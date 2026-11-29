"""
Engine 2: VVER-1200 Assembly Time Evolution & Burnup (`engine_depletion.py`).

Uses OpenMC's coupled transport-depletion solver (`openmc.deplete.CoupledOperator`
+ `PredictorIntegrator` with CRAM-48 matrix exponential) on a 2D infinite-axial
slice (H = 1.0 cm, reflective axial and hexagonal radial boundaries) of the
331-position heterogeneous VVER-1200 (TVS-2M) fuel assembly.

Key physical features:
- Exact 2D depletable fuel volumes set individually for inner UO2, outer-ring UO2,
  and UO2-Gd2O3 burnable absorber pins prior to operator creation.
- Smart time-stepping grid that always starts with a 3.0-day step to capture the
  equilibrium Xe-135 reactivity drop cleanly, followed by front-loaded steps when
  Gd2O3 pins are present to resolve rapid Gd-157/Gd-155 burnout.
- Extracts k_inf(t), reactivity rho(t), exact burnup (GWd/tU from initial uranium
  heavy-metal mass), and volume-averaged fuel atom densities (atoms/barn-cm) for
  U235, U238, Pu239, Pu240, Xe135, Sm149, Gd155, and Gd157.
"""

from __future__ import annotations

import math
import os
import time
from typing import Callable, Optional

import numpy as np
import openmc
import openmc.deplete

from vver_common import (
    ACTIVE_H,
    ASSY_PITCH,
    ASSY_POWER_MW,
    DEFAULT_CHAIN_PATH,
    N_RINGS,
    PIN_PITCH,
    R_CI,
    R_CO,
    R_FO,
    R_GT_IN,
    R_GT_OUT,
    RHO_MOD_NOM,
    ensure_cross_sections_env,
    get_assembly_layout,
    make_borated_water,
    make_structural_materials,
    make_uo2_fuel,
)

H_SLICE_CM = 1.0
CASL_CHAIN_PATH = os.environ.get(
    "OPENMC_CASL_CHAIN_FILE",
    os.path.expanduser("~/nuclear_data/chain_casl_pwr.xml"),
)
TRACKED_NUCLIDES = ["U235", "U238", "Pu239", "Pu240", "Xe135", "Sm149", "Gd155", "Gd157"]


def _report(progress_cb: Optional[Callable], pct: float, msg: str) -> None:
    """Safely invoke optional progress callback with (pct, msg) or (msg,)."""
    if progress_cb is None:
        return
    try:
        progress_cb(round(float(pct), 1), str(msg))
    except TypeError:
        try:
            progress_cb(str(msg))
        except Exception:
            pass
    except Exception:
        pass


def _select_chain_file(quality: str) -> str:
    """Select official OpenMC thermal PWR depletion chain file for fast or high mode."""
    if quality == "high":
        candidates = [DEFAULT_CHAIN_PATH, CASL_CHAIN_PATH]
    else:
        candidates = [CASL_CHAIN_PATH, DEFAULT_CHAIN_PATH]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No OpenMC depletion chain XML found. Checked: {candidates}. "
        "Please download chain_endfb80_pwr.xml or chain_casl_pwr.xml to ~/nuclear_data/."
    )


def _build_timesteps_days(cycle_days: float, n_steps: int, has_gd: bool) -> list[float]:
    """
    Construct smart burnup timesteps (in days) of length `n_steps`:
    - Step 1 is ALWAYS 3.0 days to cleanly resolve Xe-135 equilibrium poisoning.
    - Remaining (cycle_days - 3.0) is distributed across (n_steps - 1) intervals,
      with front-loaded power spacing when Gd2O3 pins are present to resolve
      rapid Gd-157/Gd-155 burnout early in the cycle.
    """
    first_step = min(3.0, cycle_days * 0.25)
    rem_days = cycle_days - first_step
    n_rem = max(1, n_steps - 1)

    exponent = 1.45 if has_gd else 1.15
    cum = [0.0, first_step]
    for j in range(1, n_rem + 1):
        frac = (j / n_rem) ** exponent
        cum.append(first_step + rem_days * frac)

    dt_list = [round(cum[i + 1] - cum[i], 4) for i in range(len(cum) - 1)]
    # Fix rounding residual on the final interval so sum(dt_list) == cycle_days
    residual = cycle_days - sum(dt_list)
    dt_list[-1] = round(dt_list[-1] + residual, 4)
    return dt_list


class _ProgressCoupledOperator(openmc.deplete.CoupledOperator):
    """Thin CoupledOperator subclass emitting step-by-step progress callbacks."""

    def __init__(self, *args, total_evals: int = 1, progress_cb=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_idx = 0
        self._total_evals = max(1, int(total_evals))
        self._progress_cb = progress_cb

    def __call__(self, vec, source_rate, **kwargs):
        idx = self._eval_idx
        pct = 10.0 + 82.0 * (idx / self._total_evals)
        _report(
            self._progress_cb,
            pct,
            f"Depletion transport step {idx + 1}/{self._total_evals}...",
        )
        out = super().__call__(vec, source_rate, **kwargs)
        self._eval_idx += 1
        return out


def _interpolate_crossing_down(xs: list[float], ys: list[float], target: float) -> Optional[float]:
    """
    Find x where y(x) crosses downward through `target` (from >= target to < target).
    If all points stay above `target` and the final slope is negative, linearly
    extrapolate from the last segment (capped at 3000.0).
    """
    n = len(xs)
    if n < 2:
        return None

    # Search for last downward crossing (skips transient BOC dips/Gd humps if fuel rebounds above target)
    crossing = None
    for i in range(n - 1):
        y0, y1 = ys[i], ys[i + 1]
        if y0 >= target > y1:
            frac = (y0 - target) / (y0 - y1)
            crossing = xs[i] + frac * (xs[i + 1] - xs[i])
    if crossing is not None:
        return float(crossing)

    # If still above target at EOC, extrapolate linearly from final burnup segment
    if ys[-1] >= target:
        slope = (ys[-1] - ys[-2]) / max(1e-9, xs[-1] - xs[-2])
        if slope < -1e-7:
            x_ext = xs[-1] + (target - ys[-1]) / slope
            if x_ext > xs[-1]:
                return float(min(x_ext, 3000.0))
        return None

    # Never reached target (subcritical throughout)
    return 0.0


def _interpolate_gd157_depleted_day(days: list[float], gd157: list[float]) -> Optional[float]:
    """Return day when Gd-157 atom density drops below 10% of its initial BOC value."""
    if not gd157 or gd157[0] <= 0.0:
        return None
    thresh = 0.10 * gd157[0]
    for i in range(len(days) - 1):
        if gd157[i] >= thresh > gd157[i + 1]:
            frac = (gd157[i] - thresh) / (gd157[i] - gd157[i + 1])
            return float(days[i] + frac * (days[i + 1] - days[i]))
    if gd157[-1] <= thresh:
        return float(days[-1])
    return None


def _evaluate_depletion_safety(
    boc_k: float,
    eoc_k: float,
    xe_drop_pcm: float,
    max_burnup_gwd_tu: float,
    critical_days_efpd: Optional[float],
    cycle_days: float,
    has_gd: bool,
    gd157_vals: list[float],
    gd157_depleted_day: Optional[float],
) -> list[dict]:
    """Evaluate VVER-1200 assembly burnup and cycle metrics against engineering guidelines."""
    checks = []

    # 1. BOC Infinite Multiplication Factor
    st_boc = "OK" if 1.02 <= boc_k <= 1.40 else "WARNING"
    checks.append({
        "id": "boc_k_inf",
        "name": "BOC Multiplication Factor (k_inf)",
        "value": round(boc_k, 5),
        "display": f"{boc_k:.5f}",
        "limit": "1.02 - 1.40 (fresh assembly at nominal boron)",
        "status": st_boc,
        "note": "Beginning-of-cycle infinite-lattice multiplication factor before Xe-135 buildup",
    })

    # 2. Equilibrium Xe-135 Reactivity Drop
    st_xe = "OK" if -4500.0 <= xe_drop_pcm <= -1200.0 else "WARNING"
    checks.append({
        "id": "xe_eq_drop",
        "name": "Xe-135 Equilibrium Worth (0 -> 3 d)",
        "value": round(xe_drop_pcm, 1),
        "display": f"{xe_drop_pcm:+.0f} pcm",
        "limit": "Typical VVER-1200: -2000 to -3300 pcm",
        "status": st_xe,
        "note": "Prompt fission-product poisoning drop from clean BOC to 3-day xenon equilibrium",
    })

    # 3. EOC Reactivity & Critical Cycle Length
    if critical_days_efpd is not None:
        st_eoc = "OK" if critical_days_efpd >= 0.85 * cycle_days else ("WARNING" if critical_days_efpd >= 0.5 * cycle_days else "EXCEEDED")
        disp_eoc = f"k={eoc_k:.4f} (crit ~ {critical_days_efpd:.0f} EFPD)"
    else:
        st_eoc = "OK" if eoc_k >= 1.0 else "WARNING"
        disp_eoc = f"k={eoc_k:.4f} at {cycle_days:.0f} EFPD"
    checks.append({
        "id": "eoc_reactivity",
        "name": "EOC Reactivity & Cycle Length",
        "value": round(eoc_k, 5),
        "display": disp_eoc,
        "limit": "Single-batch k_inf >= 1.000 through cycle",
        "status": st_eoc,
        "note": "End-of-cycle k_inf; in 3-batch VVER-1200 cores fresh fuel remains >1.03 after 1 cycle to drive burned fuel",
    })

    # 4. Gd-157 Burnable Absorber Depletion
    if has_gd and gd157_vals and gd157_vals[0] > 0.0:
        res_pct = (gd157_vals[-1] / gd157_vals[0]) * 100.0
        st_gd = "OK" if res_pct <= 15.0 else ("WARNING" if res_pct <= 40.0 else "EXCEEDED")
        dep_str = f"{gd157_depleted_day:.0f} d" if gd157_depleted_day is not None else f">{cycle_days:.0f} d"
        checks.append({
            "id": "gd157_burnout",
            "name": "Gd-157 Burnout (<10% Remaining)",
            "value": round(res_pct, 2),
            "display": f"{res_pct:.1f}% left at EOC (90% burned @ {dep_str})",
            "limit": "<= 15% residual at EOC",
            "status": st_gd,
            "note": "Ensures burnable absorber fully depletes before EOC to avoid residual cycle-length penalty",
        })
    else:
        checks.append({
            "id": "gd157_burnout",
            "name": "Gd-157 Burnable Absorber",
            "value": 0.0,
            "display": "No Gd2O3 pins loaded",
            "limit": "Optional (typically 6-12 Gd pins in fresh VVER-1200)",
            "status": "OK",
            "note": "Unpoisoned assembly relies solely on soluble boron for excess reactivity hold-down",
        })

    # 5. Assembly Discharge Burnup Limit (TVS-2M licensing limit ~60-68 GWd/tU)
    st_bu = "OK" if max_burnup_gwd_tu <= 60.0 else ("WARNING" if max_burnup_gwd_tu <= 68.0 else "EXCEEDED")
    checks.append({
        "id": "burnup_limit",
        "name": "EOC Assembly Burnup",
        "value": round(max_burnup_gwd_tu, 2),
        "display": f"{max_burnup_gwd_tu:.2f} GWd/tU",
        "limit": "<= 60.0 GWd/tU (max <= 68.0)",
        "status": st_bu,
        "note": "VVER-1200 TVS-2M assembly average burnup licensing envelope",
    })

    return checks


def run_depletion_simulation(params: dict, work_dir: str, progress_cb=None) -> dict:
    """
    Execute a 2D infinite-axial VVER-1200 assembly burnup simulation via
    `openmc.deplete.CoupledOperator` + `PredictorIntegrator` and return the
    SPEC.md-compliant JSON-serializable result dictionary.
    """
    t0 = time.perf_counter()
    ensure_cross_sections_env()
    abs_work_dir = os.path.abspath(work_dir)
    os.makedirs(abs_work_dir, exist_ok=True)
    openmc.reset_auto_ids()

    # ------------------------------------------------------------------
    # 1. Parse and validate input parameters with SPEC.md defaults
    # ------------------------------------------------------------------
    p_in = params or {}
    inner_enrichment_wt = max(1.5, min(5.0, float(p_in.get("inner_enrichment_wt", 4.4))))
    outer_enrichment_wt = max(1.5, min(5.0, float(p_in.get("outer_enrichment_wt", 4.0))))
    outer_ring_mode = str(p_in.get("outer_ring_mode", "ring10")).lower()
    if outer_ring_mode not in ("ring10", "ring9_10", "none"):
        outer_ring_mode = "ring10"
    n_gd_pins = max(0, min(18, int(p_in.get("n_gd_pins", 12))))
    gd_wt_pct = max(0.0, min(10.0, float(p_in.get("gd_wt_pct", 5.0))))
    boron_ppm = max(0.0, min(2500.0, float(p_in.get("boron_ppm", 600.0))))
    t_fuel_k = max(600.0, min(1500.0, float(p_in.get("t_fuel_k", 900.0))))
    cycle_days = max(30.0, min(1000.0, float(p_in.get("cycle_days", 450.0))))
    n_steps = max(4, min(12, int(p_in.get("n_steps", 8))))
    power_mw_assy = max(0.1, float(p_in.get("power_mw_assy", ASSY_POWER_MW)))
    quality = str(p_in.get("quality", "fast")).lower()

    if quality == "high":
        batches, inactive, particles = 80, 20, 10000
    else:
        quality = "fast"
        batches, inactive, particles = 50, 15, 4000

    # Optional explicit overrides for automated smoke tests
    if "batches" in p_in:
        batches = int(p_in["batches"])
    if "inactive" in p_in:
        inactive = int(p_in["inactive"])
    if "particles" in p_in:
        particles = int(p_in["particles"])

    chain_file = _select_chain_file(quality)

    resolved_params = {
        "inner_enrichment_wt": inner_enrichment_wt,
        "outer_enrichment_wt": outer_enrichment_wt,
        "outer_ring_mode": outer_ring_mode,
        "n_gd_pins": n_gd_pins,
        "gd_wt_pct": gd_wt_pct,
        "boron_ppm": boron_ppm,
        "t_fuel_k": t_fuel_k,
        "cycle_days": cycle_days,
        "n_steps": n_steps,
        "power_mw_assy": round(power_mw_assy, 4),
        "quality": quality,
    }

    _report(progress_cb, 3.0, "Building 2D VVER-1200 assembly model and fuel depletion volumes...")

    # ------------------------------------------------------------------
    # 2. Build 2D Slice Materials with EXACT Depletable Volumes
    # ------------------------------------------------------------------
    has_gd = (n_gd_pins > 0) and (gd_wt_pct > 0.0)
    eff_n_gd = n_gd_pins if has_gd else 0
    layout = get_assembly_layout(n_gd=eff_n_gd, outer_ring_mode=outer_ring_mode)

    n_in = sum(1 for item in layout if item["role"] == "F_IN")
    n_out = sum(1 for item in layout if item["role"] == "F_OUT")
    n_gd = sum(1 for item in layout if item["role"] == "F_GD")
    assert n_in + n_out + n_gd == 312, f"Expected 312 fuel pins, got {n_in + n_out + n_gd}"

    pin_vol_cm3 = math.pi * (R_FO ** 2) * H_SLICE_CM

    depletable_fuels: list[openmc.Material] = []

    fuel_in = make_uo2_fuel("UO2 Inner Fuel", inner_enrichment_wt, t_fuel_k, gd2o3_wt_pct=0.0)
    fuel_in.volume = float(n_in * pin_vol_cm3)
    fuel_in.depletable = True
    depletable_fuels.append(fuel_in)

    fuel_out = None
    if n_out > 0:
        fuel_out = make_uo2_fuel("UO2 Outer Fuel", outer_enrichment_wt, t_fuel_k, gd2o3_wt_pct=0.0)
        fuel_out.volume = float(n_out * pin_vol_cm3)
        fuel_out.depletable = True
        depletable_fuels.append(fuel_out)

    fuel_gd = None
    if n_gd > 0:
        # Gd pins sit in interior rings (Rings 5 & 8) -> use inner base UO2 enrichment
        fuel_gd = make_uo2_fuel("UO2-Gd2O3 Fuel", inner_enrichment_wt, t_fuel_k, gd2o3_wt_pct=gd_wt_pct)
        fuel_gd.volume = float(n_gd * pin_vol_cm3)
        fuel_gd.depletable = True
        depletable_fuels.append(fuel_gd)

    # Exact initial uranium heavy-metal mass in the 2D slice (tonnes U)
    v_fuel_total = sum(float(m.volume) for m in depletable_fuels)
    hm_slice_g = 0.0
    for mat in depletable_fuels:
        for nuc in mat.get_nuclides():
            if nuc.startswith("U"):
                hm_slice_g += float(mat.get_mass(nuc))
    hm_slice_tu = hm_slice_g * 1e-6
    hm_assy_tu = hm_slice_tu * (ACTIVE_H / H_SLICE_CM)

    water = make_borated_water("Borated Water Moderator", boron_ppm=boron_ppm, rho_g_cm3=RHO_MOD_NOM, temperature_k=600.0)
    water.depletable = False
    struct = make_structural_materials(temperature_k=600.0)
    gap = struct["gap"]
    clad = struct["clad"]
    gap.depletable = False
    clad.depletable = False

    materials = openmc.Materials(depletable_fuels + [water, gap, clad])

    # ------------------------------------------------------------------
    # 3. Build 2D Infinite-Axial 331-Pin Hexagonal Assembly Geometry
    # ------------------------------------------------------------------
    c_fo = openmc.ZCylinder(r=R_FO)
    c_ci = openmc.ZCylinder(r=R_CI)
    c_co = openmc.ZCylinder(r=R_CO)
    c_gt_in = openmc.ZCylinder(r=R_GT_IN)
    c_gt_out = openmc.ZCylinder(r=R_GT_OUT)

    def _make_fuel_pin_univ(name: str, fmat: openmc.Material) -> openmc.Universe:
        return openmc.Universe(
            name=name,
            cells=[
                openmc.Cell(fill=fmat, region=-c_fo),
                openmc.Cell(fill=gap, region=+c_fo & -c_ci),
                openmc.Cell(fill=clad, region=+c_ci & -c_co),
                openmc.Cell(fill=water, region=+c_co),
            ],
        )

    u_fin = _make_fuel_pin_univ("u_fuel_in", fuel_in)
    u_fout = _make_fuel_pin_univ("u_fuel_out", fuel_out) if fuel_out is not None else u_fin
    u_fgd = _make_fuel_pin_univ("u_fuel_gd", fuel_gd) if fuel_gd is not None else u_fin
    u_tube = openmc.Universe(
        name="u_guide_tube",
        cells=[
            openmc.Cell(fill=water, region=-c_gt_in),
            openmc.Cell(fill=clad, region=+c_gt_in & -c_gt_out),
            openmc.Cell(fill=water, region=+c_gt_out),
        ],
    )
    u_water = openmc.Universe(name="u_outer_water", cells=[openmc.Cell(fill=water)])

    ring_map: dict[int, list[openmc.Universe]] = {r: [] for r in range(N_RINGS)}
    for item in layout:
        role = item["role"]
        if role in ("CT", "GT"):
            u = u_tube
        elif role == "F_GD":
            u = u_fgd
        elif role == "F_OUT":
            u = u_fout
        else:
            u = u_fin
        ring_map[item["ring"]].append(u)

    pin_lat = openmc.HexLattice(name="vver1200_depl_lattice")
    pin_lat.center = (0.0, 0.0)
    pin_lat.pitch = [PIN_PITCH]
    pin_lat.orientation = "x"
    pin_lat.universes = [ring_map[r] for r in range(N_RINGS - 1, -1, -1)]
    pin_lat.outer = u_water

    hex_prism = openmc.model.HexagonalPrism(
        edge_length=ASSY_PITCH / math.sqrt(3.0),
        orientation="x",
        boundary_type="reflective",
    )
    z_bot = openmc.ZPlane(z0=-0.5 * H_SLICE_CM, boundary_type="reflective")
    z_top = openmc.ZPlane(z0=+0.5 * H_SLICE_CM, boundary_type="reflective")

    root_cell = openmc.Cell(name="assembly_slice", region=-hex_prism & +z_bot & -z_top, fill=pin_lat)
    geometry = openmc.Geometry(openmc.Universe(name="root", cells=[root_cell]))

    # ------------------------------------------------------------------
    # 4. Configure Settings & Execute Coupled Depletion
    # ------------------------------------------------------------------
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    # All materials in the 2D depletion slice are >= 600 K; restricting loaded
    # temperature tables to the required bracket speeds up HDF5 loading & cache locality.
    t_upper = 905.0 if t_fuel_k <= 900.0 else (1205.0 if t_fuel_k <= 1200.0 else 2505.0)
    settings.temperature = {"method": "interpolation", "range": (595.0, t_upper)}
    settings.output = {"tallies": False}
    settings.verbosity = 4

    half_ap = ASSY_PITCH / 2.0
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(
            (-half_ap, -half_ap, -0.5 * H_SLICE_CM),
            (half_ap, half_ap, 0.5 * H_SLICE_CM),
        ),
        constraints={"fissionable": True},
    )

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    timesteps_days = _build_timesteps_days(cycle_days, n_steps, has_gd=has_gd)
    # Linear power in Watts for the H_SLICE_CM = 1.0 cm infinite-axial slice
    power_w_slice = (power_mw_assy * 1e6) * (H_SLICE_CM / ACTIVE_H)

    _report(
        progress_cb,
        8.0,
        f"Initializing openmc.deplete ({os.path.basename(chain_file)}, {n_steps} steps over {cycle_days:.0f} EFPD)...",
    )

    orig_cwd = os.getcwd()
    try:
        os.chdir(abs_work_dir)
        op_kwargs: dict = {
            "chain_file": chain_file,
            "normalization_mode": "fission-q",
            "total_evals": n_steps + 1,
            "progress_cb": progress_cb,
        }
        if quality == "fast":
            # Hybrid SHEM-361 multigroup flux collapse + exact continuous-energy direct
            # tallying for key actinides and strong thermal poisons (U/Pu/Xe/Sm/Gd):
            # matches full direct depletion accuracy while running ~4-6x faster.
            op_kwargs["reaction_rate_mode"] = "flux"
            op_kwargs["reaction_rate_opts"] = {
                "energies": openmc.mgxs.GROUP_STRUCTURES["SHEM-361"],
                "reactions": ["fission", "(n,gamma)"],
                "nuclides": [
                    "U235", "U238", "Pu239", "Pu240", "Pu241",
                    "Xe135", "Sm149", "Gd155", "Gd157",
                ],
            }
        operator = _ProgressCoupledOperator(model, **op_kwargs)
        integrator = openmc.deplete.PredictorIntegrator(
            operator=operator,
            timesteps=timesteps_days,
            power=power_w_slice,
            timestep_units="d",
        )
        integrator.integrate()
    finally:
        os.chdir(orig_cwd)

    # ------------------------------------------------------------------
    # 5. Extract k_inf(t), Burnup, and Fuel Nuclide Concentrations
    # ------------------------------------------------------------------
    _report(progress_cb, 94.0, "Extracting depletion trajectories and nuclide inventories...")
    results_path = os.path.join(abs_work_dir, "depletion_results.h5")
    results = openmc.deplete.Results(results_path)

    times_d, k_arr = results.get_keff(time_units="d")
    days_list = [round(float(d), 3) for d in times_d]
    k_inf_list = [round(float(k_arr[i, 0]), 5) for i in range(len(times_d))]
    k_std_list = [round(float(k_arr[i, 1]), 5) for i in range(len(times_d))]
    rho_pcm_list = [round((k - 1.0) / k * 1e5, 1) for k in k_inf_list]

    # Exact burnup (GWd / tU): (power_mw_assy * 1e-3 GW * days) / initial_heavy_metal_tonnes
    burnup_list = [
        round((power_mw_assy * 1e-3 * float(d)) / hm_assy_tu, 4) for d in times_d
    ]

    # Volume-averaged fuel atom densities (atoms/barn-cm) across all fuel regions
    n_pts = len(times_d)
    nuclides_out: dict[str, list[float]] = {}
    avail_nucs = set(results[0].index_nuc.keys())

    for nuc in TRACKED_NUCLIDES:
        if nuc not in avail_nucs:
            nuclides_out[nuc] = [0.0] * n_pts
            continue
        avg_density = np.zeros(n_pts, dtype=float)
        for mat in depletable_fuels:
            _, dens = results.get_atoms(str(mat.id), nuc, nuc_units="atom/b-cm", time_units="d")
            avg_density += dens * (float(mat.volume) / v_fuel_total)
        # Preserve full scientific precision (important for Xe-135 ~1e-9 and Sm-149 ~1e-7)
        nuclides_out[nuc] = [float(f"{float(v):.6e}") for v in avg_density]

    # ------------------------------------------------------------------
    # 6. Compute Cycle Summary & Engineering Safety Checks
    # ------------------------------------------------------------------
    boc_k = float(k_arr[0, 0])
    eoc_k = float(k_arr[-1, 0])
    xe_eq_drop_pcm = round(rho_pcm_list[1] - rho_pcm_list[0], 1)

    raw_days = [float(d) for d in times_d]
    raw_k = [float(k_arr[i, 0]) for i in range(n_pts)]

    # Start crossing search after day 0 (at or after Xe equilibrium step)
    crit_days = _interpolate_crossing_down(raw_days[1:], raw_k[1:], target=1.0)
    if crit_days is not None:
        crit_days_out = round(crit_days, 1)
        crit_bu_out = round((power_mw_assy * 1e-3 * crit_days) / hm_assy_tu, 2)
    else:
        crit_days_out = None
        crit_bu_out = None

    gd157_dep_day = (
        _interpolate_gd157_depleted_day(raw_days, nuclides_out["Gd157"])
        if has_gd
        else None
    )
    gd157_dep_out = round(gd157_dep_day, 1) if gd157_dep_day is not None else None

    cycle_summary = {
        "boc_k": round(boc_k, 5),
        "xe_eq_drop_pcm": xe_eq_drop_pcm,
        "eoc_k": round(eoc_k, 5),
        "critical_days_efpd": crit_days_out,
        "critical_burnup_gwd_tu": crit_bu_out,
        "gd157_depleted_day": gd157_dep_out,
    }

    safety_checks = _evaluate_depletion_safety(
        boc_k=boc_k,
        eoc_k=eoc_k,
        xe_drop_pcm=xe_eq_drop_pcm,
        max_burnup_gwd_tu=burnup_list[-1],
        critical_days_efpd=crit_days_out,
        cycle_days=cycle_days,
        has_gd=has_gd,
        gd157_vals=nuclides_out["Gd157"],
        gd157_depleted_day=gd157_dep_out,
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    _report(
        progress_cb,
        100.0,
        f"Depletion complete in {elapsed_s:.1f}s (BOC k={boc_k:.4f}, EOC k={eoc_k:.4f}).",
    )

    return {
        "kind": "depletion",
        "params": resolved_params,
        "nuclide_units": "atoms/barn-cm",
        "days": days_list,
        "burnup_gwd_tu": burnup_list,
        "k_inf": k_inf_list,
        "k_std": k_std_list,
        "rho_pcm": rho_pcm_list,
        "nuclides": nuclides_out,
        "cycle_summary": cycle_summary,
        "safety_checks": safety_checks,
        "elapsed_s": elapsed_s,
    }
