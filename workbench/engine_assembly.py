"""
Engine 1: Single 3D VVER-1200 (TVS-2M) Fuel Assembly Sandbox (OpenMC).

Supports:
  - Individual selection of any subset of the 18 control rod guide tubes (IDs 0..17)
    with continuous axial insertion depth 0..100%.
  - Radial enrichment zoning (inner vs. outer peripheral rings: 'ring10', 'ring9_10', 'none').
  - 0..18 UO2-Gd2O3 integral burnable absorber pins with configurable Gd2O3 wt%.
  - Soluble boron concentration, fuel Doppler temperature, and moderator void fraction.
  - Optional 8-zone axial water density & temperature feedback profile (0.73 -> 0.65 g/cm^3,
    570 K -> 602 K from core bottom to top).
  - Full 3D pin-by-pin x 16-slice axial fission power tallies with exact coordinate mapping,
    sum-conservation verification, leakage extraction, and VVER-1200 safety checks.
"""

import glob
import math
import os
import re
import shutil
import subprocess
import time
import numpy as np
import openmc

from vver_common import (
    ACTIVE_H,
    ASSY_PITCH,
    HALF_H,
    LHGR_AVG_W_CM,
    N_FUEL_PINS_PER_ASSY,
    N_RINGS,
    PIN_PITCH,
    R_CI,
    R_CO,
    R_CR_ABS,
    R_CR_CLAD,
    R_FO,
    R_GT_IN,
    R_GT_OUT,
    RHO_MOD_NOM,
    T_MOD_NOM_K,
    TOTAL_HALF_H,
    ensure_cross_sections_env,
    evaluate_assembly_safety,
    get_assembly_layout,
    make_borated_water,
    make_structural_materials,
    make_uo2_fuel,
    map_hex_distribcell_xy,
    water_density_162bar,
)

N_AXIAL = 16
N_AXIAL_DENSITY_ZONES = 8
Z_PLANE_EPS = 1.0e-6

QUALITY_PRESETS = {
    "fast": {"batches": 80, "inactive": 30, "particles": 10000},
    "high": {"batches": 150, "inactive": 50, "particles": 25000},
}

_BATCH_LINE_RE = re.compile(r"^\s*(\d+)/(\d+)\s+([0-9.]+)")


def _emit_progress(progress_cb, pct: float, stage: str):
    """Safely invoke optional progress callback."""
    if progress_cb is not None:
        try:
            progress_cb(round(float(pct), 1), str(stage))
        except Exception:
            pass


def _parse_params(params: dict) -> dict:
    """Validate and normalize input parameters against SPEC.md defaults."""
    p = params or {}

    raw_rods = p.get("selected_rods", [])
    if raw_rods is None:
        raw_rods = []
    selected_rods = sorted({int(r) for r in raw_rods if 0 <= int(r) <= 17})

    rod_insertion_pct = max(0.0, min(100.0, float(p.get("rod_insertion_pct", 0.0))))
    inner_enrichment_wt = max(0.5, min(20.0, float(p.get("inner_enrichment_wt", 4.4))))
    outer_enrichment_wt = max(0.5, min(20.0, float(p.get("outer_enrichment_wt", 4.4))))

    outer_ring_mode = str(p.get("outer_ring_mode", "ring10")).strip()
    if outer_ring_mode not in ("ring10", "ring9_10", "none"):
        raise ValueError(
            f"Invalid outer_ring_mode '{outer_ring_mode}'; expected 'ring10', 'ring9_10', or 'none'."
        )

    n_gd_pins = max(0, min(18, int(p.get("n_gd_pins", 0))))
    gd_wt_pct = max(0.0, min(15.0, float(p.get("gd_wt_pct", 5.0))))
    boron_ppm = max(0.0, min(5000.0, float(p.get("boron_ppm", 600.0))))
    t_fuel_k = max(300.0, min(2400.0, float(p.get("t_fuel_k", 900.0))))
    t_mod_k = max(540.0, min(615.0, float(p.get("t_mod_k", T_MOD_NOM_K))))
    void_pct = max(0.0, min(95.0, float(p.get("void_pct", 0.0))))
    raw_ax = p.get("axial_density_profile", False)
    if isinstance(raw_ax, str):
        axial_density_profile = raw_ax.strip().lower() in ("true", "1", "yes", "on")
    else:
        axial_density_profile = bool(raw_ax)

    quality = str(p.get("quality", "fast")).strip().lower()
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"Invalid quality '{quality}'; expected 'fast' or 'high'.")

    ref_rho_raw = p.get("ref_rho_pcm", None)
    ref_rho_pcm = None if (ref_rho_raw is None or ref_rho_raw == "") else float(ref_rho_raw)

    return {
        "selected_rods": selected_rods,
        "rod_insertion_pct": rod_insertion_pct,
        "inner_enrichment_wt": inner_enrichment_wt,
        "outer_enrichment_wt": outer_enrichment_wt,
        "outer_ring_mode": outer_ring_mode,
        "n_gd_pins": n_gd_pins,
        "gd_wt_pct": gd_wt_pct,
        "boron_ppm": boron_ppm,
        "t_fuel_k": t_fuel_k,
        "t_mod_k": t_mod_k,
        "void_pct": void_pct,
        "axial_density_profile": axial_density_profile,
        "quality": quality,
        "ref_rho_pcm": ref_rho_pcm,
    }


def _build_assembly_model(cfg: dict):
    """
    Construct the 3D VVER-1200 OpenMC model for the normalized parameter dict.

    Returns:
        materials: openmc.Materials
        geometry: openmc.Geometry
        fuel_cells: dict[str, openmc.Cell] mapping active fuel role -> pellet cell
        layout: list[dict] (331 assembly positions)
        meta: dict with n_slabs, active_roles, role_counts, any_rod_inserted, z_tip
    """
    openmc.reset_auto_ids()

    layout = get_assembly_layout(
        n_gd=cfg["n_gd_pins"],
        outer_ring_mode=cfg["outer_ring_mode"],
    )

    layout_by_ring = {r: [] for r in range(N_RINGS)}
    role_counts = {}
    for item in layout:
        layout_by_ring[item["ring"]].append(item)
        role = item["role"]
        if role.startswith("F_"):
            role_counts[role] = role_counts.get(role, 0) + 1

    active_roles = [r for r in ("F_IN", "F_OUT", "F_GD") if role_counts.get(r, 0) > 0]
    assert sum(role_counts.values()) == N_FUEL_PINS_PER_ASSY, (
        f"Expected {N_FUEL_PINS_PER_ASSY} fuel pins, got {sum(role_counts.values())}"
    )

    selected_set = set(cfg["selected_rods"])
    any_rod_inserted = (len(selected_set) > 0) and (cfg["rod_insertion_pct"] > 0.0)
    z_tip = HALF_H - (cfg["rod_insertion_pct"] / 100.0) * ACTIVE_H

    # --- Materials ---
    struct = make_structural_materials(temperature_k=600.0)

    fuel_mats = {}
    if "F_IN" in active_roles:
        fuel_mats["F_IN"] = make_uo2_fuel(
            "UO2_Inner",
            cfg["inner_enrichment_wt"],
            cfg["t_fuel_k"],
            gd2o3_wt_pct=0.0,
        )
    if "F_OUT" in active_roles:
        fuel_mats["F_OUT"] = make_uo2_fuel(
            "UO2_Outer",
            cfg["outer_enrichment_wt"],
            cfg["t_fuel_k"],
            gd2o3_wt_pct=0.0,
        )
    if "F_GD" in active_roles:
        fuel_mats["F_GD"] = make_uo2_fuel(
            "UO2_Gd",
            cfg["inner_enrichment_wt"],
            cfg["t_fuel_k"],
            gd2o3_wt_pct=cfg["gd_wt_pct"],
        )

    void_factor = 1.0 - cfg["void_pct"] / 100.0
    t_mod_nom = float(cfg["t_mod_k"])
    if cfg["axial_density_profile"]:
        n_slabs = N_AXIAL_DENSITY_ZONES
        t_lo = max(540.0, t_mod_nom - 16.0)
        t_hi = min(618.0, t_mod_nom + 16.0)
        temp_zones = np.linspace(t_lo, t_hi, n_slabs)
        rho_zones = np.array([water_density_162bar(float(tk)) * void_factor for tk in temp_zones], dtype=float)
        water_zones = [
            make_borated_water(
                f"Water_Zone_{k}",
                cfg["boron_ppm"],
                float(rho_zones[k]),
                float(temp_zones[k]),
            )
            for k in range(n_slabs)
        ]
    else:
        n_slabs = 1
        rho_unif = water_density_162bar(t_mod_nom) * void_factor
        water_zones = [
            make_borated_water(
                "Water_Uniform",
                cfg["boron_ppm"],
                float(rho_unif),
                t_mod_nom,
            )
        ]

    mat_list = list(fuel_mats.values()) + [struct["gap"], struct["clad"]] + water_zones
    if any_rod_inserted:
        mat_list.extend([struct["b4c"], struct["ss304"]])
    materials = openmc.Materials(mat_list)

    # --- Shared Radial Surfaces ---
    s_fo = openmc.ZCylinder(r=R_FO)
    s_ci = openmc.ZCylinder(r=R_CI)
    s_co = openmc.ZCylinder(r=R_CO)
    s_cr_abs = openmc.ZCylinder(r=R_CR_ABS)
    s_cr_clad = openmc.ZCylinder(r=R_CR_CLAD)
    s_gt_in = openmc.ZCylinder(r=R_GT_IN)
    s_gt_out = openmc.ZCylinder(r=R_GT_OUT)

    # --- Shared Fuel Pin Core Universes (clipped at r = R_CO by slab pin universe) ---
    # Reusing a single pellet cell per role across axial slabs gives exact DistribcellFilter
    # tracking with at most 3 filters (F_IN, F_OUT, F_GD) even for 8 axial water zones.
    fuel_cells = {}
    fuel_core_univs = {}
    for role in active_roles:
        c_fuel = openmc.Cell(name=f"FuelPellet_{role}", fill=fuel_mats[role], region=-s_fo)
        c_gap = openmc.Cell(name=f"FuelGap_{role}", fill=struct["gap"], region=+s_fo & -s_ci)
        c_clad = openmc.Cell(name=f"FuelClad_{role}", fill=struct["clad"], region=+s_ci)
        fuel_cells[role] = c_fuel
        fuel_core_univs[role] = openmc.Universe(
            name=f"FuelCore_{role}",
            cells=[c_fuel, c_gap, c_clad],
        )

    # --- Axial Slab Surfaces and Outer Hexagonal Prism ---
    assy_hex = openmc.model.HexagonalPrism(
        edge_length=ASSY_PITCH / math.sqrt(3.0),
        orientation="x",
        boundary_type="reflective",
    )
    z_slab_edges = np.linspace(-HALF_H, +HALF_H, n_slabs + 1)
    z_planes = [openmc.ZPlane(z0=float(z)) for z in z_slab_edges]
    z_bot_refl = openmc.ZPlane(z0=-TOTAL_HALF_H, boundary_type="vacuum")
    z_top_refl = openmc.ZPlane(z0=+TOTAL_HALF_H, boundary_type="vacuum")

    root_cells = []
    for k in range(n_slabs):
        z_lo = float(z_slab_edges[k])
        z_hi = float(z_slab_edges[k + 1])
        water_k = water_zones[k]

        # Fuel pin universes for slab k
        pin_univs_k = {}
        for role in active_roles:
            pin_univs_k[role] = openmc.Universe(
                name=f"Pin_{role}_z{k}",
                cells=[
                    openmc.Cell(
                        name=f"PinInterior_{role}_z{k}",
                        fill=fuel_core_univs[role],
                        region=-s_co,
                    ),
                    openmc.Cell(
                        name=f"PinCoolant_{role}_z{k}",
                        fill=water_k,
                        region=+s_co,
                    ),
                ],
            )

        # Central instrumentation tube & unrodded guide tube for slab k
        ct_u_k = openmc.Universe(
            name=f"CentralTube_z{k}",
            cells=[
                openmc.Cell(fill=water_k, region=-s_gt_in),
                openmc.Cell(fill=struct["clad"], region=+s_gt_in & -s_gt_out),
                openmc.Cell(fill=water_k, region=+s_gt_out),
            ],
        )
        gt_out_u_k = openmc.Universe(
            name=f"GuideTube_Out_z{k}",
            cells=[
                openmc.Cell(fill=water_k, region=-s_gt_in),
                openmc.Cell(fill=struct["clad"], region=+s_gt_in & -s_gt_out),
                openmc.Cell(fill=water_k, region=+s_gt_out),
            ],
        )

        # Inserted guide tube universe for slab k (handles partial insertion without coincident ZPlanes)
        if any_rod_inserted:
            if z_tip <= z_lo + Z_PLANE_EPS:
                # Entire slab is above rod tip -> fully rodded
                gt_ins_u_k = openmc.Universe(
                    name=f"GuideTube_InFull_z{k}",
                    cells=[
                        openmc.Cell(fill=struct["b4c"], region=-s_cr_abs),
                        openmc.Cell(fill=struct["ss304"], region=+s_cr_abs & -s_cr_clad),
                        openmc.Cell(fill=water_k, region=+s_cr_clad & -s_gt_in),
                        openmc.Cell(fill=struct["clad"], region=+s_gt_in & -s_gt_out),
                        openmc.Cell(fill=water_k, region=+s_gt_out),
                    ],
                )
            elif z_tip >= z_hi - Z_PLANE_EPS:
                # Entire slab is below rod tip -> water-filled
                gt_ins_u_k = gt_out_u_k
            else:
                # Rod tip lies strictly inside slab k
                z_tip_plane = openmc.ZPlane(z0=float(z_tip))
                gt_ins_u_k = openmc.Universe(
                    name=f"GuideTube_InPartial_z{k}",
                    cells=[
                        openmc.Cell(fill=water_k, region=-s_gt_in & -z_tip_plane),
                        openmc.Cell(fill=struct["b4c"], region=-s_cr_abs & +z_tip_plane),
                        openmc.Cell(
                            fill=struct["ss304"],
                            region=+s_cr_abs & -s_cr_clad & +z_tip_plane,
                        ),
                        openmc.Cell(
                            fill=water_k,
                            region=+s_cr_clad & -s_gt_in & +z_tip_plane,
                        ),
                        openmc.Cell(fill=struct["clad"], region=+s_gt_in & -s_gt_out),
                        openmc.Cell(fill=water_k, region=+s_gt_out),
                    ],
                )
        else:
            gt_ins_u_k = gt_out_u_k

        # Assemble 11-ring HexLattice (ring 10 down to ring 0)
        rings_k = []
        for r in range(N_RINGS - 1, -1, -1):
            ring_univs = []
            for p in layout_by_ring[r]:
                role = p["role"]
                if role == "CT":
                    ring_univs.append(ct_u_k)
                elif role == "GT":
                    if any_rod_inserted and p["gt_id"] in selected_set:
                        ring_univs.append(gt_ins_u_k)
                    else:
                        ring_univs.append(gt_out_u_k)
                else:
                    ring_univs.append(pin_univs_k[role])
            rings_k.append(ring_univs)

        outer_u_k = openmc.Universe(
            name=f"OuterWater_z{k}",
            cells=[openmc.Cell(fill=water_k)],
        )
        hex_lat_k = openmc.HexLattice(name=f"VVER1200_Lat_z{k}")
        hex_lat_k.center = (0.0, 0.0)
        hex_lat_k.pitch = [PIN_PITCH]
        hex_lat_k.orientation = "x"
        hex_lat_k.outer = outer_u_k
        hex_lat_k.universes = rings_k

        root_cells.append(
            openmc.Cell(
                name=f"Active_Slab_z{k}",
                fill=hex_lat_k,
                region=-assy_hex & +z_planes[k] & -z_planes[k + 1],
            )
        )

    # Axial water reflectors (cold inlet water at bottom, hot outlet water at top)
    root_cells.append(
        openmc.Cell(
            name="Bottom_Water_Reflector",
            fill=water_zones[0],
            region=-assy_hex & +z_bot_refl & -z_planes[0],
        )
    )
    root_cells.append(
        openmc.Cell(
            name="Top_Water_Reflector",
            fill=water_zones[-1],
            region=-assy_hex & +z_planes[-1] & -z_top_refl,
        )
    )

    geometry = openmc.Geometry(root_cells)
    geometry.determine_paths()

    for role in active_roles:
        expected = n_slabs * role_counts[role]
        actual = fuel_cells[role].num_instances
        assert actual == expected, (
            f"Distribcell count mismatch for {role}: expected {expected}, got {actual}"
        )

    meta = {
        "n_slabs": n_slabs,
        "active_roles": active_roles,
        "role_counts": role_counts,
        "any_rod_inserted": any_rod_inserted,
        "z_tip": z_tip,
    }
    return materials, geometry, fuel_cells, layout, meta


def _run_openmc_with_progress(work_dir: str, batches: int, progress_cb=None):
    """Execute OpenMC inside work_dir while streaming batch progress to progress_cb."""
    openmc_bin = shutil.which("openmc")
    if not openmc_bin:
        openmc.run(cwd=work_dir, output=False)
        return

    env = os.environ.copy()
    proc = subprocess.Popen(
        [openmc_bin],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    tail_lines = []
    last_reported_batch = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        stripped = line.rstrip()
        if stripped:
            tail_lines.append(stripped)
            if len(tail_lines) > 40:
                tail_lines.pop(0)
        m = _BATCH_LINE_RE.match(line)
        if m:
            b_cur = int(m.group(1))
            b_tot = max(1, int(m.group(2)))
            if b_cur > last_reported_batch:
                last_reported_batch = b_cur
                pct = 15.0 + 75.0 * (b_cur / b_tot)
                _emit_progress(
                    progress_cb,
                    pct,
                    f"Monte Carlo transport batch {b_cur}/{b_tot}",
                )

    rc = proc.wait()
    if rc != 0:
        err_tail = "\n".join(tail_lines[-20:])
        raise RuntimeError(f"OpenMC exited with status {rc}:\n{err_tail}")


def _extract_leakage_pct(sp: openmc.StatePoint) -> float:
    """Extract total neutron leakage fraction (%) from OpenMC global_tallies."""
    for row in sp.global_tallies:
        name = row["name"]
        if isinstance(name, (bytes, bytearray)):
            name = name.decode("utf-8", errors="ignore")
        if str(name).strip() == "leakage":
            return float(row["mean"]) * 100.0
    return 0.0


def run_assembly_simulation(params: dict, work_dir: str, progress_cb=None) -> dict:
    """
    Run a full 3D single VVER-1200 fuel assembly OpenMC eigenvalue simulation.

    Args:
        params: Input configuration dict matching SPEC.md Section 2.
        work_dir: Directory where XML inputs and HDF5 outputs are written.
        progress_cb: Optional callback(pct: float, stage: str) for live progress.

    Returns:
        JSON-serializable dict strictly conforming to SPEC.md Section 2 output schema.
    """
    t0 = time.time()
    ensure_cross_sections_env()

    cfg = _parse_params(params)
    preset = QUALITY_PRESETS[cfg["quality"]]
    batches = preset["batches"]
    inactive = preset["inactive"]
    particles = preset["particles"]

    os.makedirs(work_dir, exist_ok=True)
    # Remove stale statepoint/summary files so we always read fresh results
    for stale in glob.glob(os.path.join(work_dir, "statepoint.*.h5")):
        try:
            os.remove(stale)
        except OSError:
            pass
    stale_summary = os.path.join(work_dir, "summary.h5")
    if os.path.exists(stale_summary):
        try:
            os.remove(stale_summary)
        except OSError:
            pass

    _emit_progress(progress_cb, 5.0, "Building 3D VVER-1200 hexagonal assembly model")
    materials, geometry, fuel_cells, layout, meta = _build_assembly_model(cfg)
    n_slabs = meta["n_slabs"]
    active_roles = meta["active_roles"]
    any_rod_inserted = meta["any_rod_inserted"]
    z_tip = meta["z_tip"]

    # --- Settings ---
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.temperature = {"method": "interpolation"}
    settings.output = {"tallies": False}

    source_box = openmc.stats.Box(
        [-13.5, -12.0, -HALF_H],
        [+13.5, +12.0, +HALF_H],
    )
    settings.source = openmc.IndependentSource(
        space=source_box,
        constraints={"fissionable": True},
    )

    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left = (-13.6, -11.8, -HALF_H)
    entropy_mesh.upper_right = (+13.6, +11.8, +HALF_H)
    entropy_mesh.dimension = (4, 4, N_AXIAL)
    settings.entropy_mesh = entropy_mesh

    # --- Tallies ---
    z_edges = np.linspace(-HALF_H, +HALF_H, N_AXIAL + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    z_mesh = openmc.RegularMesh(name="axial_mesh")
    z_mesh.lower_left = (-14.5, -14.5, -HALF_H)
    z_mesh.upper_right = (+14.5, +14.5, +HALF_H)
    z_mesh.dimension = (1, 1, N_AXIAL)
    mesh_f = openmc.MeshFilter(z_mesh)

    tally_list = []
    for role in active_roles:
        distrib_f = openmc.DistribcellFilter(fuel_cells[role])

        t_3d = openmc.Tally(name=f"power_3d_{role}")
        t_3d.filters = [distrib_f, mesh_f]
        t_3d.scores = ["kappa-fission"]
        tally_list.append(t_3d)

        t_pin = openmc.Tally(name=f"power_pin_{role}")
        t_pin.filters = [distrib_f]
        t_pin.scores = ["kappa-fission"]
        tally_list.append(t_pin)

    t_axial = openmc.Tally(name="power_axial")
    t_axial.filters = [mesh_f]
    t_axial.scores = ["kappa-fission"]
    tally_list.append(t_axial)

    tallies = openmc.Tallies(tally_list)

    _emit_progress(progress_cb, 12.0, "Exporting OpenMC XML inputs")
    materials.export_to_xml(path=os.path.join(work_dir, "materials.xml"))
    geometry.export_to_xml(path=os.path.join(work_dir, "geometry.xml"))
    settings.export_to_xml(path=os.path.join(work_dir, "settings.xml"))
    tallies.export_to_xml(path=os.path.join(work_dir, "tallies.xml"))

    _emit_progress(progress_cb, 15.0, f"Starting OpenMC ({batches} batches x {particles} particles)")
    _run_openmc_with_progress(work_dir, batches, progress_cb=progress_cb)

    _emit_progress(progress_cb, 92.0, "Post-processing 3D pin power tallies and safety checks")
    sp_path = os.path.join(work_dir, f"statepoint.{batches}.h5")
    if not os.path.exists(sp_path):
        raise FileNotFoundError(f"Expected OpenMC statepoint not found: {sp_path}")

    # Deterministic 312-pin layout reference for coordinate & role mapping
    fuel_layout = [p for p in layout if p["role"].startswith("F_")]
    assert len(fuel_layout) == N_FUEL_PINS_PER_ASSY
    layout_xy = np.array([(p["x"], p["y"]) for p in fuel_layout], dtype=float)

    p_3d_raw = np.zeros((N_FUEL_PINS_PER_ASSY, N_AXIAL), dtype=float)
    p_pin_raw = np.zeros(N_FUEL_PINS_PER_ASSY, dtype=float)
    instance_counts = np.zeros(N_FUEL_PINS_PER_ASSY, dtype=int)

    with openmc.StatePoint(sp_path) as sp:
        k_val = float(sp.keff.nominal_value)
        k_std = float(sp.keff.std_dev)
        rho_pcm = (k_val - 1.0) / k_val * 1.0e5
        rho_std_pcm = (k_std / (k_val ** 2)) * 1.0e5
        leakage_pct = _extract_leakage_pct(sp)

        t_ax_obj = sp.get_tally(name="power_axial")
        p_ax_raw = np.asarray(t_ax_obj.mean, dtype=float).ravel()
        p_ax_std_raw = np.asarray(t_ax_obj.std_dev, dtype=float).ravel()
        assert p_ax_raw.shape == (N_AXIAL,)

        for role in active_roles:
            cell = fuel_cells[role]
            n_inst = cell.num_instances
            coords = map_hex_distribcell_xy([cell], pitch=PIN_PITCH)
            assert coords.shape == (n_inst, 2), (
                f"Coordinate shape mismatch for {role}: {coords.shape} vs ({n_inst}, 2)"
            )

            t3d_vals = np.asarray(
                sp.get_tally(name=f"power_3d_{role}").mean,
                dtype=float,
            ).reshape((n_inst, N_AXIAL))
            tpin_vals = np.asarray(
                sp.get_tally(name=f"power_pin_{role}").mean,
                dtype=float,
            ).ravel()
            assert tpin_vals.shape == (n_inst,)

            # Vectorized nearest-neighbor matching from OpenMC instance (x, y) to canonical layout
            dists = np.hypot(
                coords[:, 0:1] - layout_xy[None, :, 0],
                coords[:, 1:2] - layout_xy[None, :, 1],
            )
            matched_idx = np.argmin(dists, axis=1)
            max_err = float(np.max(dists[np.arange(n_inst), matched_idx]))
            assert max_err < 1.0e-3, (
                f"HexLattice coordinate mismatch for {role}: max_err={max_err:.6f} cm"
            )

            for m in range(n_inst):
                j = int(matched_idx[m])
                assert fuel_layout[j]["role"] == role, (
                    f"Role mismatch at pin {j}: layout={fuel_layout[j]['role']} vs cell={role}"
                )
                p_3d_raw[j, :] += t3d_vals[m, :]
                p_pin_raw[j] += tpin_vals[m]
                instance_counts[j] += 1

    # Strict mathematical integrity checks across all 312 pins and 16 axial slices
    assert np.all(instance_counts == n_slabs), (
        f"Expected exactly {n_slabs} axial instances per fuel pin; "
        f"min={int(np.min(instance_counts))}, max={int(np.max(instance_counts))}"
    )
    assert np.allclose(np.sum(p_3d_raw, axis=1), p_pin_raw, rtol=1.0e-3, atol=1.0e-12), (
        "3D-to-2D pin power sum conservation failed!"
    )
    assert np.allclose(np.sum(p_3d_raw, axis=0), p_ax_raw, rtol=1.0e-3, atol=1.0e-12), (
        "3D-to-axial power sum conservation failed!"
    )

    # Normalization: mean(power_2d) = 1.0, mean(axial_power) = 1.0, mean(power_3d) = 1.0
    pin_mean = float(np.mean(p_pin_raw))
    p_pin_norm = p_pin_raw / pin_mean

    ax_mean = float(np.mean(p_ax_raw))
    p_ax_norm = p_ax_raw / ax_mean
    p_ax_std_norm = p_ax_std_raw / ax_mean

    p_3d_mean = float(np.mean(p_3d_raw))
    p_3d_norm = p_3d_raw / p_3d_mean

    half_n = N_AXIAL // 2
    p_bot = float(np.sum(p_ax_raw[:half_n]))
    p_top = float(np.sum(p_ax_raw[half_n:]))
    axial_offset_pct = (p_top - p_bot) / (p_top + p_bot) * 100.0

    f_pin = float(np.max(p_pin_norm))
    f_q_3d = float(np.max(p_3d_norm))
    lhgr_max_w_cm = LHGR_AVG_W_CM * f_q_3d

    delta_rho_pcm = (
        round(rho_pcm - cfg["ref_rho_pcm"], 2)
        if cfg["ref_rho_pcm"] is not None
        else None
    )

    # Assemble 312 pin records
    pins_out = []
    for j, item in enumerate(fuel_layout):
        pins_out.append({
            "x": round(float(item["x"]), 4),
            "y": round(float(item["y"]), 4),
            "role": str(item["role"]),
            "power_2d": round(float(p_pin_norm[j]), 5),
            "power_z": [round(float(v), 5) for v in p_3d_norm[j, :]],
        })

    # Assemble 18 guide tube records sorted by gt_id 0..17
    selected_set = set(cfg["selected_rods"])
    gt_items = [p for p in layout if p["role"] == "GT"]
    gt_items.sort(key=lambda p: p["gt_id"])
    guide_tubes_out = []
    for gt in gt_items:
        is_ins = bool(any_rod_inserted and (gt["gt_id"] in selected_set))
        guide_tubes_out.append({
            "gt_id": int(gt["gt_id"]),
            "x": round(float(gt["x"]), 4),
            "y": round(float(gt["y"]), 4),
            "inserted": is_ins,
            "z_tip": round(float(z_tip), 3) if is_ins else round(float(HALF_H), 3),
        })

    n_rods_inserted = len(selected_set) if any_rod_inserted else 0
    safety_checks = evaluate_assembly_safety(
        k_eff=k_val,
        k_std=k_std,
        f_pin=f_pin,
        f_q=f_q_3d,
        axial_offset_pct=axial_offset_pct,
        n_rods_inserted=n_rods_inserted,
        rod_insertion_pct=cfg["rod_insertion_pct"],
    )

    elapsed_s = round(time.time() - t0, 2)
    _emit_progress(progress_cb, 100.0, f"Completed in {elapsed_s:.1f}s")

    return {
        "kind": "assembly",
        "params": cfg,
        "k_eff": round(k_val, 6),
        "k_std": round(k_std, 6),
        "rho_pcm": round(rho_pcm, 2),
        "rho_std_pcm": round(rho_std_pcm, 2),
        "delta_rho_pcm": delta_rho_pcm,
        "f_pin": round(f_pin, 4),
        "f_q_3d": round(f_q_3d, 4),
        "lhgr_max_w_cm": round(lhgr_max_w_cm, 2),
        "axial_offset_pct": round(axial_offset_pct, 3),
        "leakage_pct": round(leakage_pct, 4),
        "n_axial": int(N_AXIAL),
        "z_edges": [round(float(z), 4) for z in z_edges],
        "z_centers": [round(float(z), 4) for z in z_centers],
        "axial_power": [round(float(v), 5) for v in p_ax_norm],
        "axial_power_std": [round(float(v), 5) for v in p_ax_std_norm],
        "pins": pins_out,
        "guide_tubes": guide_tubes_out,
        "central_tube": {"x": 0.0, "y": 0.0},
        "safety_checks": safety_checks,
        "elapsed_s": elapsed_s,
    }
