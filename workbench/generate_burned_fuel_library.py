"""
Generate `burned_fuel_library.json` — authentic 255-nuclide VVER-1200 (TVS-2M)
burned UO2 fuel compositions at 15, 30, and 45 GWd/tU (1-, 2-, and 3-cycle)
using OpenMC 0.15.3 + ENDF/B-VIII.0 + official CASL PWR depletion chain.

Run once in WSL (`openmc-env`):
    python generate_burned_fuel_library.py
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import xml.etree.ElementTree as ET

import openmc
import openmc.deplete

from vver_common import (
    ACTIVE_H,
    ASSY_PITCH,
    ASSY_POWER_MW,
    DEFAULT_CHAIN_PATH,
    DEFAULT_XS_PATH,
    N_RINGS,
    PIN_PITCH,
    R_CI,
    R_CO,
    R_FO,
    R_GT_IN,
    R_GT_OUT,
    T_MOD_NOM_K,
    ensure_cross_sections_env,
    get_assembly_layout,
    make_borated_water,
    make_structural_materials,
    make_uo2_fuel,
    water_density_162bar,
)

H_SLICE_CM = 1.0
FRESH_ENR_WT = 4.4
T_FUEL_K = 900.0
BORON_PPM = 600.0
TARGET_BURNUP_GWD_TU = [15.0, 30.0, 45.0]
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "burned_fuel_library.json")
CASL_CHAIN_PATH = os.environ.get(
    "OPENMC_CASL_CHAIN_FILE",
    os.path.expanduser("~/nuclear_data/chain_casl_pwr.xml"),
)


def _available_xs_nuclides(xs_path: str) -> set[str]:
    """Read available neutron nuclide names from cross_sections.xml."""
    tree = ET.parse(xs_path)
    root = tree.getroot()
    nucs = set()
    for lib in root.findall("library"):
        if lib.attrib.get("type") == "neutron":
            mats = lib.attrib.get("materials", "")
            for tok in mats.split():
                nucs.add(tok.strip())
    return nucs


def main() -> None:
    t0 = time.perf_counter()
    ensure_cross_sections_env()
    xs_path = openmc.config["cross_sections"]
    avail_nucs = _available_xs_nuclides(xs_path)

    chain_file = CASL_CHAIN_PATH if os.path.exists(CASL_CHAIN_PATH) else DEFAULT_CHAIN_PATH
    if not os.path.exists(chain_file):
        raise FileNotFoundError(f"Depletion chain not found: {chain_file}")

    rho_mod = water_density_162bar(T_MOD_NOM_K)
    fuel = make_uo2_fuel("TVS2M_4.4wt_UO2", FRESH_ENR_WT, T_FUEL_K, gd2o3_wt_pct=0.0)
    water = make_borated_water("Water_600ppm", BORON_PPM, rho_mod, T_MOD_NOM_K)
    struct = make_structural_materials(T_MOD_NOM_K)
    he_gap, zirc = struct["gap"], struct["clad"]

    layout = get_assembly_layout(n_gd=0, outer_ring_mode="none")
    n_fuel = sum(1 for p in layout if p["role"].startswith("F_"))
    fuel.volume = float(n_fuel * math.pi * (R_FO ** 2) * H_SLICE_CM)
    fuel.depletable = True

    # Heavy-metal mass (metric tonnes U) for the 1.0 cm 2D slice
    u_mass_g = sum(fuel.get_mass(nuclide=n) for n in ("U234", "U235", "U236", "U238"))
    hm_tonnes_slice = u_mass_g * 1.0e-6
    power_w_slice = (ASSY_POWER_MW * 1.0e6) * (H_SLICE_CM / ACTIVE_H)
    mw_per_tu = (power_w_slice * 1.0e-6) / hm_tonnes_slice  # MW/tU = GWd/(tU*1000d)
    days_per_gwd_tu = 1000.0 / mw_per_tu

    print(
        f"Building 2D TVS-2M 4.4 wt% assembly | HM_slice={hm_tonnes_slice*1e3:.4f} kgU "
        f"| specific_power={mw_per_tu:.2f} MW/tU | 15 GWd/tU = {15.0*days_per_gwd_tu:.1f} d",
        flush=True,
    )

    # Pin universes
    s_fo = openmc.ZCylinder(r=R_FO)
    s_ci = openmc.ZCylinder(r=R_CI)
    s_co = openmc.ZCylinder(r=R_CO)
    u_fuel = openmc.Universe(cells=[
        openmc.Cell(fill=fuel, region=-s_fo),
        openmc.Cell(fill=he_gap, region=+s_fo & -s_ci),
        openmc.Cell(fill=zirc, region=+s_ci & -s_co),
        openmc.Cell(fill=water, region=+s_co),
    ])

    s_gti = openmc.ZCylinder(r=R_GT_IN)
    s_gto = openmc.ZCylinder(r=R_GT_OUT)
    u_gt = openmc.Universe(cells=[
        openmc.Cell(fill=water, region=-s_gti),
        openmc.Cell(fill=zirc, region=+s_gti & -s_gto),
        openmc.Cell(fill=water, region=+s_gto),
    ])

    # HexLattice(orientation='x') matching vver_common.get_assembly_layout
    lat = openmc.HexLattice(name="TVS2M_Library_Lattice")
    lat.center = (0.0, 0.0)
    lat.pitch = (PIN_PITCH,)
    lat.orientation = "x"
    lat.outer = openmc.Universe(cells=[openmc.Cell(fill=water)])

    rings_list = []
    idx_ptr = 0
    for r in range(N_RINGS - 1, -1, -1):
        n_pos = 1 if r == 0 else 6 * r
        row = []
        for _ in range(n_pos):
            item = layout[idx_ptr]
            idx_ptr += 1
            row.append(u_fuel if item["role"].startswith("F_") else u_gt)
        rings_list.append(row)
    lat.universes = rings_list

    hex_outer = openmc.model.HexagonalPrism(
        edge_length=ASSY_PITCH / math.sqrt(3.0),
        orientation="x",
        boundary_type="reflective",
    )
    z_lo = openmc.ZPlane(z0=-0.5 * H_SLICE_CM, boundary_type="reflective")
    z_hi = openmc.ZPlane(z0=+0.5 * H_SLICE_CM, boundary_type="reflective")

    root_cell = openmc.Cell(fill=lat, region=-hex_outer & +z_lo & -z_hi)
    geometry = openmc.Geometry([root_cell])
    materials = openmc.Materials([fuel, water, he_gap, zirc])

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = 45
    settings.inactive = 15
    settings.particles = 4000
    settings.temperature = {"method": "interpolation", "range": (290.0, 905.0)}
    settings.output = {"tallies": False}
    settings.verbosity = 4

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    # Exact burnup milestones (GWd/tU): 0 -> 0.15 (Xe) -> 5 -> 10 -> 15 -> 22.5 -> 30 -> 37.5 -> 45
    bu_milestones = [0.0, 0.15, 5.0, 10.0, 15.0, 22.5, 30.0, 37.5, 45.0]
    dt_days = [
        round((bu_milestones[i + 1] - bu_milestones[i]) * days_per_gwd_tu, 4)
        for i in range(len(bu_milestones) - 1)
    ]

    with tempfile.TemporaryDirectory(prefix="vver_burn_lib_") as tmpdir:
        orig_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            op = openmc.deplete.CoupledOperator(model, chain_file)
            integrator = openmc.deplete.PredictorIntegrator(
                op,
                dt_days,
                power=power_w_slice,
                timestep_units="d",
            )
            integrator.integrate()

            res = openmc.deplete.Results(os.path.join(tmpdir, "depletion_results.h5"))
            _, k_arr = res.get_keff()

            profiles = {}
            for target_bu, key, label in [
                (15.0, "cycle1_15", "1-Cycle (~15 GWd/tU)"),
                (30.0, "cycle2_30", "2-Cycle (~30 GWd/tU)"),
                (45.0, "cycle3_45", "3-Cycle (~45 GWd/tU)"),
            ]:
                step_idx = bu_milestones.index(target_bu)
                mats_step = res.export_to_materials(burnup_index=step_idx)
                burned_fuel = next(m for m in mats_step if int(m.id) == int(fuel.id))
                raw_dens = burned_fuel.get_nuclide_atom_densities()

                # Refueling outage adjustment: remove short-lived I-135 & Xe-135 (t1/2 <= 9.1 h)
                # and fold Np-239 (t1/2 = 2.36 d) into Pu-239 so Day-0 startup is clean Xe-free BOC.
                np239 = float(raw_dens.get("Np239", 0.0))
                filtered: dict[str, float] = {}
                for nuc, dens in raw_dens.items():
                    if nuc in ("I135", "Xe135", "Np239"):
                        continue
                    if nuc not in avail_nucs:
                        continue
                    val = float(dens)
                    if nuc == "Pu239":
                        val += np239
                    if val >= 1.0e-14:
                        filtered[nuc] = float(f"{val:.8e}")

                u_tot = sum(filtered.get(n, 0.0) for n in ("U234", "U235", "U236", "U238"))
                u235_pct = (filtered.get("U235", 0.0) / u_tot * 100.0) if u_tot > 0 else 0.0
                pu239_val = filtered.get("Pu239", 0.0)
                k_val = float(k_arr[step_idx, 0])

                profiles[key] = {
                    "label": label,
                    "burnup_gwd_tu": target_bu,
                    "days_efpd": round(target_bu * days_per_gwd_tu, 1),
                    "fresh_enrichment_wt": FRESH_ENR_WT,
                    "k_inf_600ppm": round(k_val, 5),
                    "u235_remaining_at_pct": round(u235_pct, 3),
                    "pu239_atoms_b_cm": float(f"{pu239_val:.6e}"),
                    "n_nuclides": len(filtered),
                    "nuclide_atom_densities": filtered,
                }
                print(
                    f"  Saved {key}: BU={target_bu} GWd/tU | k_inf={k_val:.5f} | "
                    f"U235_rem={u235_pct:.2f}% | Pu239={pu239_val:.3e} | n_nuc={len(filtered)}",
                    flush=True,
                )
        finally:
            os.chdir(orig_cwd)

    payload = {
        "schema_version": 1,
        "description": (
            "Precomputed VVER-1200 (TVS-2M) burned UO2 fuel isotope library generated "
            "with OpenMC 0.15.3 + ENDF/B-VIII.0 + CASL PWR chain (4.4 wt% fresh UO2, "
            "900 K fuel, 586 K / 600 ppm borated water, 19.632 MW/assembly, Xe-free post-outage)."
        ),
        "reference": {
            "fresh_enrichment_wt": FRESH_ENR_WT,
            "t_fuel_k": T_FUEL_K,
            "t_mod_k": T_MOD_NOM_K,
            "boron_ppm": BORON_PPM,
            "assy_power_mw": ASSY_POWER_MW,
            "chain": os.path.basename(chain_file),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "profiles": profiles,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {OUT_PATH} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
