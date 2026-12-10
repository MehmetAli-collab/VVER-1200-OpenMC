"""
Engine 3: Full 3D 163-Assembly VVER-1200 Core Simulation & 3D Depletion (`engine_fullcore.py`).

Models an authentic heterogeneous 163-assembly VVER-1200 (TVS-2M) reactor core:
- 8-ring hexagonal core lattice (orientation='y', pitch=23.60 cm) with the 6
  outermost corners of Ring 7 replaced by stainless steel core baffle (169 - 6 = 163
  fuel assemblies), matching real VVER-1200 core geometry.
- Each fuel assembly contains a full 331-position heterogeneous pin lattice
  (orientation='x', pitch=1.275 cm: 312 fuel pins + 18 guide tubes + 1 central tube)
  aligned to the exact Voronoi hexagon of the core lattice (zero clipped pins).
- 3-zone out-in checkerboard enrichment loading with optional Gd2O3 burnable
  absorber pins in the high-enrichment outer Zone 3 assemblies.
- Stepped hexagonal SS304 stainless steel core baffle surrounding the 163 assemblies,
  outer borated water radial reflector (25 cm), top & bottom axial water reflectors
  (25 cm each), and vacuum exterior boundary conditions.
- Individual selection of any subset of the 121 interior CRDM control rod clusters
  (or legacy 6-fold symmetric bank modes ARO, BANK10_HALF, BANKS_HALF, SCRAM_ALL,
  SCRAM_STUCK_ROD) at continuous insertion 0..100%, plus optional 4-slab axial
  coolant density/temperature feedback profile.
- Exact 163-assembly x 12-axial-slice fission-energy tallying via CellInstanceFilter
  + 1D axial RectilinearMesh, whole-core neutron leakage, and VVER-1200 safety checks.
- Real 3D 163-assembly coupled transport-depletion via `openmc.deplete.CoupledOperator`
  + `PredictorIntegrator`, returning per-step 3D power snapshots, core/zone nuclide
  inventories, and cycle summary metrics.
"""

from __future__ import annotations

import glob
import math
import os
import re
import subprocess
import time
from typing import Callable, Optional

import numpy as np
import openmc
import openmc.deplete

from vver_common import (
    ACTIVE_H,
    ASSY_PITCH,
    CORE_POWER_MW,
    DEFAULT_CHAIN_PATH,
    HALF_H,
    N_CORE_ASSEMBLIES,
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
    REFL_H,
    RHO_MOD_NOM,
    T_MOD_NOM_K,
    TOTAL_HALF_H,
    VALID_FUEL_AGES,
    ensure_cross_sections_env,
    evaluate_fullcore_safety,
    get_assembly_layout,
    make_borated_water,
    make_burned_uo2_fuel,
    make_structural_materials,
    make_uo2_fuel,
    water_density_162bar,
)

# Outermost vertex radius of the 163-assembly hex envelope is 167.433 cm;
# 168.0 cm cleanly circumscribes all 163 assemblies without clipping any pin.
BAFFLE_INNER_ENVELOPE_R_CM = 168.0
RADIAL_REFLECTOR_THICKNESS_CM = 25.0
N_CORE_RINGS = 8  # Rings 0..7 -> 169 positions minus 6 Ring-7 corners = 163 assemblies
N_AXIAL_SLICES = 12
N_AXIAL_TH_SLABS = 4
N_GD_RINGS = 5    # 5 equal-volume radial onion-skin rings for UO2-Gd2O3 depletion
AXIAL_SHAPING_HALF_CM = 110.0  # Central 220 cm band (|z| <= 110 cm) for axial Gd/enrichment shaping

FISSION_SHARE_NUCLIDES = ["U235", "U238", "Pu239", "Pu240", "Pu241"]
SPECTRUM_N_BINS = 60
SPECTRUM_EDGES = np.geomspace(1.0e-3, 2.0e7, SPECTRUM_N_BINS + 1)
FLUX_GROUP_EDGES = [0.0, 0.625, 1.0e5, 2.0e7]

# The 6 removed corner indices on Ring 7 (replaced by SS304 stepped core baffle)
RING7_BAFFLE_CORNERS = {0, 7, 14, 21, 28, 35}

# Stuck control rod position for SCRAM_STUCK_ROD:
# Ring 2 edge-midpoint (2, 1) — Zone 2 (2.4 wt%) high-worth off-center cluster,
# producing the classic N-1 stuck-rod reactivity penalty and radial hot-spot tilt.
STUCK_ROD_POS = (2, 1)

VALID_BANK_MODES = {
    "ARO",
    "BANK10_HALF",
    "BANKS_HALF",
    "SCRAM_ALL",
    "SCRAM_STUCK_ROD",
}

CASL_CHAIN_PATH = os.environ.get(
    "OPENMC_CASL_CHAIN_FILE",
    os.path.expanduser("~/nuclear_data/chain_casl_pwr.xml"),
)
TRACKED_NUCLIDES = ["U235", "U238", "Pu239", "Pu240", "Xe135", "Sm149", "Gd155", "Gd157"]
DIRECT_TALLY_NUCLIDES = [
    "U235",
    "U238",
    "Pu239",
    "Pu240",
    "Pu241",
    "Xe135",
    "Sm149",
    "Gd155",
    "Gd157",
]

_URANIUM_NUC_RE = re.compile(r"^U\d+$")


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


def _parse_bool(val, default: bool) -> bool:
    """Parse boolean flag robustly from Python or JSON/string values."""
    if val is None:
        return default
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)


def _ring_k_to_xy_y_orient(r: int, k: int, pitch: float = ASSY_PITCH) -> tuple[float, float]:
    """
    Compute exact (x, y) center of position (ring=r, idx=k) in OpenMC
    HexLattice(orientation='y') where k=0 starts at (0, +r*pitch) (+90 deg)
    and walks clockwise around corners at 90, 30, -30, -90, -150, 150 deg.
    """
    if r == 0:
        return (0.0, 0.0)
    side = k // r
    step = k % r
    ang0 = math.radians(90.0 - 60.0 * side)
    ang1 = math.radians(90.0 - 60.0 * ((side + 1) % 6))
    x0, y0 = r * pitch * math.cos(ang0), r * pitch * math.sin(ang0)
    x1, y1 = r * pitch * math.cos(ang1), r * pitch * math.sin(ang1)
    frac = step / r
    return (x0 + frac * (x1 - x0), y0 + frac * (y1 - y0))


def _ia_ig_to_xy_y_orient(ia: int, ig: int, pitch: float = ASSY_PITCH) -> tuple[float, float]:
    """Convert OpenMC HexLattice(orientation='y') path indices (ia, ig) to (x, y)."""
    x = pitch * (math.sqrt(3.0) / 2.0 * ia)
    y = pitch * (ig + 0.5 * ia)
    return (x, y)


def _assign_zone(r: int, k: int) -> int:
    """
    Assign an authentic 60-degree D6 (rotational + mirror) symmetric VVER-1200
    3-zone out-in staggered checkerboard loading for position (ring=r, idx=k):
      Zone 1 (low enrichment,  default 1.6 wt%): 54 assemblies (inner checkerboard)
      Zone 2 (mid enrichment,  default 2.4 wt%): 67 assemblies (mid/outer checkerboard)
      Zone 3 (high enrichment, default 3.6 wt% + Gd): 42 baffle-facing boundary assemblies
        (all 36 Ring-7 positions + the 6 Ring-6 corners touching the stepped baffle)

    Every ring r = 0..7 is strictly invariant under 60-deg rotation and 30-deg
    mirror reflection, enabling exact 1/6 (60-deg) reflective sector modeling.
    """
    if r == 7:
        return 3  # All 36 Ring-7 assemblies facing the stepped steel baffle
    if r == 6:
        # 6 baffle-facing corners -> Zone 3; 6 edge midpoints -> Zone 1; 24 -> Zone 2
        if k % 6 == 0:
            return 3
        return 1 if (k % 6 == 3) else 2
    if r == 5:
        # 60-deg D6 mirror-symmetric edge: Z2 - Z1 - Z2 - Z2 - Z1 - Z2 (12 Z1 + 18 Z2)
        step = k % 5
        return 1 if step in (1, 4) else 2
    if r == 4:
        # 12 Zone 1 (corners + mids) + 12 Zone 2
        return 1 if (k % 2 == 0) else 2
    if r == 3:
        # 12 Zone 1 + 6 Zone 2 (corners, staggered between R2-Z1 & R4-Z1 corners)
        return 2 if (k % 3 == 0) else 1
    if r == 2:
        # 6 Zone 1 (corners) + 6 Zone 2 (mids)
        return 1 if (k % 2 == 0) else 2
    if r == 1:
        # All 6 Ring-1 assemblies Zone 1 (exact D6 symmetry around Zone-2 center)
        return 1
    # Ring 0 central assembly
    return 2


def _is_bank10_position(r: int, k: int) -> bool:
    """6-fold symmetric Bank 10 regulating group (12 clusters: Ring 3 & Ring 5 corners)."""
    return (r == 3 and (k % 3 == 0)) or (r == 5 and (k % 5 == 0))


def _is_control_rod_position(r: int, k: int) -> bool:
    """
    Authentic VVER-1200 (AES-2006) 121-cluster control rod assembly (CRA) map:
    All 121 interior fuel assemblies underneath the RPV closure head CRDM array
    (Rings 0..6 excluding the 6 baffle-facing Ring-6 corners; 163 - 42 = 121 CRAs).
    """
    if r == 7:
        return False
    if r == 6 and (k % 6 == 0):
        return False
    return True


def _assign_bank_id(r: int, k: int) -> Optional[int]:
    """
    Assign a 6-fold (D6) symmetric VVER-1200 control bank ID (1..10) to each of the
    121 interior CRDM assemblies, or None for the 42 baffle-facing non-CRDM assemblies.

    Bank partition (exact total = 121 CRAs):
      Bank 10 (12): Ring 3 corners (6) + Ring 5 corners (6)   [regulating bank]
      Bank  9 (13): Ring 0 center (1) + Ring 2 corners (6) + Ring 4 corners (6)
      Bank  8 (12): Ring 1 all (6) + Ring 4 edge midpoints (6)
      Bank  7 (12): Ring 2 edge midpoints (6) + Ring 6 edge midpoints (6)
      Bank  6 (12): Ring 3 interior edges (12)
      Bank  5 (12): Ring 4 off-midpoint edges (12)
      Bank  4 (12): Ring 5 near-midpoint edges (12)
      Bank  3 (12): Ring 5 near-corner edges (12)
      Bank  2 (12): Ring 6 inner-edge pairs (12)
      Bank  1 (12): Ring 6 near-corner edges (12)

    Banks 6..10 together form the 61 symmetric interior CRDM clusters (`HALF_BANKS`).
    """
    if not _is_control_rod_position(r, k):
        return None
    if r == 0:
        return 9
    if r == 1:
        return 8
    if r == 2:
        return 9 if (k % 2 == 0) else 7
    if r == 3:
        return 10 if (k % 3 == 0) else 6
    if r == 4:
        m = k % 4
        if m == 0:
            return 9
        if m == 2:
            return 8
        return 5
    if r == 5:
        m = k % 5
        if m == 0:
            return 10
        if m in (1, 4):
            return 3
        return 4
    if r == 6:
        m = k % 6
        if m == 3:
            return 7
        if m in (2, 4):
            return 2
        return 1  # m in (1, 5); corners (m == 0) already excluded
    return None


def get_fullcore_layout_metadata() -> dict:
    """
    Return canonical 163-assembly VVER-1200 core layout metadata, the 121 interior
    CRDM cluster IDs, and the 5 standard cluster presets strictly following SPEC.md
    Section 6A.
    """
    assemblies: list[dict] = []
    crdm_ids: list[int] = []
    bank10_ids: list[int] = []
    half_banks_ids: list[int] = []
    stuck_rod_id: Optional[int] = None

    assy_id = 0
    for r in range(N_CORE_RINGS):
        n_pos = 1 if r == 0 else 6 * r
        for k in range(n_pos):
            if r == 7 and k in RING7_BAFFLE_CORNERS:
                continue
            x, y = _ring_k_to_xy_y_orient(r, k, ASSY_PITCH)
            zone = _assign_zone(r, k)
            has_crdm = _is_control_rod_position(r, k)
            bank_id = _assign_bank_id(r, k)

            assemblies.append({
                "assy_id": int(assy_id),
                "ring": int(r),
                "idx": int(k),
                "x": round(float(x), 3),
                "y": round(float(y), 3),
                "zone": int(zone),
                "has_crdm": bool(has_crdm),
                "bank_id": int(bank_id) if bank_id is not None else None,
            })

            if has_crdm:
                crdm_ids.append(int(assy_id))
                if bank_id == 10:
                    bank10_ids.append(int(assy_id))
                if bank_id is not None and bank_id >= 6:
                    half_banks_ids.append(int(assy_id))
                if (r, k) == STUCK_ROD_POS:
                    stuck_rod_id = int(assy_id)

            assy_id += 1

    assert len(assemblies) == N_CORE_ASSEMBLIES, f"Expected 163 assemblies, got {len(assemblies)}"
    assert len(crdm_ids) == 121, f"Expected 121 CRDM assemblies, got {len(crdm_ids)}"
    assert len(bank10_ids) == 12, f"Expected 12 Bank-10 clusters, got {len(bank10_ids)}"
    assert len(half_banks_ids) == 61, f"Expected 61 HALF_BANKS clusters, got {len(half_banks_ids)}"
    assert stuck_rod_id is not None, f"Stuck rod position {STUCK_ROD_POS} missing from CRDM map"

    scram_stuck_ids = [aid for aid in crdm_ids if aid != stuck_rod_id]
    assert len(scram_stuck_ids) == 120

    return {
        "assemblies": assemblies,
        "crdm_ids": crdm_ids,
        "cluster_presets": {
            "ARO": [],
            "BANK10": bank10_ids,
            "HALF_BANKS": half_banks_ids,
            "SCRAM_ALL": list(crdm_ids),
            "SCRAM_STUCK_ROD": scram_stuck_ids,
        },
        "baffle_inner_r_cm": float(BAFFLE_INNER_ENVELOPE_R_CM),
    }


def get_core_layout(
    bank_mode: str = "ARO",
    bank_insertion_pct: Optional[float] = None,
    selected_clusters: Optional[list[int]] = None,
) -> list[dict]:
    """
    Build deterministic metadata for all 163 active VVER-1200 fuel assemblies,
    ordered by (ring, idx) with assy_id = 0..162.

    If `selected_clusters` is provided (not None), every ID is validated against the
    121 interior CRDM assembly IDs and those exact clusters are rodded at
    `bank_insertion_pct`, overriding `bank_mode`.
    """
    meta = get_fullcore_layout_metadata()
    crdm_set = set(meta["crdm_ids"])

    selected_set: Optional[set[int]] = None
    if selected_clusters is not None:
        raw_ids = [int(c) for c in selected_clusters]
        invalid = sorted({c for c in raw_ids if c not in crdm_set})
        if invalid:
            raise ValueError(
                f"Invalid cluster ID(s) in selected_clusters: {invalid}. "
                "All selected clusters must be among the 121 interior CRDM assy_ids."
            )
        selected_set = set(raw_ids)
        if bank_insertion_pct is None:
            if len(selected_set) == 0:
                eff_ins = 0.0
            elif len(selected_set) >= 100:
                eff_ins = 100.0
            else:
                eff_ins = 50.0
        else:
            eff_ins = max(0.0, min(100.0, float(bank_insertion_pct)))
    else:
        if bank_mode not in VALID_BANK_MODES:
            raise ValueError(
                f"Unsupported bank_mode '{bank_mode}'. Must be one of {sorted(VALID_BANK_MODES)}."
            )
        if bank_insertion_pct is None:
            if bank_mode == "ARO":
                eff_ins = 0.0
            elif bank_mode in ("BANK10_HALF", "BANKS_HALF"):
                eff_ins = 50.0
            else:
                eff_ins = 100.0
        else:
            eff_ins = max(0.0, min(100.0, float(bank_insertion_pct)))
        if bank_mode == "ARO":
            eff_ins = 0.0

    assemblies: list[dict] = []
    assy_id = 0
    for r in range(N_CORE_RINGS):
        n_pos = 1 if r == 0 else 6 * r
        for k in range(n_pos):
            if r == 7 and k in RING7_BAFFLE_CORNERS:
                continue
            x, y = _ring_k_to_xy_y_orient(r, k, ASSY_PITCH)
            zone = _assign_zone(r, k)
            has_crdm = _is_control_rod_position(r, k)
            bank_id = _assign_bank_id(r, k)

            if selected_set is not None:
                rodded = assy_id in selected_set
            elif bank_mode == "ARO":
                rodded = False
            elif bank_mode == "BANK10_HALF":
                rodded = _is_bank10_position(r, k)
            elif bank_mode in ("BANKS_HALF", "SCRAM_ALL"):
                rodded = has_crdm
            elif bank_mode == "SCRAM_STUCK_ROD":
                rodded = has_crdm and ((r, k) != STUCK_ROD_POS)
            else:
                rodded = False

            ins_pct = eff_ins if (rodded and eff_ins > 1e-4) else 0.0
            rodded_active = ins_pct > 1e-4

            assemblies.append({
                "assy_id": assy_id,
                "ring": r,
                "idx": k,
                "x": x,
                "y": y,
                "zone": zone,
                "has_crdm": has_crdm,
                "bank_id": bank_id,
                "rodded": rodded_active,
                "insertion_pct": ins_pct,
            })
            assy_id += 1

    assert len(assemblies) == N_CORE_ASSEMBLIES, f"Expected 163 assemblies, got {len(assemblies)}"
    return assemblies


def _build_pin_lattice(
    name: str,
    pin_layout: list[dict],
    fuel_mat: openmc.Material,
    gd_mats: Optional[list[openmc.Material]],
    water_mat: openmc.Material,
    struct_mats: dict,
    surfaces: dict,
    gt_mode: str,
    z_tip_plane: Optional[openmc.ZPlane] = None,
    movable_init_z_tip: Optional[float] = None,
    bank10_mv_cells: Optional[list[openmc.Cell]] = None,
) -> openmc.HexLattice:
    """
    Build a 331-position VVER-1200 pin HexLattice (orientation='x', pitch=1.275 cm)
    for one axial slab of a given assembly type.

    gt_mode: 'water' | 'full_rod' | 'partial_rod' | 'movable_rod'
    """
    c_fo = surfaces["r_fo"]
    c_ci = surfaces["r_ci"]
    c_co = surfaces["r_co"]
    c_gt_in = surfaces["r_gt_in"]
    c_gt_out = surfaces["r_gt_out"]
    c_cr_abs = surfaces["r_cr_abs"]
    c_cr_clad = surfaces["r_cr_clad"]

    gap = struct_mats["gap"]
    clad = struct_mats["clad"]
    b4c = struct_mats["b4c"]
    ss304 = struct_mats["ss304"]

    # Standard fuel pin universe
    u_fuel = openmc.Universe(
        name=f"{name}_fuel",
        cells=[
            openmc.Cell(fill=fuel_mat, region=-c_fo),
            openmc.Cell(fill=gap, region=+c_fo & -c_ci),
            openmc.Cell(fill=clad, region=+c_ci & -c_co),
            openmc.Cell(fill=water_mat, region=+c_co),
        ],
    )

    # Gd2O3 fuel pin universe with 5 equal-volume radial onion-skin rings (if needed)
    if gd_mats:
        gd_ring_cyls = surfaces.get("r_gd_rings") or []
        gd_cells = []
        if len(gd_mats) > 1 and len(gd_ring_cyls) == len(gd_mats) - 1:
            for r_idx, r_mat in enumerate(gd_mats):
                if r_idx == 0:
                    reg = -gd_ring_cyls[0]
                elif r_idx == len(gd_mats) - 1:
                    reg = +gd_ring_cyls[-1] & -c_fo
                else:
                    reg = +gd_ring_cyls[r_idx - 1] & -gd_ring_cyls[r_idx]
                gd_cells.append(openmc.Cell(fill=r_mat, region=reg))
        else:
            gd_cells.append(openmc.Cell(fill=gd_mats[0], region=-c_fo))
        gd_cells.extend([
            openmc.Cell(fill=gap, region=+c_fo & -c_ci),
            openmc.Cell(fill=clad, region=+c_ci & -c_co),
            openmc.Cell(fill=water_mat, region=+c_co),
        ])
        u_gd = openmc.Universe(name=f"{name}_gd", cells=gd_cells)
    else:
        u_gd = u_fuel

    # Central tube / unrodded guide tube universe
    u_ct = openmc.Universe(
        name=f"{name}_ct",
        cells=[
            openmc.Cell(fill=water_mat, region=-c_gt_in),
            openmc.Cell(fill=clad, region=+c_gt_in & -c_gt_out),
            openmc.Cell(fill=water_mat, region=+c_gt_out),
        ],
    )

    # Guide tube universe based on rod presence in this axial slab
    if gt_mode == "water":
        u_gt = u_ct
    elif gt_mode == "full_rod":
        u_gt = openmc.Universe(
            name=f"{name}_gt_rod",
            cells=[
                openmc.Cell(fill=b4c, region=-c_cr_abs),
                openmc.Cell(fill=ss304, region=+c_cr_abs & -c_cr_clad),
                openmc.Cell(fill=water_mat, region=+c_cr_clad & -c_gt_in),
                openmc.Cell(fill=clad, region=+c_gt_in & -c_gt_out),
                openmc.Cell(fill=water_mat, region=+c_gt_out),
            ],
        )
    elif gt_mode == "partial_rod":
        assert z_tip_plane is not None
        u_gt = openmc.Universe(
            name=f"{name}_gt_part",
            cells=[
                # Below control rod tip: water inside guide tube
                openmc.Cell(fill=water_mat, region=-c_gt_in & -z_tip_plane),
                # Above control rod tip: B4C absorber + SS304 clad + coolant annulus
                openmc.Cell(fill=b4c, region=-c_cr_abs & +z_tip_plane),
                openmc.Cell(fill=ss304, region=+c_cr_abs & -c_cr_clad & +z_tip_plane),
                openmc.Cell(fill=water_mat, region=+c_cr_clad & -c_gt_in & +z_tip_plane),
                # Guide tube wall and outer moderator across entire slab height
                openmc.Cell(fill=clad, region=+c_gt_in & -c_gt_out),
                openmc.Cell(fill=water_mat, region=+c_gt_out),
            ],
        )
    elif gt_mode == "movable_rod":
        z_local_zero = surfaces["z_local_zero"]
        u_mv_rod = openmc.Universe(
            name=f"{name}_b10_u",
            cells=[
                openmc.Cell(fill=water_mat, region=-z_local_zero),
                openmc.Cell(fill=b4c, region=-c_cr_abs & +z_local_zero),
                openmc.Cell(fill=ss304, region=+c_cr_abs & -c_cr_clad & +z_local_zero),
                openmc.Cell(fill=water_mat, region=+c_cr_clad & +z_local_zero),
            ],
        )
        c_mv_rod = openmc.Cell(name=f"{name}_b10_mv", fill=u_mv_rod, region=-c_gt_in)
        z_init = float(movable_init_z_tip) if movable_init_z_tip is not None else (HALF_H + 5.0)
        c_mv_rod.translation = np.array([0.0, 0.0, z_init], dtype=float)
        if bank10_mv_cells is not None:
            bank10_mv_cells.append(c_mv_rod)
        u_gt = openmc.Universe(
            name=f"{name}_gt_mv",
            cells=[
                c_mv_rod,
                openmc.Cell(fill=clad, region=+c_gt_in & -c_gt_out),
                openmc.Cell(fill=water_mat, region=+c_gt_out),
            ],
        )
    else:
        raise ValueError(f"Unknown gt_mode: {gt_mode}")

    # Inter-assembly water gap universe outside ring 10 pins up to Voronoi hex boundary
    u_water = openmc.Universe(name=f"{name}_outer_w", cells=[openmc.Cell(fill=water_mat)])

    # Populate 11 rings (ring 10 down to ring 0) matching get_assembly_layout ordering
    ring_map: dict[int, list[openmc.Universe]] = {r: [] for r in range(N_RINGS)}
    for item in pin_layout:
        role = item["role"]
        if role == "CT":
            u = u_ct
        elif role == "GT":
            u = u_gt
        elif role == "F_GD":
            u = u_gd
        else:
            u = u_fuel
        ring_map[item["ring"]].append(u)

    pin_lat = openmc.HexLattice(name=name)
    pin_lat.center = (0.0, 0.0)
    pin_lat.pitch = [PIN_PITCH]
    pin_lat.orientation = "x"
    pin_lat.universes = [ring_map[r] for r in range(N_RINGS - 1, -1, -1)]
    pin_lat.outer = u_water
    return pin_lat


def _build_assembly_universe(
    type_key: str,
    pin_layout: list[dict],
    fuel_mat: openmc.Material,
    gd_mats: Optional[list[openmc.Material]],
    water_slabs: list[openmc.Material],
    slab_z_edges: np.ndarray,
    slab_z_planes: list[openmc.ZPlane],
    struct_mats: dict,
    surfaces: dict,
    rodded: bool,
    insertion_pct: float,
    z_tip_plane: Optional[openmc.ZPlane],
    fuel_mat_end: Optional[openmc.Material] = None,
    fuel_mat_bot: Optional[openmc.Material] = None,
    axial_fuel_shaping: bool = False,
    axial_cutback_half_cm: float = AXIAL_SHAPING_HALF_CM,
    movable_rod: bool = False,
    bank10_mv_cells: Optional[list[openmc.Cell]] = None,
) -> tuple[openmc.Universe, openmc.Cell]:
    """
    Build a reusable assembly universe wrapped in a single parent Cell (`c_wrap`)
    so CellInstanceFilter cleanly tallies every one of the 163 assembly instances.

    When `axial_fuel_shaping=True`, slabs inside `|z| <= axial_cutback_half_cm`
    use `(fuel_mat, gd_mats)` while top/bottom slabs (`|z| > axial_cutback_half_cm`)
    apply axial Gd cutback and top-end enrichment boost to flatten K_z & AO.
    """
    if movable_rod:
        z_tip = (HALF_H + 5.0) if insertion_pct <= 1e-4 else (HALF_H - (insertion_pct / 100.0) * ACTIVE_H)
    else:
        z_tip = HALF_H - (insertion_pct / 100.0) * ACTIVE_H if rodded else (HALF_H + 10.0)
    n_slabs = len(water_slabs)

    if n_slabs == 1 and not axial_fuel_shaping:
        if movable_rod:
            gt_mode = "movable_rod"
        elif (not rodded) or insertion_pct <= 1e-4:
            gt_mode = "water"
        elif insertion_pct >= 99.999:
            gt_mode = "full_rod"
        else:
            gt_mode = "partial_rod"
        pin_lat = _build_pin_lattice(
            name=f"plat_{type_key}",
            pin_layout=pin_layout,
            fuel_mat=fuel_mat,
            gd_mats=gd_mats,
            water_mat=water_slabs[0],
            struct_mats=struct_mats,
            surfaces=surfaces,
            gt_mode=gt_mode,
            z_tip_plane=z_tip_plane if gt_mode == "partial_rod" else None,
            movable_init_z_tip=z_tip if movable_rod else None,
            bank10_mv_cells=bank10_mv_cells if movable_rod else None,
        )
        c_wrap = openmc.Cell(name=f"assy_wrap_{type_key}", fill=pin_lat)
        u_assy = openmc.Universe(name=f"u_assy_{type_key}", cells=[c_wrap])
        return u_assy, c_wrap

    # Multiple axial water/fuel slabs inside a single wrapper cell
    slab_cells = []
    f_top_eff = fuel_mat_end if fuel_mat_end is not None else fuel_mat
    f_bot_eff = fuel_mat_bot if fuel_mat_bot is not None else fuel_mat
    for s in range(n_slabs):
        z_lo = float(slab_z_edges[s])
        z_hi = float(slab_z_edges[s + 1])
        z_mid = 0.5 * (z_lo + z_hi)

        if movable_rod:
            gt_mode = "movable_rod"
        elif (not rodded) or z_tip >= (z_hi - 1e-5):
            gt_mode = "water"
        elif z_tip <= (z_lo + 1e-5):
            gt_mode = "full_rod"
        else:
            gt_mode = "partial_rod"

        if axial_fuel_shaping and z_mid > axial_cutback_half_cm:
            slab_fuel = f_top_eff  # Top cutback region (z > +h): independent depletable end + top boost
            slab_gd = None
        elif axial_fuel_shaping and z_mid < -axial_cutback_half_cm:
            slab_fuel = f_bot_eff  # Bottom cutback region (z < -h): independent depletable end (symmetric burnup)
            slab_gd = None
        else:
            slab_fuel = fuel_mat
            slab_gd = gd_mats

        pin_lat = _build_pin_lattice(
            name=f"plat_{type_key}_s{s}",
            pin_layout=pin_layout,
            fuel_mat=slab_fuel,
            gd_mats=slab_gd,
            water_mat=water_slabs[s],
            struct_mats=struct_mats,
            surfaces=surfaces,
            gt_mode=gt_mode,
            z_tip_plane=z_tip_plane if gt_mode == "partial_rod" else None,
            movable_init_z_tip=z_tip if movable_rod else None,
            bank10_mv_cells=bank10_mv_cells if movable_rod else None,
        )

        if s == 0:
            reg = -slab_z_planes[0]
        elif s == n_slabs - 1:
            reg = +slab_z_planes[s - 1]
        else:
            reg = +slab_z_planes[s - 1] & -slab_z_planes[s]

        slab_cells.append(openmc.Cell(name=f"slab_{type_key}_s{s}", region=reg, fill=pin_lat))

    u_axial = openmc.Universe(name=f"u_axial_{type_key}", cells=slab_cells)
    c_wrap = openmc.Cell(name=f"assy_wrap_{type_key}", fill=u_axial)
    u_assy = openmc.Universe(name=f"u_assy_{type_key}", cells=[c_wrap])
    return u_assy, c_wrap


def _parse_common_core_params(p_in: dict) -> dict:
    """Parse and validate shared 3D 163-assembly core parameters."""
    enr_zone1_wt = max(0.5, min(20.0, float(p_in.get("enr_zone1_wt", 1.6))))
    enr_zone2_wt = max(0.5, min(20.0, float(p_in.get("enr_zone2_wt", 2.4))))
    enr_zone3_wt = max(0.5, min(20.0, float(p_in.get("enr_zone3_wt", 3.6))))
    fuel_age_zone1 = str(p_in.get("fuel_age_zone1", "fresh")).strip().lower()
    fuel_age_zone2 = str(p_in.get("fuel_age_zone2", "fresh")).strip().lower()
    fuel_age_zone3 = str(p_in.get("fuel_age_zone3", "fresh")).strip().lower()
    if fuel_age_zone1 not in VALID_FUEL_AGES:
        fuel_age_zone1 = "fresh"
    if fuel_age_zone2 not in VALID_FUEL_AGES:
        fuel_age_zone2 = "fresh"
    if fuel_age_zone3 not in VALID_FUEL_AGES:
        fuel_age_zone3 = "fresh"
    n_gd_outer = max(0, min(18, int(p_in.get("n_gd_outer", 6))))
    gd_wt_pct = max(0.0, min(10.0, float(p_in.get("gd_wt_pct", 5.0))))
    gd_radial_rings = _parse_bool(p_in.get("gd_radial_rings", True), True)
    axial_fuel_shaping = _parse_bool(p_in.get("axial_fuel_shaping", False), False)
    axial_cutback_half_cm = max(80.0, min(150.0, float(p_in.get("axial_cutback_half_cm", AXIAL_SHAPING_HALF_CM))))
    axial_top_enr_boost_wt = max(0.0, min(0.15, float(p_in.get("axial_top_enr_boost_wt", 0.03))))
    core_symmetry = str(p_in.get("core_symmetry", "full_360")).strip().lower()
    if core_symmetry not in ("full_360", "sector_60"):
        core_symmetry = "full_360"
    boron_ppm = max(0.0, min(2500.0, float(p_in.get("boron_ppm", 600.0))))
    boron_mode = str(p_in.get("boron_mode", "fixed")).strip().lower()
    if boron_mode not in ("fixed", "critical_letdown"):
        boron_mode = "fixed"
    t_fuel_k = max(600.0, min(1500.0, float(p_in.get("t_fuel_k", 900.0))))
    t_mod_k = max(540.0, min(615.0, float(p_in.get("t_mod_k", T_MOD_NOM_K))))
    void_pct = max(0.0, min(60.0, float(p_in.get("void_pct", 0.0))))
    axial_density_profile = _parse_bool(p_in.get("axial_density_profile", True), True)
    dynamic_fuel_temp = _parse_bool(p_in.get("dynamic_fuel_temp", False), False)
    dynamic_mod_density = _parse_bool(p_in.get("dynamic_mod_density", False), False)
    auto_bank10_ao = _parse_bool(p_in.get("auto_bank10_ao", False), False)
    baffle_thickness_cm = max(0.0, float(p_in.get("baffle_thickness_cm", 6.0)))

    raw_selected = p_in.get("selected_clusters", None)
    selected_clusters: Optional[list[int]] = None
    if raw_selected is not None:
        meta = get_fullcore_layout_metadata()
        crdm_set = set(meta["crdm_ids"])
        cleaned = sorted({int(c) for c in raw_selected})
        invalid = [c for c in cleaned if c not in crdm_set]
        if invalid:
            raise ValueError(
                f"Invalid cluster ID(s) in selected_clusters: {invalid}. "
                "All selected clusters must be among the 121 interior CRDM assy_ids."
            )
        selected_clusters = cleaned

    raw_ins = p_in.get("bank_insertion_pct", None)
    if selected_clusters is not None:
        bank_mode = str(p_in.get("bank_mode", "CUSTOM")).upper()
        if raw_ins is None:
            if len(selected_clusters) == 0:
                bank_insertion_pct = 0.0
            elif len(selected_clusters) >= 100:
                bank_insertion_pct = 100.0
            else:
                bank_insertion_pct = 50.0
        else:
            bank_insertion_pct = max(0.0, min(100.0, float(raw_ins)))
    else:
        bank_mode = str(p_in.get("bank_mode", "ARO")).upper()
        if bank_mode not in VALID_BANK_MODES:
            raise ValueError(
                f"Invalid bank_mode '{bank_mode}'. Expected one of {sorted(VALID_BANK_MODES)}."
            )
        if raw_ins is None:
            if bank_mode == "ARO":
                bank_insertion_pct = 0.0
            elif bank_mode in ("BANK10_HALF", "BANKS_HALF"):
                bank_insertion_pct = 50.0
            else:
                bank_insertion_pct = 100.0
        else:
            bank_insertion_pct = max(0.0, min(100.0, float(raw_ins)))
            if bank_mode == "ARO":
                bank_insertion_pct = 0.0

    ref_rho_raw = p_in.get("ref_rho_pcm", None)
    ref_rho_pcm = None if (ref_rho_raw is None or ref_rho_raw == "") else float(ref_rho_raw)

    quality = str(p_in.get("quality", "fast")).strip().lower()
    if quality not in ("fast", "high", "ultra"):
        quality = "fast"

    return {
        "enr_zone1_wt": enr_zone1_wt,
        "enr_zone2_wt": enr_zone2_wt,
        "enr_zone3_wt": enr_zone3_wt,
        "fuel_age_zone1": fuel_age_zone1,
        "fuel_age_zone2": fuel_age_zone2,
        "fuel_age_zone3": fuel_age_zone3,
        "n_gd_outer": n_gd_outer,
        "gd_wt_pct": gd_wt_pct,
        "gd_radial_rings": gd_radial_rings,
        "axial_fuel_shaping": axial_fuel_shaping,
        "axial_cutback_half_cm": axial_cutback_half_cm,
        "axial_top_enr_boost_wt": axial_top_enr_boost_wt,
        "core_symmetry": core_symmetry,
        "boron_ppm": boron_ppm,
        "boron_mode": boron_mode,
        "t_fuel_k": t_fuel_k,
        "t_mod_k": t_mod_k,
        "void_pct": void_pct,
        "axial_density_profile": axial_density_profile,
        "dynamic_fuel_temp": dynamic_fuel_temp,
        "dynamic_mod_density": dynamic_mod_density,
        "auto_bank10_ao": auto_bank10_ao,
        "bank_mode": bank_mode,
        "bank_insertion_pct": bank_insertion_pct,
        "selected_clusters": selected_clusters,
        "baffle_thickness_cm": baffle_thickness_cm,
        "ref_rho_pcm": ref_rho_pcm,
        "quality": quality,
    }


def _is_layout_d6_symmetric(core_layout: list[dict]) -> bool:
    """
    Verify that the 163-assembly loading and control-rod pattern is strictly
    invariant under the full D6 symmetry group (60-deg rotation + mirror reflection
    across the 90-deg and 30-deg reflective wedge boundaries).
    """
    pos_map = {(int(a["ring"]), int(a["idx"])): a for a in core_layout}
    for (r, k), a in pos_map.items():
        if r == 0:
            continue
        n_pos = 6 * r
        for k_img in ((k + r) % n_pos, (-k) % n_pos):
            a_img = pos_map.get((r, k_img))
            if a_img is None:
                return False
            if (
                a_img["zone"] != a["zone"]
                or bool(a_img["rodded"]) != bool(a["rodded"])
                or abs(float(a_img["insertion_pct"]) - float(a["insertion_pct"])) > 1e-4
            ):
                return False
    return True


def _build_fullcore_model(
    cfg: dict,
    batches: int,
    inactive: int,
    particles: int,
    verbosity: Optional[int] = None,
) -> dict:
    """
    Construct the complete 3D 163-assembly VVER-1200 OpenMC Model (materials with exact
    3D fuel volumes & depletable flags, heterogeneous pin/core geometry, 3D assembly x
    axial + ex-core absorption tallies, and settings).

    When `core_symmetry == "sector_60"` and the core/control-rod layout is D6 symmetric,
    constructs an exact 1/6 (60-degree) reflective wedge model with 1/6 fuel volumes.
    Used identically by both `run_fullcore_simulation` and `run_fullcore_depletion`.
    """
    openmc.reset_auto_ids()

    enr_zone1_wt = cfg["enr_zone1_wt"]
    enr_zone2_wt = cfg["enr_zone2_wt"]
    enr_zone3_wt = cfg["enr_zone3_wt"]
    fuel_age_zone1 = cfg.get("fuel_age_zone1", "fresh")
    fuel_age_zone2 = cfg.get("fuel_age_zone2", "fresh")
    fuel_age_zone3 = cfg.get("fuel_age_zone3", "fresh")
    n_gd_outer = cfg["n_gd_outer"]
    gd_wt_pct = cfg["gd_wt_pct"]
    gd_radial_rings = bool(cfg.get("gd_radial_rings", True))
    axial_fuel_shaping = bool(cfg.get("axial_fuel_shaping", False))
    cutback_half_cm = float(cfg.get("axial_cutback_half_cm", AXIAL_SHAPING_HALF_CM))
    top_boost_wt = float(cfg.get("axial_top_enr_boost_wt", 0.03))
    req_symmetry = str(cfg.get("core_symmetry", "full_360")).strip().lower()
    boron_ppm = cfg["boron_ppm"]
    boron_mode = cfg.get("boron_mode", "fixed")
    t_fuel_k = cfg["t_fuel_k"]
    t_mod_k = cfg.get("t_mod_k", T_MOD_NOM_K)
    void_pct = cfg["void_pct"]
    axial_density_profile = cfg["axial_density_profile"]
    dynamic_fuel_temp = bool(cfg.get("dynamic_fuel_temp", False))
    dynamic_mod_density = bool(cfg.get("dynamic_mod_density", False))
    auto_bank10_ao = bool(cfg.get("auto_bank10_ao", False))
    bank_mode = cfg["bank_mode"]
    bank_insertion_pct = cfg["bank_insertion_pct"]
    selected_clusters = cfg["selected_clusters"]
    baffle_thickness_cm = cfg["baffle_thickness_cm"]

    # When critical boron letdown is active, ensure B10/B11 are always loaded at init
    init_boron_ppm = max(boron_ppm, 50.0) if boron_mode == "critical_letdown" else boron_ppm

    core_layout = get_core_layout(
        bank_mode=bank_mode,
        bank_insertion_pct=bank_insertion_pct,
        selected_clusters=selected_clusters,
    )
    pos_lookup = {(a["ring"], a["idx"]): a for a in core_layout}

    is_sector_60 = (req_symmetry == "sector_60") and _is_layout_d6_symmetric(core_layout)
    effective_symmetry = "sector_60" if is_sector_60 else "full_360"
    vol_scale = (1.0 / 6.0) if is_sector_60 else 1.0

    n_z1_assy = sum(1 for a in core_layout if a["zone"] == 1)
    n_z2_assy = sum(1 for a in core_layout if a["zone"] == 2)
    n_z3_assy = sum(1 for a in core_layout if a["zone"] == 3)
    assert n_z1_assy + n_z2_assy + n_z3_assy == N_CORE_ASSEMBLIES

    # ------------------------------------------------------------------
    # 1. Build Materials with Exact 3D Fuel Volumes & Depletable Flags
    # ------------------------------------------------------------------
    has_gd = (n_gd_outer > 0) and (gd_wt_pct > 0.0)
    n_gd_eff = n_gd_outer if has_gd else 0
    vol_pin_3d = math.pi * (R_FO ** 2) * ACTIVE_H
    f_mid = (2.0 * cutback_half_cm) / ACTIVE_H
    f_top = (HALF_H - cutback_half_cm) / ACTIVE_H
    f_bot = f_top
    f_lo_mid = f_bot + f_mid
    lo_mid_shift = top_boost_wt * (f_top / max(1e-6, f_lo_mid))

    def _build_zone_uo2(
        zone_num: int,
        enr_wt: float,
        age_key: str,
        n_assy: int,
        n_uo2_pins_mid: int,
        n_uo2_pins_end: int,
    ) -> tuple[openmc.Material, openmc.Material, openmc.Material, list[openmc.Material]]:
        if age_key != "fresh":
            # Precomputed 255-nuclide TVS-2M burned fuel profile
            if not axial_fuel_shaping:
                m_b = make_burned_uo2_fuel(f"UO2 Zone {zone_num} ({age_key})", age_key, t_fuel_k)
                m_b.volume = float(n_assy * n_uo2_pins_mid * vol_pin_3d * vol_scale)
                m_b.depletable = True
                return m_b, m_b, m_b, [m_b]
            m_bot = make_burned_uo2_fuel(f"UO2 Zone {zone_num} Bot ({age_key})", age_key, t_fuel_k)
            m_bot.volume = float(n_assy * n_uo2_pins_end * f_bot * vol_pin_3d * vol_scale)
            m_bot.depletable = True
            m_mid = make_burned_uo2_fuel(f"UO2 Zone {zone_num} Mid ({age_key})", age_key, t_fuel_k)
            m_mid.volume = float(n_assy * n_uo2_pins_mid * f_mid * vol_pin_3d * vol_scale)
            m_mid.depletable = True
            m_top = make_burned_uo2_fuel(f"UO2 Zone {zone_num} Top ({age_key})", age_key, t_fuel_k)
            m_top.volume = float(n_assy * n_uo2_pins_end * f_top * vol_pin_3d * vol_scale)
            m_top.depletable = True
            return m_bot, m_mid, m_top, [m_bot, m_mid, m_top]

        if not axial_fuel_shaping:
            m = make_uo2_fuel(f"UO2 Zone {zone_num}", enr_wt, t_fuel_k, gd2o3_wt_pct=0.0)
            m.volume = float(n_assy * n_uo2_pins_mid * vol_pin_3d * vol_scale)
            m.depletable = True
            return m, m, m, [m]

        # Symmetric 3-region axial depletable fuel (Bot / Mid / Top):
        # Bot (z < -h) and Top (z > +h) deplete independently at their true low end-flux
        # while Mid (|z| <= h) depletes at the higher central flux (no artificial Top > Bot bias).
        enr_lo_mid = max(0.7, min(5.0, enr_wt - lo_mid_shift))
        enr_top = max(0.7, min(5.0, enr_wt + top_boost_wt))

        m_bot = make_uo2_fuel(f"UO2 Zone {zone_num} Bot", enr_lo_mid, t_fuel_k, gd2o3_wt_pct=0.0)
        m_bot.volume = float(n_assy * n_uo2_pins_end * f_bot * vol_pin_3d * vol_scale)
        m_bot.depletable = True

        m_mid = make_uo2_fuel(f"UO2 Zone {zone_num} Mid", enr_lo_mid, t_fuel_k, gd2o3_wt_pct=0.0)
        m_mid.volume = float(n_assy * n_uo2_pins_mid * f_mid * vol_pin_3d * vol_scale)
        m_mid.depletable = True

        m_top = make_uo2_fuel(f"UO2 Zone {zone_num} Top", enr_top, t_fuel_k, gd2o3_wt_pct=0.0)
        m_top.volume = float(n_assy * n_uo2_pins_end * f_top * vol_pin_3d * vol_scale)
        m_top.depletable = True
        return m_bot, m_mid, m_top, [m_bot, m_mid, m_top]

    fuel_z1_bot, fuel_z1_mid, fuel_z1_top, z1_mats = _build_zone_uo2(
        1, enr_zone1_wt, fuel_age_zone1, n_z1_assy, N_FUEL_PINS_PER_ASSY, N_FUEL_PINS_PER_ASSY
    )
    fuel_z2_bot, fuel_z2_mid, fuel_z2_top, z2_mats = _build_zone_uo2(
        2, enr_zone2_wt, fuel_age_zone2, n_z2_assy, N_FUEL_PINS_PER_ASSY, N_FUEL_PINS_PER_ASSY
    )
    # In axial_fuel_shaping mode, Zone-3 Gd pins have pure UO2 cutback ends -> all 312 pins in ends are UO2
    fuel_z3_bot, fuel_z3_mid, fuel_z3_top, z3_mats = _build_zone_uo2(
        3,
        enr_zone3_wt,
        fuel_age_zone3,
        n_z3_assy,
        N_FUEL_PINS_PER_ASSY - n_gd_eff,
        N_FUEL_PINS_PER_ASSY if axial_fuel_shaping else (N_FUEL_PINS_PER_ASSY - n_gd_eff),
    )

    n_gd_rings_eff = N_GD_RINGS if (has_gd and gd_radial_rings) else (1 if has_gd else 0)
    fuel_z3_gd_rings: list[openmc.Material] = []
    if has_gd:
        gd_axial_frac = f_mid if axial_fuel_shaping else 1.0
        vol_gd_ring = float(n_z3_assy * n_gd_eff * vol_pin_3d * gd_axial_frac * vol_scale / n_gd_rings_eff)
        gd_enr_eff = max(0.7, min(5.0, enr_zone3_wt - lo_mid_shift)) if (axial_fuel_shaping and fuel_age_zone3 == "fresh") else enr_zone3_wt
        for r_idx in range(n_gd_rings_eff):
            m_name = (
                f"UO2-Gd2O3 Zone 3 Ring {r_idx + 1}"
                if n_gd_rings_eff > 1
                else "UO2-Gd2O3 Zone 3"
            )
            m_gd = make_uo2_fuel(
                m_name,
                gd_enr_eff,
                t_fuel_k,
                gd2o3_wt_pct=gd_wt_pct,
            )
            m_gd.volume = vol_gd_ring
            m_gd.depletable = True
            fuel_z3_gd_rings.append(m_gd)

    uo2_all_mats: list[openmc.Material] = z1_mats + z2_mats + z3_mats
    depletable_fuels: list[openmc.Material] = uo2_all_mats + fuel_z3_gd_rings
    zone_fuel_map: dict[str, list[openmc.Material]] = {
        "Zone 1 (Inner)": list(z1_mats),
        "Zone 2 (Middle)": list(z2_mats),
        "Zone 3 (Outer UO2)": list(z3_mats),
    }
    if fuel_z3_gd_rings:
        zone_fuel_map["Zone 3 (Outer Gd)"] = list(fuel_z3_gd_rings)

    # Exact initial heavy-metal uranium mass in metric tonnes (tU) for the full 163-assembly core
    hm_sim_g = 0.0
    for mat in depletable_fuels:
        for nuc in mat.get_nuclides():
            if _URANIUM_NUC_RE.match(nuc):
                hm_sim_g += float(mat.get_mass(nuc))
    hm_tonnes = hm_sim_g * 1e-6 * (6.0 if is_sector_60 else 1.0)

    void_factor = 1.0 - (void_pct / 100.0)
    water_mat_specs: list[tuple[openmc.Material, float, float]] = []
    use_4_water_mats = bool(axial_density_profile or dynamic_mod_density)
    need_4_th_slabs = bool(use_4_water_mats or dynamic_fuel_temp)

    if use_4_water_mats:
        if axial_density_profile:
            # 4 axial coolant slabs spanning [T_mod - 16 K, T_mod + 16 K] at 16.2 MPa
            t_in = max(530.0, t_mod_k - 16.0)
            t_out = min(620.0, t_mod_k + 16.0)
            slab_fracs = (np.arange(N_AXIAL_TH_SLABS) + 0.5) / N_AXIAL_TH_SLABS
            slab_temps = t_in + (t_out - t_in) * slab_fracs
        else:
            # Uniform initial T_mod at Day 0 when only dynamic feedback is enabled
            t_in = float(t_mod_k)
            t_out = float(t_mod_k)
            slab_temps = np.full(N_AXIAL_TH_SLABS, float(t_mod_k), dtype=float)

        slab_rhos = [water_density_162bar(float(ts)) * void_factor for ts in slab_temps]
        water_slabs = []
        for s in range(N_AXIAL_TH_SLABS):
            wm = make_borated_water(
                f"Core Water Slab {s}",
                boron_ppm=init_boron_ppm,
                rho_g_cm3=float(slab_rhos[s]),
                temperature_k=float(slab_temps[s]),
            )
            wm.depletable = False
            water_slabs.append(wm)
            water_mat_specs.append((wm, float(slab_rhos[s]), float(slab_temps[s])))

        rho_bot = water_density_162bar(t_in) * void_factor
        rho_top = water_density_162bar(t_out) * void_factor
        rho_rad = water_density_162bar(t_mod_k) * void_factor

        water_refl_bot = make_borated_water(
            "Bottom Reflector Water",
            boron_ppm=init_boron_ppm,
            rho_g_cm3=float(rho_bot),
            temperature_k=float(t_in),
        )
        water_refl_top = make_borated_water(
            "Top Reflector Water",
            boron_ppm=init_boron_ppm,
            rho_g_cm3=float(rho_top),
            temperature_k=float(t_out),
        )
        water_refl_rad = make_borated_water(
            "Radial Reflector Water",
            boron_ppm=init_boron_ppm,
            rho_g_cm3=float(rho_rad),
            temperature_k=float(t_mod_k),
        )
        slab_z_edges = np.linspace(-HALF_H, HALF_H, N_AXIAL_TH_SLABS + 1)
        slab_z_planes = [openmc.ZPlane(z0=float(z)) for z in slab_z_edges[1:-1]]
        for wm, rho_w, t_w in (
            (water_refl_bot, rho_bot, t_in),
            (water_refl_top, rho_top, t_out),
            (water_refl_rad, rho_rad, t_mod_k),
        ):
            wm.depletable = False
            water_mat_specs.append((wm, float(rho_w), float(t_w)))
        slab_water_refs = list(water_slabs)
    else:
        rho_nom = water_density_162bar(t_mod_k) * void_factor
        w_nom = make_borated_water(
            "Core Borated Water",
            boron_ppm=init_boron_ppm,
            rho_g_cm3=float(rho_nom),
            temperature_k=float(t_mod_k),
        )
        w_nom.depletable = False
        water_slabs = [w_nom]
        water_refl_bot = w_nom
        water_refl_top = w_nom
        water_refl_rad = w_nom
        water_mat_specs.append((w_nom, float(rho_nom), float(t_mod_k)))
        if dynamic_fuel_temp:
            # Partition geometry into 4 axial slabs so T_fuel(z) varies per quarter even with uniform water
            slab_z_edges = np.linspace(-HALF_H, HALF_H, N_AXIAL_TH_SLABS + 1)
            slab_z_planes = [openmc.ZPlane(z0=float(z)) for z in slab_z_edges[1:-1]]
            slab_water_refs = [w_nom] * N_AXIAL_TH_SLABS
        else:
            slab_z_edges = np.array([-HALF_H, HALF_H], dtype=float)
            slab_z_planes = []
            slab_water_refs = [w_nom]

    struct_mats = make_structural_materials(temperature_k=float(t_mod_k))
    for sm in struct_mats.values():
        sm.depletable = False

    all_mats: list[openmc.Material] = list(depletable_fuels)
    all_mats.extend(water_slabs)
    if use_4_water_mats:
        all_mats.extend([water_refl_bot, water_refl_top, water_refl_rad])
    all_mats.extend([
        struct_mats["gap"],
        struct_mats["clad"],
        struct_mats["b4c"],
        struct_mats["ss304"],
    ])
    materials = openmc.Materials(all_mats)

    mat_groups = {
        "uo2_ids": [int(m.id) for m in uo2_all_mats],
        "gd_ids": [int(m.id) for m in fuel_z3_gd_rings],
        "water_ids": [int(wm.id) for wm, _, _ in water_mat_specs],
        "b4c_ids": [int(struct_mats["b4c"].id)],
        "struct_ids": [int(struct_mats["gap"].id), int(struct_mats["clad"].id), int(struct_mats["ss304"].id)],
    }

    # Merge axial fuel shaping cutback planes (+/- cutback_half_cm) cleanly with TH slabs
    if axial_fuel_shaping:
        raw_edges = sorted(
            list(slab_z_edges) + [-cutback_half_cm, +cutback_half_cm]
        )
        merged_edges: list[float] = []
        for zv in raw_edges:
            if not merged_edges or abs(zv - merged_edges[-1]) > 1e-4:
                merged_edges.append(float(zv))
        assy_z_edges = np.array(merged_edges, dtype=float)
        assy_z_planes = [openmc.ZPlane(z0=float(z)) for z in assy_z_edges[1:-1]]
        assy_water_slabs: list[openmc.Material] = []
        for s in range(len(assy_z_edges) - 1):
            z_mid = 0.5 * (float(assy_z_edges[s]) + float(assy_z_edges[s + 1]))
            # Map midpoint onto slab_water_refs index
            w_idx = int(np.searchsorted(slab_z_edges, z_mid, side="right")) - 1
            w_idx = max(0, min(len(slab_water_refs) - 1, w_idx))
            assy_water_slabs.append(slab_water_refs[w_idx])
    else:
        assy_z_edges = slab_z_edges
        assy_z_planes = slab_z_planes
        assy_water_slabs = slab_water_refs

    # ------------------------------------------------------------------
    # 2. Build Reusable Heterogeneous Assembly Universes
    # ------------------------------------------------------------------
    gd_ring_radii = (
        [R_FO * math.sqrt(m / n_gd_rings_eff) for m in range(1, n_gd_rings_eff)]
        if n_gd_rings_eff > 1
        else []
    )
    pin_surfaces = {
        "r_fo": openmc.ZCylinder(r=R_FO),
        "r_gd_rings": [openmc.ZCylinder(r=float(r_val)) for r_val in gd_ring_radii],
        "r_ci": openmc.ZCylinder(r=R_CI),
        "r_co": openmc.ZCylinder(r=R_CO),
        "r_gt_in": openmc.ZCylinder(r=R_GT_IN),
        "r_gt_out": openmc.ZCylinder(r=R_GT_OUT),
        "r_cr_abs": openmc.ZCylinder(r=R_CR_ABS),
        "r_cr_clad": openmc.ZCylinder(r=R_CR_CLAD),
        "z_local_zero": openmc.ZPlane(z0=0.0),
    }

    pin_layout_no_gd = get_assembly_layout(n_gd=0, outer_ring_mode="none")
    pin_layout_z3 = get_assembly_layout(n_gd=n_gd_eff, outer_ring_mode="none")

    zone_fuel_cfg = {
        1: (fuel_z1_bot, fuel_z1_mid, fuel_z1_top, None, pin_layout_no_gd),
        2: (fuel_z2_bot, fuel_z2_mid, fuel_z2_top, None, pin_layout_no_gd),
        3: (fuel_z3_bot, fuel_z3_mid, fuel_z3_top, fuel_z3_gd_rings if fuel_z3_gd_rings else None, pin_layout_z3),
    }

    z_tip_plane = None
    if 1e-4 < bank_insertion_pct < 99.999:
        z_tip_val = HALF_H - (bank_insertion_pct / 100.0) * ACTIVE_H
        z_tip_plane = openmc.ZPlane(z0=float(z_tip_val))

    def _assy_rod_kind(info: dict) -> str:
        if auto_bank10_ao and info.get("bank_id") == 10:
            return "bank10"
        return "rod" if info["rodded"] else "unrod"

    b10_init_vals = [
        float(a["insertion_pct"]) for a in core_layout if a.get("bank_id") == 10 and a["rodded"]
    ]
    init_bank10_ins_pct = max(0.0, min(50.0, b10_init_vals[0])) if (auto_bank10_ao and b10_init_vals) else 0.0
    bank10_mv_cells: list[openmc.Cell] = []

    needed_types = sorted({(a["zone"], _assy_rod_kind(a)) for a in core_layout})
    assy_universes: dict[tuple[int, str], openmc.Universe] = {}
    assy_wrap_cells: dict[tuple[int, str], openmc.Cell] = {}

    for zone, rod_kind in needed_types:
        f_bot_mat, f_mid_mat, f_top_mat, gd_mats, p_layout = zone_fuel_cfg[zone]
        is_mv = (rod_kind == "bank10")
        rodded = (rod_kind == "rod") or is_mv
        ins_val = init_bank10_ins_pct if is_mv else (bank_insertion_pct if rod_kind == "rod" else 0.0)
        t_key = f"z{zone}_{rod_kind}"
        u_assy, c_wrap = _build_assembly_universe(
            type_key=t_key,
            pin_layout=p_layout,
            fuel_mat=f_mid_mat,
            gd_mats=gd_mats,
            water_slabs=assy_water_slabs,
            slab_z_edges=assy_z_edges,
            slab_z_planes=assy_z_planes,
            struct_mats=struct_mats,
            surfaces=pin_surfaces,
            rodded=rodded,
            insertion_pct=ins_val,
            z_tip_plane=z_tip_plane if (not is_mv) else None,
            fuel_mat_end=f_top_mat,
            fuel_mat_bot=f_bot_mat,
            axial_fuel_shaping=axial_fuel_shaping,
            axial_cutback_half_cm=cutback_half_cm,
            movable_rod=is_mv,
            bank10_mv_cells=bank10_mv_cells if is_mv else None,
        )
        assy_universes[(zone, rod_kind)] = u_assy
        assy_wrap_cells[(zone, rod_kind)] = c_wrap

    # Stepped hexagonal SS304 stainless steel core baffle universe
    c_baffle_ss = openmc.Cell(name="baffle_ss304_fill", fill=struct_mats["ss304"])
    u_baffle_ss = openmc.Universe(name="u_baffle_ss304", cells=[c_baffle_ss])

    # ------------------------------------------------------------------
    # 3. Build 163-Assembly Core HexLattice + Stepped Baffle + Reflectors
    # ------------------------------------------------------------------
    core_rings: list[list[openmc.Universe]] = []
    n_fuel_placed = 0
    for r in range(N_CORE_RINGS - 1, -1, -1):
        n_pos = 1 if r == 0 else 6 * r
        ring_univs: list[openmc.Universe] = []
        for k in range(n_pos):
            if r == 7 and k in RING7_BAFFLE_CORNERS:
                ring_univs.append(u_baffle_ss)
            else:
                info = pos_lookup[(r, k)]
                ring_univs.append(assy_universes[(info["zone"], _assy_rod_kind(info))])
                n_fuel_placed += 1
        core_rings.append(ring_univs)

    assert n_fuel_placed == N_CORE_ASSEMBLIES, f"Placed {n_fuel_placed} fuel assemblies, expected 163"

    core_lat = openmc.HexLattice(name="vver1200_163_core")
    core_lat.center = (0.0, 0.0)
    core_lat.pitch = [ASSY_PITCH]
    core_lat.orientation = "y"
    core_lat.universes = core_rings
    core_lat.outer = u_baffle_ss

    baffle_inner_r_cm = BAFFLE_INNER_ENVELOPE_R_CM
    baffle_outer_r_cm = baffle_inner_r_cm + baffle_thickness_cm
    reflector_outer_r_cm = baffle_outer_r_cm + RADIAL_REFLECTOR_THICKNESS_CM

    cyl_baffle_out = openmc.ZCylinder(r=baffle_outer_r_cm)
    cyl_refl_out = openmc.ZCylinder(r=reflector_outer_r_cm, boundary_type="vacuum")

    z_bot_refl = openmc.ZPlane(z0=-TOTAL_HALF_H, boundary_type="vacuum")
    z_bot_active = openmc.ZPlane(z0=-HALF_H)
    z_top_active = openmc.ZPlane(z0=+HALF_H)
    z_top_refl = openmc.ZPlane(z0=+TOTAL_HALF_H, boundary_type="vacuum")

    reg_core = -cyl_baffle_out & +z_bot_active & -z_top_active
    reg_rad = +cyl_baffle_out & -cyl_refl_out & +z_bot_active & -z_top_active
    reg_bot = -cyl_refl_out & +z_bot_refl & -z_bot_active
    reg_top = -cyl_refl_out & +z_top_active & -z_top_refl

    if is_sector_60:
        # Exact 60-degree reflective wedge spanning phi in [30 deg, 90 deg]
        # +p_wedge_90: x > 0; +p_wedge_30: -0.5*x + (sqrt(3)/2)*y > 0  (y > x/sqrt(3))
        p_wedge_90 = openmc.Plane(a=1.0, b=0.0, c=0.0, d=0.0, boundary_type="reflective")
        p_wedge_30 = openmc.Plane(
            a=-0.5, b=math.sqrt(3.0) / 2.0, c=0.0, d=0.0, boundary_type="reflective"
        )
        wedge_reg = +p_wedge_90 & +p_wedge_30
        reg_core = reg_core & wedge_reg
        reg_rad = reg_rad & wedge_reg
        reg_bot = reg_bot & wedge_reg
        reg_top = reg_top & wedge_reg

    c_core_baffle = openmc.Cell(
        name="core_and_steel_baffle",
        region=reg_core,
        fill=core_lat,
    )
    c_rad_refl = openmc.Cell(
        name="radial_water_reflector",
        region=reg_rad,
        fill=water_refl_rad,
    )
    c_bot_refl = openmc.Cell(
        name="bottom_water_reflector",
        region=reg_bot,
        fill=water_refl_bot,
    )
    c_top_refl = openmc.Cell(
        name="top_water_reflector",
        region=reg_top,
        fill=water_refl_top,
    )
    root_cells = [c_core_baffle, c_rad_refl, c_bot_refl, c_top_refl]
    geometry = openmc.Geometry(openmc.Universe(name="root", cells=root_cells))
    geometry.determine_paths()

    # ------------------------------------------------------------------
    # 4. Map Every Distribcell Instance to Exact Assembly ID (0..162)
    # ------------------------------------------------------------------
    lat_re = re.compile(r"l\d+\((-?\d+),(-?\d+)\)")
    coord_lookup = {(round(a["x"], 2), round(a["y"], 2)): a["assy_id"] for a in core_layout}

    cell_instances: list[tuple[openmc.Cell, int]] = []
    instance_to_assy_id: list[int] = []

    for key in needed_types:
        c_wrap = assy_wrap_cells[key]
        for inst_idx, path in enumerate(c_wrap.paths):
            matches = lat_re.findall(path)
            if not matches:
                raise RuntimeError(f"Could not parse core HexLattice indices from path: {path}")
            ia, ig = int(matches[0][0]), int(matches[0][1])
            x, y = _ia_ig_to_xy_y_orient(ia, ig, ASSY_PITCH)
            xy_key = (round(x, 2), round(y, 2))
            if xy_key not in coord_lookup:
                best_id = None
                best_d2 = 1e9
                for a in core_layout:
                    d2 = (a["x"] - x) ** 2 + (a["y"] - y) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_id = a["assy_id"]
                if best_d2 > 0.05 or best_id is None:
                    raise RuntimeError(f"Unmatched core instance at ({x:.3f}, {y:.3f}) from path {path}")
                aid = best_id
            else:
                aid = coord_lookup[xy_key]
            cell_instances.append((c_wrap, inst_idx))
            instance_to_assy_id.append(aid)

    assert len(cell_instances) == N_CORE_ASSEMBLIES, (
        f"Expected 163 assembly cell instances, found {len(cell_instances)}"
    )
    assert len(set(instance_to_assy_id)) == N_CORE_ASSEMBLIES, (
        "Duplicate assembly IDs in instance mapping"
    )

    # ------------------------------------------------------------------
    # 5. Configure Tallies (163 x 12 3D Power + 12-Slice Axial + Ex-Core Abs)
    # ------------------------------------------------------------------
    z_edges = np.linspace(-HALF_H, HALF_H, N_AXIAL_SLICES + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    z_mesh = openmc.RectilinearMesh(name="core_axial_mesh")
    z_mesh.x_grid = [-reflector_outer_r_cm - 10.0, reflector_outer_r_cm + 10.0]
    z_mesh.y_grid = [-reflector_outer_r_cm - 10.0, reflector_outer_r_cm + 10.0]
    z_mesh.z_grid = z_edges.tolist()

    mesh_filter = openmc.MeshFilter(z_mesh)
    ci_filter = openmc.CellInstanceFilter(cell_instances)

    t_assy_3d = openmc.Tally(name="core_assy_3d_power")
    t_assy_3d.filters = [ci_filter, mesh_filter]
    t_assy_3d.scores = ["kappa-fission"]

    # Ultra-lightweight tallies for exact correlated batch-to-batch +/- sigma uncertainty
    t_assy_2d = openmc.Tally(name="core_assy_2d_power")
    t_assy_2d.filters = [ci_filter]
    t_assy_2d.scores = ["kappa-fission"]

    q_mesh = openmc.RectilinearMesh(name="core_quadrant_mesh")
    q_mesh.x_grid = [-reflector_outer_r_cm - 10.0, 0.0, reflector_outer_r_cm + 10.0]
    q_mesh.y_grid = [-reflector_outer_r_cm - 10.0, 0.0, reflector_outer_r_cm + 10.0]
    q_mesh.z_grid = [-HALF_H, HALF_H]
    t_quad = openmc.Tally(name="core_quadrant_power")
    t_quad.filters = [openmc.MeshFilter(q_mesh)]
    t_quad.scores = ["kappa-fission"]

    ao_mesh = openmc.RectilinearMesh(name="core_axial_halves_mesh")
    ao_mesh.x_grid = [-reflector_outer_r_cm - 10.0, reflector_outer_r_cm + 10.0]
    ao_mesh.y_grid = [-reflector_outer_r_cm - 10.0, reflector_outer_r_cm + 10.0]
    ao_mesh.z_grid = [-HALF_H, 0.0, HALF_H]
    t_ao_halves = openmc.Tally(name="core_axial_halves")
    t_ao_halves.filters = [openmc.MeshFilter(ao_mesh)]
    t_ao_halves.scores = ["kappa-fission"]

    t_axial_1d = openmc.Tally(name="core_axial_1d_power")
    t_axial_1d.filters = [mesh_filter]
    t_axial_1d.scores = ["kappa-fission"]

    t_excore_abs = openmc.Tally(name="excore_absorption")
    t_excore_abs.filters = [openmc.CellFilter([c_baffle_ss, c_rad_refl, c_bot_refl, c_top_refl])]
    t_excore_abs.scores = ["absorption"]

    # New diagnostic tallies (<5% runtime overhead combined):
    # 1. Core Neutron Balance (material-resolved absorption & fission)
    t_balance = openmc.Tally(name="core_neutron_balance")
    t_balance.filters = [openmc.MaterialFilter(all_mats)]
    t_balance.scores = ["absorption", "fission"]

    # 2. Isotope-resolved Fission Share (U-235/Pu-239/Pu-241/U-238) & Conversion Ratio
    t_fiss_nuc = openmc.Tally(name="core_fission_nuclides")
    t_fiss_nuc.filters = [openmc.MaterialFilter(depletable_fuels)]
    t_fiss_nuc.nuclides = list(FISSION_SHARE_NUCLIDES)
    t_fiss_nuc.scores = ["fission", "(n,gamma)"]

    # 3. Full-Core Neutron Energy Spectrum (60 log-spaced bins) & 3-group flux
    t_spectrum = openmc.Tally(name="core_neutron_spectrum")
    t_spectrum.filters = [openmc.EnergyFilter(SPECTRUM_EDGES.tolist())]
    t_spectrum.scores = ["flux"]

    t_flux_grp = openmc.Tally(name="core_flux_groups")
    t_flux_grp.filters = [openmc.EnergyFilter(FLUX_GROUP_EDGES)]
    t_flux_grp.scores = ["flux"]

    tallies = openmc.Tallies([
        t_assy_3d,
        t_assy_2d,
        t_quad,
        t_ao_halves,
        t_axial_1d,
        t_excore_abs,
        t_balance,
        t_fiss_nuc,
        t_spectrum,
        t_flux_grp,
    ])

    # ------------------------------------------------------------------
    # 6. Configure Settings & Uniform Cylindrical Fission Source
    # ------------------------------------------------------------------
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.statepoint = {"batches": [batches]}

    # Bracket loaded HDF5 temperatures tightly while covering all materials (530 K -> t_fuel_k / 1200 K for dynamic TH)
    t_lo = 290.0
    eff_t_hi = max(float(t_fuel_k), 1200.0) if dynamic_fuel_temp else float(t_fuel_k)
    t_hi = 905.0 if eff_t_hi <= 900.0 else (1205.0 if eff_t_hi <= 1200.0 else 2505.0)
    settings.temperature = {"method": "interpolation", "range": (t_lo, t_hi)}
    settings.output = {"tallies": False}
    if verbosity is not None:
        settings.verbosity = int(verbosity)

    phi_dist = (
        openmc.stats.Uniform(math.pi / 6.0, math.pi / 2.0)
        if is_sector_60
        else openmc.stats.Uniform(0.0, 2.0 * math.pi)
    )
    src_space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0.0, 166.0, 1.0),
        phi=phi_dist,
        z=openmc.stats.Uniform(-HALF_H, HALF_H),
        origin=(0.0, 0.0, 0.0),
    )
    settings.source = openmc.IndependentSource(
        space=src_space,
        constraints={"fissionable": True},
    )

    ent_mesh = openmc.RegularMesh()
    if is_sector_60:
        ent_mesh.lower_left = [0.0, 0.0, -HALF_H]
        ent_mesh.upper_right = [168.0, 168.0, HALF_H]
        ent_mesh.dimension = [5, 5, 6]
    else:
        ent_mesh.lower_left = [-168.0, -168.0, -HALF_H]
        ent_mesh.upper_right = [168.0, 168.0, HALF_H]
        ent_mesh.dimension = [8, 8, 6]
    settings.entropy_mesh = ent_mesh

    model = openmc.Model(
        geometry=geometry,
        materials=materials,
        settings=settings,
        tallies=tallies,
    )

    rodded_set = {a["assy_id"] for a in core_layout if a["rodded"]}
    if selected_clusters is not None:
        is_shutdown_check = len(rodded_set) >= 100 and bank_insertion_pct >= 99.0
    else:
        is_shutdown_check = (
            bank_mode in ("SCRAM_ALL", "SCRAM_STUCK_ROD")
            or (len(rodded_set) >= 100 and bank_insertion_pct >= 99.0)
        )

    # Optional per-slab TH cell/material mapping for dynamic Doppler & moderator density feedback
    th_cell_map: Optional[dict] = None
    if need_4_th_slabs and (dynamic_fuel_temp or dynamic_mod_density):
        depl_ids = {int(m.id) for m in depletable_fuels}
        th_water_ids = [int(wm.id) for wm in slab_water_refs]

        def _collect_leaf_cells(obj) -> list[openmc.Cell]:
            out: list[openmc.Cell] = []
            if isinstance(obj, openmc.Cell):
                if isinstance(obj.fill, openmc.Material):
                    out.append(obj)
                elif isinstance(obj.fill, openmc.Universe):
                    out.extend(_collect_leaf_cells(obj.fill))
                elif isinstance(obj.fill, openmc.HexLattice):
                    seen_u = set()
                    for ring in obj.fill.universes:
                        for u in ring:
                            if id(u) not in seen_u:
                                seen_u.add(id(u))
                                out.extend(_collect_leaf_cells(u))
                    if obj.fill.outer is not None and id(obj.fill.outer) not in seen_u:
                        out.extend(_collect_leaf_cells(obj.fill.outer))
            elif isinstance(obj, openmc.Universe):
                for c in obj.cells.values():
                    out.extend(_collect_leaf_cells(c))
            return out

        fuel_cells_by_slab: list[set[int]] = [set() for _ in range(N_AXIAL_TH_SLABS)]
        water_cells_by_slab: list[set[int]] = [set() for _ in range(N_AXIAL_TH_SLABS)]
        for cell in geometry.get_all_cells().values():
            cname = str(cell.name or "")
            if not cname.startswith("slab_") or "_s" not in cname:
                continue
            try:
                assy_s = int(cname.rsplit("_s", 1)[1])
            except ValueError:
                continue
            if assy_s < 0 or assy_s >= len(assy_z_edges) - 1:
                continue
            z_mid = 0.5 * (float(assy_z_edges[assy_s]) + float(assy_z_edges[assy_s + 1]))
            th_idx = int(np.searchsorted(slab_z_edges, z_mid, side="right")) - 1
            th_idx = max(0, min(N_AXIAL_TH_SLABS - 1, th_idx))
            expected_wid = th_water_ids[th_idx]
            for lc in _collect_leaf_cells(cell):
                if not isinstance(lc.fill, openmc.Material):
                    continue
                mid = int(lc.fill.id)
                if mid in depl_ids:
                    fuel_cells_by_slab[th_idx].add(int(lc.id))
                elif mid == expected_wid:
                    water_cells_by_slab[th_idx].add(int(lc.id))

        th_cell_map = {
            "slab_water_ids": th_water_ids,
            "init_slab_temps": [round(float(t), 2) for t in slab_temps] if use_4_water_mats else [float(t_mod_k)] * N_AXIAL_TH_SLABS,
            "fuel_cells_by_slab": [sorted(s) for s in fuel_cells_by_slab],
            "water_cells_by_slab": [sorted(s) for s in water_cells_by_slab],
            "refl_ids": {
                "bot": int(water_refl_bot.id),
                "top": int(water_refl_top.id),
                "rad": int(water_refl_rad.id),
            },
            "refl_cells": {
                "bot": [int(c_bot_refl.id)],
                "top": [int(c_top_refl.id)],
                "rad": [int(c_rad_refl.id)],
            },
            "axial_tally_id": int(t_axial_1d.id),
        }

    return {
        "model": model,
        "core_layout": core_layout,
        "instance_to_assy_id": instance_to_assy_id,
        "depletable_fuels": depletable_fuels,
        "zone_fuel_map": zone_fuel_map,
        "gd_ring_mats": fuel_z3_gd_rings,
        "water_mat_specs": water_mat_specs,
        "th_cell_map": th_cell_map,
        "axial_tally_id": int(t_axial_1d.id),
        "bank10_mv_cell_ids": sorted({int(c.id) for c in bank10_mv_cells}),
        "init_bank10_ins_pct": float(init_bank10_ins_pct),
        "mat_groups": mat_groups,
        "has_gd": has_gd,
        "hm_tonnes": hm_tonnes,
        "z_edges": z_edges,
        "z_centers": z_centers,
        "baffle_inner_r_cm": baffle_inner_r_cm,
        "baffle_outer_r_cm": baffle_outer_r_cm,
        "reflector_outer_r_cm": reflector_outer_r_cm,
        "is_shutdown_check": is_shutdown_check,
        "is_sector_60": is_sector_60,
        "effective_symmetry": effective_symmetry,
    }


def _compute_qptr(core_layout: list[dict], p_2d_norm: np.ndarray) -> tuple[float, list[float]]:
    """
    Compute Quadrant Power Tilt Ratio (QPTR = max(P_Q) / mean(P_Q)) across the
    4 geometric core quadrants, splitting axis-lying assemblies evenly across
    adjacent quadrants (and the center assembly 1/4 each) to preserve exact symmetry.
    """
    q = [0.0, 0.0, 0.0, 0.0]  # Q1(+x,+y), Q2(-x,+y), Q3(-x,-y), Q4(+x,-y)
    eps = 1.0e-3
    for a in core_layout:
        aid = int(a["assy_id"])
        p = float(p_2d_norm[aid])
        x = float(a["x"])
        y = float(a["y"])
        if abs(x) <= eps and abs(y) <= eps:
            for i in range(4):
                q[i] += 0.25 * p
        elif abs(y) <= eps:
            if x > 0:
                q[0] += 0.5 * p
                q[3] += 0.5 * p
            else:
                q[1] += 0.5 * p
                q[2] += 0.5 * p
        elif abs(x) <= eps:
            if y > 0:
                q[0] += 0.5 * p
                q[1] += 0.5 * p
            else:
                q[2] += 0.5 * p
                q[3] += 0.5 * p
        elif x > 0 and y > 0:
            q[0] += p
        elif x < 0 and y > 0:
            q[1] += p
        elif x < 0 and y < 0:
            q[2] += p
        else:
            q[3] += p

    q_avg = sum(q) / 4.0
    if q_avg <= 0.0:
        return 1.0, [1.0, 1.0, 1.0, 1.0]
    q_norm = [round(v / q_avg, 4) for v in q]
    return float(max(q) / q_avg), q_norm


def _extract_statepoint_metrics(
    sp_path: str,
    core_layout: list[dict],
    instance_to_assy_id: list[int],
    is_shutdown_check: bool,
    mat_groups: Optional[dict[str, list[int]]] = None,
    is_sector_60: bool = False,
) -> dict:
    """
    Read an OpenMC StatePoint (either `statepoint.{batches}.h5` or
    `openmc_simulation_n{step}.h5`) and extract full 3D 163-assembly power
    distribution, peaking factors, QPTR, leakage, axial profile, neutron balance,
    fission share / conversion ratio, neutron energy spectrum, and safety checks.
    """
    if not os.path.exists(sp_path):
        raise FileNotFoundError(f"Expected OpenMC statepoint not found: {sp_path}")

    neutron_balance = None
    fission_share = None
    spectrum = None

    with openmc.StatePoint(sp_path) as sp:
        k_eff = float(sp.keff.nominal_value)
        k_std = float(sp.keff.std_dev)
        rho_pcm = (k_eff - 1.0) / k_eff * 1e5
        rho_std_pcm = (k_std / (k_eff ** 2)) * 1e5

        # Exterior vacuum boundary leakage from global tallies
        vac_leakage_frac = 0.0
        for row in sp.global_tallies:
            gt_name = (
                row["name"].decode("utf-8")
                if isinstance(row["name"], (bytes, bytearray))
                else str(row["name"])
            )
            if gt_name.strip() == "leakage":
                vac_leakage_frac = float(row["mean"])
                break

        # Total core neutron leakage = ex-core baffle/reflector absorption + vacuum escape
        excore_abs_frac = float(sp.get_tally(name="excore_absorption").mean.sum())
        leakage_pct = (vac_leakage_frac + excore_abs_frac) * 100.0

        # 3D assembly x axial power array (mean + exact std_dev) reordered to assy_id 0..162
        t_3d_obj = sp.get_tally(name="core_assy_3d_power")
        raw_3d = t_3d_obj.mean.reshape(N_CORE_ASSEMBLIES, N_AXIAL_SLICES)
        raw_3d_std = t_3d_obj.std_dev.reshape(N_CORE_ASSEMBLIES, N_AXIAL_SLICES)
        p_3d = np.zeros((N_CORE_ASSEMBLIES, N_AXIAL_SLICES), dtype=float)
        p_3d_std = np.zeros((N_CORE_ASSEMBLIES, N_AXIAL_SLICES), dtype=float)
        for row_idx, aid in enumerate(instance_to_assy_id):
            p_3d[aid, :] = raw_3d[row_idx, :]
            p_3d_std[aid, :] = raw_3d_std[row_idx, :]

        # Whole-core 1D axial profile with exact Monte Carlo std
        t_ax = sp.get_tally(name="core_axial_1d_power")
        ax_mean = t_ax.mean.reshape(N_AXIAL_SLICES)
        ax_std = t_ax.std_dev.reshape(N_AXIAL_SLICES)

        # Optional diagnostic tallies: 2D/quadrant/AO std_dev, Balance, Fission Share/CR, Spectrum
        tally_names = {t.name for t in sp.tallies.values()}

        p_2d_exact_std = None
        if "core_assy_2d_power" in tally_names:
            raw_2d_std = sp.get_tally(name="core_assy_2d_power").std_dev.reshape(N_CORE_ASSEMBLIES)
            p_2d_exact_std = np.zeros(N_CORE_ASSEMBLIES, dtype=float)
            for row_idx, aid in enumerate(instance_to_assy_id):
                p_2d_exact_std[aid] = raw_2d_std[row_idx]

        q_mesh_mean = None
        q_mesh_std = None
        if "core_quadrant_power" in tally_names:
            t_q = sp.get_tally(name="core_quadrant_power")
            q_mesh_mean = t_q.mean.reshape(-1)
            q_mesh_std = t_q.std_dev.reshape(-1)

        ao_halves_mean = None
        ao_halves_std = None
        if "core_axial_halves" in tally_names:
            t_aoh = sp.get_tally(name="core_axial_halves")
            ao_halves_mean = t_aoh.mean.reshape(-1)
            ao_halves_std = t_aoh.std_dev.reshape(-1)

        if "core_neutron_balance" in tally_names and mat_groups is not None:
            t_bal = sp.get_tally(name="core_neutron_balance")
            mat_filter = t_bal.filters[0]
            mat_bins = [int(mid) for mid in mat_filter.bins]
            bal_vals = t_bal.mean.reshape(len(mat_bins), 2)  # [absorption, fission]
            abs_by_id = {mid: float(bal_vals[i, 0]) for i, mid in enumerate(mat_bins)}
            fis_by_id = {mid: float(bal_vals[i, 1]) for i, mid in enumerate(mat_bins)}

            uo2_ids = mat_groups.get("uo2_ids", [])
            gd_ids = mat_groups.get("gd_ids", [])
            water_ids = mat_groups.get("water_ids", [])
            b4c_ids = mat_groups.get("b4c_ids", [])
            struct_ids = mat_groups.get("struct_ids", [])

            fuel_fiss = sum(fis_by_id.get(m, 0.0) for m in uo2_ids + gd_ids)
            uo2_cap = sum(max(0.0, abs_by_id.get(m, 0.0) - fis_by_id.get(m, 0.0)) for m in uo2_ids)
            gd_cap = sum(max(0.0, abs_by_id.get(m, 0.0) - fis_by_id.get(m, 0.0)) for m in gd_ids)
            water_abs = sum(abs_by_id.get(m, 0.0) for m in water_ids)
            b4c_abs = sum(abs_by_id.get(m, 0.0) for m in b4c_ids)
            struct_abs = sum(abs_by_id.get(m, 0.0) for m in struct_ids)
            vac_leak = max(0.0, vac_leakage_frac)

            tot_loss = fuel_fiss + uo2_cap + gd_cap + water_abs + b4c_abs + struct_abs + vac_leak
            if tot_loss > 0.0:
                s = 100.0 / tot_loss
                neutron_balance = {
                    "fuel_fission_pct": round(fuel_fiss * s, 2),
                    "uo2_capture_pct": round(uo2_cap * s, 2),
                    "gd_capture_pct": round(gd_cap * s, 2),
                    "water_boron_pct": round(water_abs * s, 2),
                    "b4c_rods_pct": round(b4c_abs * s, 2),
                    "struct_baffle_pct": round(struct_abs * s, 2),
                    "vacuum_leakage_pct": round(vac_leak * s, 2),
                }

        if "core_fission_nuclides" in tally_names:
            t_fn = sp.get_tally(name="core_fission_nuclides")
            n_mats = len(t_fn.filters[0].bins)
            nucs = list(t_fn.nuclides)
            arr = t_fn.mean.reshape(n_mats, len(nucs), 2).sum(axis=0)  # (n_nucs, [fission, (n,gamma)])
            fiss_map = {nucs[i]: max(0.0, float(arr[i, 0])) for i in range(len(nucs))}
            cap_map = {nucs[i]: max(0.0, float(arr[i, 1])) for i in range(len(nucs))}
            tot_fiss = sum(fiss_map.values())
            if tot_fiss > 0.0:
                u235_p = fiss_map.get("U235", 0.0) / tot_fiss * 100.0
                pu239_p = fiss_map.get("Pu239", 0.0) / tot_fiss * 100.0
                pu241_p = fiss_map.get("Pu241", 0.0) / tot_fiss * 100.0
                u238_p = fiss_map.get("U238", 0.0) / tot_fiss * 100.0
                fertile_cap = cap_map.get("U238", 0.0) + cap_map.get("Pu240", 0.0)
                fissile_abs = (
                    fiss_map.get("U235", 0.0) + cap_map.get("U235", 0.0)
                    + fiss_map.get("Pu239", 0.0) + cap_map.get("Pu239", 0.0)
                    + fiss_map.get("Pu241", 0.0) + cap_map.get("Pu241", 0.0)
                )
                cr_val = (fertile_cap / fissile_abs) if fissile_abs > 0.0 else 0.0
                fission_share = {
                    "u235_pct": round(u235_p, 2),
                    "pu239_pct": round(pu239_p, 2),
                    "pu241_pct": round(pu241_p, 2),
                    "u238_pct": round(u238_p, 2),
                    "conversion_ratio": round(cr_val, 4),
                }

        if "core_neutron_spectrum" in tally_names and "core_flux_groups" in tally_names:
            t_spec = sp.get_tally(name="core_neutron_spectrum")
            spec_raw = np.maximum(0.0, t_spec.mean.reshape(SPECTRUM_N_BINS))
            e_edges = SPECTRUM_EDGES
            e_mid = np.sqrt(e_edges[:-1] * e_edges[1:])
            d_ln_e = np.log(e_edges[1:] / e_edges[:-1])
            spec_tot = float(spec_raw.sum())
            phi_u = (spec_raw / spec_tot / d_ln_e) if spec_tot > 0.0 else np.zeros(SPECTRUM_N_BINS)

            t_grp = sp.get_tally(name="core_flux_groups")
            grp_raw = np.maximum(0.0, t_grp.mean.reshape(3))
            grp_tot = float(grp_raw.sum())
            if grp_tot > 0.0:
                th_pct = float(grp_raw[0] / grp_tot * 100.0)
                epi_pct = float(grp_raw[1] / grp_tot * 100.0)
                fast_pct = float(grp_raw[2] / grp_tot * 100.0)
                th_to_fast = float(grp_raw[0] / grp_raw[2]) if grp_raw[2] > 0.0 else 0.0
            else:
                th_pct, epi_pct, fast_pct, th_to_fast = 0.0, 0.0, 0.0, 0.0

            spectrum = {
                "e_mid_ev": [float(f"{v:.4e}") for v in e_mid],
                "flux_per_lethargy": [float(f"{v:.5e}") for v in phi_u],
                "thermal_pct": round(th_pct, 2),
                "epithermal_pct": round(epi_pct, 2),
                "fast_pct": round(fast_pct, 2),
                "thermal_to_fast_ratio": round(th_to_fast, 4),
            }

    if is_sector_60:
        # Unfold exact 60-degree reflective wedge (phi in [30 deg, 90 deg]) onto all 163 assemblies:
        # - Center (0,0) occupies 1/6 wedge -> scale by 6
        # - Ray assemblies (r, 0) on 90-deg ray + (r, r) on 30-deg ray each occupy 1/2 -> sum to 1.0
        # - Interior wedge assemblies (r, 1..r-1) occupy 1.0 -> unfold by 6-fold rotation
        pos_to_aid = {(int(a["ring"]), int(a["idx"])): int(a["assy_id"]) for a in core_layout}
        p3_full = np.zeros_like(p_3d)
        s3_full = np.zeros_like(p_3d_std)
        s2_full = np.zeros_like(p_2d_exact_std) if p_2d_exact_std is not None else None

        aid_center = pos_to_aid[(0, 0)]
        p3_full[aid_center, :] = 6.0 * p_3d[aid_center, :]
        s3_full[aid_center, :] = 6.0 * p_3d_std[aid_center, :]
        if s2_full is not None:
            s2_full[aid_center] = 6.0 * p_2d_exact_std[aid_center]

        for r in range(1, N_CORE_RINGS):
            if (r, 0) in pos_to_aid and (r, r) in pos_to_aid:
                aid_90 = pos_to_aid[(r, 0)]
                aid_30 = pos_to_aid[(r, r)]
                p_comb = p_3d[aid_90, :] + p_3d[aid_30, :]
                s_comb = np.sqrt(p_3d_std[aid_90, :] ** 2 + p_3d_std[aid_30, :] ** 2)
                s2_comb = (
                    math.sqrt(float(p_2d_exact_std[aid_90]) ** 2 + float(p_2d_exact_std[aid_30]) ** 2)
                    if s2_full is not None
                    else 0.0
                )
                for side in range(6):
                    aid_dst = pos_to_aid[(r, side * r)]
                    p3_full[aid_dst, :] = p_comb
                    s3_full[aid_dst, :] = s_comb
                    if s2_full is not None:
                        s2_full[aid_dst] = s2_comb

            for step in range(1, r):
                if (r, step) not in pos_to_aid:
                    continue
                aid_src = pos_to_aid[(r, step)]
                for side in range(6):
                    aid_dst = pos_to_aid[(r, side * r + step)]
                    p3_full[aid_dst, :] = p_3d[aid_src, :]
                    s3_full[aid_dst, :] = p_3d_std[aid_src, :]
                    if s2_full is not None:
                        s2_full[aid_dst] = p_2d_exact_std[aid_src]

        p_3d = p3_full
        p_3d_std = s3_full
        p_2d_exact_std = s2_full

    total_power = float(p_3d.sum())
    if total_power <= 0.0:
        raise RuntimeError(f"Zero total fission power scored in 163-assembly core tally ({sp_path}).")

    avg_3d_slice = total_power / (N_CORE_ASSEMBLIES * N_AXIAL_SLICES)
    p_3d_norm = p_3d / avg_3d_slice
    p_3d_std_norm = p_3d_std / avg_3d_slice
    fq_idx = np.unravel_index(int(np.argmax(p_3d_norm)), p_3d_norm.shape)
    fq_core_3d = float(p_3d_norm[fq_idx])
    fq_core_std = float(p_3d_std_norm[fq_idx])

    p_2d = p_3d.sum(axis=1)
    p_2d_mean_val = float(p_2d.mean())
    p_2d_norm = p_2d / p_2d_mean_val
    kq_idx = int(np.argmax(p_2d_norm))
    kq_max = float(p_2d_norm[kq_idx])
    if p_2d_exact_std is not None:
        kq_std = float(p_2d_exact_std[kq_idx] / p_2d_mean_val)
    else:
        kq_std = float(math.sqrt(float(np.sum(p_3d_std[kq_idx, :] ** 2))) / p_2d_mean_val)

    if is_sector_60:
        qptr, quadrant_powers = 1.0, [1.0, 1.0, 1.0, 1.0]
        qptr_std = 0.0
    else:
        qptr, quadrant_powers = _compute_qptr(core_layout, p_2d_norm)
        if q_mesh_mean is not None and q_mesh_std is not None and len(q_mesh_mean) == 4 and float(q_mesh_mean.mean()) > 0.0:
            # Use exact batch-correlated 2x2 quadrant mesh relative uncertainty at peak quadrant
            q_m_avg = float(q_mesh_mean.mean())
            q_peak_i = int(np.argmax(q_mesh_mean))
            qptr_std = float(q_mesh_std[q_peak_i] / q_m_avg)
        else:
            qptr_std = float(kq_std / math.sqrt(max(1.0, N_CORE_ASSEMBLIES / 4.0)))

    ax_avg = float(ax_mean.mean())
    axial_power_norm = ax_mean / ax_avg
    axial_power_std_norm = ax_std / ax_avg

    half_n = N_AXIAL_SLICES // 2
    p_bot = float(ax_mean[:half_n].sum())
    p_top = float(ax_mean[half_n:].sum())
    axial_offset_pct = (p_top - p_bot) / (p_top + p_bot) * 100.0
    if ao_halves_mean is not None and ao_halves_std is not None and len(ao_halves_mean) == 2 and float(ao_halves_mean.sum()) > 0.0:
        pb_h, pt_h = float(ao_halves_mean[0]), float(ao_halves_mean[1])
        sb_h, st_h = float(ao_halves_std[0]), float(ao_halves_std[1])
        denom2 = (pt_h + pb_h) ** 2
        ao_std_pct = (2.0 / denom2) * math.sqrt((pb_h * st_h) ** 2 + (pt_h * sb_h) ** 2) * 100.0
    else:
        sb_h = math.sqrt(float(np.sum(ax_std[:half_n] ** 2)))
        st_h = math.sqrt(float(np.sum(ax_std[half_n:] ** 2)))
        denom2 = (p_top + p_bot) ** 2
        ao_std_pct = (2.0 / denom2) * math.sqrt((p_bot * st_h) ** 2 + (p_top * sb_h) ** 2) * 100.0

    assemblies_out = []
    for a in core_layout:
        aid = a["assy_id"]
        assemblies_out.append({
            "assy_id": int(aid),
            "ring": int(a["ring"]),
            "x": round(float(a["x"]), 3),
            "y": round(float(a["y"]), 3),
            "zone": int(a["zone"]),
            "has_crdm": bool(a["has_crdm"]),
            "rodded": bool(a["rodded"]),
            "bank_id": a.get("bank_id"),
            "insertion_pct": round(float(a["insertion_pct"]), 2),
            "power_2d": round(float(p_2d_norm[aid]), 4),
            "power_z": [round(float(v), 4) for v in p_3d_norm[aid]],
        })

    safety_checks = evaluate_fullcore_safety(
        k_eff=k_eff,
        k_std=k_std,
        kq_max=kq_max,
        fq_assy_3d=fq_core_3d,
        axial_offset_pct=axial_offset_pct,
        leakage_pct=leakage_pct,
        is_shutdown_check=is_shutdown_check,
        qptr=qptr,
        kq_std=kq_std,
        fq_assy_std=fq_core_std,
        ao_std_pct=ao_std_pct,
        qptr_std=qptr_std,
    )

    return {
        "k_eff": k_eff,
        "k_std": k_std,
        "rho_pcm": rho_pcm,
        "rho_std_pcm": rho_std_pcm,
        "leakage_pct": leakage_pct,
        "kq_max": kq_max,
        "kq_std": kq_std,
        "fq_core_3d": fq_core_3d,
        "fq_core_std": fq_core_std,
        "qptr": qptr,
        "qptr_std": qptr_std,
        "quadrant_powers": quadrant_powers,
        "axial_offset_pct": axial_offset_pct,
        "ao_std_pct": ao_std_pct,
        "axial_power": [round(float(v), 4) for v in axial_power_norm],
        "axial_power_std": [round(float(v), 4) for v in axial_power_std_norm],
        "assemblies": assemblies_out,
        "neutron_balance": neutron_balance,
        "fission_share": fission_share,
        "spectrum": spectrum,
        "safety_checks": safety_checks,
    }


def _clean_stale_h5(work_dir: str) -> None:
    """Remove stale OpenMC HDF5 outputs in work_dir prior to launching a new run."""
    patterns = [
        "statepoint.*.h5",
        "summary.h5",
        "depletion_results.h5",
        "openmc_simulation_n*.h5",
    ]
    for pat in patterns:
        for fpath in glob.glob(os.path.join(work_dir, pat)):
            try:
                os.remove(fpath)
            except OSError:
                pass


def _run_openmc_with_progress(
    work_dir: str,
    total_batches: int,
    progress_cb: Optional[Callable],
    pct_start: float = 15.0,
    pct_end: float = 90.0,
) -> None:
    """Run OpenMC subprocess in work_dir and stream batch progress to progress_cb."""
    batch_re = re.compile(r"^\s*(\d+)/\d+\s+")
    env = os.environ.copy()
    proc = subprocess.Popen(
        ["openmc"],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        tail_lines.append(line.rstrip())
        if len(tail_lines) > 40:
            tail_lines.pop(0)
        m = batch_re.match(line)
        if m:
            b = int(m.group(1))
            frac = min(1.0, b / max(1, total_batches))
            pct = pct_start + frac * (pct_end - pct_start)
            _report(progress_cb, pct, f"Transport simulation: batch {b}/{total_batches}")

    ret = proc.wait()
    if ret != 0:
        err_tail = "\n".join(tail_lines[-25:])
        raise RuntimeError(f"OpenMC exited with code {ret}:\n{err_tail}")


def run_fullcore_simulation(params: dict, work_dir: str, progress_cb=None) -> dict:
    """
    Execute a full 3D 163-assembly VVER-1200 OpenMC criticality and power distribution
    simulation and return the SPEC.md-compliant JSON-serializable result dictionary.
    """
    t0 = time.perf_counter()
    ensure_cross_sections_env()
    abs_work_dir = os.path.abspath(work_dir)
    os.makedirs(abs_work_dir, exist_ok=True)
    _clean_stale_h5(abs_work_dir)

    p_in = params or {}
    cfg = _parse_common_core_params(p_in)

    if cfg["quality"] == "ultra":
        batches, inactive, particles = 220, 80, 25000
    elif cfg["quality"] == "high":
        batches, inactive, particles = 120, 40, 25000
    else:
        batches, inactive, particles = 70, 25, 10000

    # Optional explicit overrides for automated smoke tests
    if "batches" in p_in:
        batches = int(p_in["batches"])
    if "inactive" in p_in:
        inactive = int(p_in["inactive"])
    if "particles" in p_in:
        particles = int(p_in["particles"])

    _report(progress_cb, 3.0, "Building 163-assembly VVER-1200 core materials and geometry...")
    built = _build_fullcore_model(
        cfg=cfg,
        batches=batches,
        inactive=inactive,
        particles=particles,
    )

    _report(progress_cb, 10.0, "Exporting OpenMC 3D full-core XML files...")
    built["model"].export_to_xml(directory=abs_work_dir)

    _report(progress_cb, 15.0, f"Running OpenMC ({batches} batches x {particles} particles)...")
    _run_openmc_with_progress(
        work_dir=abs_work_dir,
        total_batches=batches,
        progress_cb=progress_cb,
        pct_start=15.0,
        pct_end=92.0,
    )

    _report(progress_cb, 94.0, "Post-processing 163-assembly 3D power distribution...")
    sp_path = os.path.join(abs_work_dir, f"statepoint.{batches}.h5")
    metrics = _extract_statepoint_metrics(
        sp_path=sp_path,
        core_layout=built["core_layout"],
        instance_to_assy_id=built["instance_to_assy_id"],
        is_shutdown_check=built["is_shutdown_check"],
        mat_groups=built["mat_groups"],
        is_sector_60=built["is_sector_60"],
    )

    ref_rho_pcm = cfg["ref_rho_pcm"]
    delta_rho_pcm = (
        round(metrics["rho_pcm"] - ref_rho_pcm, 1) if ref_rho_pcm is not None else None
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    _report(
        progress_cb,
        100.0,
        f"Full-core simulation complete in {elapsed_s:.1f}s (k_eff={metrics['k_eff']:.5f}).",
    )

    return {
        "kind": "fullcore",
        "params": cfg,
        "effective_symmetry": built["effective_symmetry"],
        "k_eff": round(metrics["k_eff"], 5),
        "k_std": round(metrics["k_std"], 5),
        "rho_pcm": round(metrics["rho_pcm"], 1),
        "rho_std_pcm": round(metrics["rho_std_pcm"], 1),
        "delta_rho_pcm": delta_rho_pcm,
        "leakage_pct": round(metrics["leakage_pct"], 3),
        "kq_max": round(metrics["kq_max"], 4),
        "kq_std": round(metrics["kq_std"], 4),
        "fq_core_3d": round(metrics["fq_core_3d"], 4),
        "fq_core_std": round(metrics["fq_core_std"], 4),
        "qptr": round(metrics["qptr"], 4),
        "qptr_std": round(metrics["qptr_std"], 4),
        "quadrant_powers": metrics["quadrant_powers"],
        "axial_offset_pct": round(metrics["axial_offset_pct"], 2),
        "ao_std_pct": round(metrics["ao_std_pct"], 2),
        "n_axial": N_AXIAL_SLICES,
        "z_edges": [round(float(z), 3) for z in built["z_edges"]],
        "z_centers": [round(float(z), 3) for z in built["z_centers"]],
        "axial_power": metrics["axial_power"],
        "axial_power_std": metrics["axial_power_std"],
        "assemblies": metrics["assemblies"],
        "neutron_balance": metrics["neutron_balance"],
        "fission_share": metrics["fission_share"],
        "spectrum": metrics["spectrum"],
        "baffle_inner_r_cm": round(built["baffle_inner_r_cm"], 2),
        "baffle_outer_r_cm": round(built["baffle_outer_r_cm"], 2),
        "reflector_outer_r_cm": round(built["reflector_outer_r_cm"], 2),
        "safety_checks": metrics["safety_checks"],
        "elapsed_s": elapsed_s,
    }


# ==============================================================================
# 3D 163-ASSEMBLY FULL-CORE DEPLETION HELPERS & ENGINE
# ==============================================================================
def _select_chain_file(quality: str) -> str:
    """
    Select official OpenMC thermal PWR depletion chain XML.
    Prefer the official ORNL/CASL VERA 255-nuclide thermal PWR chain in both fast and
    high modes so 3D full-core depletion stays within ~2-5 min instead of loading
    690+ trace isotopes (3,820-nuclide full chain) on every collision.
    """
    candidates = [CASL_CHAIN_PATH, DEFAULT_CHAIN_PATH]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No OpenMC depletion chain XML found. Checked: {candidates}. "
        "Please download chain_casl_pwr.xml or chain_endfb80_pwr.xml to ~/nuclear_data/."
    )


def _build_timesteps_days(
    cycle_days: float, n_steps: int, has_gd: bool, is_cecm: bool = False
) -> list[float]:
    """
    Construct burnup timesteps (in days) of length `n_steps`:
    - Step 1 is ALWAYS 3.0 days to cleanly resolve Xe-135 equilibrium poisoning.
    - Under CE/CM (2nd-order midpoint), use mild front-loading (exponent=1.12)
      so end-of-cycle steps never inflate past the explicit RK2 axial stability limit.
    """
    first_step = min(3.0, cycle_days * 0.25)
    rem_days = cycle_days - first_step
    n_rem = max(1, n_steps - 1)

    if is_cecm:
        exponent = 1.12 if has_gd else 1.05
    else:
        exponent = 1.35 if has_gd else 1.12
    cum = [0.0, first_step]
    for j in range(1, n_rem + 1):
        frac = (j / n_rem) ** exponent
        cum.append(first_step + rem_days * frac)

    dt_list = [round(cum[i + 1] - cum[i], 4) for i in range(len(cum) - 1)]
    residual = cycle_days - sum(dt_list)
    dt_list[-1] = round(dt_list[-1] + residual, 4)
    return dt_list


class _FullCoreProgressCoupledOperator(openmc.deplete.CoupledOperator):
    """
    CoupledOperator subclass emitting per-step 3D full-core progress callbacks
    and optionally executing an in-memory `openmc.lib` Critical Boron Letdown
    search (C_B(t) holding k_eff = 1.000) prior to each depletion step.
    """

    def __init__(
        self,
        *args,
        total_evals: int = 1,
        step_days: Optional[list[float]] = None,
        stages_per_step: int = 1,
        progress_cb=None,
        boron_mode: str = "fixed",
        initial_boron_ppm: float = 600.0,
        water_mat_specs: Optional[list[tuple[openmc.Material, float, float]]] = None,
        dynamic_fuel_temp: bool = False,
        dynamic_mod_density: bool = False,
        auto_bank10_ao: bool = False,
        th_cell_map: Optional[dict] = None,
        axial_tally_id: Optional[int] = None,
        bank10_mv_cell_ids: Optional[list[int]] = None,
        init_bank10_ins_pct: float = 0.0,
        t_fuel_nom_k: float = 900.0,
        t_mod_nom_k: float = T_MOD_NOM_K,
        void_pct: float = 0.0,
        core_power_mw: float = CORE_POWER_MW,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._eval_idx = 0
        self._total_evals = max(1, int(total_evals))
        self._step_days = step_days or []
        self._stages_per_step = max(1, int(stages_per_step))
        self._progress_cb = progress_cb
        self._boron_mode = boron_mode
        self._initial_boron_ppm = float(initial_boron_ppm)
        self._last_boron_ppm = max(float(initial_boron_ppm), 100.0)
        self._boron_exhausted = False
        self._water_mat_specs = [
            (int(mat.id), float(rho), float(temp_k))
            for mat, rho, temp_k in (water_mat_specs or [])
        ]
        self.boron_history: list[float] = []

        self._dynamic_fuel_temp = bool(dynamic_fuel_temp) and (th_cell_map is not None)
        self._dynamic_mod_density = bool(dynamic_mod_density) and (th_cell_map is not None)
        self._bank10_mv_cell_ids = [int(c) for c in (bank10_mv_cell_ids or [])]
        self._auto_bank10_ao = bool(auto_bank10_ao) and (len(self._bank10_mv_cell_ids) > 0)
        self._th_map = th_cell_map
        self._axial_tally_id = (
            int(axial_tally_id)
            if axial_tally_id is not None
            else (int(th_cell_map["axial_tally_id"]) if th_cell_map is not None else None)
        )
        self._t_fuel_nom = float(t_fuel_nom_k)
        self._t_mod_nom = float(t_mod_nom_k)
        self._power_scale = max(0.05, float(core_power_mw) / float(CORE_POWER_MW))
        self._dt_core_k = 32.0 * self._power_scale
        self._void_factor = 1.0 - max(0.0, min(60.0, float(void_pct))) / 100.0
        if th_cell_map is not None:
            init_tm = np.asarray(th_cell_map.get("init_slab_temps", [self._t_mod_nom] * N_AXIAL_TH_SLABS), dtype=float)
        else:
            init_tm = np.full(N_AXIAL_TH_SLABS, self._t_mod_nom, dtype=float)
        self._th_t_mod = init_tm
        self._th_rho_mod = np.array([water_density_162bar(float(t)) * self._void_factor for t in self._th_t_mod], dtype=float)
        self._th_t_fuel = np.full(N_AXIAL_TH_SLABS, self._t_fuel_nom, dtype=float)
        self._bank10_ins_pct = max(0.0, min(50.0, float(init_bank10_ins_pct)))
        self.th_history: list[dict] = []
        self.bank10_history: list[float] = []

    def _sync_water_specs_from_th(self) -> None:
        """Update parent _water_mat_specs entries from dynamic axial T_mod / rho_mod."""
        if not self._th_map or not self._dynamic_mod_density:
            return
        wid_to_k = {wid: k for k, wid in enumerate(self._th_map["slab_water_ids"])}
        refl_ids = self._th_map.get("refl_ids", {})
        t_in = max(530.0, self._t_mod_nom - 0.5 * self._dt_core_k)
        t_out = min(618.0, t_in + self._dt_core_k)
        t_rad = float(np.mean(self._th_t_mod))
        new_specs = []
        for mid, rho, tk in self._water_mat_specs:
            if mid in wid_to_k:
                k = wid_to_k[mid]
                new_specs.append((mid, float(self._th_rho_mod[k]), float(self._th_t_mod[k])))
            elif mid == refl_ids.get("bot"):
                new_specs.append((mid, float(water_density_162bar(t_in) * self._void_factor), t_in))
            elif mid == refl_ids.get("top"):
                new_specs.append((mid, float(water_density_162bar(t_out) * self._void_factor), t_out))
            elif mid == refl_ids.get("rad"):
                new_specs.append((mid, float(water_density_162bar(t_rad) * self._void_factor), t_rad))
            else:
                new_specs.append((mid, rho, tk))
        self._water_mat_specs = new_specs

    def _apply_th_and_bank10_in_lib(self, boron_ppm: float) -> None:
        """Apply current T_fuel(z), T_mod(z)/rho_mod(z), and Bank 10 translation in openmc.lib memory."""
        import openmc.lib

        if self._auto_bank10_ao and self._bank10_mv_cell_ids:
            ins = max(0.0, min(50.0, float(self._bank10_ins_pct)))
            z_tip = (HALF_H + 5.0) if ins <= 1e-4 else (HALF_H - (ins / 100.0) * ACTIVE_H)
            for cid in self._bank10_mv_cell_ids:
                openmc.lib.cells[cid].translation = np.array([0.0, 0.0, float(z_tip)], dtype=float)

        if self._th_map and self._dynamic_mod_density:
            self._sync_water_specs_from_th()
            self._set_all_water_boron(boron_ppm)
            for k in range(N_AXIAL_TH_SLABS):
                tm = float(self._th_t_mod[k])
                for cid in self._th_map["water_cells_by_slab"][k]:
                    openmc.lib.cells[cid].set_temperature(tm)
            t_in = max(530.0, self._t_mod_nom - 16.0)
            t_out = min(618.0, t_in + 32.0)
            t_rad = float(np.mean(self._th_t_mod))
            refl_temps = {"bot": t_in, "top": t_out, "rad": t_rad}
            for rk, cids in self._th_map.get("refl_cells", {}).items():
                tr = refl_temps.get(rk, t_rad)
                for cid in cids:
                    openmc.lib.cells[cid].set_temperature(tr)

        if self._th_map and self._dynamic_fuel_temp:
            for k in range(N_AXIAL_TH_SLABS):
                tf = float(self._th_t_fuel[k])
                for cid in self._th_map["fuel_cells_by_slab"][k]:
                    openmc.lib.cells[cid].set_temperature(tf)

    def _read_axial_power_4slab(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Read 12-bin core_axial_1d_power from openmc.lib memory -> (f_4, p_4, ao_pct)."""
        import openmc.lib

        if self._axial_tally_id is None:
            return np.full(N_AXIAL_TH_SLABS, 0.25), np.ones(N_AXIAL_TH_SLABS), 0.0
        raw = np.asarray(openmc.lib.tallies[self._axial_tally_id].mean, dtype=float).ravel()
        if raw.size != 12:
            return np.full(N_AXIAL_TH_SLABS, 0.25), np.ones(N_AXIAL_TH_SLABS), 0.0
        p_slab = raw.reshape(N_AXIAL_TH_SLABS, 3).sum(axis=1)
        tot = float(p_slab.sum())
        if tot <= 0.0:
            return np.full(N_AXIAL_TH_SLABS, 0.25), np.ones(N_AXIAL_TH_SLABS), 0.0
        f_4 = p_slab / tot
        p_4 = N_AXIAL_TH_SLABS * f_4
        p_bot = float(p_slab[:2].sum())
        p_top = float(p_slab[2:].sum())
        ao_pct = 100.0 * (p_top - p_bot) / max(1e-12, p_top + p_bot)
        return f_4, p_4, float(ao_pct)

    def _relax_in_step_th_and_bank10(self, vec, cb_ppm: float, idx: int, day_lbl: str) -> None:
        """
        Converge coupled axial T_fuel(z), T_mod(z)/rho_mod(z), and Bank 10 AO trim
        self-consistently INSIDE the current evaluation (zero phase lag across CE/CM steps).
        """
        if not (self._dynamic_fuel_temp or self._dynamic_mod_density or self._auto_bank10_ao):
            return
        if self._axial_tally_id is None:
            return
        import openmc.lib

        orig_batches = int(openmc.lib.settings.get_batches())
        orig_inactive = int(openmc.lib.settings.inactive)
        orig_particles = int(openmc.lib.settings.particles)
        orig_summary = bool(openmc.lib.settings.output_summary)

        p_batches = min(65, max(36, orig_batches // 2))
        p_inactive = min(20, max(12, p_batches // 3))
        if p_inactive >= p_batches:
            p_inactive = max(1, p_batches - 5)
        p_particles = min(6000, max(3000, int(0.65 * orig_particles)))

        n_iters = 3 if idx == 0 else 2
        alphas = (0.55, 0.35, 0.25)
        b10_gains = (0.45, 0.30, 0.22)
        ao_target = -4.0

        try:
            openmc.lib.settings.output_summary = False
            openmc.lib.settings.inactive = p_inactive
            openmc.lib.settings.set_batches(p_batches)
            openmc.lib.settings.particles = p_particles

            for it in range(n_iters):
                pct = 8.0 + 80.0 * (idx / self._total_evals)
                openmc.lib.reset()
                self._update_materials_and_nuclides(vec)
                self._apply_th_and_bank10_in_lib(cb_ppm)
                openmc.lib.run(output=False)

                f_4, p_4, ao_pct = self._read_axial_power_4slab()
                a = alphas[min(it, len(alphas) - 1)]

                if self._dynamic_mod_density and self._th_map:
                    dt_core = self._dt_core_k
                    t_in = max(530.0, self._t_mod_nom - 0.5 * dt_core)
                    tm_target = np.zeros(N_AXIAL_TH_SLABS, dtype=float)
                    cum = 0.0
                    for k in range(N_AXIAL_TH_SLABS):
                        fk = float(f_4[k])
                        tm_target[k] = max(540.0, min(618.0, t_in + dt_core * (cum + 0.5 * fk)))
                        cum += fk
                    self._th_t_mod = (1.0 - a) * self._th_t_mod + a * tm_target
                    self._th_rho_mod = np.array(
                        [water_density_162bar(float(t)) * self._void_factor for t in self._th_t_mod],
                        dtype=float,
                    )
                    self._sync_water_specs_from_th()

                if self._dynamic_fuel_temp and self._th_map:
                    dt_fuel = max(150.0, self._t_fuel_nom - self._t_mod_nom) * self._power_scale
                    tf_max = 1195.0 if self._t_fuel_nom <= 1195.0 else 2450.0
                    tf_target = np.zeros(N_AXIAL_TH_SLABS, dtype=float)
                    for k in range(N_AXIAL_TH_SLABS):
                        tf_target[k] = max(600.0, min(tf_max, float(self._th_t_mod[k]) + dt_fuel * float(p_4[k])))
                    self._th_t_fuel = (1.0 - a) * self._th_t_fuel + a * tf_target

                if self._auto_bank10_ao:
                    # Operational VVER-1200 AO deadband: [-7.5%, -0.5%] around -4.0%
                    if ao_pct > -0.5 or (ao_pct < -7.5 and self._bank10_ins_pct > 0.1):
                        g = b10_gains[min(it, len(b10_gains) - 1)]
                        err = ao_pct - ao_target
                        d_ins = max(-8.0, min(10.0, g * err))
                        self._bank10_ins_pct = max(0.0, min(50.0, self._bank10_ins_pct + d_ins))

                parts = [f"AO={ao_pct:+.2f}%", f"P4={[round(float(x), 2) for x in p_4]}"]
                if self._auto_bank10_ao:
                    parts.append(f"B10={self._bank10_ins_pct:.1f}%")
                if self._dynamic_fuel_temp:
                    parts.append(f"Tf={[int(round(x)) for x in self._th_t_fuel]} K")
                if self._dynamic_mod_density:
                    parts.append(f"Tm={[round(float(x), 1) for x in self._th_t_mod]} K")
                _report(
                    self._progress_cb,
                    pct,
                    f"In-step solve{day_lbl} ({it + 1}/{n_iters}): " + " | ".join(parts),
                )
        finally:
            openmc.lib.settings.set_batches(orig_batches)
            openmc.lib.settings.inactive = orig_inactive
            openmc.lib.settings.particles = orig_particles
            openmc.lib.settings.output_summary = orig_summary

        self._apply_th_and_bank10_in_lib(cb_ppm)

    def _set_all_water_boron(self, boron_ppm: float) -> None:
        """Update all core & reflector water materials in-memory via openmc.lib."""
        import openmc.lib  # lazy import inside depletion worker

        ppm_eff = max(float(boron_ppm), 1.0e-6)  # keep B10/B11 loaded in material table
        for mat_id, rho_g_cm3, temp_k in self._water_mat_specs:
            tmp = make_borated_water(
                "_tmp_boron",
                boron_ppm=ppm_eff,
                rho_g_cm3=rho_g_cm3,
                temperature_k=temp_k,
            )
            nuc_dens = tmp.get_nuclide_atom_densities()
            nucs = list(nuc_dens.keys())
            dens = [float(nuc_dens[n]) for n in nucs]
            openmc.lib.materials[mat_id].set_densities(nucs, dens)

    def _search_critical_boron(self, vec, idx: int, day_lbl: str) -> float:
        """
        Find critical soluble boron C_B(t) in [0, 2500] ppm holding k_eff ~ 1.000
        using high-SNR +/- 300 ppm bracketing, linear interpolation, and explicit
        verification directly in openmc.lib memory (never applies an untested jump).
        """
        import openmc.lib

        if self._boron_exhausted:
            self._set_all_water_boron(0.0)
            return 0.0

        orig_batches = int(openmc.lib.settings.get_batches())
        orig_inactive = int(openmc.lib.settings.inactive)
        orig_particles = int(openmc.lib.settings.particles)
        orig_summary = bool(openmc.lib.settings.output_summary)

        search_batches = min(40, orig_batches)
        search_inactive = min(15, max(8, search_batches // 3))
        search_particles = min(4000, orig_particles)

        cb_init = self._last_boron_ppm if idx > 0 else max(self._initial_boron_ppm, 200.0)
        tested: list[tuple[float, float, float, float]] = []  # (cb, k, k_sd, rho)

        def _probe(cb_val: float, tag: str) -> tuple[float, float, float]:
            cb_clamped = max(0.0, min(2500.0, float(cb_val)))
            pct = 8.0 + 80.0 * (idx / self._total_evals)
            _report(
                self._progress_cb,
                pct,
                f"Critical boron search{day_lbl} ({tag}, {cb_clamped:.0f} ppm)...",
            )
            openmc.lib.reset()
            self._update_materials_and_nuclides(vec)
            self._set_all_water_boron(cb_clamped)
            openmc.lib.run(output=False)
            k_est, k_sd = openmc.lib.keff()
            k_est = float(k_est)
            k_sd = max(1.0e-5, float(k_sd))
            rho_est = (k_est - 1.0) / max(1.0e-6, k_est) * 1.0e5
            tested.append((cb_clamped, k_est, k_sd, rho_est))
            _report(
                self._progress_cb,
                pct,
                f"Critical boron{day_lbl}: {tag} @ {cb_clamped:.0f} ppm -> k={k_est:.5f} +/- {k_sd:.5f} ({rho_est:+.0f} pcm)",
            )
            return k_est, k_sd, rho_est

        try:
            openmc.lib.settings.output_summary = False
            openmc.lib.settings.inactive = search_inactive
            openmc.lib.settings.set_batches(search_batches)
            openmc.lib.settings.particles = search_particles

            # Probe 1: Evaluate starting guess
            cb1 = max(0.0, min(2500.0, cb_init))
            k1, k_sd1, rho1 = _probe(cb1, "probe 1")
            if cb1 <= 0.5 and k1 < 1.0:
                self._boron_exhausted = True
                cb_best = 0.0
            elif abs(k1 - 1.0) <= max(0.0035, 1.5 * k_sd1):
                cb_best = cb1
            else:
                # Probe 2: Deliberate significant +/- 300 ppm step so |d_rho| >> sigma
                step_ppm = 300.0 if rho1 > 0.0 else -300.0
                cb2 = max(0.0, min(2500.0, cb1 + step_ppm))
                if abs(cb2 - cb1) < 50.0:
                    # Near boundary (0 or 2500 ppm): step inward instead
                    cb2 = max(0.0, min(2500.0, cb1 - step_ppm))
                k2, k_sd2, rho2 = _probe(cb2, "bracket 2")

                if cb2 <= 0.5 and k2 < 1.0:
                    self._boron_exhausted = True
                    cb_best = 0.0
                elif abs(k2 - 1.0) <= max(0.0035, 1.5 * k_sd2):
                    cb_best = cb2
                else:
                    # Compute interpolated / extrapolated root from the high-SNR pair
                    if rho1 * rho2 < 0.0:
                        # Cleanly bracketed: exact linear interpolation guaranteed inside [cb1, cb2]
                        cb3 = cb1 + (-rho1) / (rho2 - rho1) * (cb2 - cb1)
                    else:
                        # Same side (e.g. far Day-0 initial guess): extrapolate with clamped measured worth
                        raw_alpha = (rho2 - rho1) / (cb2 - cb1)
                        alpha_b = max(-16.0, min(-3.5, raw_alpha))
                        anchor_cb, anchor_rho = (cb2, rho2) if abs(rho2) < abs(rho1) else (cb1, rho1)
                        cb3 = max(0.0, min(2500.0, anchor_cb - anchor_rho / alpha_b))

                    # Probe 3: Explicitly verify cb3 (never apply an untested boron value)
                    k3, k_sd3, rho3 = _probe(cb3, "verify 3")
                    if cb3 <= 0.5 and k3 < 1.0:
                        self._boron_exhausted = True
                        cb_best = 0.0
                    else:
                        # Optional 4th refinement probe if still > 0.0045 away (e.g. large Day-0 jump)
                        if abs(k3 - 1.0) > max(0.0045, 1.5 * k_sd3):
                            pos_pts = [t for t in tested if t[3] > 0.0]
                            neg_pts = [t for t in tested if t[3] < 0.0]
                            if pos_pts and neg_pts:
                                p_best = min(pos_pts, key=lambda t: t[3])
                                n_best = max(neg_pts, key=lambda t: t[3])
                                cb4 = p_best[0] + (-p_best[3]) / (n_best[3] - p_best[3]) * (n_best[0] - p_best[0])
                            else:
                                # Use widest tested pair for slope
                                lo_pt = min(tested, key=lambda t: t[0])
                                hi_pt = max(tested, key=lambda t: t[0])
                                raw_a = (hi_pt[3] - lo_pt[3]) / max(1.0, hi_pt[0] - lo_pt[0])
                                alpha_b = max(-16.0, min(-3.5, raw_a))
                                cb4 = max(0.0, min(2500.0, cb3 - rho3 / alpha_b))
                            if min(abs(cb4 - t[0]) for t in tested) >= 15.0:
                                k4, _, _ = _probe(cb4, "refine 4")
                                if cb4 <= 0.5 and k4 < 1.0:
                                    self._boron_exhausted = True
                        if self._boron_exhausted:
                            cb_best = 0.0
                        else:
                            cb_best = min(tested, key=lambda t: abs(t[1] - 1.0))[0]
        finally:
            # Restore batches BEFORE inactive so inactive < batches always holds
            openmc.lib.settings.set_batches(orig_batches)
            openmc.lib.settings.inactive = orig_inactive
            openmc.lib.settings.particles = orig_particles
            openmc.lib.settings.output_summary = orig_summary

        self._set_all_water_boron(cb_best)
        self._last_boron_ppm = cb_best
        pct_conv = 8.0 + 80.0 * (idx / self._total_evals)
        _report(
            self._progress_cb,
            pct_conv,
            f"Critical boron{day_lbl}: converged C_B = {cb_best:.1f} ppm ({len(tested)} probe(s))",
        )
        return cb_best

    def __call__(self, vec, source_rate, **kwargs):
        idx = self._eval_idx
        pct = 8.0 + 80.0 * (idx / self._total_evals)
        is_midpoint = (self._stages_per_step == 2) and (idx % 2 == 1)
        s_idx = idx // self._stages_per_step
        if is_midpoint and (s_idx + 1) < len(self._step_days):
            mid_day = 0.5 * (self._step_days[s_idx] + self._step_days[s_idx + 1])
            day_lbl = f" (Day {mid_day:.1f} mid)"
        elif s_idx < len(self._step_days):
            day_lbl = f" (Day {self._step_days[s_idx]:.1f})"
        else:
            day_lbl = ""

        ctrl_active = self._dynamic_fuel_temp or self._dynamic_mod_density or self._auto_bank10_ao
        cb_ref = self._last_boron_ppm if (self._boron_mode == "critical_letdown" and idx > 0) else self._initial_boron_ppm
        if ctrl_active and source_rate > 0.0:
            self._relax_in_step_th_and_bank10(vec, cb_ref, idx, day_lbl)

        used_tf = [round(float(x), 1) for x in self._th_t_fuel]
        used_tm = [round(float(x), 2) for x in self._th_t_mod]
        used_rho = [round(float(x), 4) for x in self._th_rho_mod]
        used_b10 = round(float(self._bank10_ins_pct), 1)

        cb_used = self._initial_boron_ppm
        if self._boron_mode == "critical_letdown" and source_rate > 0.0 and self._water_mat_specs:
            cb_used = self._search_critical_boron(vec, idx, day_lbl)
            if not is_midpoint:
                self.boron_history.append(round(float(cb_used), 1))
            b10_msg = f" | Bank10={used_b10:.1f}%" if self._auto_bank10_ao else ""
            _report(
                self._progress_cb,
                pct,
                f"3D depletion eval {idx + 1}/{self._total_evals}{day_lbl} @ C_B = {cb_used:.0f} ppm{b10_msg}...",
            )
        else:
            if not is_midpoint:
                self.boron_history.append(round(float(cb_used), 1))
            b10_msg = f" | Bank10={used_b10:.1f}%" if self._auto_bank10_ao else ""
            _report(
                self._progress_cb,
                pct,
                f"3D full-core depletion transport eval {idx + 1}/{self._total_evals}{day_lbl}{b10_msg}...",
            )

        if ctrl_active:
            self._apply_th_and_bank10_in_lib(cb_used)

        out = super().__call__(vec, source_rate, **kwargs)
        self._eval_idx += 1
        pct_done = 8.0 + 80.0 * (self._eval_idx / self._total_evals)
        b_tag = f" @ {cb_used:.0f} ppm" if self._boron_mode == "critical_letdown" else ""
        k_tag = ""
        try:
            k_obj = getattr(out, "k", None)
            if k_obj is not None:
                k_tag = f" -> k={float(k_obj.nominal_value):.5f} +/- {float(k_obj.std_dev):.5f}"
        except Exception:
            pass
        _report(
            self._progress_cb,
            pct_done,
            f"Completed 3D depletion eval {self._eval_idx}/{self._total_evals}{day_lbl}{b_tag}{k_tag}",
        )
        if ctrl_active:
            if not is_midpoint:
                self.bank10_history.append(used_b10)
                if self._dynamic_fuel_temp or self._dynamic_mod_density:
                    self.th_history.append({
                        "t_fuel_z": used_tf,
                        "t_mod_z": used_tm,
                        "rho_mod_z": used_rho,
                        "bank10_ins_pct": used_b10 if self._auto_bank10_ao else None,
                    })
            if source_rate > 0.0:
                _, p_4, main_ao = self._read_axial_power_4slab()
                cparts = [f"AO={main_ao:+.2f}%", f"P4={[round(float(x), 2) for x in p_4]}"]
                if self._auto_bank10_ao:
                    cparts.append(f"Bank10={used_b10:.1f}%")
                if self._dynamic_fuel_temp:
                    cparts.append(f"Tf(z)={[int(round(x)) for x in used_tf]} K")
                if self._dynamic_mod_density:
                    cparts.append(
                        f"Tm(z)={[round(float(x), 1) for x in used_tm]} K | "
                        f"rho={[round(float(x), 3) for x in used_rho]} g/cm3"
                    )
                _report(self._progress_cb, pct_done, f"Active state{day_lbl}: " + " | ".join(cparts))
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

    crossing = None
    for i in range(n - 1):
        y0, y1 = ys[i], ys[i + 1]
        if y0 >= target > y1:
            frac = (y0 - target) / (y0 - y1)
            crossing = xs[i] + frac * (xs[i + 1] - xs[i])
    if crossing is not None:
        return float(crossing)

    if ys[-1] >= target:
        slope = (ys[-1] - ys[-2]) / max(1e-9, xs[-1] - xs[-2])
        if slope < -1e-7:
            x_ext = xs[-1] + (target - ys[-1]) / slope
            if x_ext > xs[-1]:
                return float(min(x_ext, 3000.0))
        return None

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


def _evaluate_fullcore_depletion_safety(
    boc_k: float,
    eoc_k: float,
    xe_drop_pcm: float,
    max_kq_cycle: float,
    max_burnup_gwd_tu: float,
    critical_days_efpd: Optional[float],
    cycle_days: float,
    has_gd: bool,
    gd157_vals: Optional[list[float]],
    gd157_depleted_day: Optional[float],
    boc_leakage_pct: float,
    eoc_leakage_pct: float,
    boron_mode: str = "fixed",
    boc_boron_ppm: Optional[float] = None,
    eoc_boron_ppm: Optional[float] = None,
    xe_boron_drop_ppm: Optional[float] = None,
    max_kq_std: Optional[float] = None,
) -> list[dict]:
    """Evaluate cycle-level VVER-1200 3D full-core depletion engineering metrics."""
    checks = []
    is_letdown = boron_mode == "critical_letdown"

    # 1. BOC Core Criticality (or BOC Critical Boron in letdown mode)
    if is_letdown and boc_boron_ppm is not None:
        if 400.0 <= boc_boron_ppm <= 1600.0:
            st_boc = "OK"
        elif (0.0 < boc_boron_ppm < 400.0) or (1600.0 < boc_boron_ppm <= 2200.0):
            st_boc = "WARNING"
        else:
            st_boc = "EXCEEDED"
        checks.append({
            "id": "boc_k_eff",
            "name": "BOC Critical Boron (Day 0)",
            "value": round(boc_boron_ppm, 1),
            "display": f"{boc_boron_ppm:.0f} ppm (k={boc_k:.4f})",
            "limit": "VVER-1200 ref: 400 - 1600 ppm (typical 800-1400)",
            "status": st_boc,
            "note": "Initial critical soluble boron holding k_eff = 1.000 before Xe-135 buildup",
        })
    else:
        if 1.03 <= boc_k <= 1.15:
            st_boc = "OK"
        elif (1.00 <= boc_k < 1.03) or (1.15 < boc_k <= 1.22):
            st_boc = "WARNING"
        else:
            st_boc = "EXCEEDED"
        checks.append({
            "id": "boc_k_eff",
            "name": "BOC Core Criticality (Day 0)",
            "value": round(boc_k, 5),
            "display": f"{boc_k:.5f}",
            "limit": "1.03 - 1.15 fixed-B BOC (real HFP: 1.000 w/ boron letdown)",
            "status": st_boc,
            "note": "Fresh-core Day-0 k_eff before Xe-135 under fixed soluble boron; real VVER-1200 holds 1.000 via boron letdown",
        })

    # 2. Equilibrium Xe-135 Reactivity Worth (measured in ppm drop in letdown mode, pcm in fixed mode)
    if is_letdown and xe_boron_drop_ppm is not None:
        if -750.0 <= xe_boron_drop_ppm <= -250.0:
            st_xe = "OK"
        elif -1000.0 <= xe_boron_drop_ppm <= -150.0:
            st_xe = "WARNING"
        else:
            st_xe = "EXCEEDED"
        checks.append({
            "id": "xe_eq_drop",
            "name": "Xe-135 Equil. Drop (0 -> 3 d)",
            "value": round(xe_boron_drop_ppm, 1),
            "display": f"{xe_boron_drop_ppm:+.0f} ppm",
            "limit": "VVER-1200 ref: -250 to -750 ppm (Day 0 -> Day 3)",
            "status": st_xe,
            "note": "Critical boron reduction required to compensate Day-3 equilibrium Xe-135 poisoning",
        })
    else:
        if -3600.0 <= xe_drop_pcm <= -2000.0:
            st_xe = "OK"
        elif -4500.0 <= xe_drop_pcm <= -1200.0:
            st_xe = "WARNING"
        else:
            st_xe = "EXCEEDED"
        checks.append({
            "id": "xe_eq_drop",
            "name": "Xe-135 Equil. Drop (0 -> 3 d)",
            "value": round(xe_drop_pcm, 1),
            "display": f"{xe_drop_pcm:+.0f} pcm",
            "limit": "VVER-1200 ref: -2000 to -3600 pcm (warn -4500..-1200)",
            "status": st_xe,
            "note": "Prompt fission-product poisoning drop from clean BOC to Day-3 xenon equilibrium",
        })

    # 3. Peak Radial Assembly Peaking Across Cycle
    st_kq = "OK" if max_kq_cycle <= 1.35 else ("WARNING" if max_kq_cycle <= 1.50 else "EXCEEDED")
    kq_cyc_disp = (
        f"{max_kq_cycle:.3f} +/- {max_kq_std:.3f}"
        if (max_kq_std is not None and max_kq_std > 0)
        else f"{max_kq_cycle:.3f}"
    )
    checks.append({
        "id": "kq_cycle_max",
        "name": "Cycle Peak Assembly Peaking (K_q)",
        "value": round(max_kq_cycle, 3),
        "std": round(max_kq_std, 3) if max_kq_std is not None else None,
        "display": kq_cyc_disp,
        "limit": "VVER-1200 limit: <= 1.35 (hard <= 1.50)",
        "status": st_kq,
        "note": "Maximum hottest-to-average assembly power ratio across all 163 assemblies over the cycle",
    })

    # 4. EOC Criticality & Critical Cycle Length
    if is_letdown and eoc_boron_ppm is not None:
        if eoc_k >= 0.995:
            st_eoc = "OK"
        elif eoc_k >= 0.985:
            st_eoc = "WARNING"
        else:
            st_eoc = "EXCEEDED"
        crit_tag = f"0-ppm @ {critical_days_efpd:.0f} EFPD" if critical_days_efpd is not None else f"{cycle_days:.0f} EFPD"
        disp_eoc = f"C_B={eoc_boron_ppm:.0f} ppm · k={eoc_k:.4f} ({crit_tag})"
        lim_eoc = "Target: critical (k >= 0.995, C_B >= 0 ppm) through EOC"
    else:
        if 1.000 <= eoc_k <= 1.030:
            st_eoc = "OK"
        elif (0.985 <= eoc_k < 1.000) or (1.030 < eoc_k <= 1.060):
            st_eoc = "WARNING"
        else:
            st_eoc = "EXCEEDED"
        if critical_days_efpd is not None and critical_days_efpd > 0.0:
            disp_eoc = f"k={eoc_k:.4f} (crit ~ {critical_days_efpd:.0f} EFPD)"
        else:
            disp_eoc = f"k={eoc_k:.4f} at {cycle_days:.0f} EFPD ({max_burnup_gwd_tu:.2f} GWd/tU)"
        lim_eoc = "Target EOC k_eff: 1.000 - 1.030 (subcritical < 1.000)"
    checks.append({
        "id": "eoc_reactivity",
        "name": "EOC Boron & Natural Cycle" if is_letdown else "EOC k_eff & Critical Cycle",
        "value": round(eoc_k, 5),
        "display": disp_eoc,
        "limit": lim_eoc,
        "status": st_eoc,
        "note": "End-of-cycle criticality and cycle lifetime; k < 1.000 means core extinguished before cycle end",
    })

    # 5. Zone-3 Gd-157 Burnout
    if has_gd and gd157_vals and gd157_vals[0] > 0.0:
        res_pct = (gd157_vals[-1] / gd157_vals[0]) * 100.0
        st_gd = "OK" if res_pct <= 20.0 else ("WARNING" if res_pct <= 50.0 else "EXCEEDED")
        dep_str = f"Day {gd157_depleted_day:.0f}" if gd157_depleted_day is not None else f">{cycle_days:.0f} d"
        checks.append({
            "id": "gd157_burnout",
            "name": "Zone-3 Gd-157 Burnout",
            "value": round(res_pct, 2),
            "display": f"{res_pct:.1f}% left (90% @ {dep_str})",
            "limit": "Target: <= 20% residual at EOC (warn <= 50%)",
            "status": st_gd,
            "note": "Tracks Gd-157 burnable absorber depletion inside outer Zone-3 UO2-Gd2O3 pins",
        })
    else:
        checks.append({
            "id": "gd157_burnout",
            "name": "Zone-3 Gd-157 Burnout",
            "value": 0.0,
            "display": "No Gd2O3 loaded",
            "limit": "Optional (typically 6-12 Gd pins in outer zone)",
            "status": "INFO",
            "note": "Core operated without integral Gd2O3 burnable absorber pins",
        })

    # 6. Whole-Core Neutron Leakage (BOC -> EOC)
    min_leak = min(boc_leakage_pct, eoc_leakage_pct)
    max_leak = max(boc_leakage_pct, eoc_leakage_pct)
    if 1.5 <= min_leak and max_leak <= 6.0:
        st_leak = "OK"
    elif 1.0 <= min_leak and max_leak <= 8.0:
        st_leak = "WARNING"
    else:
        st_leak = "EXCEEDED"
    checks.append({
        "id": "core_leakage",
        "name": "BOC -> EOC Core Leakage",
        "value": round(eoc_leakage_pct, 2),
        "display": f"{boc_leakage_pct:.2f}% -> {eoc_leakage_pct:.2f}%",
        "limit": "VVER-1200 ref: 2.5% - 4.5% (OK 1.5% - 6.0%)",
        "status": st_leak,
        "note": "Total neutrons leaving the 163 fuel assemblies into steel baffle, reflectors, and vacuum BC",
    })

    return checks


def run_fullcore_depletion(params: dict, work_dir: str, progress_cb=None) -> dict:
    """
    Execute a real 3D 163-assembly VVER-1200 coupled transport-depletion simulation
    using `openmc.deplete.CoupledOperator` + `PredictorIntegrator` at `core_power_mw`
    (default 3200.0 MW_th) and return the SPEC.md Section 6A-compliant dictionary.
    """
    t0 = time.perf_counter()
    ensure_cross_sections_env()
    abs_work_dir = os.path.abspath(work_dir)
    os.makedirs(abs_work_dir, exist_ok=True)
    _clean_stale_h5(abs_work_dir)

    # ------------------------------------------------------------------
    # 1. Parse and Validate Parameters (Full-Core + Depletion)
    # ------------------------------------------------------------------
    p_in = params or {}
    cfg = _parse_common_core_params(p_in)

    cycle_days = max(30.0, min(900.0, float(p_in.get("cycle_days", 360.0))))
    n_steps = max(3, min(10, int(p_in.get("n_steps", 6))))
    core_power_mw = max(1.0, float(p_in.get("core_power_mw", CORE_POWER_MW)))
    integrator_mode = str(p_in.get("integrator", "predictor")).strip().lower()
    if integrator_mode not in ("predictor", "cecm"):
        integrator_mode = "predictor"

    if cfg["quality"] == "ultra":
        batches, inactive, particles = 220, 80, 12000
    elif cfg["quality"] == "high":
        batches, inactive, particles = 150, 50, 8000
    else:
        batches, inactive, particles = 60, 20, 4000

    # Optional explicit overrides for automated tests
    if "batches" in p_in:
        batches = int(p_in["batches"])
    if "inactive" in p_in:
        inactive = int(p_in["inactive"])
    if "particles" in p_in:
        particles = int(p_in["particles"])

    chain_file = _select_chain_file(cfg["quality"])

    resolved_params = dict(cfg)
    resolved_params.update({
        "cycle_days": cycle_days,
        "n_steps": n_steps,
        "core_power_mw": round(core_power_mw, 2),
        "integrator": integrator_mode,
    })

    # ------------------------------------------------------------------
    # 2. Build Exact 3D 163-Assembly Model with Exact Fuel Volumes
    # ------------------------------------------------------------------
    _report(
        progress_cb,
        3.0,
        "Building 3D 163-assembly VVER-1200 depletion model and exact fuel volumes...",
    )
    built = _build_fullcore_model(
        cfg=cfg,
        batches=batches,
        inactive=inactive,
        particles=particles,
        verbosity=4,
    )

    model: openmc.Model = built["model"]
    core_layout = built["core_layout"]
    instance_to_assy_id = built["instance_to_assy_id"]
    depletable_fuels: list[openmc.Material] = built["depletable_fuels"]
    zone_fuel_map: dict[str, list[openmc.Material]] = built["zone_fuel_map"]
    gd_ring_mats: list[openmc.Material] = built["gd_ring_mats"]
    water_mat_specs = built["water_mat_specs"]
    mat_groups = built["mat_groups"]
    has_gd: bool = built["has_gd"]
    hm_tonnes: float = built["hm_tonnes"]
    is_shutdown_check: bool = built["is_shutdown_check"]
    is_sector_60: bool = built["is_sector_60"]
    effective_symmetry: str = built["effective_symmetry"]
    boron_mode: str = cfg.get("boron_mode", "fixed")
    dynamic_fuel_temp: bool = bool(cfg.get("dynamic_fuel_temp", False))
    dynamic_mod_density: bool = bool(cfg.get("dynamic_mod_density", False))
    auto_bank10_ao: bool = bool(cfg.get("auto_bank10_ao", False))

    timesteps_days = _build_timesteps_days(
        cycle_days, n_steps, has_gd=has_gd, is_cecm=(integrator_mode == "cecm")
    )
    planned_days = [0.0]
    for dt in timesteps_days:
        planned_days.append(planned_days[-1] + dt)

    power_watts = (core_power_mw * 1e6) / 6.0 if is_sector_60 else (core_power_mw * 1e6)

    stages_per_step = 2 if integrator_mode == "cecm" else 1
    total_evals = stages_per_step * n_steps + 1
    sym_lbl = "60-deg 1/6 sector" if is_sector_60 else "360-deg full core"
    int_lbl = "CE/CM" if integrator_mode == "cecm" else "Predictor"
    th_tags = []
    if dynamic_fuel_temp:
        th_tags.append("inStep_Tfuel")
    if dynamic_mod_density:
        th_tags.append("inStep_Tmod/rho")
    if auto_bank10_ao:
        th_tags.append("autoBank10")
    th_lbl = (", " + "+".join(th_tags)) if th_tags else ""
    _report(
        progress_cb,
        6.0,
        f"Initializing 3D openmc.deplete ({os.path.basename(chain_file)}, {sym_lbl}, {int_lbl}, "
        f"{n_steps} steps over {cycle_days:.0f} EFPD, {hm_tonnes:.2f} tU, boron={boron_mode}{th_lbl})...",
    )

    # ------------------------------------------------------------------
    # 3. Execute Coupled 3D Transport-Depletion Integration
    # ------------------------------------------------------------------
    orig_cwd = os.getcwd()
    try:
        os.chdir(abs_work_dir)
        op_kwargs: dict = {
            "chain_file": chain_file,
            "normalization_mode": "fission-q",
            "total_evals": total_evals,
            "step_days": planned_days,
            "stages_per_step": stages_per_step,
            "progress_cb": progress_cb,
            "boron_mode": boron_mode,
            "initial_boron_ppm": cfg["boron_ppm"],
            "water_mat_specs": water_mat_specs,
            "dynamic_fuel_temp": dynamic_fuel_temp,
            "dynamic_mod_density": dynamic_mod_density,
            "auto_bank10_ao": auto_bank10_ao,
            "th_cell_map": built.get("th_cell_map"),
            "axial_tally_id": built.get("axial_tally_id"),
            "bank10_mv_cell_ids": built.get("bank10_mv_cell_ids"),
            "init_bank10_ins_pct": built.get("init_bank10_ins_pct", 0.0),
            "t_fuel_nom_k": cfg["t_fuel_k"],
            "t_mod_nom_k": cfg["t_mod_k"],
            "void_pct": cfg["void_pct"],
            "core_power_mw": core_power_mw,
            # Use SHEM-361 multigroup flux collapse + direct continuous-energy tallying
            # on all primary actinides and poisons (U235/238, Pu239/240/241, Xe135, Sm149,
            # Gd155/157) in BOTH fast and high quality modes so high quality scales cleanly
            # with Monte Carlo particle statistics (~4-5 min) rather than 15x direct-tally overhead.
            "reaction_rate_mode": "flux",
            "reaction_rate_opts": {
                "energies": openmc.mgxs.GROUP_STRUCTURES["SHEM-361"],
                "reactions": ["fission", "(n,gamma)"],
                "nuclides": list(DIRECT_TALLY_NUCLIDES),
            },
        }

        operator = _FullCoreProgressCoupledOperator(model, **op_kwargs)
        integrator_cls = (
            openmc.deplete.CECMIntegrator
            if integrator_mode == "cecm"
            else openmc.deplete.PredictorIntegrator
        )
        integrator = integrator_cls(
            operator=operator,
            timesteps=timesteps_days,
            power=power_watts,
            timestep_units="d",
        )
        integrator.integrate()
    finally:
        os.chdir(orig_cwd)

    # ------------------------------------------------------------------
    # 4. Extract Depletion Inventories & Per-Step 3D StatePoint Snapshots
    # ------------------------------------------------------------------
    _report(progress_cb, 91.0, "Reading depletion_results.h5 and per-step 3D StatePoint tallies...")
    results_path = os.path.join(abs_work_dir, "depletion_results.h5")
    results = openmc.deplete.Results(results_path)

    times_d, k_arr = results.get_keff(time_units="d")
    n_pts = len(times_d)
    assert n_pts == n_steps + 1, f"Expected {n_steps + 1} depletion points, got {n_pts}"

    boron_ppm_series = list(operator.boron_history[:n_pts])
    while len(boron_ppm_series) < n_pts:
        boron_ppm_series.append(boron_ppm_series[-1] if boron_ppm_series else round(float(cfg["boron_ppm"]), 1))

    days_list = [round(float(d), 3) for d in times_d]
    raw_days = [float(d) for d in times_d]
    burnup_list = [
        round((core_power_mw * 1e-3 * float(d)) / hm_tonnes, 4) for d in times_d
    ]

    # Per-step 3D snapshots from openmc_simulation_n{step}.h5
    step_snapshots: list[dict] = []
    k_eff_list: list[float] = []
    k_std_list: list[float] = []
    rho_pcm_list: list[float] = []
    leakage_list: list[float] = []
    kq_max_list: list[float] = []
    qptr_list: list[float] = []
    ao_list: list[float] = []
    th_fast_list: list[float] = []
    fission_share_series: dict[str, list[float]] = {
        "u235_pct": [],
        "pu239_pct": [],
        "pu241_pct": [],
        "u238_pct": [],
        "conversion_ratio": [],
    }
    raw_k: list[float] = []

    for step_idx in range(n_pts):
        sp_step_path = os.path.join(abs_work_dir, f"openmc_simulation_n{step_idx}.h5")
        m = _extract_statepoint_metrics(
            sp_path=sp_step_path,
            core_layout=core_layout,
            instance_to_assy_id=instance_to_assy_id,
            is_shutdown_check=is_shutdown_check,
            mat_groups=mat_groups,
            is_sector_60=is_sector_60,
        )
        k_val = m["k_eff"]
        k_sd = m["k_std"]
        rho_val = m["rho_pcm"]
        rho_sd = m["rho_std_pcm"]

        raw_k.append(k_val)
        k_eff_list.append(round(k_val, 5))
        k_std_list.append(round(k_sd, 5))
        rho_pcm_list.append(round(rho_val, 1))
        leakage_list.append(round(m["leakage_pct"], 3))
        kq_max_list.append(round(m["kq_max"], 4))
        qptr_list.append(round(m["qptr"], 4))
        ao_list.append(round(m["axial_offset_pct"], 2))

        spec = m.get("spectrum") or {}
        th_fast_list.append(round(float(spec.get("thermal_to_fast_ratio", 0.0)), 4))

        fs = m.get("fission_share") or {}
        fission_share_series["u235_pct"].append(round(float(fs.get("u235_pct", 0.0)), 2))
        fission_share_series["pu239_pct"].append(round(float(fs.get("pu239_pct", 0.0)), 2))
        fission_share_series["pu241_pct"].append(round(float(fs.get("pu241_pct", 0.0)), 2))
        fission_share_series["u238_pct"].append(round(float(fs.get("u238_pct", 0.0)), 2))
        fission_share_series["conversion_ratio"].append(round(float(fs.get("conversion_ratio", 0.0)), 4))

        step_snap = {
            "step_idx": int(step_idx),
            "day": days_list[step_idx],
            "burnup_gwd_tu": burnup_list[step_idx],
            "boron_ppm": boron_ppm_series[step_idx],
            "k_eff": round(k_val, 5),
            "k_std": round(k_sd, 5),
            "rho_pcm": round(rho_val, 1),
            "rho_std_pcm": round(rho_sd, 1),
            "leakage_pct": round(m["leakage_pct"], 3),
            "kq_max": round(m["kq_max"], 4),
            "kq_std": round(m["kq_std"], 4),
            "fq_core_3d": round(m["fq_core_3d"], 4),
            "fq_core_std": round(m["fq_core_std"], 4),
            "qptr": round(m["qptr"], 4),
            "qptr_std": round(m["qptr_std"], 4),
            "quadrant_powers": m["quadrant_powers"],
            "axial_offset_pct": round(m["axial_offset_pct"], 2),
            "ao_std_pct": round(m["ao_std_pct"], 2),
            "axial_power": m["axial_power"],
            "axial_power_std": m["axial_power_std"],
            "assemblies": m["assemblies"],
            "neutron_balance": m["neutron_balance"],
            "fission_share": m["fission_share"],
            "spectrum": m["spectrum"],
            "safety_checks": m["safety_checks"],
        }
        if step_idx < len(operator.th_history):
            step_snap["th_state"] = operator.th_history[step_idx]
        if auto_bank10_ao and step_idx < len(operator.bank10_history):
            b10_ins = round(float(operator.bank10_history[step_idx]), 1)
            step_snap["bank10_insertion_pct"] = b10_ins
            for a_item in step_snap["assemblies"]:
                if a_item.get("bank_id") == 10:
                    a_item["rodded"] = bool(b10_ins > 0.05)
                    a_item["insertion_pct"] = b10_ins if a_item["rodded"] else 0.0
        step_snapshots.append(step_snap)

    # ------------------------------------------------------------------
    # 5. Extract Nuclide Atom Densities (atoms/barn-cm): Core Average & By Zone
    #    (Volume-averaging the 5 radial onion-skin Gd rings for Zone 3 Outer Gd)
    # ------------------------------------------------------------------
    _report(progress_cb, 96.0, "Computing core-averaged and zone-resolved nuclide inventories...")
    v_fuel_total = sum(float(m.volume) for m in depletable_fuels)
    avail_nucs = set(results[0].index_nuc.keys())

    zone_raw_dens: dict[str, dict[str, np.ndarray]] = {}
    zone_volumes: dict[str, float] = {}
    for z_label, mats_list in zone_fuel_map.items():
        v_zone = sum(float(m.volume) for m in mats_list)
        zone_volumes[z_label] = v_zone
        z_dict: dict[str, np.ndarray] = {}
        for nuc in TRACKED_NUCLIDES:
            if nuc not in avail_nucs or v_zone <= 0.0:
                z_dict[nuc] = np.zeros(n_pts, dtype=float)
            else:
                z_avg = np.zeros(n_pts, dtype=float)
                for m in mats_list:
                    _, dens = results.get_atoms(
                        str(m.id), nuc, nuc_units="atom/b-cm", time_units="d"
                    )
                    z_avg += np.asarray(dens, dtype=float) * (float(m.volume) / v_zone)
                z_dict[nuc] = z_avg
        zone_raw_dens[z_label] = z_dict

    # Also extract radial onion-skin Gd-157 ring profiles (Ring 1 center -> Ring 5 rim)
    gd157_ring_profiles: dict[str, list[float]] = {}
    if gd_ring_mats and "Gd157" in avail_nucs:
        for r_idx, gm in enumerate(gd_ring_mats):
            _, dens = results.get_atoms(
                str(gm.id), "Gd157", nuc_units="atom/b-cm", time_units="d"
            )
            gd157_ring_profiles[f"Ring {r_idx + 1}"] = [float(f"{float(v):.6e}") for v in dens]

    nuclides_core: dict[str, list[float]] = {}
    for nuc in TRACKED_NUCLIDES:
        avg_dens = np.zeros(n_pts, dtype=float)
        for z_label in zone_fuel_map:
            avg_dens += zone_raw_dens[z_label][nuc] * (zone_volumes[z_label] / v_fuel_total)
        nuclides_core[nuc] = [float(f"{float(v):.6e}") for v in avg_dens]

    nuclides_by_zone: dict[str, dict[str, list[float]]] = {
        "Core Average": {nuc: list(vals) for nuc, vals in nuclides_core.items()}
    }
    for z_label in zone_fuel_map:
        nuclides_by_zone[z_label] = {
            nuc: [float(f"{float(v):.6e}") for v in zone_raw_dens[z_label][nuc]]
            for nuc in TRACKED_NUCLIDES
        }

    # ------------------------------------------------------------------
    # 6. Cycle Summary & Cycle-Level Engineering Safety Checks
    # ------------------------------------------------------------------
    boc_k = raw_k[0]
    eoc_k = raw_k[-1]
    xe_eq_drop_pcm = round(rho_pcm_list[1] - rho_pcm_list[0], 1)
    boc_boron_ppm = boron_ppm_series[0]
    eoc_boron_ppm = boron_ppm_series[-1]
    xe_boron_drop_ppm = round(boron_ppm_series[1] - boron_ppm_series[0], 1) if n_pts >= 2 else 0.0

    if boron_mode == "critical_letdown":
        # Natural cycle end is where critical boron reaches 0 ppm (after Day 3 Xe equilibrium)
        crit_days = _interpolate_crossing_down(raw_days[1:], boron_ppm_series[1:], target=0.5)
    else:
        crit_days = _interpolate_crossing_down(raw_days[1:], raw_k[1:], target=1.0)

    if crit_days is not None:
        crit_days_out = round(crit_days, 1)
        crit_bu_out = round((core_power_mw * 1e-3 * crit_days) / hm_tonnes, 2)
    else:
        crit_days_out = None
        crit_bu_out = None

    gd_zone_vals = (
        nuclides_by_zone["Zone 3 (Outer Gd)"]["Gd157"]
        if has_gd and "Zone 3 (Outer Gd)" in nuclides_by_zone
        else None
    )
    gd157_dep_day = (
        _interpolate_gd157_depleted_day(raw_days, gd_zone_vals)
        if gd_zone_vals is not None
        else None
    )
    gd157_dep_out = round(gd157_dep_day, 1) if gd157_dep_day is not None else None

    cycle_summary = {
        "boron_mode": boron_mode,
        "boc_k": round(boc_k, 5),
        "boc_boron_ppm": boc_boron_ppm,
        "eoc_boron_ppm": eoc_boron_ppm,
        "xe_eq_drop_pcm": xe_eq_drop_pcm,
        "xe_boron_drop_ppm": xe_boron_drop_ppm,
        "eoc_k": round(eoc_k, 5),
        "critical_days_efpd": crit_days_out,
        "critical_burnup_gwd_tu": crit_bu_out,
        "gd157_depleted_day": gd157_dep_out,
        "boc_leakage_pct": leakage_list[0],
        "eoc_leakage_pct": leakage_list[-1],
        "max_qptr_cycle": round(max(qptr_list), 4),
        "hm_tonnes_u": round(hm_tonnes, 3),
        "n_gd_rings": len(gd_ring_mats) if has_gd else 0,
    }

    peak_kq_idx = int(np.argmax(kq_max_list)) if kq_max_list else 0
    peak_kq_std = step_snapshots[peak_kq_idx].get("kq_std") if step_snapshots else None

    safety_checks = _evaluate_fullcore_depletion_safety(
        boc_k=boc_k,
        eoc_k=eoc_k,
        xe_drop_pcm=xe_eq_drop_pcm,
        max_kq_cycle=max(kq_max_list),
        max_burnup_gwd_tu=burnup_list[-1],
        critical_days_efpd=crit_days_out,
        cycle_days=cycle_days,
        has_gd=has_gd,
        gd157_vals=gd_zone_vals,
        gd157_depleted_day=gd157_dep_out,
        boc_leakage_pct=leakage_list[0],
        eoc_leakage_pct=leakage_list[-1],
        boron_mode=boron_mode,
        boc_boron_ppm=boc_boron_ppm,
        eoc_boron_ppm=eoc_boron_ppm,
        xe_boron_drop_ppm=xe_boron_drop_ppm,
        max_kq_std=peak_kq_std,
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    _report(
        progress_cb,
        100.0,
        f"3D full-core depletion complete in {elapsed_s:.1f}s "
        f"(BOC k={boc_k:.4f}, EOC k={eoc_k:.4f}, {hm_tonnes:.2f} tU).",
    )

    return {
        "kind": "fullcore_depletion",
        "params": resolved_params,
        "effective_symmetry": effective_symmetry,
        "integrator": integrator_mode,
        "boron_mode": boron_mode,
        "dynamic_fuel_temp": dynamic_fuel_temp,
        "dynamic_mod_density": dynamic_mod_density,
        "auto_bank10_ao": auto_bank10_ao,
        "th_history": list(operator.th_history) if (dynamic_fuel_temp or dynamic_mod_density) else None,
        "bank10_insertion_series": list(operator.bank10_history) if auto_bank10_ao else None,
        "days": days_list,
        "burnup_gwd_tu": burnup_list,
        "boron_ppm_series": boron_ppm_series,
        "k_eff": k_eff_list,
        "k_std": k_std_list,
        "rho_pcm": rho_pcm_list,
        "leakage_pct": leakage_list,
        "kq_max": kq_max_list,
        "qptr_series": qptr_list,
        "axial_offset_pct": ao_list,
        "thermal_to_fast_series": th_fast_list,
        "fission_share_series": fission_share_series,
        "nuclide_units": "atoms/barn-cm",
        "nuclides_core": nuclides_core,
        "nuclides_by_zone": nuclides_by_zone,
        "gd157_ring_profiles": gd157_ring_profiles,
        "cycle_summary": cycle_summary,
        "n_axial": N_AXIAL_SLICES,
        "z_edges": [round(float(z), 3) for z in built["z_edges"]],
        "z_centers": [round(float(z), 3) for z in built["z_centers"]],
        "baffle_inner_r_cm": round(built["baffle_inner_r_cm"], 2),
        "baffle_outer_r_cm": round(built["baffle_outer_r_cm"], 2),
        "reflector_outer_r_cm": round(built["reflector_outer_r_cm"], 2),
        "step_snapshots": step_snapshots,
        "safety_checks": safety_checks,
        "elapsed_s": elapsed_s,
    }
