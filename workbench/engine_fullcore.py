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
    TOTAL_HALF_H,
    ensure_cross_sections_env,
    evaluate_fullcore_safety,
    get_assembly_layout,
    make_borated_water,
    make_structural_materials,
    make_uo2_fuel,
)

# Outermost vertex radius of the 163-assembly hex envelope is 167.433 cm;
# 168.0 cm cleanly circumscribes all 163 assemblies without clipping any pin.
BAFFLE_INNER_ENVELOPE_R_CM = 168.0
RADIAL_REFLECTOR_THICKNESS_CM = 25.0
N_CORE_RINGS = 8  # Rings 0..7 -> 169 positions minus 6 Ring-7 corners = 163 assemblies
N_AXIAL_SLICES = 12
N_AXIAL_TH_SLABS = 4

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
    Assign a balanced VVER-1200 3-zone out-in staggered checkerboard loading
    for active core position (ring=r, idx=k):
      Zone 1 (low enrichment,  default 1.6 wt%): 54 assemblies (staggered inner checkerboard)
      Zone 2 (mid enrichment,  default 2.4 wt%): 67 assemblies (staggered mid/outer checkerboard)
      Zone 3 (high enrichment, default 3.6 wt% + Gd): 42 baffle-facing boundary assemblies
        (all 36 Ring-7 positions + the 6 Ring-6 corners touching the stepped baffle)

    Corner-ray enrichment is staggered across rings to avoid radial hot spokes
    while gently increasing mean enrichment toward the baffle perimeter to flatten K_q.
    """
    if r == 7:
        return 3  # All 36 Ring-7 assemblies facing the stepped steel baffle
    if r == 6:
        # 6 baffle-facing corners -> Zone 3; 6 edge midpoints -> Zone 1; 24 -> Zone 2
        if k % 6 == 0:
            return 3
        return 1 if (k % 6 == 3) else 2
    if r == 5:
        # 15 Zone 1 + 15 Zone 2 alternating checkerboard -> avg 2.00 wt%
        return 1 if (k % 2 == 0) else 2
    if r == 4:
        # 12 Zone 1 (corners + mids) + 12 Zone 2 -> avg 2.00 wt%
        return 1 if (k % 2 == 0) else 2
    if r == 3:
        # 12 Zone 1 + 6 Zone 2 (corners, staggered between R2-Z1 & R4-Z1 corners)
        return 2 if (k % 3 == 0) else 1
    if r == 2:
        # 6 Zone 1 (corners) + 6 Zone 2 (mids) -> avg 2.00 wt%
        return 1 if (k % 2 == 0) else 2
    if r == 1:
        # 3 Zone 1 + 3 Zone 2 alternating around center
        return 1 if (k % 2 == 0) else 2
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
    gd_mat: Optional[openmc.Material],
    water_mat: openmc.Material,
    struct_mats: dict,
    surfaces: dict,
    gt_mode: str,
    z_tip_plane: Optional[openmc.ZPlane] = None,
) -> openmc.HexLattice:
    """
    Build a 331-position VVER-1200 pin HexLattice (orientation='x', pitch=1.275 cm)
    for one axial slab of a given assembly type.

    gt_mode: 'water' | 'full_rod' | 'partial_rod'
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

    # Gd2O3 fuel pin universe (if needed)
    if gd_mat is not None:
        u_gd = openmc.Universe(
            name=f"{name}_gd",
            cells=[
                openmc.Cell(fill=gd_mat, region=-c_fo),
                openmc.Cell(fill=gap, region=+c_fo & -c_ci),
                openmc.Cell(fill=clad, region=+c_ci & -c_co),
                openmc.Cell(fill=water_mat, region=+c_co),
            ],
        )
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
    gd_mat: Optional[openmc.Material],
    water_slabs: list[openmc.Material],
    slab_z_edges: np.ndarray,
    slab_z_planes: list[openmc.ZPlane],
    struct_mats: dict,
    surfaces: dict,
    rodded: bool,
    insertion_pct: float,
    z_tip_plane: Optional[openmc.ZPlane],
) -> tuple[openmc.Universe, openmc.Cell]:
    """
    Build a reusable assembly universe wrapped in a single parent Cell (`c_wrap`)
    so CellInstanceFilter cleanly tallies every one of the 163 assembly instances.
    """
    z_tip = HALF_H - (insertion_pct / 100.0) * ACTIVE_H if rodded else (HALF_H + 10.0)
    n_slabs = len(water_slabs)

    if n_slabs == 1:
        if (not rodded) or insertion_pct <= 1e-4:
            gt_mode = "water"
        elif insertion_pct >= 99.999:
            gt_mode = "full_rod"
        else:
            gt_mode = "partial_rod"
        pin_lat = _build_pin_lattice(
            name=f"plat_{type_key}",
            pin_layout=pin_layout,
            fuel_mat=fuel_mat,
            gd_mat=gd_mat,
            water_mat=water_slabs[0],
            struct_mats=struct_mats,
            surfaces=surfaces,
            gt_mode=gt_mode,
            z_tip_plane=z_tip_plane if gt_mode == "partial_rod" else None,
        )
        c_wrap = openmc.Cell(name=f"assy_wrap_{type_key}", fill=pin_lat)
        u_assy = openmc.Universe(name=f"u_assy_{type_key}", cells=[c_wrap])
        return u_assy, c_wrap

    # Multiple axial water density slabs inside a single wrapper cell
    slab_cells = []
    for s in range(n_slabs):
        z_lo = float(slab_z_edges[s])
        z_hi = float(slab_z_edges[s + 1])

        if (not rodded) or z_tip >= (z_hi - 1e-5):
            gt_mode = "water"
        elif z_tip <= (z_lo + 1e-5):
            gt_mode = "full_rod"
        else:
            gt_mode = "partial_rod"

        pin_lat = _build_pin_lattice(
            name=f"plat_{type_key}_s{s}",
            pin_layout=pin_layout,
            fuel_mat=fuel_mat,
            gd_mat=gd_mat,
            water_mat=water_slabs[s],
            struct_mats=struct_mats,
            surfaces=surfaces,
            gt_mode=gt_mode,
            z_tip_plane=z_tip_plane if gt_mode == "partial_rod" else None,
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
    n_gd_outer = max(0, min(18, int(p_in.get("n_gd_outer", 6))))
    gd_wt_pct = max(0.0, min(10.0, float(p_in.get("gd_wt_pct", 5.0))))
    boron_ppm = max(0.0, min(2500.0, float(p_in.get("boron_ppm", 600.0))))
    t_fuel_k = max(600.0, min(1500.0, float(p_in.get("t_fuel_k", 900.0))))
    void_pct = max(0.0, min(60.0, float(p_in.get("void_pct", 0.0))))
    axial_density_profile = _parse_bool(p_in.get("axial_density_profile", True), True)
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
    if quality not in ("fast", "high"):
        quality = "fast"

    return {
        "enr_zone1_wt": enr_zone1_wt,
        "enr_zone2_wt": enr_zone2_wt,
        "enr_zone3_wt": enr_zone3_wt,
        "n_gd_outer": n_gd_outer,
        "gd_wt_pct": gd_wt_pct,
        "boron_ppm": boron_ppm,
        "t_fuel_k": t_fuel_k,
        "void_pct": void_pct,
        "axial_density_profile": axial_density_profile,
        "bank_mode": bank_mode,
        "bank_insertion_pct": bank_insertion_pct,
        "selected_clusters": selected_clusters,
        "baffle_thickness_cm": baffle_thickness_cm,
        "ref_rho_pcm": ref_rho_pcm,
        "quality": quality,
    }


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

    Used identically by both `run_fullcore_simulation` and `run_fullcore_depletion`.
    """
    openmc.reset_auto_ids()

    enr_zone1_wt = cfg["enr_zone1_wt"]
    enr_zone2_wt = cfg["enr_zone2_wt"]
    enr_zone3_wt = cfg["enr_zone3_wt"]
    n_gd_outer = cfg["n_gd_outer"]
    gd_wt_pct = cfg["gd_wt_pct"]
    boron_ppm = cfg["boron_ppm"]
    t_fuel_k = cfg["t_fuel_k"]
    void_pct = cfg["void_pct"]
    axial_density_profile = cfg["axial_density_profile"]
    bank_mode = cfg["bank_mode"]
    bank_insertion_pct = cfg["bank_insertion_pct"]
    selected_clusters = cfg["selected_clusters"]
    baffle_thickness_cm = cfg["baffle_thickness_cm"]

    core_layout = get_core_layout(
        bank_mode=bank_mode,
        bank_insertion_pct=bank_insertion_pct,
        selected_clusters=selected_clusters,
    )
    pos_lookup = {(a["ring"], a["idx"]): a for a in core_layout}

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

    fuel_z1 = make_uo2_fuel("UO2 Zone 1", enr_zone1_wt, t_fuel_k, gd2o3_wt_pct=0.0)
    fuel_z1.volume = float(n_z1_assy * N_FUEL_PINS_PER_ASSY * vol_pin_3d)
    fuel_z1.depletable = True

    fuel_z2 = make_uo2_fuel("UO2 Zone 2", enr_zone2_wt, t_fuel_k, gd2o3_wt_pct=0.0)
    fuel_z2.volume = float(n_z2_assy * N_FUEL_PINS_PER_ASSY * vol_pin_3d)
    fuel_z2.depletable = True

    fuel_z3 = make_uo2_fuel("UO2 Zone 3", enr_zone3_wt, t_fuel_k, gd2o3_wt_pct=0.0)
    fuel_z3.volume = float(n_z3_assy * (N_FUEL_PINS_PER_ASSY - n_gd_eff) * vol_pin_3d)
    fuel_z3.depletable = True

    fuel_z3_gd: Optional[openmc.Material] = None
    if has_gd:
        fuel_z3_gd = make_uo2_fuel(
            "UO2-Gd2O3 Zone 3", enr_zone3_wt, t_fuel_k, gd2o3_wt_pct=gd_wt_pct
        )
        fuel_z3_gd.volume = float(n_z3_assy * n_gd_eff * vol_pin_3d)
        fuel_z3_gd.depletable = True

    depletable_fuels: list[openmc.Material] = [fuel_z1, fuel_z2, fuel_z3]
    zone_fuel_map: dict[str, openmc.Material] = {
        "Zone 1 (Inner)": fuel_z1,
        "Zone 2 (Middle)": fuel_z2,
        "Zone 3 (Outer UO2)": fuel_z3,
    }
    if fuel_z3_gd is not None:
        depletable_fuels.append(fuel_z3_gd)
        zone_fuel_map["Zone 3 (Outer Gd)"] = fuel_z3_gd

    # Exact initial heavy-metal uranium mass in metric tonnes (tU)
    hm_core_g = 0.0
    for mat in depletable_fuels:
        for nuc in mat.get_nuclides():
            if _URANIUM_NUC_RE.match(nuc):
                hm_core_g += float(mat.get_mass(nuc))
    hm_tonnes = hm_core_g * 1e-6

    void_factor = 1.0 - (void_pct / 100.0)
    if axial_density_profile:
        # 4 axial coolant slabs evaluated at slab midpoints of the 0.73 -> 0.65 g/cm^3
        # (570 -> 602 K) linear thermal-hydraulic profile across active core height
        slab_fracs = (np.arange(N_AXIAL_TH_SLABS) + 0.5) / N_AXIAL_TH_SLABS
        slab_rhos = (0.73 + (0.65 - 0.73) * slab_fracs) * void_factor
        slab_temps = 570.0 + (602.0 - 570.0) * slab_fracs
        water_slabs = [
            make_borated_water(
                f"Core Water Slab {s}",
                boron_ppm=boron_ppm,
                rho_g_cm3=float(slab_rhos[s]),
                temperature_k=float(slab_temps[s]),
            )
            for s in range(N_AXIAL_TH_SLABS)
        ]
        water_refl_bot = make_borated_water(
            "Bottom Reflector Water",
            boron_ppm=boron_ppm,
            rho_g_cm3=float(0.73 * void_factor),
            temperature_k=570.0,
        )
        water_refl_top = make_borated_water(
            "Top Reflector Water",
            boron_ppm=boron_ppm,
            rho_g_cm3=float(0.65 * void_factor),
            temperature_k=602.0,
        )
        water_refl_rad = make_borated_water(
            "Radial Reflector Water",
            boron_ppm=boron_ppm,
            rho_g_cm3=float(RHO_MOD_NOM * void_factor),
            temperature_k=586.0,
        )
        slab_z_edges = np.linspace(-HALF_H, HALF_H, N_AXIAL_TH_SLABS + 1)
        slab_z_planes = [openmc.ZPlane(z0=float(z)) for z in slab_z_edges[1:-1]]
        for wm in water_slabs + [water_refl_bot, water_refl_top, water_refl_rad]:
            wm.depletable = False
    else:
        w_nom = make_borated_water(
            "Core Borated Water",
            boron_ppm=boron_ppm,
            rho_g_cm3=float(RHO_MOD_NOM * void_factor),
            temperature_k=600.0,
        )
        w_nom.depletable = False
        water_slabs = [w_nom]
        water_refl_bot = w_nom
        water_refl_top = w_nom
        water_refl_rad = w_nom
        slab_z_edges = np.array([-HALF_H, HALF_H], dtype=float)
        slab_z_planes = []

    struct_mats = make_structural_materials(temperature_k=600.0)
    for sm in struct_mats.values():
        sm.depletable = False

    all_mats: list[openmc.Material] = list(depletable_fuels)
    all_mats.extend(water_slabs)
    if axial_density_profile:
        all_mats.extend([water_refl_bot, water_refl_top, water_refl_rad])
    all_mats.extend([
        struct_mats["gap"],
        struct_mats["clad"],
        struct_mats["b4c"],
        struct_mats["ss304"],
    ])
    materials = openmc.Materials(all_mats)

    # ------------------------------------------------------------------
    # 2. Build Reusable Heterogeneous Assembly Universes
    # ------------------------------------------------------------------
    pin_surfaces = {
        "r_fo": openmc.ZCylinder(r=R_FO),
        "r_ci": openmc.ZCylinder(r=R_CI),
        "r_co": openmc.ZCylinder(r=R_CO),
        "r_gt_in": openmc.ZCylinder(r=R_GT_IN),
        "r_gt_out": openmc.ZCylinder(r=R_GT_OUT),
        "r_cr_abs": openmc.ZCylinder(r=R_CR_ABS),
        "r_cr_clad": openmc.ZCylinder(r=R_CR_CLAD),
    }

    pin_layout_no_gd = get_assembly_layout(n_gd=0, outer_ring_mode="none")
    pin_layout_z3 = get_assembly_layout(n_gd=n_gd_eff, outer_ring_mode="none")

    zone_fuel_cfg = {
        1: (fuel_z1, None, pin_layout_no_gd),
        2: (fuel_z2, None, pin_layout_no_gd),
        3: (fuel_z3, fuel_z3_gd, pin_layout_z3),
    }

    z_tip_plane = None
    if 1e-4 < bank_insertion_pct < 99.999:
        z_tip_val = HALF_H - (bank_insertion_pct / 100.0) * ACTIVE_H
        z_tip_plane = openmc.ZPlane(z0=float(z_tip_val))

    needed_types = sorted({(a["zone"], a["rodded"]) for a in core_layout})
    assy_universes: dict[tuple[int, bool], openmc.Universe] = {}
    assy_wrap_cells: dict[tuple[int, bool], openmc.Cell] = {}

    for zone, rodded in needed_types:
        f_mat, gd_mat, p_layout = zone_fuel_cfg[zone]
        t_key = f"z{zone}_{'rod' if rodded else 'unrod'}"
        u_assy, c_wrap = _build_assembly_universe(
            type_key=t_key,
            pin_layout=p_layout,
            fuel_mat=f_mat,
            gd_mat=gd_mat,
            water_slabs=water_slabs,
            slab_z_edges=slab_z_edges,
            slab_z_planes=slab_z_planes,
            struct_mats=struct_mats,
            surfaces=pin_surfaces,
            rodded=rodded,
            insertion_pct=bank_insertion_pct if rodded else 0.0,
            z_tip_plane=z_tip_plane,
        )
        assy_universes[(zone, rodded)] = u_assy
        assy_wrap_cells[(zone, rodded)] = c_wrap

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
                ring_univs.append(assy_universes[(info["zone"], info["rodded"])])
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

    c_core_baffle = openmc.Cell(
        name="core_and_steel_baffle",
        region=-cyl_baffle_out & +z_bot_active & -z_top_active,
        fill=core_lat,
    )
    c_rad_refl = openmc.Cell(
        name="radial_water_reflector",
        region=+cyl_baffle_out & -cyl_refl_out & +z_bot_active & -z_top_active,
        fill=water_refl_rad,
    )
    c_bot_refl = openmc.Cell(
        name="bottom_water_reflector",
        region=-cyl_refl_out & +z_bot_refl & -z_bot_active,
        fill=water_refl_bot,
    )
    c_top_refl = openmc.Cell(
        name="top_water_reflector",
        region=-cyl_refl_out & +z_top_active & -z_top_refl,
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

    t_axial_1d = openmc.Tally(name="core_axial_1d_power")
    t_axial_1d.filters = [mesh_filter]
    t_axial_1d.scores = ["kappa-fission"]

    t_excore_abs = openmc.Tally(name="excore_absorption")
    t_excore_abs.filters = [openmc.CellFilter([c_baffle_ss, c_rad_refl, c_bot_refl, c_top_refl])]
    t_excore_abs.scores = ["absorption"]

    tallies = openmc.Tallies([t_assy_3d, t_axial_1d, t_excore_abs])

    # ------------------------------------------------------------------
    # 6. Configure Settings & Uniform Cylindrical Fission Source
    # ------------------------------------------------------------------
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles

    # Bracket loaded HDF5 temperatures tightly while covering all materials (570 K -> t_fuel_k)
    t_lo = 290.0 if axial_density_profile else 595.0
    t_hi = 905.0 if t_fuel_k <= 900.0 else (1205.0 if t_fuel_k <= 1200.0 else 2505.0)
    settings.temperature = {"method": "interpolation", "range": (t_lo, t_hi)}
    settings.output = {"tallies": False}
    if verbosity is not None:
        settings.verbosity = int(verbosity)

    src_space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.PowerLaw(0.0, 166.0, 1.0),
        phi=openmc.stats.Uniform(0.0, 2.0 * math.pi),
        z=openmc.stats.Uniform(-HALF_H, HALF_H),
        origin=(0.0, 0.0, 0.0),
    )
    settings.source = openmc.IndependentSource(
        space=src_space,
        constraints={"fissionable": True},
    )

    ent_mesh = openmc.RegularMesh()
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

    return {
        "model": model,
        "core_layout": core_layout,
        "instance_to_assy_id": instance_to_assy_id,
        "depletable_fuels": depletable_fuels,
        "zone_fuel_map": zone_fuel_map,
        "has_gd": has_gd,
        "hm_tonnes": hm_tonnes,
        "z_edges": z_edges,
        "z_centers": z_centers,
        "baffle_inner_r_cm": baffle_inner_r_cm,
        "baffle_outer_r_cm": baffle_outer_r_cm,
        "reflector_outer_r_cm": reflector_outer_r_cm,
        "is_shutdown_check": is_shutdown_check,
    }


def _extract_statepoint_metrics(
    sp_path: str,
    core_layout: list[dict],
    instance_to_assy_id: list[int],
    is_shutdown_check: bool,
) -> dict:
    """
    Read an OpenMC StatePoint (either `statepoint.{batches}.h5` or
    `openmc_simulation_n{step}.h5`) and extract full 3D 163-assembly power
    distribution, peaking factors, leakage, axial profile, and safety checks.
    """
    if not os.path.exists(sp_path):
        raise FileNotFoundError(f"Expected OpenMC statepoint not found: {sp_path}")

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

        # 3D assembly x axial power array reordered to assy_id 0..162
        raw_3d = sp.get_tally(name="core_assy_3d_power").mean.reshape(
            N_CORE_ASSEMBLIES, N_AXIAL_SLICES
        )
        p_3d = np.zeros((N_CORE_ASSEMBLIES, N_AXIAL_SLICES), dtype=float)
        for row_idx, aid in enumerate(instance_to_assy_id):
            p_3d[aid, :] = raw_3d[row_idx, :]

        # Whole-core 1D axial profile with exact Monte Carlo std
        t_ax = sp.get_tally(name="core_axial_1d_power")
        ax_mean = t_ax.mean.reshape(N_AXIAL_SLICES)
        ax_std = t_ax.std_dev.reshape(N_AXIAL_SLICES)

    total_power = float(p_3d.sum())
    if total_power <= 0.0:
        raise RuntimeError(f"Zero total fission power scored in 163-assembly core tally ({sp_path}).")

    avg_3d_slice = total_power / (N_CORE_ASSEMBLIES * N_AXIAL_SLICES)
    p_3d_norm = p_3d / avg_3d_slice
    fq_core_3d = float(p_3d_norm.max())

    p_2d = p_3d.sum(axis=1)
    p_2d_norm = p_2d / float(p_2d.mean())
    kq_max = float(p_2d_norm.max())

    ax_avg = float(ax_mean.mean())
    axial_power_norm = ax_mean / ax_avg
    axial_power_std_norm = ax_std / ax_avg

    half_n = N_AXIAL_SLICES // 2
    p_bot = float(ax_mean[:half_n].sum())
    p_top = float(ax_mean[half_n:].sum())
    axial_offset_pct = (p_top - p_bot) / (p_top + p_bot) * 100.0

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
    )

    return {
        "k_eff": k_eff,
        "k_std": k_std,
        "rho_pcm": rho_pcm,
        "rho_std_pcm": rho_std_pcm,
        "leakage_pct": leakage_pct,
        "kq_max": kq_max,
        "fq_core_3d": fq_core_3d,
        "axial_offset_pct": axial_offset_pct,
        "axial_power": [round(float(v), 4) for v in axial_power_norm],
        "axial_power_std": [round(float(v), 4) for v in axial_power_std_norm],
        "assemblies": assemblies_out,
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

    if cfg["quality"] == "high":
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
        "k_eff": round(metrics["k_eff"], 5),
        "k_std": round(metrics["k_std"], 5),
        "rho_pcm": round(metrics["rho_pcm"], 1),
        "rho_std_pcm": round(metrics["rho_std_pcm"], 1),
        "delta_rho_pcm": delta_rho_pcm,
        "leakage_pct": round(metrics["leakage_pct"], 3),
        "kq_max": round(metrics["kq_max"], 4),
        "fq_core_3d": round(metrics["fq_core_3d"], 4),
        "axial_offset_pct": round(metrics["axial_offset_pct"], 2),
        "n_axial": N_AXIAL_SLICES,
        "z_edges": [round(float(z), 3) for z in built["z_edges"]],
        "z_centers": [round(float(z), 3) for z in built["z_centers"]],
        "axial_power": metrics["axial_power"],
        "axial_power_std": metrics["axial_power_std"],
        "assemblies": metrics["assemblies"],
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


def _build_timesteps_days(cycle_days: float, n_steps: int, has_gd: bool) -> list[float]:
    """
    Construct burnup timesteps (in days) of length `n_steps`:
    - Step 1 is ALWAYS 3.0 days to cleanly resolve Xe-135 equilibrium poisoning.
    - Remaining (cycle_days - 3.0) is front-loaded across (n_steps - 1) steps to
      resolve rapid early Gd-157/Gd-155 burnout when Gd2O3 pins are present.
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
    residual = cycle_days - sum(dt_list)
    dt_list[-1] = round(dt_list[-1] + residual, 4)
    return dt_list


class _FullCoreProgressCoupledOperator(openmc.deplete.CoupledOperator):
    """Thin CoupledOperator subclass emitting per-step 3D full-core progress callbacks."""

    def __init__(
        self,
        *args,
        total_evals: int = 1,
        step_days: Optional[list[float]] = None,
        progress_cb=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._eval_idx = 0
        self._total_evals = max(1, int(total_evals))
        self._step_days = step_days or []
        self._progress_cb = progress_cb

    def __call__(self, vec, source_rate, **kwargs):
        idx = self._eval_idx
        pct = 8.0 + 80.0 * (idx / self._total_evals)
        day_lbl = f" (Day {self._step_days[idx]:.1f})" if idx < len(self._step_days) else ""
        _report(
            self._progress_cb,
            pct,
            f"3D full-core depletion transport step {idx + 1}/{self._total_evals}{day_lbl}...",
        )
        out = super().__call__(vec, source_rate, **kwargs)
        self._eval_idx += 1
        pct_done = 8.0 + 80.0 * (self._eval_idx / self._total_evals)
        _report(
            self._progress_cb,
            pct_done,
            f"Completed 3D depletion step {self._eval_idx}/{self._total_evals}{day_lbl}",
        )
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
) -> list[dict]:
    """Evaluate cycle-level VVER-1200 3D full-core depletion engineering metrics."""
    checks = []

    # 1. BOC Core Criticality
    dk_boc = abs(boc_k - 1.0)
    st_boc = "OK" if dk_boc <= 0.05 else ("WARNING" if dk_boc <= 0.12 else "EXCEEDED")
    checks.append({
        "id": "boc_k_eff",
        "name": "BOC Core Criticality (Day 0)",
        "value": round(boc_k, 5),
        "display": f"{boc_k:.5f}",
        "limit": "1.00 - 1.05 fresh BOC (before Xe-135)",
        "status": st_boc,
        "note": "Clean beginning-of-cycle 3D finite-core k_eff including baffle and reflector leakage",
    })

    # 2. Equilibrium Xe-135 Reactivity Worth
    st_xe = "OK" if -4500.0 <= xe_drop_pcm <= -1200.0 else "WARNING"
    checks.append({
        "id": "xe_eq_drop",
        "name": "Xe-135 Equilibrium Worth (0 -> 3 d)",
        "value": round(xe_drop_pcm, 1),
        "display": f"{xe_drop_pcm:+.0f} pcm",
        "limit": "Typical VVER-1200: -2000 to -3300 pcm",
        "status": st_xe,
        "note": "Prompt fission-product poisoning drop from clean BOC to Day-3 xenon equilibrium",
    })

    # 3. Peak Radial Assembly Peaking Across Cycle
    st_kq = "OK" if max_kq_cycle <= 1.35 else ("WARNING" if max_kq_cycle <= 1.50 else "EXCEEDED")
    checks.append({
        "id": "kq_cycle_max",
        "name": "Cycle Peak Assembly Peaking (K_q)",
        "value": round(max_kq_cycle, 3),
        "display": f"{max_kq_cycle:.3f}",
        "limit": "<= 1.35 (hard <= 1.50)",
        "status": st_kq,
        "note": "Maximum hottest-to-average assembly power ratio across all 163 assemblies over the cycle",
    })

    # 4. EOC Criticality & Critical Cycle Length
    if critical_days_efpd is not None and critical_days_efpd > 0.0:
        st_eoc = (
            "OK"
            if critical_days_efpd >= 0.80 * cycle_days
            else ("WARNING" if critical_days_efpd >= 0.40 * cycle_days else "EXCEEDED")
        )
        disp_eoc = f"k={eoc_k:.4f} (crit ~ {critical_days_efpd:.0f} EFPD)"
    else:
        st_eoc = "OK" if eoc_k >= 0.995 else "WARNING"
        disp_eoc = f"k={eoc_k:.4f} at {cycle_days:.0f} EFPD ({max_burnup_gwd_tu:.2f} GWd/tU)"
    checks.append({
        "id": "eoc_reactivity",
        "name": "EOC Reactivity & Cycle Length",
        "value": round(eoc_k, 5),
        "display": disp_eoc,
        "limit": "Core k_eff >= 1.000 (boron letdown in operation)",
        "status": st_eoc,
        "note": "Simulated at fixed soluble boron; real VVER-1200 lets boron down to ~0 ppm at EOC",
    })

    # 5. Zone-3 Gd-157 Burnout
    if has_gd and gd157_vals and gd157_vals[0] > 0.0:
        res_pct = (gd157_vals[-1] / gd157_vals[0]) * 100.0
        st_gd = "OK" if res_pct <= 20.0 else ("WARNING" if res_pct <= 50.0 else "EXCEEDED")
        dep_str = f"{gd157_depleted_day:.0f} d" if gd157_depleted_day is not None else f">{cycle_days:.0f} d"
        checks.append({
            "id": "gd157_burnout",
            "name": "Zone-3 Gd-157 Burnout",
            "value": round(res_pct, 2),
            "display": f"{res_pct:.1f}% left at EOC (90% burned @ {dep_str})",
            "limit": "<= 20% residual at EOC",
            "status": st_gd,
            "note": "Tracks Gd-157 burnable absorber depletion inside outer Zone-3 UO2-Gd2O3 pins",
        })
    else:
        checks.append({
            "id": "gd157_burnout",
            "name": "Zone-3 Gd-157 Burnable Absorber",
            "value": 0.0,
            "display": "No Gd2O3 pins loaded",
            "limit": "Optional (typically 6-12 Gd pins in outer zone)",
            "status": "OK",
            "note": "Core operated without integral Gd2O3 burnable absorber pins",
        })

    # 6. Whole-Core Neutron Leakage (BOC -> EOC)
    st_leak = "OK" if (1.5 <= boc_leakage_pct <= 6.0 and 1.5 <= eoc_leakage_pct <= 6.0) else "WARNING"
    checks.append({
        "id": "core_leakage",
        "name": "Core Neutron Leakage (BOC -> EOC)",
        "value": round(eoc_leakage_pct, 2),
        "display": f"{boc_leakage_pct:.2f}% -> {eoc_leakage_pct:.2f}%",
        "limit": "Typical VVER-1200: 2.5% - 4.5%",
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

    if cfg["quality"] == "high":
        batches, inactive, particles = 80, 25, 10000
    else:
        batches, inactive, particles = 50, 15, 4000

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
    zone_fuel_map: dict[str, openmc.Material] = built["zone_fuel_map"]
    has_gd: bool = built["has_gd"]
    hm_tonnes: float = built["hm_tonnes"]
    is_shutdown_check: bool = built["is_shutdown_check"]

    timesteps_days = _build_timesteps_days(cycle_days, n_steps, has_gd=has_gd)
    planned_days = [0.0]
    for dt in timesteps_days:
        planned_days.append(planned_days[-1] + dt)

    power_watts = core_power_mw * 1e6

    _report(
        progress_cb,
        6.0,
        f"Initializing 3D openmc.deplete ({os.path.basename(chain_file)}, "
        f"{n_steps} steps over {cycle_days:.0f} EFPD, {hm_tonnes:.2f} tU)...",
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
            "total_evals": n_steps + 1,
            "step_days": planned_days,
            "progress_cb": progress_cb,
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
        integrator = openmc.deplete.PredictorIntegrator(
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
    ao_list: list[float] = []
    raw_k: list[float] = []

    for step_idx in range(n_pts):
        sp_step_path = os.path.join(abs_work_dir, f"openmc_simulation_n{step_idx}.h5")
        m = _extract_statepoint_metrics(
            sp_path=sp_step_path,
            core_layout=core_layout,
            instance_to_assy_id=instance_to_assy_id,
            is_shutdown_check=is_shutdown_check,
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
        ao_list.append(round(m["axial_offset_pct"], 2))

        step_snapshots.append({
            "step_idx": int(step_idx),
            "day": days_list[step_idx],
            "burnup_gwd_tu": burnup_list[step_idx],
            "k_eff": round(k_val, 5),
            "k_std": round(k_sd, 5),
            "rho_pcm": round(rho_val, 1),
            "rho_std_pcm": round(rho_sd, 1),
            "leakage_pct": round(m["leakage_pct"], 3),
            "kq_max": round(m["kq_max"], 4),
            "fq_core_3d": round(m["fq_core_3d"], 4),
            "axial_offset_pct": round(m["axial_offset_pct"], 2),
            "axial_power": m["axial_power"],
            "axial_power_std": m["axial_power_std"],
            "assemblies": m["assemblies"],
            "safety_checks": m["safety_checks"],
        })

    # ------------------------------------------------------------------
    # 5. Extract Nuclide Atom Densities (atoms/barn-cm): Core Average & By Zone
    # ------------------------------------------------------------------
    _report(progress_cb, 96.0, "Computing core-averaged and zone-resolved nuclide inventories...")
    v_fuel_total = sum(float(m.volume) for m in depletable_fuels)
    avail_nucs = set(results[0].index_nuc.keys())

    zone_raw_dens: dict[str, dict[str, np.ndarray]] = {}
    for z_label, mat in zone_fuel_map.items():
        z_dict: dict[str, np.ndarray] = {}
        mat_id_str = str(mat.id)
        for nuc in TRACKED_NUCLIDES:
            if nuc not in avail_nucs:
                z_dict[nuc] = np.zeros(n_pts, dtype=float)
            else:
                _, dens = results.get_atoms(
                    mat_id_str, nuc, nuc_units="atom/b-cm", time_units="d"
                )
                z_dict[nuc] = np.asarray(dens, dtype=float)
        zone_raw_dens[z_label] = z_dict

    nuclides_core: dict[str, list[float]] = {}
    for nuc in TRACKED_NUCLIDES:
        avg_dens = np.zeros(n_pts, dtype=float)
        for z_label, mat in zone_fuel_map.items():
            avg_dens += zone_raw_dens[z_label][nuc] * (float(mat.volume) / v_fuel_total)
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
        "boc_k": round(boc_k, 5),
        "xe_eq_drop_pcm": xe_eq_drop_pcm,
        "eoc_k": round(eoc_k, 5),
        "critical_days_efpd": crit_days_out,
        "critical_burnup_gwd_tu": crit_bu_out,
        "gd157_depleted_day": gd157_dep_out,
        "boc_leakage_pct": leakage_list[0],
        "eoc_leakage_pct": leakage_list[-1],
        "hm_tonnes_u": round(hm_tonnes, 3),
    }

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
        "days": days_list,
        "burnup_gwd_tu": burnup_list,
        "k_eff": k_eff_list,
        "k_std": k_std_list,
        "rho_pcm": rho_pcm_list,
        "leakage_pct": leakage_list,
        "kq_max": kq_max_list,
        "axial_offset_pct": ao_list,
        "nuclide_units": "atoms/barn-cm",
        "nuclides_core": nuclides_core,
        "nuclides_by_zone": nuclides_by_zone,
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
