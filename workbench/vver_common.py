"""
Shared VVER-1200 (TVS-2M) geometry constants, hexagonal lattice layout helpers,
material builders, and VVER-1200 engineering safety limit evaluators used across
all three workbench physics engines (Single Assembly, Burnup/Depletion, Full 163-Core).
"""

import json
import math
import os
import re
import numpy as np
import openmc

# ==============================================================================
# 1. CANONICAL VVER-1200 (TVS-2M) PHYSICAL & GEOMETRIC CONSTANTS
# ==============================================================================
R_FO = 0.3800          # Fuel pellet outer radius (cm)
R_CI = 0.3865          # Fuel cladding inner radius (cm)
R_CO = 0.4550          # Fuel cladding outer radius (cm)

R_CR_ABS = 0.3500      # B4C absorber outer radius (cm)
R_CR_CLAD = 0.4100     # Control rod SS304 cladding outer radius (cm)
R_GT_IN = 0.5450       # Guide / central tube inner radius (cm)
R_GT_OUT = 0.6300      # Guide / central tube outer radius (cm)

PIN_PITCH = 1.2750     # Pin-to-pin hexagonal pitch (cm)
ASSY_PITCH = 23.6000   # Assembly flat-to-flat pitch (cm)
ACTIVE_H = 373.0       # Active fuel height (cm)
REFL_H = 25.0          # Axial water reflector thickness top & bottom (cm)
HALF_H = ACTIVE_H / 2.0
TOTAL_HALF_H = HALF_H + REFL_H

N_RINGS = 11           # 11 rings (r = 0..10) -> 331 lattice positions
RHO_MOD_NOM = 0.70     # Nominal borated water density at 600 K, 16.2 MPa (g/cm^3)
T_MOD_NOM_K = 586.0    # Nominal VVER-1200 average primary coolant temperature (K, 313 C)

# Subcooled liquid water density at VVER-1200 primary pressure (16.2 MPa isobar; T_sat = 621.4 K)
# Reference: IAPWS-95 / NIST Chemistry WebBook
WATER_162BAR_T_K = np.array(
    [530.0, 540.0, 550.0, 560.0, 570.0, 580.0, 586.0, 590.0, 600.0, 610.0, 615.0, 620.0],
    dtype=float,
)
WATER_162BAR_RHO = np.array(
    [0.7984, 0.7854, 0.7718, 0.7574, 0.7418, 0.7248, 0.7138, 0.7061, 0.6849, 0.6606, 0.6467, 0.6305],
    dtype=float,
)


def water_density_162bar(temp_k: float) -> float:
    """Return subcooled liquid water density (g/cm^3) at 16.2 MPa via IAPWS-95 interpolation."""
    t_clamped = max(float(WATER_162BAR_T_K[0]), min(float(WATER_162BAR_T_K[-1]), float(temp_k)))
    return float(np.interp(t_clamped, WATER_162BAR_T_K, WATER_162BAR_RHO))

# VVER-1200 nominal thermal power parameters for Linear Heat Generation Rate (LHGR)
CORE_POWER_MW = 3200.0
N_CORE_ASSEMBLIES = 163
N_FUEL_PINS_PER_ASSY = 312
ASSY_POWER_MW = CORE_POWER_MW / N_CORE_ASSEMBLIES  # ~19.632 MW_th per assembly
LHGR_AVG_W_CM = (CORE_POWER_MW * 1e6) / (N_CORE_ASSEMBLIES * N_FUEL_PINS_PER_ASSY * ACTIVE_H)  # 168.69 W/cm

# Default nuclear data paths (portable via environment variables or ~/nuclear_data)
DEFAULT_XS_PATH = os.environ.get(
    "OPENMC_CROSS_SECTIONS",
    os.path.expanduser("~/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml"),
)
DEFAULT_CHAIN_PATH = os.environ.get(
    "OPENMC_CHAIN_FILE",
    os.path.expanduser("~/nuclear_data/chain_endfb80_pwr.xml"),
)

BURNED_FUEL_LIBRARY_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "burned_fuel_library.json",
)
VALID_FUEL_AGES = ("fresh", "cycle1_15", "cycle2_30", "cycle3_45")
_BURNED_LIB_CACHE = None


def load_burned_fuel_library() -> dict:
    """Load precomputed 255-nuclide TVS-2M burned fuel library JSON (cached)."""
    global _BURNED_LIB_CACHE
    if _BURNED_LIB_CACHE is not None:
        return _BURNED_LIB_CACHE
    if not os.path.exists(BURNED_FUEL_LIBRARY_PATH):
        return {"profiles": {}}
    with open(BURNED_FUEL_LIBRARY_PATH, "r", encoding="utf-8") as fh:
        _BURNED_LIB_CACHE = json.load(fh)
    return _BURNED_LIB_CACHE


def make_burned_uo2_fuel(name: str, age_key: str, temperature_k: float) -> openmc.Material:
    """
    Create a depletable OpenMC UO2 fuel material initialized directly from a
    precomputed 255-nuclide VVER-1200 (TVS-2M) burned fuel profile (atoms/barn-cm).
    """
    lib = load_burned_fuel_library()
    profiles = lib.get("profiles") or {}
    if age_key not in profiles:
        raise ValueError(
            f"Burned fuel profile '{age_key}' not found in {BURNED_FUEL_LIBRARY_PATH}. "
            f"Available: {sorted(profiles.keys())}"
        )
    prof = profiles[age_key]
    nuc_dens = prof["nuclide_atom_densities"]
    mat = openmc.Material(name=name)
    for nuc, dens in nuc_dens.items():
        val = float(dens)
        if val > 0.0:
            mat.add_nuclide(str(nuc), val, "ao")
    mat.set_density("sum")
    mat.temperature = float(temperature_k)
    return mat

# Ordered 18 canonical candidate fuel positions for Gd2O3 burnable absorber pins
# (Zero overlap with Ring-0 CT or Ring-3/Ring-6 18 guide tubes; preserves 6-fold symmetry for 6, 12, 18
# and balanced 2-fold symmetry for 8).
GD_CANDIDATE_POSITIONS = [
    # First 6: Ring 5 corners (6-fold symmetric)
    (5, 0), (5, 5), (5, 10), (5, 15), (5, 20), (5, 25),
    # Next 2 (for 8 Gd rods): opposite Ring 8 edge midpoints (balanced across assembly)
    (8, 4), (8, 28),
    # Next 4 (completes all 6 Ring 8 edge midpoints for 12 Gd rods!)
    (8, 12), (8, 20), (8, 36), (8, 44),
    # Final 6: Ring 8 corners (completes 18 Gd rods with 6-fold symmetry)
    (8, 0), (8, 8), (8, 16), (8, 24), (8, 32), (8, 40),
]


# ==============================================================================
# 2. 331-PIN HEXAGONAL ASSEMBLY LAYOUT (MATCHING OPENMC orientation='x')
# ==============================================================================
def get_assembly_layout(n_gd: int = 0, outer_ring_mode: str = "ring10"):
    """
    Return exact list of 331 dicts for a VVER-1200 assembly matching
    openmc.HexLattice(orientation='x') ordering (ring 10 down to ring 0).

    Each item has keys:
      ring (0..10), idx, x, y, role ('CT', 'GT', 'F_IN', 'F_OUT', 'F_GD'),
      gt_id (0..17 for GT else None), gt_group ('inner_6' | 'outer_corner_6' | 'outer_mid_6' | None)
    """
    n_gd = max(0, min(18, int(n_gd)))
    gd_set = set(GD_CANDIDATE_POSITIONS[:n_gd])
    outer_rings = {10} if outer_ring_mode == "ring10" else ({9, 10} if outer_ring_mode == "ring9_10" else set())

    raw_positions = []
    for r in range(N_RINGS - 1, -1, -1):
        if r == 0:
            raw_positions.append({
                "ring": 0, "idx": 0, "x": 0.0, "y": 0.0,
                "role": "CT", "gt_id": None, "gt_group": None,
            })
            continue

        for idx in range(6 * r):
            side = idx // r
            step = idx % r
            ang0 = -math.radians(60.0 * side)
            ang1 = -math.radians(60.0 * ((side + 1) % 6))
            x0, y0 = r * PIN_PITCH * math.cos(ang0), r * PIN_PITCH * math.sin(ang0)
            x1, y1 = r * PIN_PITCH * math.cos(ang1), r * PIN_PITCH * math.sin(ang1)
            frac = step / r
            x = x0 + frac * (x1 - x0)
            y = y0 + frac * (y1 - y0)

            is_gt = (r == 3 and idx % 3 == 0) or (r == 6 and idx % 3 == 0)
            if is_gt:
                role = "GT"
                if r == 3:
                    gt_group = "inner_6"
                elif idx % 6 == 0:
                    gt_group = "outer_corner_6"
                else:
                    gt_group = "outer_mid_6"
            elif (r, idx) in gd_set:
                role = "F_GD"
                gt_group = None
            elif r in outer_rings:
                role = "F_OUT"
                gt_group = None
            else:
                role = "F_IN"
                gt_group = None

            raw_positions.append({
                "ring": r, "idx": idx,
                "x": round(x, 5), "y": round(y, 5),
                "role": role, "gt_id": None, "gt_group": gt_group,
            })

    # Assign deterministic, intuitive gt_id 0..17:
    #   0..5  : inner_6 (Ring 3 corners)
    #   6..11 : outer_corner_6 (Ring 6 corners)
    #   12..17: outer_mid_6 (Ring 6 edge midpoints)
    gt_items = [p for p in raw_positions if p["role"] == "GT"]
    group_order = {"inner_6": 0, "outer_corner_6": 1, "outer_mid_6": 2}
    gt_items.sort(key=lambda p: (group_order[p["gt_group"]], p["idx"]))
    for gid, item in enumerate(gt_items):
        item["gt_id"] = gid

    assert len(gt_items) == 18
    n_fuel = sum(1 for p in raw_positions if p["role"].startswith("F_"))
    assert n_fuel == 312
    return raw_positions


def get_guide_tube_metadata():
    """Return metadata for the 18 guide tubes (id 0..17) for frontend interactive selector."""
    layout = get_assembly_layout(n_gd=0)
    gts = [p for p in layout if p["role"] == "GT"]
    gts.sort(key=lambda p: p["gt_id"])
    return [
        {
            "gt_id": p["gt_id"],
            "ring": p["ring"],
            "idx": p["idx"],
            "x": round(p["x"], 3),
            "y": round(p["y"], 3),
            "group": p["gt_group"],
        }
        for p in gts
    ]


# ==============================================================================
# 3. STANDARD MATERIAL BUILDERS
# ==============================================================================
def make_uo2_fuel(name: str, enrichment_wt: float, temperature_k: float, gd2o3_wt_pct: float = 0.0) -> openmc.Material:
    """Create UO2 or UO2-Gd2O3 fuel material at given enrichment (wt% U-235) and temperature."""
    mat = openmc.Material(name=name)
    if gd2o3_wt_pct <= 0.0:
        mat.add_element("U", 1.0, enrichment=float(enrichment_wt))
        mat.add_element("O", 2.0)
        mat.set_density("g/cm3", 10.40)
    else:
        # Exact weight-fraction mix: w_gd2o3 of Gd2O3 + (1 - w_gd2o3) of UO2
        w_gd_ox = float(gd2o3_wt_pct) / 100.0
        w_uo2 = 1.0 - w_gd_ox
        # Molar masses: Gd2O3 = 2*157.25 + 3*15.999 = 362.497 g/mol (Gd = 86.76 wt%, O = 13.24 wt%)
        # UO2 (approx 238 - 0.03*e + 32 ~ 270.0 g/mol; U = 88.15 wt%, O = 11.85 wt%)
        m_u = 238.0289 * (1.0 - enrichment_wt / 100.0) + 235.0439 * (enrichment_wt / 100.0)
        m_uo2 = m_u + 2.0 * 15.999
        w_u_in_uo2 = m_u / m_uo2
        w_o_in_uo2 = 1.0 - w_u_in_uo2
        w_gd_in_gd2o3 = (2.0 * 157.25) / (2.0 * 157.25 + 3.0 * 15.999)
        w_o_in_gd2o3 = 1.0 - w_gd_in_gd2o3

        mat.add_element("U", w_uo2 * w_u_in_uo2, "wo", enrichment=float(enrichment_wt))
        mat.add_element("Gd", w_gd_ox * w_gd_in_gd2o3, "wo")
        mat.add_element("O", w_uo2 * w_o_in_uo2 + w_gd_ox * w_o_in_gd2o3, "wo")
        # Slight density reduction with Gd2O3 addition (standard TVS-2M UO2-Gd2O3 ~10.2 g/cm^3 at 5 wt%)
        rho_gd = 10.40 * (1.0 - 0.0038 * float(gd2o3_wt_pct))
        mat.set_density("g/cm3", round(rho_gd, 4))
    mat.temperature = float(temperature_k)
    return mat


def make_borated_water(
    name: str,
    boron_ppm: float,
    rho_g_cm3: float,
    temperature_k: float = 600.0,
) -> openmc.Material:
    """Create borated light water with ENDF/B-VIII.0 S(alpha,beta) thermal scattering."""
    mat = openmc.Material(name=name)
    w_b = max(0.0, float(boron_ppm)) * 1e-6
    w_h2o = 1.0 - w_b
    mat.add_element("H", w_h2o * 0.111898, "wo")
    mat.add_element("O", w_h2o * 0.888102, "wo")
    if w_b > 0.0:
        mat.add_element("B", w_b, "wo")
    mat.set_density("g/cm3", max(0.01, float(rho_g_cm3)))
    mat.temperature = float(temperature_k)
    mat.add_s_alpha_beta("c_H_in_H2O")
    return mat


def make_structural_materials(temperature_k: float = 600.0):
    """Return dict with gap (He), clad (E110 Zr-1%Nb), b4c (absorber), ss304 (steel/baffle)."""
    gap = openmc.Material(name="Helium Gap")
    gap.add_element("He", 1.0)
    gap.set_density("g/cm3", 0.0016)
    gap.temperature = float(temperature_k)

    clad = openmc.Material(name="E110 Cladding (Zr-1%Nb)")
    clad.add_element("Zr", 0.99, "wo")
    clad.add_element("Nb", 0.01, "wo")
    clad.set_density("g/cm3", 6.55)
    clad.temperature = float(temperature_k)

    b4c = openmc.Material(name="B4C Control Rod Absorber")
    b4c.add_element("B", 4.0)
    b4c.add_element("C", 1.0)
    b4c.set_density("g/cm3", 1.75)
    b4c.temperature = float(temperature_k)

    ss304 = openmc.Material(name="SS304 Stainless Steel (Clad / Core Baffle)")
    ss304.add_element("Fe", 0.70, "wo")
    ss304.add_element("Cr", 0.19, "wo")
    ss304.add_element("Ni", 0.09, "wo")
    ss304.add_element("Mn", 0.02, "wo")
    ss304.set_density("g/cm3", 7.90)
    ss304.temperature = float(temperature_k)

    return {"gap": gap, "clad": clad, "b4c": b4c, "ss304": ss304}


# ==============================================================================
# 4. DISTRIBCELL -> (X, Y) MAPPING FOR HEX LATTICES
# ==============================================================================
def map_hex_distribcell_xy(fuel_cells: list, pitch: float = PIN_PITCH):
    """
    Given one or more fuel cells inside a HexLattice(orientation='x'), parse exact
    (x, y) coordinates for every distribcell instance across all cells in order.
    Returns np.ndarray of shape (N_total_instances, 2).
    """
    pattern = re.compile(r"l\d+\((-?\d+),(-?\d+)\)")
    coords = []
    for cell in fuel_cells:
        for path in cell.paths:
            matches = pattern.findall(path)
            assert matches, f"Cannot parse HexLattice indices from path: {path}"
            # Take the innermost lattice match (pin lattice)
            ia, ig = int(matches[-1][0]), int(matches[-1][1])
            x = pitch * (ia + 0.5 * ig)
            y = pitch * (math.sqrt(3.0) / 2.0 * ig)
            coords.append((x, y))
    return np.array(coords, dtype=float)


# ==============================================================================
# 5. VVER-1200 ENGINEERING SAFETY LIMIT EVALUATOR
# ==============================================================================
def evaluate_assembly_safety(
    k_eff: float,
    k_std: float,
    f_pin: float,
    f_q: float,
    axial_offset_pct: float,
    n_rods_inserted: int = 0,
    rod_insertion_pct: float = 0.0,
) -> list:
    """Evaluate VVER-1200 single-assembly metrics against nominal engineering limits."""
    lhgr_max = LHGR_AVG_W_CM * f_q
    checks = []

    # 1. k_eff status (note single fresh assembly has reflective radial BC -> no radial leakage)
    if n_rods_inserted == 18 and rod_insertion_pct >= 99.0:
        sdm_pcm = (1.0 - k_eff) / k_eff * 1e5
        st = "OK" if sdm_pcm >= 1000.0 else ("WARNING" if sdm_pcm >= 0.0 else "EXCEEDED")
        note = f"Shutdown margin = {sdm_pcm:+.0f} pcm (fresh reflective assembly without radial leakage/burnup)"
        lim = "SDM >= 1000 pcm (k_eff <= 0.990)"
    else:
        st = "OK" if 0.99 <= k_eff <= 1.38 else "WARNING"
        note = "Reflective radial BC (single fresh assembly; core radial leakage & burnup absent)"
        lim = "Target core k_eff = 1.000"
    checks.append({
        "id": "k_eff",
        "name": "Multiplication Factor (k_eff)",
        "value": round(k_eff, 5),
        "display": f"{k_eff:.5f} +/- {k_std:.5f}",
        "limit": lim,
        "status": st,
        "note": note,
    })

    # 2. Radial Pin Peaking F_pin
    st_fpin = "OK" if f_pin <= 1.12 else ("WARNING" if f_pin <= 1.18 else "EXCEEDED")
    checks.append({
        "id": "f_pin",
        "name": "Radial Pin Peaking (F_pin)",
        "value": round(f_pin, 3),
        "display": f"{f_pin:.3f}",
        "limit": "<= 1.12 (warn <= 1.18)",
        "status": st_fpin,
        "note": "Max-to-average assembly pin power ratio; asymmetric rods or unprofiled corners raise F_pin",
    })

    # 3. 3D Total Peaking F_Q (K_V)
    st_fq = "OK" if f_q <= 2.20 else ("WARNING" if f_q <= 2.45 else "EXCEEDED")
    checks.append({
        "id": "f_q",
        "name": "3D Volumetric Peaking (F_Q / K_V)",
        "value": round(f_q, 3),
        "display": f"{f_q:.3f}",
        "limit": "<= 2.20 (hard <= 2.45)",
        "status": st_fq,
        "note": "VVER-1200 design volumetric peaking limit K_V ~ 2.35-2.45",
    })

    # 4. Max Linear Heat Generation Rate q'_max
    st_q = "OK" if lhgr_max <= 420.0 else ("WARNING" if lhgr_max <= 448.0 else "EXCEEDED")
    checks.append({
        "id": "lhgr_max",
        "name": "Peak Linear Heat Rate (q'_max)",
        "value": round(lhgr_max, 1),
        "display": f"{lhgr_max:.1f} W/cm",
        "limit": "<= 420 W/cm (hard <= 448)",
        "status": st_q,
        "note": f"Computed as q'_avg ({LHGR_AVG_W_CM:.1f} W/cm) x F_Q; guards against UO2 centerline melt",
    })

    # 5. Axial Offset (AO)
    abs_ao = abs(axial_offset_pct)
    st_ao = "OK" if abs_ao <= 10.0 else ("WARNING" if abs_ao <= 20.0 else "EXCEEDED")
    checks.append({
        "id": "axial_offset",
        "name": "Axial Offset (AO)",
        "value": round(axial_offset_pct, 2),
        "display": f"{axial_offset_pct:+.2f}%",
        "limit": "-10% to +10% (warn +/-20%)",
        "status": st_ao,
        "note": "(P_top - P_bot)/(P_top + P_bot); large negative AO indicates severe bottom power peaking",
    })

    return checks


def evaluate_fullcore_safety(
    k_eff: float,
    k_std: float,
    kq_max: float,
    fq_assy_3d: float,
    axial_offset_pct: float,
    leakage_pct: float,
    is_shutdown_check: bool = False,
    qptr: float | None = None,
    kq_std: float | None = None,
    fq_assy_std: float | None = None,
    ao_std_pct: float | None = None,
    qptr_std: float | None = None,
) -> list:
    """Evaluate VVER-1200 163-assembly full-core metrics against reactor safety limits."""
    checks = []

    if is_shutdown_check:
        sdm_pcm = (1.0 - k_eff) / k_eff * 1e5
        sdm_std_pcm = (k_std / (k_eff ** 2)) * 1e5
        st_k = "OK" if sdm_pcm >= 1000.0 else ("WARNING" if sdm_pcm >= 0.0 else "EXCEEDED")
        checks.append({
            "id": "sdm",
            "name": "Shutdown Margin (SDM)",
            "value": round(sdm_pcm, 0),
            "std": round(sdm_std_pcm, 0),
            "display": f"{sdm_pcm:+.0f} +/- {sdm_std_pcm:.0f} pcm (k={k_eff:.5f})",
            "limit": ">= +1000 pcm (k_eff <= 0.990)",
            "status": st_k,
            "note": "Subcriticality margin with control banks inserted",
        })
    else:
        dk = abs(k_eff - 1.0)
        st_k = "OK" if dk <= 0.015 else ("WARNING" if dk <= 0.05 else "EXCEEDED")
        checks.append({
            "id": "k_eff",
            "name": "Core Criticality (k_eff)",
            "value": round(k_eff, 5),
            "std": round(k_std, 5),
            "display": f"{k_eff:.5f} +/- {k_std:.5f}",
            "limit": "1.000 (+/- 0.015 HFP target)",
            "status": st_k,
            "note": "Includes finite 3D radial steel baffle + water reflector + vacuum boundary leakage",
        })

    st_kq = "OK" if kq_max <= 1.35 else ("WARNING" if kq_max <= 1.50 else "EXCEEDED")
    kq_disp = f"{kq_max:.3f} +/- {kq_std:.3f}" if (kq_std is not None and kq_std > 0) else f"{kq_max:.3f}"
    checks.append({
        "id": "kq_max",
        "name": "Assembly Radial Peaking (K_q)",
        "value": round(kq_max, 3),
        "std": round(kq_std, 3) if kq_std is not None else None,
        "display": kq_disp,
        "limit": "<= 1.35 (hard <= 1.50)",
        "status": st_kq,
        "note": "Hottest-to-average assembly power across all 163 VVER-1200 fuel assemblies",
    })

    st_fq = "OK" if fq_assy_3d <= 1.95 else ("WARNING" if fq_assy_3d <= 2.25 else "EXCEEDED")
    fq_disp = f"{fq_assy_3d:.3f} +/- {fq_assy_std:.3f}" if (fq_assy_std is not None and fq_assy_std > 0) else f"{fq_assy_3d:.3f}"
    checks.append({
        "id": "fq_core",
        "name": "3D Assembly-Level Peaking",
        "value": round(fq_assy_3d, 3),
        "std": round(fq_assy_std, 3) if fq_assy_std is not None else None,
        "display": fq_disp,
        "limit": "<= 1.95 (warn <= 2.25)",
        "status": st_fq,
        "note": "Max 3D assembly-slice power normalized to core average (before intra-assembly F_pin)",
    })

    abs_ao = abs(axial_offset_pct)
    st_ao = "OK" if abs_ao <= 10.0 else ("WARNING" if abs_ao <= 20.0 else "EXCEEDED")
    ao_disp = f"{axial_offset_pct:+.2f}% +/- {ao_std_pct:.2f}%" if (ao_std_pct is not None and ao_std_pct > 0) else f"{axial_offset_pct:+.2f}%"
    checks.append({
        "id": "axial_offset",
        "name": "Core Axial Offset (AO)",
        "value": round(axial_offset_pct, 2),
        "std": round(ao_std_pct, 2) if ao_std_pct is not None else None,
        "display": ao_disp,
        "limit": "-10% to +10% (warn +/-20%)",
        "status": st_ao,
        "note": "Whole-core upper vs. lower half power balance",
    })

    st_leak = "OK" if 1.5 <= leakage_pct <= 6.0 else "WARNING"
    checks.append({
        "id": "leakage",
        "name": "Total Neutron Leakage",
        "value": round(leakage_pct, 2),
        "display": f"{leakage_pct:.2f}%",
        "limit": "Typical VVER-1200: 2.5% - 4.5%",
        "status": st_leak,
        "note": "Fraction of fission neutrons escaping core through steel baffle and axial reflectors",
    })

    if qptr is not None:
        st_qptr = "OK" if qptr <= 1.02 else ("WARNING" if qptr <= 1.05 else "EXCEEDED")
        qptr_disp = f"{qptr:.4f} +/- {qptr_std:.4f}" if (qptr_std is not None and qptr_std > 0) else f"{qptr:.4f}"
        checks.append({
            "id": "qptr",
            "name": "Quadrant Power Tilt (QPTR)",
            "value": round(qptr, 4),
            "std": round(qptr_std, 4) if qptr_std is not None else None,
            "display": qptr_disp,
            "limit": "<= 1.02 (warn <= 1.05)",
            "status": st_qptr,
            "note": "Max-to-average quadrant core power ratio; flags asymmetric rod or N-1 stuck-rod tilt",
        })

    return checks


def ensure_cross_sections_env():
    """Ensure both OPENMC_CROSS_SECTIONS env var and openmc.config['cross_sections'] are set."""
    xs_path = os.environ.get("OPENMC_CROSS_SECTIONS") or DEFAULT_XS_PATH
    if os.path.exists(xs_path):
        os.environ["OPENMC_CROSS_SECTIONS"] = xs_path
        openmc.config["cross_sections"] = xs_path
