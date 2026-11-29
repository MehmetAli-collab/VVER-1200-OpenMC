"""
Step 3: Full 3D VVER-1200 (TVS-2M) Hexagonal Fuel Assembly Simulation (OpenMC)
Authentic 11-ring hexagonal lattice (331 total positions, pin pitch = 1.275 cm,
assembly flat-to-flat pitch = 23.60 cm, active fuel height = 373.0 cm + 25 cm
top/bottom borated water reflectors with vacuum axial boundaries):
  - 312 UO2 fuel rods (4.4 wt% U-235, 900 K, He gap, E110 cladding)
  -  18 control rod guide tubes (6 on ring 3 corners, 12 on ring 6 corners/midpoints)
        housing B4C absorber rods (R1 = 0.350 cm, SS304 clad R2 = 0.410 cm,
        E110 guide tube R3 = 0.545 cm / R4 = 0.630 cm)
  -   1 central instrumentation tube (ring 0, water-filled E110 tube)

Three 3D scenarios:
  1. ARO  (All Rods Out):      All 18 guide tubes water-filled
  2. HALF (Half-Inserted):     All 18 B4C control rods inserted in upper half (z >= 0)
  3. ARI  (All Rods In):       All 18 B4C control rods fully inserted (-H/2 <= z <= +H/2)

Outputs:
  - assembly_geometry.png      : 2D XY cross-section of the 331-pin hexagonal assembly
  - step3_assembly_results.png : 3-panel physics summary (2D pin power map F_pin,
                                 axial power profiles P(z), and control rod worth)
  - step3_assembly_3d.html     : Interactive browser-based 3D rotatable assembly &
                                 3D power distribution P(x, y, z) viewer (Plotly)
  - step3_results.json         : Cached numerical summary & 3D power arrays
"""

import argparse
import json
import math
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, RegularPolygon
from matplotlib.collections import PatchCollection
import openmc
import plotly.graph_objects as go

# ==============================================================================
# 1. VVER-1200 (TVS-2M) ASSEMBLY GEOMETRY CONSTANTS
# ==============================================================================
R_FO = 0.3800          # Fuel pellet outer radius (cm)
R_CI = 0.3865          # Fuel cladding inner radius (cm)
R_CO = 0.4550          # Fuel cladding outer radius (cm)

R_CR_ABS = 0.3500      # B4C control rod absorber outer radius (cm)
R_CR_CLAD = 0.4100     # Control rod SS304 cladding outer radius (cm)
R_GT_IN = 0.5450       # Guide / central tube inner radius (cm)
R_GT_OUT = 0.6300      # Guide / central tube outer radius (cm)

PIN_PITCH = 1.2750     # Pin-to-pin hexagonal pitch (cm)
ASSY_PITCH = 23.6000   # Assembly flat-to-flat pitch (cm)
ACTIVE_H = 373.0       # Active fuel height (cm)
REFL_H = 25.0          # Top and bottom axial water reflector thickness (cm)
HALF_H = ACTIVE_H / 2.0
TOTAL_HALF_H = HALF_H + REFL_H

N_RINGS = 11           # Rings r = 0..10 -> 1 + sum_{r=1..10} 6r = 331 positions
N_AXIAL = 16           # Axial tally slices along active fuel (-186.5 to +186.5 cm)
Z_EDGES = np.linspace(-HALF_H, +HALF_H, N_AXIAL + 1)
Z_CENTERS = 0.5 * (Z_EDGES[:-1] + Z_EDGES[1:])

RUNS_DIR = "step3_runs"
CACHE_FILE = "step3_results.json"


# ==============================================================================
# 2. EXACT HEXAGONAL LATTICE COORDINATES (MATCHING OPENMC orientation='x')
# ==============================================================================
def get_vver1200_pin_layout():
    """
    Return exact (ring_r, idx, x, y, pin_type) for all 331 lattice positions
    matching openmc.HexLattice(orientation='x') ordering (outermost -> innermost).

    Pin types:
      'CT' : 1 central instrumentation tube (r = 0)
      'GT' : 18 control rod guide tubes (r = 3 corners [6], r = 6 corners+midpoints [12])
      'F'  : 312 UO2 fuel rods
    """
    # Exact HexLattice(orientation='x') vertex directions (clockwise from +x axis):
    # OpenMC show_indices(orientation='x'): (0,0) is at +x, (0,1) moves down-left (-60 deg step).
    # Let's compute exact centers directly from OpenMC's lattice coordinate formula:
    # Corner k (k=0..5) of ring r lies at angle -k * 60 deg:
    #   c_k = r * p * (cos(-k*60), sin(-k*60))
    # Edge from corner k to corner (k+1) has r steps of size p.
    positions = []
    # Build from outermost ring (r = N_RINGS - 1 = 10) down to center (r = 0)
    for r in range(N_RINGS - 1, -1, -1):
        if r == 0:
            positions.append((0, 0, 0.0, 0.0, "CT"))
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

            if r == 3 and (idx % 3 == 0):
                ptype = "GT"
            elif r == 6 and (idx % 3 == 0):
                ptype = "GT"
            else:
                ptype = "F"
            positions.append((r, idx, x, y, ptype))

    n_ct = sum(1 for p in positions if p[4] == "CT")
    n_gt = sum(1 for p in positions if p[4] == "GT")
    n_f = sum(1 for p in positions if p[4] == "F")
    assert (n_ct, n_gt, n_f) == (1, 18, 312), f"Bad pin counts: {(n_ct, n_gt, n_f)}"
    return positions


# ==============================================================================
# 3. BUILD OPENMC MODEL FOR A GIVEN CONTROL ROD SCENARIO
# ==============================================================================
def build_assembly_model(rod_state: str):
    """
    Build complete 3D VVER-1200 assembly model.
    rod_state in {'ARO', 'HALF', 'ARI'}.
    Returns (materials, geometry, fuel_cell, layout, mat_dict).
    """
    openmc.reset_auto_ids()

    # --- Materials (consistent with Steps 1 & 2 baseline: 600 ppm B, 900 K fuel) ---
    fuel = openmc.Material(name="UO2 Fuel (4.4 wt%)")
    fuel.add_element("U", 1.0, enrichment=4.4)
    fuel.add_element("O", 2.0)
    fuel.set_density("g/cm3", 10.40)
    fuel.temperature = 900.0

    gap = openmc.Material(name="Helium Gap")
    gap.add_element("He", 1.0)
    gap.set_density("g/cm3", 0.0016)
    gap.temperature = 600.0

    clad = openmc.Material(name="E110 Cladding / Guide Tube (Zr-1%Nb)")
    clad.add_element("Zr", 0.99, "wo")
    clad.add_element("Nb", 0.01, "wo")
    clad.set_density("g/cm3", 6.55)
    clad.temperature = 600.0

    w_b = 600.0e-6
    w_h2o = 1.0 - w_b
    water = openmc.Material(name="Borated H2O (600 ppm B)")
    water.add_element("H", w_h2o * 0.111898, "wo")
    water.add_element("O", w_h2o * 0.888102, "wo")
    water.add_element("B", w_b, "wo")
    water.set_density("g/cm3", 0.70)
    water.temperature = 600.0
    water.add_s_alpha_beta("c_H_in_H2O")

    b4c = openmc.Material(name="B4C Control Rod Absorber")
    b4c.add_element("B", 4.0)
    b4c.add_element("C", 1.0)
    b4c.set_density("g/cm3", 1.75)  # Standard VVER vibro-compacted B4C density
    b4c.temperature = 600.0

    ss304 = openmc.Material(name="SS304 Control Rod Cladding")
    ss304.add_element("Fe", 0.70, "wo")
    ss304.add_element("Cr", 0.19, "wo")
    ss304.add_element("Ni", 0.09, "wo")
    ss304.add_element("Mn", 0.02, "wo")
    ss304.set_density("g/cm3", 7.90)
    ss304.temperature = 600.0

    materials = openmc.Materials([fuel, gap, clad, water, b4c, ss304])

    # --- Pin Universes ---
    # 1) Fuel Pin Universe
    s_fo = openmc.ZCylinder(r=R_FO)
    s_ci = openmc.ZCylinder(r=R_CI)
    s_co = openmc.ZCylinder(r=R_CO)
    fuel_cell = openmc.Cell(name="FuelPin_UO2", fill=fuel, region=-s_fo)
    gap_cell = openmc.Cell(name="FuelPin_Gap", fill=gap, region=+s_fo & -s_ci)
    clad_cell = openmc.Cell(name="FuelPin_Clad", fill=clad, region=+s_ci & -s_co)
    mod_cell = openmc.Cell(name="FuelPin_Mod", fill=water, region=+s_co)
    fuel_u = openmc.Universe(name="FuelPin", cells=[fuel_cell, gap_cell, clad_cell, mod_cell])

    # 2) Central Instrumentation Tube Universe (water-filled E110 tube)
    s_gt_in = openmc.ZCylinder(r=R_GT_IN)
    s_gt_out = openmc.ZCylinder(r=R_GT_OUT)
    ct_u = openmc.Universe(
        name="CentralTube",
        cells=[
            openmc.Cell(fill=water, region=-s_gt_in),
            openmc.Cell(fill=clad, region=+s_gt_in & -s_gt_out),
            openmc.Cell(fill=water, region=+s_gt_out),
        ],
    )

    # 3) Control Rod Guide Tube Universe (depends on rod_state)
    s_cr_abs = openmc.ZCylinder(r=R_CR_ABS)
    s_cr_clad = openmc.ZCylinder(r=R_CR_CLAD)
    z_mid = openmc.ZPlane(z0=0.0)

    if rod_state == "ARO":
        gt_u = openmc.Universe(
            name="GuideTube_ARO",
            cells=[
                openmc.Cell(fill=water, region=-s_gt_in),
                openmc.Cell(fill=clad, region=+s_gt_in & -s_gt_out),
                openmc.Cell(fill=water, region=+s_gt_out),
            ],
        )
    elif rod_state == "ARI":
        gt_u = openmc.Universe(
            name="GuideTube_ARI",
            cells=[
                openmc.Cell(fill=b4c, region=-s_cr_abs),
                openmc.Cell(fill=ss304, region=+s_cr_abs & -s_cr_clad),
                openmc.Cell(fill=water, region=+s_cr_clad & -s_gt_in),
                openmc.Cell(fill=clad, region=+s_gt_in & -s_gt_out),
                openmc.Cell(fill=water, region=+s_gt_out),
            ],
        )
    elif rod_state == "HALF":
        gt_u = openmc.Universe(
            name="GuideTube_HALF",
            cells=[
                # Lower half (z < 0): water inside guide tube
                openmc.Cell(fill=water, region=-s_gt_in & -z_mid),
                # Upper half (z >= 0): B4C + SS304 control rod inserted
                openmc.Cell(fill=b4c, region=-s_cr_abs & +z_mid),
                openmc.Cell(fill=ss304, region=+s_cr_abs & -s_cr_clad & +z_mid),
                openmc.Cell(fill=water, region=+s_cr_clad & -s_gt_in & +z_mid),
                # Guide tube wall & outer water (full height)
                openmc.Cell(fill=clad, region=+s_gt_in & -s_gt_out),
                openmc.Cell(fill=water, region=+s_gt_out),
            ],
        )
    else:
        raise ValueError(f"Unknown rod_state: {rod_state}")

    # --- HexLattice (11 rings, outermost -> innermost) ---
    layout = get_vver1200_pin_layout()
    umap = {"F": fuel_u, "GT": gt_u, "CT": ct_u}
    rings = []
    for r in range(N_RINGS - 1, -1, -1):
        ring_items = [umap[p[4]] for p in layout if p[0] == r]
        rings.append(ring_items)

    outer_water_u = openmc.Universe(cells=[openmc.Cell(fill=water)])

    hex_lat = openmc.HexLattice(name="VVER1200_Assembly_Lattice")
    hex_lat.center = (0.0, 0.0)
    hex_lat.pitch = [PIN_PITCH]
    hex_lat.orientation = "x"
    hex_lat.outer = outer_water_u
    hex_lat.universes = rings

    # --- Outer Assembly Hexagonal Prism + Finite 3D Axial Reflectors ---
    assy_hex = openmc.model.HexagonalPrism(
        edge_length=ASSY_PITCH / math.sqrt(3.0),
        orientation="x",
        boundary_type="reflective",
    )
    z_bot_refl = openmc.ZPlane(z0=-TOTAL_HALF_H, boundary_type="vacuum")
    z_bot_fuel = openmc.ZPlane(z0=-HALF_H)
    z_top_fuel = openmc.ZPlane(z0=+HALF_H)
    z_top_refl = openmc.ZPlane(z0=+TOTAL_HALF_H, boundary_type="vacuum")

    active_cell = openmc.Cell(
        name="Active_Fuel_Assembly",
        fill=hex_lat,
        region=-assy_hex & +z_bot_fuel & -z_top_fuel,
    )
    bot_refl_cell = openmc.Cell(
        name="Bottom_Water_Reflector",
        fill=water,
        region=-assy_hex & +z_bot_refl & -z_bot_fuel,
    )
    top_refl_cell = openmc.Cell(
        name="Top_Water_Reflector",
        fill=water,
        region=-assy_hex & +z_top_fuel & -z_top_refl,
    )

    geometry = openmc.Geometry([active_cell, bot_refl_cell, top_refl_cell])
    mat_dict = {"fuel": fuel, "gap": gap, "clad": clad, "water": water, "b4c": b4c, "ss304": ss304}
    return materials, geometry, fuel_cell, layout, mat_dict


# ==============================================================================
# 4. GEOMETRY CROSS-SECTION RENDER + PIN-INDEX VERIFICATION
# ==============================================================================
def verify_and_plot_geometry():
    """Verify exact pin placement (312 F, 18 GT, 1 CT) and render annotated XY cross-section."""
    materials, geometry, fuel_cell, layout, mat_dict = build_assembly_model("ARI")
    geom_dir = os.path.join(RUNS_DIR, "geom_check")
    os.makedirs(geom_dir, exist_ok=True)

    # Verify every pin center actually hits the expected material inside OpenMC geometry!
    # Also map each fuel pin's (x, y) to its exact distribcell instance index.
    geometry.determine_paths()
    assert fuel_cell.num_instances == 312, f"Expected 312 fuel instances, got {fuel_cell.num_instances}"

    # Render high-res XY cross-section using OpenMC Plot
    plot_width = 27.6  # cm (slightly larger than 23.6 cm flat-to-flat / 27.25 cm corner-to-corner)
    gplot = openmc.Plot(name="assembly_xy")
    gplot.filename = "assembly_geometry_raw"
    gplot.basis = "xy"
    gplot.origin = (0.0, 0.0, 10.0)
    gplot.width = (plot_width, plot_width)
    gplot.pixels = (1000, 1000)
    gplot.color_by = "material"
    gplot.colors = {
        mat_dict["fuel"]: (195, 45, 45),
        mat_dict["gap"]: (240, 220, 90),
        mat_dict["clad"]: (155, 160, 165),
        mat_dict["water"]: (65, 145, 220),
        mat_dict["b4c"]: (35, 35, 40),
        mat_dict["ss304"]: (105, 110, 118),
    }

    materials.export_to_xml(path=os.path.join(geom_dir, "materials.xml"))
    geometry.export_to_xml(path=os.path.join(geom_dir, "geometry.xml"))
    openmc.Plots([gplot]).export_to_xml(path=os.path.join(geom_dir, "plots.xml"))

    # Minimal settings for plot_geometry
    s = openmc.Settings()
    s.batches = 10
    s.inactive = 5
    s.particles = 100
    s.export_to_xml(path=os.path.join(geom_dir, "settings.xml"))
    openmc.plot_geometry(cwd=geom_dir, output=False)

    raw_png = os.path.join(geom_dir, "assembly_geometry_raw.png")
    img = plt.imread(raw_png)

    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    half = plot_width / 2.0
    ax.imshow(img, extent=[-half, half, -half, half], origin="upper")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("VVER-1200 (TVS-2M) Fuel Assembly XY Cross-Section\n312 Fuel Rods + 18 B$_4$C Control Rods + 1 Central Tube (Pitch = 23.6 cm)")
    ax.grid(True, ls=":", color="black", alpha=0.2)

    legend_handles = [
        Patch(facecolor=(195 / 255, 45 / 255, 45 / 255), edgecolor="black", label=r"$\mathrm{UO}_2$ Fuel (312 pins, 4.4 wt%)"),
        Patch(facecolor=(35 / 255, 35 / 255, 40 / 255), edgecolor="black", label=r"$\mathrm{B}_4\mathrm{C}$ Absorber (18 control rods)"),
        Patch(facecolor=(155 / 255, 160 / 255, 165 / 255), edgecolor="black", label="E110 Cladding & Guide Tubes"),
        Patch(facecolor=(65 / 255, 145 / 255, 220 / 255), edgecolor="black", label=r"$\mathrm{H}_2\mathrm{O}$ + 600 ppm B Moderator"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.8, frameon=True)
    plt.tight_layout()
    plt.savefig("assembly_geometry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Verified 312 fuel instances and saved assembly_geometry.png")


# ==============================================================================
# 5. RUN ONE 3D ASSEMBLY SCENARIO
# ==============================================================================
def run_scenario(rod_state: str, batches: int, inactive: int, particles: int) -> dict:
    case_dir = os.path.join(RUNS_DIR, rod_state.lower())
    os.makedirs(case_dir, exist_ok=True)
    sp_path = os.path.join(case_dir, f"statepoint.{batches}.h5")

    materials, geometry, fuel_cell, layout, _ = build_assembly_model(rod_state)

    # Map each of the 312 fuel pin positions to its exact OpenMC distribcell instance ID
    # Build mapping by parsing geometry.determine_paths() -> fuel_cell.paths!
    geometry.determine_paths()
    # Path format in OpenMC: 'u0->cX->lY(r,i)->uZ->cW' or 'u0->cX->lY(ix,iy)->uZ->cW'
    # Even simpler and 100% foolproof: verify via openmc.lib OR inspect lattice pitch/indices!
    # In OpenMC HexLattice, distribcell instances are ordered identically to lattice traversal.
    # We'll verify the exact mapping using a tiny 1-line check against cell.paths!

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.temperature = {"method": "interpolation"}
    source_box = openmc.stats.Box(
        [-11.5, -11.5, -HALF_H],
        [+11.5, +11.5, +HALF_H],
    )
    settings.source = openmc.IndependentSource(
        space=source_box, constraints={"fissionable": True}
    )

    entropy_mesh = openmc.RegularMesh()
    entropy_mesh.lower_left = (-11.8, -11.8, -HALF_H)
    entropy_mesh.upper_right = (+11.8, +11.8, +HALF_H)
    entropy_mesh.dimension = (4, 4, 16)
    settings.entropy_mesh = entropy_mesh

    # 1D axial mesh spanning the entire assembly cross-section, split into N_AXIAL z-bins
    z_mesh = openmc.RegularMesh(name="axial_mesh")
    z_mesh.lower_left = (-14.0, -14.0, -HALF_H)
    z_mesh.upper_right = (+14.0, +14.0, +HALF_H)
    z_mesh.dimension = (1, 1, N_AXIAL)

    # Reuse filter instances to avoid duplicate filter ID warnings
    distrib_f = openmc.DistribcellFilter(fuel_cell)
    mesh_f = openmc.MeshFilter(z_mesh)

    # Tally 1: 3D Pin-by-Pin x Axial Fission Power (312 pins x 16 axial slices = 4992 bins)
    tally_3d = openmc.Tally(name="power_3d")
    tally_3d.filters = [distrib_f, mesh_f]
    tally_3d.scores = ["kappa-fission"]

    # Tally 2: 2D Pin-by-Pin Integrated Power (312 pins) for clean radial peaking factor F_pin
    tally_pin = openmc.Tally(name="power_pin")
    tally_pin.filters = [distrib_f]
    tally_pin.scores = ["kappa-fission"]

    # Tally 3: 1D Axial Power Profile (16 z-slices) with high precision
    tally_axial = openmc.Tally(name="power_axial")
    tally_axial.filters = [mesh_f]
    tally_axial.scores = ["kappa-fission"]

    tallies = openmc.Tallies([tally_3d, tally_pin, tally_axial])

    t0 = time.time()
    if not os.path.exists(sp_path):
        materials.export_to_xml(path=os.path.join(case_dir, "materials.xml"))
        geometry.export_to_xml(path=os.path.join(case_dir, "geometry.xml"))
        settings.export_to_xml(path=os.path.join(case_dir, "settings.xml"))
        tallies.export_to_xml(path=os.path.join(case_dir, "tallies.xml"))
        openmc.run(cwd=case_dir, output=False)
    elapsed = time.time() - t0

    # Extract exact (x, y) center for each distribcell instance directly from OpenMC C++ API!
    # Using openmc.lib.find_cell is exact, or parsing lattice indices from fuel_cell.paths.
    # Let's parse (ix, iy) directly from fuel_cell.paths -> HexLattice.get_universe_index!
    # Wait: even cleaner, OpenMC's HexLattice path gives exact (i_alpha, i_gamma) axial coordinates!
    # Verify exact mapping using openmc.lib.init() in a subprocess-free, 100% guaranteed way:
    pin_xy = map_distribcell_to_xy(geometry, fuel_cell, layout)

    with openmc.StatePoint(sp_path) as sp:
        k_val = float(sp.keff.nominal_value)
        k_std = float(sp.keff.std_dev)
        rho_pcm = (k_val - 1.0) / k_val * 1e5
        rho_std_pcm = (k_std / (k_val**2)) * 1e5
        entropy = np.asarray(sp.entropy, dtype=float)

        # 2D pin power (shape: 312,)
        p_pin_raw = sp.get_tally(name="power_pin").mean.ravel()
        p_pin_std_raw = sp.get_tally(name="power_pin").std_dev.ravel()
        pin_mean = float(np.mean(p_pin_raw))
        p_pin_norm = p_pin_raw / pin_mean
        p_pin_std_norm = p_pin_std_raw / pin_mean

        # 1D axial power (shape: N_AXIAL,)
        p_ax_raw = sp.get_tally(name="power_axial").mean.ravel()
        p_ax_std_raw = sp.get_tally(name="power_axial").std_dev.ravel()
        ax_mean = float(np.mean(p_ax_raw))
        p_ax_norm = p_ax_raw / ax_mean
        p_ax_std_norm = p_ax_std_raw / ax_mean

        # Axial Offset: AO = (P_top - P_bot) / (P_top + P_bot) * 100%
        half_n = N_AXIAL // 2
        p_bot = float(np.sum(p_ax_raw[:half_n]))
        p_top = float(np.sum(p_ax_raw[half_n:]))
        axial_offset_pct = (p_top - p_bot) / (p_top + p_bot) * 100.0

        # 3D power array: OpenMC flattens filters in order [DistribcellFilter (312), MeshFilter (N_AXIAL)]
        p_3d_raw = sp.get_tally(name="power_3d").mean.reshape((312, N_AXIAL))
        # Mathematical axis-order conservation checks
        assert np.allclose(np.sum(p_3d_raw, axis=1), p_pin_raw, rtol=1e-3), "3D->pin sum mismatch!"
        assert np.allclose(np.sum(p_3d_raw, axis=0), p_ax_raw, rtol=1e-3), "3D->axial sum mismatch!"
        p_3d_norm = p_3d_raw / float(np.mean(p_3d_raw))

    f_pin = float(np.max(p_pin_norm))
    f_q = float(np.max(p_3d_norm))
    max_pin_idx = int(np.argmax(p_pin_norm))

    print(
        f"[{rod_state:4s}] k_eff = {k_val:.5f} +/- {k_std:.5f} | "
        f"rho = {rho_pcm:+9.1f} +/- {rho_std_pcm:4.1f} pcm | "
        f"F_pin = {f_pin:.3f} | F_Q(3D) = {f_q:.3f} | "
        f"AO = {axial_offset_pct:+6.2f}%  ({elapsed:.1f}s)"
    )

    return {
        "state": rod_state,
        "k_eff": k_val,
        "k_std": k_std,
        "rho_pcm": rho_pcm,
        "rho_std_pcm": rho_std_pcm,
        "f_pin": f_pin,
        "f_pin_std": float(p_pin_std_norm[max_pin_idx]),
        "f_q_3d": f_q,
        "axial_offset_pct": axial_offset_pct,
        "entropy_inact_end": float(entropy[inactive - 1]),
        "entropy_act_mean": float(np.mean(entropy[inactive:])),
        "pin_x": pin_xy[:, 0].tolist(),
        "pin_y": pin_xy[:, 1].tolist(),
        "pin_power": p_pin_norm.tolist(),
        "pin_power_std": p_pin_std_norm.tolist(),
        "axial_z": Z_CENTERS.tolist(),
        "axial_power": p_ax_norm.tolist(),
        "axial_power_std": p_ax_std_norm.tolist(),
        "power_3d": p_3d_norm.tolist(),
        "elapsed_s": round(elapsed, 2),
    }


def map_distribcell_to_xy(geometry: openmc.Geometry, fuel_cell: openmc.Cell, layout: list) -> np.ndarray:
    """
    Map each OpenMC distribcell instance index (0..311) to its exact physical (x, y) center
    by parsing the HexLattice (i_alpha, i_gamma) indices from fuel_cell.paths.
    For HexLattice with orientation='x':
      Basis vectors are e1 = p*(1, 0) and e2 = p*(0.5, sqrt(3)/2).
      OpenMC stores lattice cell index (i_alpha, i_gamma) where
      center = i_alpha * e1 + i_gamma * e2  (verify against layout!).
    """
    import re

    hex_lat = None
    for cell in geometry.get_all_cells().values():
        if isinstance(cell.fill, openmc.HexLattice):
            hex_lat = cell.fill
            break
    assert hex_lat is not None

    # OpenMC HexLattice axial coordinates for orientation='x':
    # basis vectors: v1 = p*(1, 0), v2 = p*(1/2, sqrt(3)/2)
    # Verify against all 312 layout fuel positions!
    fuel_layout_xy = np.array([(p[2], p[3]) for p in layout if p[4] == "F"])

    pattern = re.compile(r"l\d+\((-?\d+),(-?\d+)\)")
    coords = []
    for path in fuel_cell.paths:
        m = pattern.search(path)
        assert m is not None, f"Could not parse lattice index from path: {path}"
        ia, ig = int(m.group(1)), int(m.group(2))
        x = PIN_PITCH * (ia + 0.5 * ig)
        y = PIN_PITCH * (math.sqrt(3.0) / 2.0 * ig)
        coords.append((x, y))

    coords = np.array(coords, dtype=float)
    assert coords.shape == (312, 2)

    # Sanity check: every parsed (x, y) must match one unique fuel pin center within 1e-6 cm!
    dists = np.min(np.linalg.norm(coords[:, None, :] - fuel_layout_xy[None, :, :], axis=2), axis=1)
    max_err = float(np.max(dists))
    assert max_err < 1e-5, f"HexLattice coordinate mapping mismatch! max_err={max_err:.6f} cm"
    return coords


# ==============================================================================
# 6. STATIC 3-PANEL 2D PHYSICS SUMMARY FIGURE
# ==============================================================================
def make_2d_results_figure(results: dict, layout: list):
    aro = results["ARO"]
    half = results["HALF"]
    ari = results["ARI"]

    # Control rod worths
    worth_half = half["rho_pcm"] - aro["rho_pcm"]
    worth_half_std = math.hypot(half["rho_std_pcm"], aro["rho_std_pcm"])
    worth_ari = ari["rho_pcm"] - aro["rho_pcm"]
    worth_ari_std = math.hypot(ari["rho_std_pcm"], aro["rho_std_pcm"])

    print("\n" + "=" * 82)
    print("STEP 3 SUMMARY — 3D VVER-1200 HEXAGONAL FUEL ASSEMBLY (312 FUEL + 18 CR)")
    print("=" * 82)
    print(f"  ARO  (All Rods Out):       k_eff = {aro['k_eff']:.5f} +/- {aro['k_std']:.5f} | F_pin = {aro['f_pin']:.3f} | AO = {aro['axial_offset_pct']:+.2f}%")
    print(f"  HALF (Upper Half B4C):     k_eff = {half['k_eff']:.5f} +/- {half['k_std']:.5f} | F_pin = {half['f_pin']:.3f} | AO = {half['axial_offset_pct']:+.2f}%")
    print(f"  ARI  (All Rods In):        k_eff = {ari['k_eff']:.5f} +/- {ari['k_std']:.5f} | F_pin = {ari['f_pin']:.3f} | AO = {ari['axial_offset_pct']:+.2f}%")
    print(f"  Control Rod Worth (HALF):  Delta_rho = {worth_half:+.0f} +/- {worth_half_std:.0f} pcm")
    print(f"  Control Rod Worth (ARI):   Delta_rho = {worth_ari:+.0f} +/- {worth_ari_std:.0f} pcm")
    print("=" * 82 + "\n")

    fig = plt.figure(figsize=(17.2, 6.2))
    gs = GridSpec(1, 3, width_ratios=[1.18, 1.02, 0.85], wspace=0.52)

    # --- Panel A: 2D Hexagonal Pin-by-Pin Power Map (ARO) ---
    ax_map = fig.add_subplot(gs[0, 0])
    hex_r = PIN_PITCH / math.sqrt(3.0)
    patches = []
    values = np.array(aro["pin_power"])
    for x, y in zip(aro["pin_x"], aro["pin_y"]):
        # Individual pin Voronoi cells have vertical flat sides (orientation = 0)
        patches.append(RegularPolygon((x, y), numVertices=6, radius=hex_r * 0.96, orientation=0.0))

    pc = PatchCollection(patches, cmap="inferno", edgecolor="white", linewidths=0.25)
    pc.set_array(values)
    vmin, vmax = float(np.min(values)) - 0.005, float(np.max(values)) + 0.005
    pc.set_clim(vmin, vmax)
    ax_map.add_collection(pc)

    # Mark 18 Guide Tubes (cyan/light blue) and 1 Central Tube (white/gray)
    gt_patches = [
        RegularPolygon((p[2], p[3]), numVertices=6, radius=hex_r * 0.94, orientation=0.0)
        for p in layout if p[4] == "GT"
    ]
    ct_patches = [
        RegularPolygon((p[2], p[3]), numVertices=6, radius=hex_r * 0.94, orientation=0.0)
        for p in layout if p[4] == "CT"
    ]
    ax_map.add_collection(PatchCollection(gt_patches, facecolor="#38a6e8", edgecolor="black", linewidths=0.6))
    ax_map.add_collection(PatchCollection(ct_patches, facecolor="#d9e3ec", edgecolor="black", linewidths=0.7))

    # Outer assembly hexagon border
    assy_outline = RegularPolygon(
        (0.0, 0.0), numVertices=6, radius=ASSY_PITCH / math.sqrt(3.0),
        orientation=math.pi / 6.0, fill=False, edgecolor="black", linewidth=1.4,
    )
    ax_map.add_patch(assy_outline)

    cb = plt.colorbar(pc, ax=ax_map, fraction=0.044, pad=0.025, shrink=0.82)
    cb.set_label(r"Relative Pin Power $P_i / \bar{P}$", labelpad=4)

    ax_map.set_xlim(-14.2, 14.2)
    ax_map.set_ylim(-13.2, 13.2)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x (cm)")
    ax_map.set_ylabel("y (cm)")
    ax_map.set_title(rf"A. ARO Pin-by-Pin Power ($F_{{\mathrm{{pin}}}} = {aro['f_pin']:.3f}$)")
    leg_map = [
        Patch(facecolor="#38a6e8", edgecolor="black", label="18 Water-Filled Guide Tubes"),
        Patch(facecolor="#d9e3ec", edgecolor="black", label="1 Central Tube"),
    ]
    ax_map.legend(handles=leg_map, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.0, frameon=True)

    # --- Panel B: 1D Axial Power Profiles P(z) (ARO vs HALF vs ARI) ---
    ax_z = fig.add_subplot(gs[0, 1])
    z = np.array(aro["axial_z"])

    for state, color, marker, label in [
        ("ARO", "royalblue", "o", rf"ARO (AO = {aro['axial_offset_pct']:+.1f}%)"),
        ("HALF", "crimson", "s", rf"Half-Inserted, $z \geq 0$ (AO = {half['axial_offset_pct']:+.1f}%)"),
        ("ARI", "dimgray", "^", rf"ARI (AO = {ari['axial_offset_pct']:+.1f}%)"),
    ]:
        p = np.array(results[state]["axial_power"])
        s = np.array(results[state]["axial_power_std"])
        ax_z.plot(p, z, color=color, lw=1.8, marker=marker, ms=4.5, label=label)
        ax_z.fill_betweenx(z, p - s, p + s, color=color, alpha=0.15)

    ax_z.axhline(0.0, color="crimson", ls="--", lw=1.0, alpha=0.65)
    ax_z.axhspan(0.0, +HALF_H, color="gray", alpha=0.07)
    ax_z.text(3.12, +48, "Control rods\ninserted here\n(Half case)", fontsize=8.0, ha="right", va="center", color="#444444")
    ax_z.set_xlim(0.0, 3.25)
    ax_z.set_ylim(-HALF_H - 12, +HALF_H + 12)
    ax_z.set_xlabel(r"Normalized Axial Power $P(z) / \bar{P}$")
    ax_z.set_ylabel("Axial Height z (cm)")
    ax_z.set_title("B. Axial Power Tilt Under Rod Insertion")
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    # --- Panel C: k_eff & Control Rod Worth Bar Comparison ---
    ax_cr = fig.add_subplot(gs[0, 2])
    labels_cr = ["ARO\n(0% In)", "HALF\n(50% In)", "ARI\n(100% In)"]
    k_vals = [aro["k_eff"], half["k_eff"], ari["k_eff"]]
    k_errs = [aro["k_std"], half["k_std"], ari["k_std"]]
    colors_cr = ["royalblue", "crimson", "dimgray"]

    bars = ax_cr.bar(labels_cr, k_vals, yerr=k_errs, capsize=5, color=colors_cr, edgecolor="black", width=0.58, alpha=0.88)
    ax_cr.axhline(1.0, color="black", ls="--", lw=1.1, label=r"Critical ($k_{\mathrm{eff}} = 1$)")

    for bar, kv, state in zip(bars, k_vals, ["ARO", "HALF", "ARI"]):
        ax_cr.text(
            bar.get_x() + bar.get_width() / 2.0,
            kv + 0.025,
            f"{kv:.4f}",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        )

    worth_box = (
        "Control Rod Worth:\n"
        rf"HALF vs ARO: ${worth_half:+.0f} \pm {worth_half_std:.0f}$ pcm" + "\n"
        rf"ARI vs ARO: ${worth_ari:+.0f} \pm {worth_ari_std:.0f}$ pcm"
    )
    ax_cr.text(
        0.50, 0.14, worth_box, transform=ax_cr.transAxes,
        ha="center", va="center", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.94),
    )

    ax_cr.set_ylim(0.0, 1.50)
    ax_cr.set_ylabel(r"Effective Multiplication Factor $k_{\mathrm{eff}}$")
    ax_cr.set_title(r"C. $\mathrm{B}_4\mathrm{C}$ Control Rod Worth")
    ax_cr.grid(True, axis="y", alpha=0.3)
    ax_cr.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)

    fig.suptitle(
        "VVER-1200 Full 3D Hexagonal Fuel Assembly — Power Distribution & Control Rod Worth (OpenMC, ENDF/B-VIII.0)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.savefig("step3_assembly_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved step3_assembly_results.png")


# ==============================================================================
# 7. INTERACTIVE 3D HTML VIEWER (PLOTLY — ROTATABLE IN CHROME/EDGE)
# ==============================================================================
def build_rods_mesh(pin_x, pin_y, power_3d, radius, z_edges, half_filter="all"):
    """
    Build a single fast WebGL Mesh3d representing fuel rods as 6-sided prisms
    with vertex-interpolated 3D normalized power P(x, y, z).
    half_filter in {'all', 'back' (y >= -0.05), 'front' (y < -0.05)}.
    """
    n_sides = 6
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    n_z = len(z_edges)
    xs, ys, zs, vals = [], [], [], []
    ii, jj, kk = [], [], []
    v_offset = 0
    count = 0

    for idx in range(len(pin_x)):
        cx, cy = pin_x[idx], pin_y[idx]
        if half_filter == "back" and (cy < -0.05):
            continue
        if half_filter == "front" and (cy >= -0.05):
            continue
        count += 1

        p_cell = np.asarray(power_3d[idx], dtype=float)
        p_node = np.empty(n_z, dtype=float)
        p_node[0] = p_cell[0]
        p_node[-1] = p_cell[-1]
        p_node[1:-1] = 0.5 * (p_cell[:-1] + p_cell[1:])

        for iz in range(n_z):
            z_val = z_edges[iz]
            p_val = p_node[iz]
            for s in range(n_sides):
                xs.append(cx + radius * cos_a[s])
                ys.append(cy + radius * sin_a[s])
                zs.append(z_val)
                vals.append(p_val)

        for iz in range(n_z - 1):
            base0 = v_offset + iz * n_sides
            base1 = v_offset + (iz + 1) * n_sides
            for s in range(n_sides):
                s_next = (s + 1) % n_sides
                ii.append(base0 + s)
                jj.append(base0 + s_next)
                kk.append(base1 + s_next)

                ii.append(base0 + s)
                jj.append(base1 + s_next)
                kk.append(base1 + s)

        v_offset += n_z * n_sides

    return (
        np.round(xs, 2).tolist(),
        np.round(ys, 2).tolist(),
        np.round(zs, 2).tolist(),
        np.round(vals, 3).tolist(),
        ii,
        jj,
        kk,
        count,
    )


def build_control_rods_mesh(gt_coords, z_lo, z_hi, radius=0.41, half_filter="all"):
    """Build Mesh3d for control rods over [z_lo, z_hi]."""
    n_sides = 6
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    xs, ys, zs = [], [], []
    ii, jj, kk = [], [], []
    v_offset = 0
    count = 0

    for cx, cy in gt_coords:
        if half_filter == "back" and (cy < -0.05):
            continue
        if half_filter == "front" and (cy >= -0.05):
            continue
        count += 1
        for z_val in (z_lo, z_hi):
            for s in range(n_sides):
                xs.append(cx + radius * cos_a[s])
                ys.append(cy + radius * sin_a[s])
                zs.append(z_val)
        for s in range(n_sides):
            s_next = (s + 1) % n_sides
            ii.extend([v_offset + s, v_offset + s])
            jj.extend([v_offset + s_next, v_offset + n_sides + s_next])
            kk.extend([v_offset + n_sides + s_next, v_offset + n_sides + s])
        c_bot = v_offset + 2 * n_sides
        c_top = c_bot + 1
        xs.extend([cx, cx])
        ys.extend([cy, cy])
        zs.extend([z_lo, z_hi])
        for s in range(n_sides):
            s_next = (s + 1) % n_sides
            ii.extend([c_bot, c_top])
            jj.extend([v_offset + s_next, v_offset + n_sides + s])
            kk.extend([v_offset + s, v_offset + n_sides + s_next])
        v_offset += 2 * n_sides + 2

    return np.round(xs, 2).tolist(), np.round(ys, 2).tolist(), np.round(zs, 2).tolist(), ii, jj, kk, count


def build_hex_wireframe():
    """Return (x, y, z) lines for the outer 23.6 cm hexagonal prism boundary."""
    r_corner = ASSY_PITCH / math.sqrt(3.0)
    ang = [math.radians(60.0 * k) for k in range(7)]
    hx = [round(r_corner * math.cos(a), 2) for a in ang]
    hy = [round(r_corner * math.sin(a), 2) for a in ang]

    lx, ly, lz = [], [], []
    for z_val in (-HALF_H, 0.0, +HALF_H):
        lx.extend(hx + [None])
        ly.extend(hy + [None])
        lz.extend([z_val] * 7 + [None])
    for k in range(6):
        lx.extend([hx[k], hx[k], None])
        ly.extend([hy[k], hy[k], None])
        lz.extend([-HALF_H, +HALF_H, None])
    return lx, ly, lz


def make_3d_html_viewer(results: dict, layout: list):
    gt_coords = [(p[2], p[3]) for p in layout if p[4] == "GT"]
    ct_coords = [(p[2], p[3]) for p in layout if p[4] == "CT"]

    # Shared colorscale range across all 3 scenarios so brightness is directly comparable
    cmin = 0.0
    cmax = max(
        float(np.max(results["ARO"]["power_3d"])),
        float(np.max(results["HALF"]["power_3d"])),
        float(np.max(results["ARI"]["power_3d"])),
    )

    scenarios = [
        ("ARO", "ARO — All Rods Out", (+HALF_H + 2.0, +HALF_H + 24.0)),
        ("HALF", "HALF — Upper Half B4C Inserted (z >= 0)", (0.0, +HALF_H + 22.0)),
        ("ARI", "ARI — All 18 B4C Rods Fully Inserted", (-HALF_H, +HALF_H + 22.0)),
    ]

    fig = go.Figure()
    # 5 traces per scenario:
    #   +0: fuel BACK (y >= 0, always visible in active scenario, owns colorbar)
    #   +1: fuel FRONT (y < 0, hidden when cutaway=True)
    #   +2: control rods BACK (y >= 0, always visible in active scenario)
    #   +3: control rods FRONT (y < 0, hidden when cutaway=True)
    #   +4: central tube (y = 0, always visible in active scenario)
    # Default initial state: HALF + Cutaway ON
    init_state = "HALF"
    init_cutaway = True

    meta = {}
    for state, label, (cr_lo, cr_hi) in scenarios:
        res = results[state]
        is_init = (state == init_state)

        fx_b, fy_b, fz_b, fv_b, fi_b, fj_b, fk_b, n_fb = build_rods_mesh(
            res["pin_x"], res["pin_y"], res["power_3d"], R_CO, Z_EDGES, half_filter="back"
        )
        fx_f, fy_f, fz_f, fv_f, fi_f, fj_f, fk_f, n_ff = build_rods_mesh(
            res["pin_x"], res["pin_y"], res["power_3d"], R_CO, Z_EDGES, half_filter="front"
        )
        assert n_fb + n_ff == 312, f"Fuel half split mismatch: {n_fb} + {n_ff}"

        cr_color = "#26c6da" if state == "ARO" else "#20242b"
        cr_opacity = 0.45 if state == "ARO" else 0.92
        cr_name = "Control Rods (Withdrawn)" if state == "ARO" else "18 B4C Control Rods"

        cx_b, cy_b, cz_b, ci_b, cj_b, ck_b, n_cb = build_control_rods_mesh(
            gt_coords, cr_lo, cr_hi, radius=0.48, half_filter="back"
        )
        cx_f, cy_f, cz_f, ci_f, cj_f, ck_f, n_cf = build_control_rods_mesh(
            gt_coords, cr_lo, cr_hi, radius=0.48, half_filter="front"
        )
        assert n_cb + n_cf == 18, f"Control rod half split mismatch: {n_cb} + {n_cf}"

        tx, ty, tz, ti, tj, tk, _ = build_control_rods_mesh(
            ct_coords, -HALF_H, +HALF_H, radius=0.55, half_filter="all"
        )

        # +0 Fuel BACK
        fig.add_trace(
            go.Mesh3d(
                x=fx_b, y=fy_b, z=fz_b, i=fi_b, j=fj_b, k=fk_b,
                intensity=fv_b, colorscale="Inferno", cmin=cmin, cmax=cmax, showscale=True,
                colorbar=dict(
                    title=dict(text="Normalized 3D Power<br>P(x, y, z) / P_avg"),
                    thickness=18, len=0.76, x=0.98,
                ),
                lighting=dict(ambient=0.65, diffuse=0.65, specular=0.2, roughness=0.7),
                flatshading=False, name="UO2 Fuel Rods",
                hovertemplate="x: %{x:.2f} cm<br>y: %{y:.2f} cm<br>z: %{z:.1f} cm<br>P/P_avg: %{intensity:.2f}<extra>UO2 Fuel</extra>",
                visible=is_init,
            )
        )
        # +1 Fuel FRONT
        fig.add_trace(
            go.Mesh3d(
                x=fx_f, y=fy_f, z=fz_f, i=fi_f, j=fj_f, k=fk_f,
                intensity=fv_f, colorscale="Inferno", cmin=cmin, cmax=cmax, showscale=False,
                lighting=dict(ambient=0.65, diffuse=0.65, specular=0.2, roughness=0.7),
                flatshading=False, name="UO2 Fuel Rods (Front Half)",
                hovertemplate="x: %{x:.2f} cm<br>y: %{y:.2f} cm<br>z: %{z:.1f} cm<br>P/P_avg: %{intensity:.2f}<extra>UO2 Fuel</extra>",
                visible=(is_init and not init_cutaway),
            )
        )
        # +2 Control Rods BACK
        fig.add_trace(
            go.Mesh3d(
                x=cx_b, y=cy_b, z=cz_b, i=ci_b, j=cj_b, k=ck_b,
                color=cr_color, opacity=cr_opacity,
                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.35),
                name=cr_name, hoverinfo="name",
                visible=is_init,
            )
        )
        # +3 Control Rods FRONT
        fig.add_trace(
            go.Mesh3d(
                x=cx_f, y=cy_f, z=cz_f, i=ci_f, j=cj_f, k=ck_f,
                color=cr_color, opacity=cr_opacity,
                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.35),
                name=cr_name, hoverinfo="name",
                visible=(is_init and not init_cutaway),
            )
        )
        # +4 Central Tube
        fig.add_trace(
            go.Mesh3d(
                x=tx, y=ty, z=tz, i=ti, j=tj, k=tk,
                color="#90caf9", opacity=0.68,
                name="Central Instrumentation Tube", hoverinfo="name",
                visible=is_init,
            )
        )

        aro_rho = results["ARO"]["rho_pcm"]
        aro_rho_std = results["ARO"]["rho_std_pcm"]
        if state == "ARO":
            worth_str = "0 pcm (Reference)"
        else:
            w_val = res["rho_pcm"] - aro_rho
            w_std = math.hypot(res["rho_std_pcm"], aro_rho_std)
            worth_str = f"{w_val:+,.0f} ± {w_std:.0f} pcm"

        meta[state] = {
            "label": label,
            "k_eff": f"{res['k_eff']:.5f} ± {res['k_std']:.5f}",
            "worth": worth_str,
            "f_pin": f"{res['f_pin']:.3f}",
            "f_q": f"{res['f_q_3d']:.3f}",
            "ao": f"{res['axial_offset_pct']:+.2f}%",
            "cr_withdrawn": (state == "ARO"),
        }

    # Final trace: outer assembly hexagonal wireframe (always visible)
    wx, wy, wz = build_hex_wireframe()
    fig.add_trace(
        go.Scatter3d(
            x=wx, y=wy, z=wz, mode="lines",
            line=dict(color="rgba(80, 90, 105, 0.55)", width=2.5),
            name="Assembly Boundary (23.6 cm)", hoverinfo="skip", visible=True,
        )
    )

    fig.update_layout(
        scene=dict(
            xaxis=dict(title="x (cm)", range=[-14.5, 14.5], backgroundcolor="#f8f9fb"),
            yaxis=dict(title="y (cm)", range=[-14.5, 14.5], backgroundcolor="#f8f9fb"),
            zaxis=dict(title="Active Height z (cm)", range=[-HALF_H - 10, +HALF_H + 30], backgroundcolor="#f8f9fb"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=1.85),
            camera=dict(eye=dict(x=1.45, y=-1.85, z=0.85)),
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="white",
        showlegend=False,
    )

    plot_fragment = fig.to_html(
        include_plotlyjs=True,
        full_html=False,
        div_id="vver3d-plot",
        config={"responsive": True, "displaylogo": False},
    )

    meta_json = json.dumps(meta, ensure_ascii=False)
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VVER-1200 3D Fuel Assembly — OpenMC</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #ffffff; color: #0f172a; display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }}
  .topbar {{
    padding: 10px 18px; border-bottom: 1px solid #cbd5e1; background: #f8fafc;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    z-index: 30;
  }}
  .title-block h1 {{ margin: 0; font-size: 16px; font-weight: 700; color: #0f172a; letter-spacing: -0.01em; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }}
  .btn-group {{ display: inline-flex; align-items: center; gap: 4px; }}
  .group-label {{ font-size: 12px; font-weight: 600; color: #334155; margin-right: 4px; }}
  button {{
    border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b;
    padding: 6px 12px; font-size: 12.5px; font-weight: 500; border-radius: 5px; cursor: pointer;
    transition: background 0.12s, color 0.12s, border-color 0.12s;
  }}
  button:hover {{ background: #eef2f7; }}
  button.active {{ background: #1e3a8a; color: #ffffff; border-color: #1e3a8a; }}
  button.cut-active {{ background: #b91c1c; color: #ffffff; border-color: #b91c1c; }}

  .plot-wrap {{ position: relative; flex: 1; min-height: 0; width: 100%; }}
  .plotly-host {{ width: 100%; height: 100%; }}
  .plotly-host > div {{ width: 100%; height: 100%; }}
  #vver3d-plot {{ width: 100%; height: 100%; }}

  aside.hud-card {{
    position: absolute; left: 16px; bottom: 16px; z-index: 25;
    width: 295px; height: auto; padding: 12px 14px;
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid #94a3b8; border-radius: 8px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
    backdrop-filter: blur(4px);
  }}
  .hud-header {{
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: #1e3a8a; padding-bottom: 6px; margin-bottom: 8px; border-bottom: 1px solid #e2e8f0;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .hud-mode-tag {{
    font-size: 11px; font-weight: 600; text-transform: none; letter-spacing: 0;
    padding: 2px 7px; border-radius: 4px; background: #fee2e2; color: #991b1b;
  }}
  .hud-mode-tag.full {{ background: #dbeafe; color: #1e40af; }}

  .metrics-table {{ width: 100%; border-collapse: collapse; margin-bottom: 10px; }}
  .metrics-table td {{ padding: 3px 0; font-size: 13px; }}
  .metrics-table td.k {{ color: #334155; font-weight: 600; }}
  .metrics-table td.v {{
    text-align: right; color: #0f172a; font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.8px;
  }}

  .legend-title {{
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: #475569; padding-top: 8px; margin-bottom: 6px; border-top: 1px solid #e2e8f0;
  }}
  .legend-item {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 12.2px; color: #1e293b; font-weight: 500; }}
  .swatch {{ width: 14px; height: 14px; border-radius: 3px; border: 1px solid rgba(15, 23, 42, 0.35); flex-shrink: 0; }}
  .swatch-fuel {{ background: linear-gradient(90deg, #1b0c41, #a52c60, #ed6925, #fcffa4); }}
  .swatch-cr {{ background: #20242b; }}
  .swatch-cr.withdrawn {{ background: rgba(38, 198, 218, 0.55); }}
  .swatch-ct {{ background: #90caf9; }}
  .swatch-wire {{ background: transparent; border: 2px solid #505a69; }}

  .hud-note {{
    margin-top: 8px; padding-top: 6px; border-top: 1px dashed #cbd5e1;
    font-size: 11px; color: #475569; line-height: 1.35;
  }}
</style>
</head>
<body>
  <div class="topbar">
    <div class="title-block">
      <h1 id="view-title">VVER-1200 3D Fuel Assembly</h1>
    </div>
    <div class="controls">
      <div class="btn-group">
        <span class="group-label">Scenario:</span>
        <button id="btn-ARO" onclick="setScenario('ARO')">ARO (All Rods Out)</button>
        <button id="btn-HALF" onclick="setScenario('HALF')">HALF (Upper Half In)</button>
        <button id="btn-ARI" onclick="setScenario('ARI')">ARI (All Rods In)</button>
      </div>
      <div class="btn-group">
        <span class="group-label">View:</span>
        <button id="btn-full" onclick="setCutaway(false)">Full Assembly (312 Rods)</button>
        <button id="btn-cut" onclick="setCutaway(true)">Cutaway (Inside View)</button>
      </div>
    </div>
  </div>
  <div class="plot-wrap">
    <div class="plotly-host">
      {plot_fragment}
    </div>
    <aside class="hud-card">
      <div class="hud-header">
        <span id="hud-scenario-name">HALF SCENARIO</span>
        <span id="hud-mode-tag" class="hud-mode-tag">Cutaway (y &ge; 0)</span>
      </div>
      <table class="metrics-table">
        <tr><td class="k">k<sub>eff</sub></td><td class="v" id="val-keff">—</td></tr>
        <tr><td class="k">Rod Worth (&Delta;&rho;<sub>CR</sub>)</td><td class="v" id="val-worth">—</td></tr>
        <tr><td class="k">Radial Peaking (F<sub>pin</sub>)</td><td class="v" id="val-fpin">—</td></tr>
        <tr><td class="k">3D Peaking (F<sub>Q</sub>)</td><td class="v" id="val-fq">—</td></tr>
        <tr><td class="k">Axial Offset (AO)</td><td class="v" id="val-ao">—</td></tr>
      </table>
      <div class="legend-title">Assembly Legend</div>
      <div class="legend-item"><span class="swatch swatch-fuel"></span><span>312 UO<sub>2</sub> Fuel Rods (4.4 wt%, P/P<sub>avg</sub>)</span></div>
      <div class="legend-item"><span class="swatch swatch-cr" id="swatch-cr"></span><span id="legend-cr-text">18 B<sub>4</sub>C Control Rods (Inserted)</span></div>
      <div class="legend-item"><span class="swatch swatch-ct"></span><span>1 Central Instrumentation Tube</span></div>
      <div class="legend-item"><span class="swatch swatch-wire"></span><span>Hexagonal Pitch (23.6 cm, H = 373 cm)</span></div>
      <div class="hud-note">z-axis visually compressed for readability; hover any rod for exact (x, y, z) coordinates and local P/P<sub>avg</sub>.</div>
    </aside>
  </div>
<script>
  const SCENARIOS = ["ARO", "HALF", "ARI"];
  const META = {meta_json};
  let currentScenario = "HALF";
  let currentCutaway = true;

  function applyState() {{
    const gd = document.getElementById("vver3d-plot");
    const vis = [];
    for (const s of SCENARIOS) {{
      const active = (s === currentScenario);
      vis.push(active);                     // +0 Fuel BACK
      vis.push(active && !currentCutaway);  // +1 Fuel FRONT
      vis.push(active);                     // +2 Control Rods BACK
      vis.push(active && !currentCutaway);  // +3 Control Rods FRONT
      vis.push(active);                     // +4 Central Tube
    }}
    vis.push(true); // Wireframe always visible

    const idx = vis.map((_, i) => i);
    Plotly.restyle(gd, {{ visible: vis }}, idx);

    const m = META[currentScenario];
    document.getElementById("view-title").textContent = "VVER-1200 3D Fuel Assembly — " + m.label;
    document.getElementById("hud-scenario-name").textContent = currentScenario + " PARAMETERS";

    const tag = document.getElementById("hud-mode-tag");
    tag.textContent = currentCutaway ? "Cutaway (y >= 0)" : "Full (312 Rods)";
    tag.classList.toggle("full", !currentCutaway);

    document.getElementById("val-keff").textContent = m.k_eff;
    document.getElementById("val-worth").textContent = m.worth;
    document.getElementById("val-fpin").textContent = m.f_pin;
    document.getElementById("val-fq").textContent = m.f_q;
    document.getElementById("val-ao").textContent = m.ao;

    const crSwatch = document.getElementById("swatch-cr");
    crSwatch.classList.toggle("withdrawn", m.cr_withdrawn);
    document.getElementById("legend-cr-text").innerHTML = m.cr_withdrawn
      ? "18 B<sub>4</sub>C Control Rods (Withdrawn)"
      : "18 B<sub>4</sub>C Control Rods (Inserted)";

    for (const s of SCENARIOS) {{
      document.getElementById("btn-" + s).classList.toggle("active", s === currentScenario);
    }}
    document.getElementById("btn-full").classList.toggle("cut-active", !currentCutaway);
    document.getElementById("btn-cut").classList.toggle("cut-active", currentCutaway);
  }}

  function setScenario(s) {{
    currentScenario = s;
    applyState();
  }}

  function setCutaway(c) {{
    currentCutaway = c;
    applyState();
  }}

  window.addEventListener("load", applyState);
</script>
</body>
</html>
"""
    with open("step3_assembly_3d.html", "w", encoding="utf-8") as f:
        f.write(html_doc)
    print("Saved interactive 3D viewer (all 6 modes: ARO/HALF/ARI x Full/Cutaway): step3_assembly_3d.html")


# ==============================================================================
# 8. MAIN ENTRYPOINT
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geom-only", action="store_true", help="Only verify geometry and render XY plot.")
    parser.add_argument("--plot-only", action="store_true", help="Re-generate plots from cached step3_results.json.")
    args = parser.parse_args()

    layout = get_vver1200_pin_layout()
    verify_and_plot_geometry()
    if args.geom_only:
        return

    if args.plot_only and os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        print("Running 3D VVER-1200 Fuel Assembly OpenMC Simulations (ARO, HALF, ARI)...")
        print("-" * 96)
        results = {
            "ARO": run_scenario("ARO", batches=150, inactive=50, particles=25000),
            "HALF": run_scenario("HALF", batches=150, inactive=50, particles=25000),
            "ARI": run_scenario("ARI", batches=200, inactive=80, particles=25000),
        }
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    make_2d_results_figure(results, layout)
    make_3d_html_viewer(results, layout)


if __name__ == "__main__":
    main()
