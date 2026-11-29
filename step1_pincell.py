"""
Step 1: VVER-1200 Hexagonal Fuel Pin-Cell Criticality & Neutron Spectrum (OpenMC)
Open-literature AES-2006 / VVER-1200 (TVS-2M) nominal pin-cell parameters:
  - Fuel pellet (UO2, 4.4 wt% U-235): r_fo = 0.3800 cm, rho = 10.40 g/cm^3, T = 900 K
  - Helium gap:                       r_ci = 0.3865 cm
  - Cladding (E110, Zr-1 wt% Nb):     r_co = 0.4550 cm, rho = 6.55 g/cm^3,  T = 600 K
  - Moderator (H2O + 600 ppm nat. B): hex pitch p = 1.275 cm, rho = 0.70 g/cm^3, T = 600 K
"""

import math
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import openmc

# ==============================================================================
# 1. MATERIALS
# ==============================================================================
fuel = openmc.Material(name="UO2 Fuel (4.4 wt%)")
fuel.add_element("U", 1.0, enrichment=4.4)
fuel.add_element("O", 2.0)
fuel.set_density("g/cm3", 10.40)
fuel.temperature = 900.0  # K

gap = openmc.Material(name="Helium Gap")
gap.add_element("He", 1.0)
gap.set_density("g/cm3", 0.0016)
gap.temperature = 600.0  # K

clad = openmc.Material(name="E110 Cladding (Zr-1%Nb)")
clad.add_element("Zr", 0.99, "wo")
clad.add_element("Nb", 0.01, "wo")
clad.set_density("g/cm3", 6.55)
clad.temperature = 600.0  # K

boron_ppm = 600.0
w_b = boron_ppm * 1e-6
w_h2o = 1.0 - w_b

water = openmc.Material(name="Borated H2O (600 ppm B)")
water.add_element("H", w_h2o * 0.111898, "wo")
water.add_element("O", w_h2o * 0.888102, "wo")
water.add_element("B", w_b, "wo")
water.set_density("g/cm3", 0.70)
water.temperature = 600.0  # K
water.add_s_alpha_beta("c_H_in_H2O")

materials = openmc.Materials([fuel, gap, clad, water])
materials.export_to_xml()

# ==============================================================================
# 2. 3D HEXAGONAL PIN-CELL GEOMETRY
# ==============================================================================
r_fo = 0.3800   # Fuel outer radius (cm)
r_ci = 0.3865   # Cladding inner radius (cm)
r_co = 0.4550   # Cladding outer radius (cm)
pitch = 1.2750  # Hexagonal flat-to-flat pitch (cm)
height = 373.0  # Active VVER-1200 fuel height (cm)

# Exact cell volumes (cm^3) for volume-averaged flux normalization
area_hex = (math.sqrt(3.0) / 2.0) * pitch**2
vol_fuel = math.pi * r_fo**2 * height
vol_mod = (area_hex - math.pi * r_co**2) * height

fuel_or = openmc.ZCylinder(r=r_fo)
clad_ir = openmc.ZCylinder(r=r_ci)
clad_or = openmc.ZCylinder(r=r_co)

hex_prism = openmc.model.HexagonalPrism(
    edge_length=pitch / math.sqrt(3.0),
    orientation="x",
    boundary_type="reflective",
)
z_min = openmc.ZPlane(z0=-height / 2.0, boundary_type="reflective")
z_max = openmc.ZPlane(z0=+height / 2.0, boundary_type="reflective")
axial_region = +z_min & -z_max

fuel_cell = openmc.Cell(name="Fuel", fill=fuel, region=-fuel_or & axial_region)
gap_cell = openmc.Cell(name="Gap", fill=gap, region=+fuel_or & -clad_ir & axial_region)
clad_cell = openmc.Cell(name="Cladding", fill=clad, region=+clad_ir & -clad_or & axial_region)
mod_cell = openmc.Cell(name="Moderator", fill=water, region=+clad_or & -hex_prism & axial_region)

geometry = openmc.Geometry([fuel_cell, gap_cell, clad_cell, mod_cell])
geometry.export_to_xml()

# ==============================================================================
# 3. 2D CROSS-SECTION PLOT (RAW RENDER -> ANNOTATED WITH AXES & LEGEND)
# ==============================================================================
plot_width = 1.6  # cm
geom_plot = openmc.Plot(name="pincell_xy")
geom_plot.filename = "pincell_geometry_raw"
geom_plot.basis = "xy"
geom_plot.origin = (0.0, 0.0, 0.0)
geom_plot.width = (plot_width, plot_width)
geom_plot.pixels = (700, 700)
geom_plot.color_by = "material"
geom_plot.colors = {
    fuel: (190, 40, 40),
    gap: (240, 220, 90),
    clad: (140, 145, 150),
    water: (55, 130, 210),
}
plots = openmc.Plots([geom_plot])
plots.export_to_xml()

# ==============================================================================
# 4. SIMULATION SETTINGS (CRITICALITY / K-EIGENVALUE MODE)
# ==============================================================================
settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.batches = 100
settings.inactive = 20
settings.particles = 10000
settings.temperature = {"method": "interpolation"}

source_box = openmc.stats.Box(
    [-r_fo, -r_fo, -height / 2.0],
    [+r_fo, +r_fo, +height / 2.0],
)
settings.source = openmc.IndependentSource(
    space=source_box, constraints={"fissionable": True}
)

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left = (-r_fo, -r_fo, -height / 2.0)
entropy_mesh.upper_right = (+r_fo, +r_fo, +height / 2.0)
entropy_mesh.dimension = (4, 4, 10)  # M = 160 cells -> H_max = log2(160) = 7.32 bits
settings.entropy_mesh = entropy_mesh
settings.export_to_xml()

# ==============================================================================
# 5. VIRTUAL DETECTORS (TALLIES): NEUTRON ENERGY SPECTRUM
# ==============================================================================
energies = np.logspace(-5, 7.3, 400)  # 1e-5 eV to ~20 MeV
energy_filter = openmc.EnergyFilter(energies)
fuel_filter = openmc.CellFilter([fuel_cell])
mod_filter = openmc.CellFilter([mod_cell])

spectrum_fuel = openmc.Tally(name="flux_spectrum_fuel")
spectrum_fuel.filters = [fuel_filter, energy_filter]
spectrum_fuel.scores = ["flux"]

spectrum_mod = openmc.Tally(name="flux_spectrum_mod")
spectrum_mod.filters = [mod_filter, energy_filter]
spectrum_mod.scores = ["flux"]

tallies = openmc.Tallies([spectrum_fuel, spectrum_mod])
tallies.export_to_xml()

# ==============================================================================
# 6. RUN + GENERATE CLEAN, PUBLICATION-GRADE PLOTS
# ==============================================================================
def make_geometry_figure():
    img = plt.imread("pincell_geometry_raw.png")
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    half = plot_width / 2.0
    ax.imshow(img, extent=[-half, half, -half, half], origin="upper")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title("VVER-1200 Hexagonal Pin-Cell Cross-Section (Pitch = 1.275 cm)")
    ax.grid(True, ls=":", color="black", alpha=0.25)

    legend_handles = [
        Patch(facecolor=(190 / 255, 40 / 255, 40 / 255), edgecolor="black", label=r"$\mathrm{UO}_2$ Fuel (4.4 wt%, $r = 0.380$ cm)"),
        Patch(facecolor=(240 / 255, 220 / 255, 90 / 255), edgecolor="black", label=r"He Gap ($r = 0.3865$ cm)"),
        Patch(facecolor=(140 / 255, 145 / 255, 150 / 255), edgecolor="black", label=r"E110 Cladding ($r = 0.455$ cm)"),
        Patch(facecolor=(55 / 255, 130 / 255, 210 / 255), edgecolor="black", label=r"$\mathrm{H}_2\mathrm{O}$ + 600 ppm B (Hex Pitch = 1.275 cm)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig("pincell_geometry.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    if os.path.exists("pincell_geometry_raw.png"):
        os.remove("pincell_geometry_raw.png")


def make_results_figure():
    with openmc.StatePoint("statepoint.100.h5") as sp:
        k_val = sp.keff.nominal_value
        k_std = sp.keff.std_dev
        k_gen = np.asarray(sp.k_generation)
        entropy = np.asarray(sp.entropy)

        print("\n" + "=" * 62)
        print("VVER-1200 Hexagonal Pin-Cell Result (600 ppm B, 900 K fuel):")
        print(f"  k_inf = {k_val:.5f} +/- {k_std:.5f}  (sigma = {k_std * 1e5:.1f} pcm)")
        print("=" * 62 + "\n")

        # True volume-averaged flux per unit lethargy: Phi_g / (V_cell * ln(E_hi/E_lo))
        e_lo = energies[:-1]
        e_hi = energies[1:]
        e_mid = np.sqrt(e_lo * e_hi)
        du = np.log(e_hi / e_lo)

        phi_fuel = sp.get_tally(name="flux_spectrum_fuel").mean.ravel() / (vol_fuel * du)
        phi_mod = sp.get_tally(name="flux_spectrum_mod").mean.ravel() / (vol_mod * du)

        # Single SHARED normalization scalar so Fuel vs Moderator ratio is physically preserved
        shared_max = max(np.max(phi_fuel), np.max(phi_mod))
        phi_fuel_norm = phi_fuel / shared_max
        phi_mod_norm = phi_mod / shared_max

    batches = np.arange(1, len(k_gen) + 1)
    n_inact = settings.inactive
    active_batches = batches[n_inact:]
    k_active = k_gen[n_inact:]

    # Running cumulative mean and standard error over active batches
    cum_mean = np.cumsum(k_active) / np.arange(1, len(k_active) + 1)
    cum_se = np.array([
        np.std(k_active[:i], ddof=1) / math.sqrt(i) if i > 1 else np.nan
        for i in range(1, len(k_active) + 1)
    ])

    fig = plt.figure(figsize=(13.5, 5.8))
    gs = GridSpec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.25)

    # Top-Left: k_inf per batch + cumulative mean +/- 1 sigma
    ax_k = fig.add_subplot(gs[0, 0])
    ax_k.plot(batches, k_gen, color="steelblue", lw=0.9, alpha=0.45, label=r"Batch $k_\infty$")
    ax_k.plot(active_batches, cum_mean, color="navy", lw=1.8, label=rf"Cumulative mean ($k_\infty = {k_val:.5f} \pm {k_std:.5f}$)")
    ax_k.fill_between(active_batches, cum_mean - cum_se, cum_mean + cum_se, color="navy", alpha=0.18, label=r"$\pm 1\sigma$ standard error")
    ax_k.axvline(n_inact, color="crimson", ls="--", lw=1.1, label="Inactive / active boundary")
    ax_k.set_ylim(1.265, 1.385)
    ax_k.set_ylabel(r"$k_\infty$")
    ax_k.set_title("Criticality Convergence")
    ax_k.grid(True, alpha=0.3)
    ax_k.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)

    # Bottom-Left: Shannon Entropy on dedicated balanced scale
    ax_h = fig.add_subplot(gs[1, 0], sharex=ax_k)
    h_max = math.log2(4 * 4 * 10)
    ax_h.plot(batches, entropy, color="darkorange", lw=1.3, label=rf"Source Shannon entropy (mean = {np.mean(entropy[n_inact:]):.2f} bits)")
    ax_h.axhline(h_max, color="gray", ls=":", lw=1.1, label=rf"Uniform upper bound $\log_2(160) = {h_max:.2f}$ bits")
    ax_h.axvline(n_inact, color="crimson", ls="--", lw=1.1)
    ax_h.set_ylim(6.75, 7.50)
    ax_h.set_xlabel("Batch (Generation)")
    ax_h.set_ylabel("Entropy (bits)")
    ax_h.set_title("Fission Source Spatial Convergence")
    ax_h.grid(True, alpha=0.3)
    ax_h.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.9)

    # Right (spanning both rows): True volume-averaged neutron energy spectrum (shared norm)
    ax_s = fig.add_subplot(gs[:, 1])
    ax_s.loglog(e_mid, phi_fuel_norm, color="firebrick", lw=1.4, label=r"Fuel ($\mathrm{UO}_2$, 900 K)")
    ax_s.loglog(e_mid, phi_mod_norm, color="royalblue", lw=1.4, alpha=0.9, label=r"Moderator ($\mathrm{H}_2\mathrm{O}$ + 600 ppm B)")
    ax_s.set_xlim(1e-3, 1.5e7)
    ax_s.set_ylim(1e-3, 5.5)
    ax_s.set_xlabel("Neutron Energy (eV)")
    ax_s.set_ylabel(r"Relative Volume-Averaged Flux per Unit Lethargy, $E\,\bar{\phi}(E)$")
    ax_s.set_title("VVER-1200 Pin-Cell Neutron Energy Spectrum (Shared Normalization)")
    ax_s.axvline(0.052, color="gray", ls=":", lw=0.8)
    ax_s.axvline(6.67, color="gray", ls=":", lw=0.8)
    ax_s.axvline(2.0e6, color="gray", ls=":", lw=0.8)
    ax_s.text(0.045, 2.3, "Thermal Maxwell\n(~0.05-0.1 eV)", fontsize=8.5, ha="center")
    ax_s.text(12.0, 2.3, r"$^{238}\mathrm{U}$ Resonances" + "\n(6.67, 20.9, 36.7 eV)", fontsize=8.5, ha="center")
    ax_s.text(2.0e6, 2.3, "Fast Fission\n(~2 MeV)", fontsize=8.5, ha="center")
    ax_s.grid(True, which="both", alpha=0.25)
    ax_s.legend(loc="lower right", fontsize=9.0, frameon=True, framealpha=0.9)

    plt.savefig("step1_results.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated pincell_geometry.png and step1_results.png")


if __name__ == "__main__":
    openmc.plot_geometry()
    make_geometry_figure()
    if not os.path.exists("statepoint.100.h5"):
        openmc.run()
    make_results_figure()
