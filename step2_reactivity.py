"""
Step 2: VVER-1200 Pin-Cell Reactivity Coefficients & Spectrum Hardening (OpenMC)
Uses the exact same hexagonal VVER-1200 pin-cell geometry and nominal baseline as Step 1:
  - Nominal baseline: UO2 (4.4 wt% U-235, 900 K), He gap (600 K), E110 clad (600 K),
                      H2O + 600 ppm nat. B (600 K, rho = 0.70 g/cm^3, 0% void)
Parametric sweeps:
  1. Boron concentration:   0, 500, 1000, 1500 ppm  (T_fuel = 900 K, 0% void)
  2. Fuel temperature:      600, 900, 1200 K        (C_B = 600 ppm, 0% void)
  3. Moderator void:        0%, 20%, 40%, 60%       (C_B = 600 ppm, T_fuel = 900 K)
     with rho_mod(v) = 0.70 * (1 - v) g/cm^3 (boron stays proportional to liquid fraction)
"""

import json
import math
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import openmc

# ==============================================================================
# 1. FIXED PIN-CELL GEOMETRY PARAMETERS (IDENTICAL TO STEP 1)
# ==============================================================================
R_FO = 0.3800      # Fuel outer radius (cm)
R_CI = 0.3865      # Cladding inner radius (cm)
R_CO = 0.4550      # Cladding outer radius (cm)
PITCH = 1.2750     # Hexagonal flat-to-flat pitch (cm)
HEIGHT = 373.0     # Active VVER-1200 fuel height (cm)
RHO_MOD_0 = 0.70   # Nominal liquid water density at 600 K, ~16 MPa (g/cm^3)

VOL_FUEL = math.pi * R_FO**2 * HEIGHT
ENERGIES = np.logspace(-5, 7.3, 300)  # 1e-5 eV to ~20 MeV for spectrum comparison

RUNS_DIR = "step2_runs"
CACHE_FILE = "step2_results.json"


# ==============================================================================
# 2. SINGLE CASE BUILDER & RUNNER
# ==============================================================================
def run_case(
    case_name: str,
    boron_ppm: float,
    t_fuel: float,
    void_pct: float,
    batches: int,
    inactive: int,
    particles: int,
    tally_spectrum: bool = False,
) -> dict:
    """Build and run one OpenMC eigenvalue calculation in an isolated subfolder."""
    case_dir = os.path.join(RUNS_DIR, case_name)
    os.makedirs(case_dir, exist_ok=True)
    sp_path = os.path.join(case_dir, f"statepoint.{batches}.h5")

    openmc.reset_auto_ids()

    # Materials
    fuel = openmc.Material(name="UO2 Fuel (4.4 wt%)")
    fuel.add_element("U", 1.0, enrichment=4.4)
    fuel.add_element("O", 2.0)
    fuel.set_density("g/cm3", 10.40)
    fuel.temperature = float(t_fuel)

    gap = openmc.Material(name="Helium Gap")
    gap.add_element("He", 1.0)
    gap.set_density("g/cm3", 0.0016)
    gap.temperature = 600.0

    clad = openmc.Material(name="E110 Cladding (Zr-1%Nb)")
    clad.add_element("Zr", 0.99, "wo")
    clad.add_element("Nb", 0.01, "wo")
    clad.set_density("g/cm3", 6.55)
    clad.temperature = 600.0

    rho_mod = RHO_MOD_0 * (1.0 - void_pct / 100.0)
    w_b = boron_ppm * 1e-6
    w_h2o = 1.0 - w_b

    water = openmc.Material(name=f"Borated H2O ({boron_ppm:.0f} ppm, {void_pct:.0f}% void)")
    water.add_element("H", w_h2o * 0.111898, "wo")
    water.add_element("O", w_h2o * 0.888102, "wo")
    if boron_ppm > 0.0:
        water.add_element("B", w_b, "wo")
    water.set_density("g/cm3", rho_mod)
    water.temperature = 600.0
    water.add_s_alpha_beta("c_H_in_H2O")

    materials = openmc.Materials([fuel, gap, clad, water])

    # Geometry
    fuel_or = openmc.ZCylinder(r=R_FO)
    clad_ir = openmc.ZCylinder(r=R_CI)
    clad_or = openmc.ZCylinder(r=R_CO)
    hex_prism = openmc.model.HexagonalPrism(
        edge_length=PITCH / math.sqrt(3.0),
        orientation="x",
        boundary_type="reflective",
    )
    z_min = openmc.ZPlane(z0=-HEIGHT / 2.0, boundary_type="reflective")
    z_max = openmc.ZPlane(z0=+HEIGHT / 2.0, boundary_type="reflective")
    axial_region = +z_min & -z_max

    fuel_cell = openmc.Cell(name="Fuel", fill=fuel, region=-fuel_or & axial_region)
    gap_cell = openmc.Cell(name="Gap", fill=gap, region=+fuel_or & -clad_ir & axial_region)
    clad_cell = openmc.Cell(name="Cladding", fill=clad, region=+clad_ir & -clad_or & axial_region)
    mod_cell = openmc.Cell(name="Moderator", fill=water, region=+clad_or & -hex_prism & axial_region)
    geometry = openmc.Geometry([fuel_cell, gap_cell, clad_cell, mod_cell])

    # Settings
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.temperature = {"method": "interpolation"}
    source_box = openmc.stats.Box(
        [-R_FO, -R_FO, -HEIGHT / 2.0],
        [+R_FO, +R_FO, +HEIGHT / 2.0],
    )
    settings.source = openmc.IndependentSource(
        space=source_box, constraints={"fissionable": True}
    )

    # Tallies (optional spectrum tally in fuel)
    tallies_list = []
    if tally_spectrum:
        spec_tally = openmc.Tally(name="fuel_spectrum")
        spec_tally.filters = [
            openmc.CellFilter([fuel_cell]),
            openmc.EnergyFilter(ENERGIES),
        ]
        spec_tally.scores = ["flux"]
        tallies_list.append(spec_tally)
    tallies = openmc.Tallies(tallies_list)

    # Run only if statepoint does not already exist
    t0 = time.time()
    if not os.path.exists(sp_path):
        materials.export_to_xml(path=os.path.join(case_dir, "materials.xml"))
        geometry.export_to_xml(path=os.path.join(case_dir, "geometry.xml"))
        settings.export_to_xml(path=os.path.join(case_dir, "settings.xml"))
        if tallies_list:
            tallies.export_to_xml(path=os.path.join(case_dir, "tallies.xml"))
        elif os.path.exists(os.path.join(case_dir, "tallies.xml")):
            os.remove(os.path.join(case_dir, "tallies.xml"))
        openmc.run(cwd=case_dir, output=False)
    elapsed = time.time() - t0

    with openmc.StatePoint(sp_path) as sp:
        k_val = float(sp.keff.nominal_value)
        k_std = float(sp.keff.std_dev)
        rho_pcm = (k_val - 1.0) / k_val * 1e5
        rho_std_pcm = (k_std / (k_val**2)) * 1e5

        result = {
            "case": case_name,
            "boron_ppm": boron_ppm,
            "t_fuel_K": t_fuel,
            "void_pct": void_pct,
            "rho_mod_g_cm3": round(rho_mod, 4),
            "k_inf": k_val,
            "k_std": k_std,
            "rho_pcm": rho_pcm,
            "rho_std_pcm": rho_std_pcm,
            "elapsed_s": round(elapsed, 2),
        }

        if tally_spectrum:
            flux_raw = sp.get_tally(name="fuel_spectrum").mean.ravel()
            result["fuel_flux_bins"] = flux_raw.tolist()

    print(
        f"[{case_name:18s}] B={boron_ppm:4.0f} ppm | Tf={t_fuel:4.0f} K | "
        f"void={void_pct:2.0f}% (rho={rho_mod:.2f}) -> "
        f"k_inf = {k_val:.5f} +/- {k_std:.5f} | "
        f"rho = {rho_pcm:+9.1f} +/- {rho_std_pcm:4.1f} pcm  ({elapsed:.1f}s)"
    )
    return result


# ==============================================================================
# 3. WEIGHTED LINEAR REGRESSION (EXACT ERROR PROPAGATION)
# ==============================================================================
def weighted_linear_fit(x: np.ndarray, y: np.ndarray, sigma_y: np.ndarray):
    """Return (slope, slope_std, intercept) using inverse-variance weights."""
    w = 1.0 / (sigma_y**2)
    s = np.sum(w)
    sx = np.sum(w * x)
    sy = np.sum(w * y)
    sxx = np.sum(w * x * x)
    sxy = np.sum(w * x * y)
    delta = s * sxx - sx * sx
    slope = (s * sxy - sx * sy) / delta
    intercept = (sxx * sy - sx * sxy) / delta
    slope_std = math.sqrt(s / delta)
    return float(slope), float(slope_std), float(intercept)


def compute_delta_rho(cases: list[dict], ref_idx: int = 0):
    """Compute reactivity difference relative to cases[ref_idx] with propagated 1-sigma."""
    ref = cases[ref_idx]
    drho = np.array([c["rho_pcm"] - ref["rho_pcm"] for c in cases])
    drho_std = np.array([
        0.0 if i == ref_idx else math.hypot(c["rho_std_pcm"], ref["rho_std_pcm"])
        for i, c in enumerate(cases)
    ])
    return drho, drho_std


# ==============================================================================
# 4. RUN ALL SWEEPS
# ==============================================================================
def run_all_sweeps() -> dict:
    print("Running VVER-1200 Step 2 Reactivity Coefficient Sweeps...")
    print("-" * 96)

    # High-precision Doppler sweep (also provides nominal baseline: 600 ppm, 900 K, 0% void)
    doppler_600 = run_case("doppler_600K", 600, 600, 0, batches=120, inactive=20, particles=25000)
    baseline = run_case(
        "baseline_900K", 600, 900, 0, batches=120, inactive=20, particles=25000, tally_spectrum=True
    )
    doppler_1200 = run_case("doppler_1200K", 600, 1200, 0, batches=120, inactive=20, particles=25000)

    # Boron concentration sweep (T_fuel = 900 K, 0% void)
    boron_cases = [
        run_case(f"boron_{ppm}ppm", ppm, 900, 0, batches=100, inactive=20, particles=15000)
        for ppm in [0, 500, 1000, 1500]
    ]

    # Moderator void sweep (C_B = 600 ppm, T_fuel = 900 K; 0% reuses baseline)
    void_20 = run_case("void_20pct", 600, 900, 20, batches=100, inactive=20, particles=15000)
    void_40 = run_case("void_40pct", 600, 900, 40, batches=100, inactive=20, particles=15000)
    void_60 = run_case(
        "void_60pct", 600, 900, 60, batches=100, inactive=20, particles=15000, tally_spectrum=True
    )

    data = {
        "boron": boron_cases,
        "doppler": [doppler_600, baseline, doppler_1200],
        "void": [baseline, void_20, void_40, void_60],
    }

    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data


# ==============================================================================
# 5. ANALYSIS & 4-PANEL PUBLICATION-GRADE FIGURE
# ==============================================================================
def analyze_and_plot(data: dict):
    boron = data["boron"]
    doppler = data["doppler"]
    void = data["void"]

    # --- 1. Boron worth alpha_B (pcm/ppm) ---
    x_b = np.array([c["boron_ppm"] for c in boron], dtype=float)
    y_b_abs = np.array([c["rho_pcm"] for c in boron], dtype=float)
    s_b_abs = np.array([c["rho_std_pcm"] for c in boron], dtype=float)
    alpha_b, alpha_b_std, b_int = weighted_linear_fit(x_b, y_b_abs, s_b_abs)
    drho_b, drho_b_std = compute_delta_rho(boron, ref_idx=0)
    # Linear extrapolation of infinite-lattice critical boron (only for reference info)
    cb_crit_lin = -b_int / alpha_b

    # --- 2. Doppler coefficient alpha_D (pcm/K) ---
    x_d = np.array([c["t_fuel_K"] for c in doppler], dtype=float)
    y_d_abs = np.array([c["rho_pcm"] for c in doppler], dtype=float)
    s_d_abs = np.array([c["rho_std_pcm"] for c in doppler], dtype=float)
    alpha_d, alpha_d_std, d_int = weighted_linear_fit(x_d, y_d_abs, s_d_abs)
    drho_d, drho_d_std = compute_delta_rho(doppler, ref_idx=0)

    # --- 3. Void coefficient alpha_V (pcm/% void) ---
    x_v = np.array([c["void_pct"] for c in void], dtype=float)
    drho_v, drho_v_std = compute_delta_rho(void, ref_idx=0)
    # Interval slopes (void effect is strongly nonlinear as moderation collapses)
    alpha_v_0_20 = (void[1]["rho_pcm"] - void[0]["rho_pcm"]) / 20.0
    alpha_v_0_20_std = math.hypot(void[1]["rho_std_pcm"], void[0]["rho_std_pcm"]) / 20.0
    alpha_v_40_60 = (void[3]["rho_pcm"] - void[2]["rho_pcm"]) / 20.0
    alpha_v_40_60_std = math.hypot(void[3]["rho_std_pcm"], void[2]["rho_std_pcm"]) / 20.0
    alpha_v_avg = (void[3]["rho_pcm"] - void[0]["rho_pcm"]) / 60.0
    alpha_v_avg_std = math.hypot(void[3]["rho_std_pcm"], void[0]["rho_std_pcm"]) / 60.0

    # --- 4. Spectrum hardening (0% vs 60% void, equal-integral normalized lethargy flux) ---
    e_lo = ENERGIES[:-1]
    e_hi = ENERGIES[1:]
    e_mid = np.sqrt(e_lo * e_hi)
    du = np.log(e_hi / e_lo)

    flux_0 = np.array(void[0]["fuel_flux_bins"], dtype=float)
    flux_60 = np.array(void[3]["fuel_flux_bins"], dtype=float)

    # Area-normalized lethargy spectrum: Integral[ p(u) du ] = 1
    p_u_0 = (flux_0 / np.sum(flux_0)) / du
    p_u_60 = (flux_60 / np.sum(flux_60)) / du

    # Quantitative thermal (< 0.625 eV) and fast (> 0.1 MeV) flux fractions
    th_mask = e_hi <= 0.625
    fast_mask = e_lo >= 1.0e5
    th_frac_0 = np.sum(flux_0[th_mask]) / np.sum(flux_0) * 100.0
    th_frac_60 = np.sum(flux_60[th_mask]) / np.sum(flux_60) * 100.0
    fast_frac_0 = np.sum(flux_0[fast_mask]) / np.sum(flux_0) * 100.0
    fast_frac_60 = np.sum(flux_60[fast_mask]) / np.sum(flux_60) * 100.0
    tf_ratio_0 = np.sum(flux_0[th_mask]) / np.sum(flux_0[fast_mask])
    tf_ratio_60 = np.sum(flux_60[th_mask]) / np.sum(flux_60[fast_mask])

    print("\n" + "=" * 78)
    print("STEP 2 SUMMARY — VVER-1200 PIN-CELL REACTIVITY COEFFICIENTS")
    print("=" * 78)
    print(f"  Boron worth (0-1500 ppm):         alpha_B = {alpha_b:+.3f} +/- {alpha_b_std:.3f} pcm/ppm")
    print(f"  Linear extrap. k_inf=1 boron:     C_B,inf ~ {cb_crit_lin:.0f} ppm (infinite fresh lattice)")
    print(f"  Fuel Doppler (600-1200 K):        alpha_D = {alpha_d:+.3f} +/- {alpha_d_std:.3f} pcm/K")
    print(f"  Void coeff. (0-20% void):         alpha_V = {alpha_v_0_20:+.1f} +/- {alpha_v_0_20_std:.1f} pcm/%void")
    print(f"  Void coeff. (40-60% void):        alpha_V = {alpha_v_40_60:+.1f} +/- {alpha_v_40_60_std:.1f} pcm/%void")
    print(f"  Void coeff. (0-60% mean):         alpha_V = {alpha_v_avg:+.1f} +/- {alpha_v_avg_std:.1f} pcm/%void")
    print(f"  Thermal flux (<0.625 eV):         {th_frac_0:.2f}% (0% void) -> {th_frac_60:.2f}% (60% void)")
    print(f"  Fast flux (>0.1 MeV):             {fast_frac_0:.2f}% (0% void) -> {fast_frac_60:.2f}% (60% void)")
    print(f"  Thermal/Fast flux ratio:          {tf_ratio_0:.3f} (0% void) -> {tf_ratio_60:.3f} (60% void)")
    print("=" * 78 + "\n")

    # ==========================================================================
    # BUILD 2x2 FIGURE
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    # --- Panel A: Boron Worth ---
    ax = axes[0, 0]
    x_fit_b = np.linspace(0, 1500, 100)
    y_fit_b = (alpha_b * x_fit_b + b_int) - boron[0]["rho_pcm"]
    ax.plot(x_fit_b, y_fit_b, color="steelblue", ls="--", lw=1.4,
            label=rf"Weighted linear fit: $\alpha_B = {alpha_b:.2f} \pm {alpha_b_std:.2f}$ pcm/ppm")
    ax.errorbar(x_b, drho_b, yerr=drho_b_std, fmt="o", color="navy", ms=6, capsize=4, lw=1.3,
                label=r"OpenMC ($\pm 1\sigma$)")
    for xi, yi, c in zip(x_b, drho_b, boron):
        y_off = 550 if xi < 1400 else -1150
        x_off = 35 if xi < 1400 else -60
        ha = "left" if xi < 1400 else "right"
        ax.annotate(
            rf"$k_\infty={c['k_inf']:.4f}$",
            xy=(xi, yi), xytext=(xi + x_off, yi + y_off),
            fontsize=8.2, color="navy", ha=ha,
        )
    ax.set_xlim(-100, 1650)
    ax.set_ylim(min(drho_b) - 2200, 1800)
    ax.axhline(0, color="gray", ls=":", lw=0.9)
    ax.set_xlabel("Soluble Boron Concentration in Moderator (ppm)")
    ax.set_ylabel(r"Reactivity Change $\Delta\rho = \rho(C_B) - \rho(0)$ (pcm)")
    ax.set_title(r"A. Boron Reactivity Worth ($T_{\mathrm{fuel}} = 900$ K, 0% Void)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92)

    # --- Panel B: Fuel Temperature (Doppler) ---
    ax = axes[0, 1]
    x_fit_d = np.linspace(600, 1200, 100)
    y_fit_d = (alpha_d * x_fit_d + d_int) - doppler[0]["rho_pcm"]
    ax.plot(x_fit_d, y_fit_d, color="firebrick", ls="--", lw=1.4,
            label=rf"Weighted linear fit: $\alpha_D = {alpha_d:.2f} \pm {alpha_d_std:.2f}$ pcm/K")
    ax.errorbar(x_d, drho_d, yerr=drho_d_std, fmt="s", color="darkred", ms=6, capsize=4, lw=1.3,
                label=r"OpenMC ($\pm 1\sigma$)")
    for xi, yi, c in zip(x_d, drho_d, doppler):
        if xi == 600:
            xytext, ha = (xi + 20, yi + 140), "left"
        elif xi == 900:
            xytext, ha = (xi + 24, yi + 115), "left"
        else:
            xytext, ha = (xi - 20, yi - 210), "right"
        ax.annotate(
            rf"$k_\infty={c['k_inf']:.5f}$",
            xy=(xi, yi), xytext=xytext,
            fontsize=8.2, color="darkred", ha=ha,
        )
    ax.set_xlim(540, 1260)
    ax.set_ylim(min(drho_d) - 420, 360)
    ax.set_xticks([600, 900, 1200])
    ax.axhline(0, color="gray", ls=":", lw=0.9)
    ax.set_xlabel(r"Fuel Temperature $T_{\mathrm{fuel}}$ (K)")
    ax.set_ylabel(r"Reactivity Change $\Delta\rho = \rho(T) - \rho(600\ \mathrm{K})$ (pcm)")
    ax.set_title(r"B. Fuel Doppler Effect ($C_B = 600$ ppm, 0% Void)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92)

    # --- Panel C: Moderator Void Effect ---
    ax = axes[1, 0]
    ax.errorbar(x_v, drho_v, yerr=drho_v_std, fmt="D-", color="teal", ms=6, capsize=4, lw=1.6,
                label=r"OpenMC ($\pm 1\sigma$)")
    for xi, yi, c in zip(x_v, drho_v, void):
        if xi == 0:
            xytext = (xi + 2.5, yi + 900)
            ha = "left"
        elif xi < 55:
            xytext = (xi + 2.5, yi + 900)
            ha = "left"
        else:
            xytext = (xi - 2.5, yi - 1500)
            ha = "right"
        ax.annotate(
            rf"$k_\infty={c['k_inf']:.4f}$",
            xy=(xi, yi), xytext=xytext,
            fontsize=8.2, color="teal", ha=ha,
        )
    info_void = (
        rf"$\alpha_V$ (0–20%) = ${alpha_v_0_20:.1f} \pm {alpha_v_0_20_std:.1f}$ pcm/%void" + "\n"
        rf"$\alpha_V$ (40–60%) = ${alpha_v_40_60:.1f} \pm {alpha_v_40_60_std:.1f}$ pcm/%void" + "\n"
        rf"$\bar{{\alpha}}_V$ (0–60%) = ${alpha_v_avg:.1f} \pm {alpha_v_avg_std:.1f}$ pcm/%void"
    )
    ax.text(
        0.04, 0.08, info_void, transform=ax.transAxes, fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.92),
    )
    ax.set_xlim(-5, 67)
    ax.set_ylim(min(drho_v) - 3200, 2600)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xticklabels(["0%\n(0.70)", "20%\n(0.56)", "40%\n(0.42)", "60%\n(0.28)"])
    ax.axhline(0, color="gray", ls=":", lw=0.9)
    ax.set_xlabel(r"Moderator Void Fraction (%)  [$\rho_{\mathrm{H}_2\mathrm{O}}$ in g/cm$^3$]")
    ax.set_ylabel(r"Reactivity Change $\Delta\rho = \rho(v) - \rho(0\%)$ (pcm)")
    ax.set_title(r"C. Moderator Void Coefficient ($C_B = 600$ ppm, $T_{\mathrm{fuel}} = 900$ K)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    # --- Panel D: Neutron Spectrum Hardening (0% vs 60% Void) ---
    ax = axes[1, 1]
    ax.loglog(e_mid, p_u_0, color="royalblue", lw=1.5,
              label=rf"0% Void ($\rho = 0.70$ g/cm$^3$, $\Phi_{{\mathrm{{th}}}}/\Phi_{{\mathrm{{fast}}}} = {tf_ratio_0:.3f}$)")
    ax.loglog(e_mid, p_u_60, color="crimson", lw=1.5, alpha=0.92,
              label=rf"60% Void ($\rho = 0.28$ g/cm$^3$, $\Phi_{{\mathrm{{th}}}}/\Phi_{{\mathrm{{fast}}}} = {tf_ratio_60:.3f}$)")
    ax.set_xlim(1e-3, 1.5e7)
    ax.set_ylim(1e-4, 2.2)
    ax.axvline(0.625, color="gray", ls=":", lw=0.9)
    ax.axvline(1.0e5, color="gray", ls=":", lw=0.9)
    ax.text(0.025, 1.35, "Thermal\n(< 0.625 eV)\nDrops sharply", fontsize=8.0, ha="center", va="top", color="#333333")
    ax.text(2.5e2, 1.35, "Epithermal /\nResonances", fontsize=8.0, ha="center", va="top", color="#333333")
    ax.text(1.3e6, 1.35, "Fast\n(> 0.1 MeV)\nRises", fontsize=8.0, ha="center", va="top", color="#333333")
    ax.set_xlabel("Neutron Energy (eV)")
    ax.set_ylabel(r"Normalized Fuel Flux per Unit Lethargy, $E\,\bar{\phi}(E)/\Phi_{\mathrm{tot}}$")
    ax.set_title("D. Neutron Spectrum Hardening in Fuel Under Voiding")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower center", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.suptitle(
        "VVER-1200 Hexagonal Pin-Cell — Reactivity Coefficients & Spectrum Hardening (ENDF/B-VIII.0)",
        fontsize=12.5, fontweight="bold", y=0.955,
    )
    plt.savefig("step2_reactivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved step2_reactivity.png")


if __name__ == "__main__":
    data = run_all_sweeps()
    analyze_and_plot(data)
