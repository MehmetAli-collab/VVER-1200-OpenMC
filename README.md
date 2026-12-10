# VVER-1200 (TVS-2M) OpenMC Monte Carlo Neutronics & Interactive 3D Workbench

Continuous-energy Monte Carlo neutron transport, reactivity feedback analysis, fuel burnup/depletion, and an interactive local 3D web workbench for a **VVER-1200 (AES-2006 / TVS-2M)** pressurized water reactor, built with **OpenMC 0.15.3**, **Python**, **Plotly WebGL**, and official **ENDF/B-VIII.0** cross-section data.

---

## Project Overview

The project progresses systematically from an infinite hexagonal fuel pin-cell to a full 3D 163-assembly reactor core with burnup/depletion:

1. **Step 1 — Hexagonal Pin-Cell Criticality & Neutron Energy Spectrum (`step1_pincell.py`)**
   - Nominal TVS-2M pin geometry: $4.4\text{ wt\%}$ $\text{UO}_2$ fuel ($r = 0.380\text{ cm}$, $900\text{ K}$), He gap ($r = 0.3865\text{ cm}$), E110 ($\text{Zr}-1\%\text{Nb}$) cladding ($r = 0.455\text{ cm}$, $600\text{ K}$), borated $\text{H}_2\text{O}$ moderator ($600\text{ ppm}$ natural B, $\rho = 0.70\text{ g/cm}^3$, $600\text{ K}$, `c_H_in_H2O` thermal scattering, hex flat-to-flat pitch $p = 1.275\text{ cm}$).
   - Evaluates $k_\infty$, source Shannon entropy convergence, and true volume-averaged fuel vs. moderator lethargy flux $E\,\bar{\phi}(E)$ resolving $^{238}\text{U}$ resonance self-shielding dips ($6.67, 20.9, 36.7\text{ eV}$) and thermal flux depression.

2. **Step 2 — Reactivity Coefficients & Spectrum Hardening (`step2_reactivity.py`)**
   - Parametric sweeps over soluble boron ($0\text{–}1500\text{ ppm}$), fuel temperature ($600\text{–}1200\text{ K}$ exact ENDF/B-VIII.0 temperatures), and moderator void fraction ($0\%\text{–}60\%$, $\rho_{\text{mod}}(v) = 0.70(1 - v)\text{ g/cm}^3$).
   - Quantifies differential boron worth ($\alpha_B$), prompt fuel Doppler feedback ($\alpha_D$), negative moderator void coefficient ($\alpha_V$), and thermal-to-fast flux ratio collapse under voiding.

3. **Step 3 — Full 3D 312-Pin Hexagonal Fuel Assembly (`step3_assembly_3d.py`)**
   - Authentic 11-ring (331-position) TVS-2M hexagonal assembly ($23.6\text{ cm}$ flat-to-flat pitch, $373\text{ cm}$ active height + $25\text{ cm}$ top/bottom borated water reflectors with vacuum axial boundaries): **312** $\text{UO}_2$ fuel rods, **18** $\text{B}_4\text{C}$ control rod guide tubes (6 on Ring 3, 12 on Ring 6), and **1** central instrumentation tube.
   - Evaluates ARO (All Rods Out), Half-Inserted ($z \ge 0$), and ARI (All Rods In) scenarios: pin-by-pin radial power peaking ($F_{\text{pin}}$), 3D total peaking ($F_Q$), axial offset ($\text{AO}$), control rod worth ($\Delta\rho_{\text{CR}}$), and exports an interactive 3D HTML viewer.

4. **Interactive 2-Tab Local OpenMC Workbench (`workbench/`)**
   - Zero-dependency Python `ThreadingHTTPServer` backend (`server.py`) serving a 100% offline HTML/JS/Plotly WebGL frontend (`static/index.html`) with isolated subprocess execution and instant job cancellation (`POST /api/cancel/<job_id>`).
   - **Tab 1 — Assembly Sandbox:** Clickable 18-rod SVG control cluster selector + continuous `0–100%` insertion depth, `1.00–5.00 wt%` (`0.05%` step) inner/outer radial enrichment profiling, `0–18` $\text{UO}_2\text{–}\text{Gd}_2\text{O}_3$ burnable absorber pins, `1 K` fuel temperature input, `16.2 MPa` coupled moderator temperature ($T_{\text{mod}}$) slider, boron/void sliders, optional 8-zone axial water density profile, live VVER-1200 engineering safety limit badges ($k_{\text{eff}}, F_{\text{pin}}, F_Q, q'_{\max}, \text{AO}$), and interactive 3D Full/Cutaway visualization.
   - **Tab 2 — Realistic 3D 163-Assembly VVER-1200 Core:** Full heterogeneous 163-assembly core ($50{,}856$ fuel rods) with 3-zone out-in checkerboard enrichment loading, multi-cycle burned fuel age presets, outer $\text{Gd}_2\text{O}_3$ pins (5-ring radial onion-skin depletion), optional axial fuel/Gd shaping, clickable 121-CRDM control cluster SVG map (`0–100%` insertion, `ARO`, `Bank 10`, `Half`, `SCRAM`, `SCRAM -1 Stuck Rod`), stepped SS304 stainless steel core baffle, $25\text{ cm}$ radial/axial water reflectors, `60° 1/6 Sector` & `360° Full Core` symmetry modes, **Static 3D Snapshot**, and **Coupled 3D Full-Core Depletion** (`openmc.deplete`, `CE/CM` 2nd-order integrator, $3200\text{ MW}_{\text{th}}$, $78.86\text{ tU}$) featuring **in-step coupled 4-slab thermal-hydraulics** ($T_{\text{fuel}}(z)$ Doppler + $T_{\text{mod}}(z)/\rho_{\text{mod}}(z)$ at `16.2 MPa`), **automatic critical boron letdown (`Auto k=1`)**, **automatic Bank 10 axial-offset trim** (`openmc.lib.Cell.translation`), a live 3D time-step scrubber, and zone-selectable isotopic inventory charts ($^{235}\text{U}, ^{238}\text{U}, ^{239}\text{Pu}, ^{240}\text{Pu}, ^{241}\text{Pu}, ^{155}\text{Gd}, ^{157}\text{Gd}, ^{135}\text{Xe}, ^{149}\text{Sm}$).

---

## Verified Simulation Results (ENDF/B-VIII.0)

| Model / Quantity | Computed Result | Notes |
| :--- | :---: | :--- |
| Pin-cell $k_\infty$ ($4.4\text{ wt\%}$, $600\text{ ppm}$ B, $900\text{ K}$) | $1.30869 \pm 0.00067$ | Fresh infinite hexagonal lattice |
| Differential boron worth $\alpha_B$ ($0\text{–}1500\text{ ppm}$) | $-4.92 \pm 0.05\text{ pcm/ppm}$ | Linear weighted fit |
| Fuel Doppler coefficient $\alpha_D$ ($600\text{–}1200\text{ K}$) | $-1.95 \pm 0.08\text{ pcm/K}$ | Exact ENDF/B-VIII.0 temperature grids |
| Moderator void coefficient $\alpha_V$ ($0\text{–}20\%$ / $40\text{–}60\%$) | $-111.2$ / $-344.7\text{ pcm/\%void}$ | Undermoderated; $\Phi_{\text{th}}/\Phi_{\text{fast}}$ drops $0.206 \to 0.075$ at $60\%$ void |
| 3D Assembly ARO $k_{\text{eff}}$ / $F_{\text{pin}}$ / $F_Q$ | $1.32057 \pm 0.00053$ / $1.087$ / $1.625$ | $\text{AO} = -0.21\%$ |
| 3D Assembly Half-Inserted ($z \ge 0$) $\Delta\rho_{\text{CR}}$ / $F_Q$ / $\text{AO}$ | $-605 \pm 43\text{ pcm}$ / $3.093$ / $-95.41\%$ | Strong bottom power shift without T/H feedback |
| 3D Assembly ARI (18 $\text{B}_4\text{C}$ rods) $\Delta\rho_{\text{CR}}$ | $-21735 \pm 63\text{ pcm}$ | $k_{\text{eff}} = 1.02607 \pm 0.00058$ |
| 3D 163-Assembly Core ARO (1.6/2.4/3.6 wt%, 6 Gd, 600 ppm B) | $k_{\text{eff}} = 1.10836 \pm 0.00136$ | Total neutron leakage $3.05\%$ (steel baffle + vacuum BC) |
| 3D 163-Assembly Core `SCRAM_ALL` / `SCRAM_STUCK_ROD` | $\text{SDM} = +5742$ / $+5634\text{ pcm}$ | $121$ / $120$ CRDM clusters @ $100\%$ |
| 3D Assembly Benchmark vs. `Serpent` / `UNK` (Tanash et al., 2021) | `0.19%` (`190 pcm`) ARO $k_{\text{eff}}$ MAE vs. `Serpent` | 6 cases (`1.30/4.00/4.95 wt%`, ARO & 18-rod $\text{B}_4\text{C}$ ARI); rod worth MAE `1.38%` vs. `UNK`, `3.14%` vs. `Serpent` ([VALIDATION.md](VALIDATION.md)) |
| 3D Full-Core Coupled Depletion (`315 EFPD`, `CE/CM`, `Auto-B`, `In-Step TH`, `Auto Bank 10`) | **7/7 steps ALL OK** (`0` warnings) | $C_B: 1475 \to 41.7\text{ ppm}$; $K_q: 1.248 \to 1.163$; $F_{q,\text{assy}} \le 1.70$; $\text{AO} \in [-7.3\%, +8.4\%]$; Bank 10: $14.7\% \to 31.0\%$ |

---

## Key Figures & Interactive Workbench Screenshots

### Step 1 & Step 2 — Pin-Cell Spectrum and Reactivity Coefficients
![Step 1 Pin-Cell Criticality and Neutron Spectrum](step1_results.png)
![Step 2 Reactivity Coefficients and Spectrum Hardening](step2_reactivity.png)

### Step 3 — Full 3D 312-Pin Hexagonal Fuel Assembly
![VVER-1200 331-Position Assembly Cross-Section](assembly_geometry.png)
![Step 3 3D Assembly Pin Power, Axial Tilt, and Control Rod Worth](step3_assembly_results.png)

### 3D Assembly Benchmark Verification (`VALIDATION.md`)
![Tanash 2021 VVER-1200 Assembly Benchmark Comparison](docs/validation_tanash2021.png)

### Interactive 3D Workbench (`workbench/`)
![Workbench Tab 1 — 3D Assembly Cutaway Sandbox](docs/workbench_assembly_3d.png)
![Workbench Tab 2 — 163-Assembly Full-Core Depletion & Isotopic Decay Chains](docs/workbench_fullcore_depletion.png)

---

## Modeling Assumptions & Limitations

- **Single-assembly steps (Steps 1–3 & Tab 1):** Reflective radial boundaries omit finite-core radial leakage; fresh zero-burnup fuel therefore gives $k_{\text{eff}} > 1$.
- **Thermal-hydraulics:** Coupled in-step thermal-hydraulics uses a 1D 4-slab core-averaged energy balance at `16.2 MPa` (IAPWS-95 water density table) with power-scaled linear coolant $\Delta T$ and linear fuel Doppler temperature scaling rather than 3D assembly-wise subchannel CFD or two-phase boiling.
- **Depletion chain & tally scope:** Full-core 3D depletion uses the official ORNL/CASL VERA 255-nuclide thermal PWR chain (`chain_casl_pwr.xml`) with `SHEM-361` flux collapse and direct continuous-energy tallying on primary actinides and poisons (`U235, U238, Pu239, Pu240, Pu241, Xe135, Sm149, Gd155, Gd157`). Control clusters use uniform $\text{B}_4\text{C}$ rods, and full-core depletion tracks 3D assembly-slice peaking ($F_{q,\text{assy}}$) rather than all `50,856` pins individually.
- **Full-core symmetry:** Symmetric depletion runs use the `60° 1/6 Sector` to obtain `6×` per-assembly neutron statistics (`QPTR = 1.0000`); `360°` full-core mode is intended for single-step asymmetric and `N-1 Stuck Rod` snapshot studies.

See [VALIDATION.md](VALIDATION.md) for the complete Tanash et al. (2021) code-to-code benchmark tables and full-core cycle verification data.

---

## Quick Start (Linux / WSL2)

### Prerequisites
- **OpenMC 0.15+** with Python 3.11+, NumPy, Matplotlib, h5py, and Plotly (e.g., via `micromamba` / `conda` in an environment named `openmc-env`).
- Official **ENDF/B-VIII.0 HDF5** cross sections (`OPENMC_CROSS_SECTIONS` pointing to `cross_sections.xml`) and thermal PWR depletion chain (`chain_casl_pwr.xml` or `chain_endfb80_pwr.xml` placed in `~/nuclear_data/`), downloadable from [openmc.org/data](https://openmc.org/data/).

### Running Standalone Physics Scripts
```bash
export OPENMC_CROSS_SECTIONS="$HOME/nuclear_data/endfb-viii.0-hdf5/cross_sections.xml"
python step1_pincell.py
python step2_reactivity.py
python step3_assembly_3d.py
```

### Launching the Interactive 3D Workbench
```bash
cd workbench
python -u server.py --host 127.0.0.1 --port 8080
```
Then open `http://127.0.0.1:8080` in Chrome/Edge. On Windows + WSL2, you can double-click `workbench/start_workbench.bat`.

---

## Repository Structure

```text
.
├── step1_pincell.py                  # Step 1: Hexagonal pin-cell criticality & spectrum
├── step2_reactivity.py               # Step 2: Boron, Doppler, void & spectrum hardening
├── step3_assembly_3d.py              # Step 3: 3D 312-pin assembly + 18 B4C rods
├── step2_results.json                # Cached Step 2 numerical summary
├── step3_results.json                # Cached Step 3 numerical summary
├── *.png                             # Generated geometry & physics figures
├── docs/                             # Interactive workbench screenshots & benchmark charts
├── VALIDATION.md                     # Tanash (2021) benchmark & 315 EFPD full-core verification
└── workbench/
    ├── vver_common.py                # Shared VVER-1200 constants, layouts, safety limits
    ├── engine_assembly.py            # Tab 1: Parameterized 3D single-assembly engine
    ├── engine_fullcore.py            # Tab 2: 3D 163-assembly core + 3D full-core depletion
    ├── engine_depletion.py           # Standalone 2D assembly depletion module
    ├── server.py                     # Zero-dependency local HTTP server + subprocess Cancel API
    ├── static/index.html             # Offline 2-tab HTML/CSS/JS + Plotly WebGL frontend
    ├── start_workbench.bat           # One-click Windows/WSL2 launcher
    └── SPEC.md                       # Internal JSON API & physics contract
```
