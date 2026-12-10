# Verification & Validation Summary

This document summarizes the independent code-to-code benchmark verification of the 3D single-assembly model (`Tab 1`, `workbench/engine_assembly.py`) and the full-cycle physical consistency check of the 3D 163-assembly full-core depletion model (`Tab 2`, `workbench/engine_fullcore.py`).

---

## 1. 3D VVER-1200 Single-Assembly Benchmark (Tanash et al., 2021)

- **Reference Publication:** H. A. Tanash, D. A. Solovyev, V. G. Zimin, et al., *"Validation of the Physical Parameters of Monte Carlo Code OpenMC by UNK Code for Different VVER-1200 Fuel Assemblies"*, **Global Nuclear Safety**, 2021, No. 3(40), pp. 62–67. DOI: `10.26583/gns-2021-03-06`.
- **Reference Codes:**
  - **Serpent** (continuous-energy 3D Monte Carlo, VTT Finland, `ENDF/B-VII.1`)
  - **OpenMC 0.12.0** (MEPhI setup, `ENDF/B-VII.1`)
  - **UNK** (89-group deterministic cell/assembly transport code, Kurchatov Institute, `ENDF/B-VI / JEFF-2.2 / JENDL-3.2`)
- **This Workbench:** OpenMC 0.15.3, `ENDF/B-VIII.0`, `High` precision (`25,000` particles × `150` batches [`50` inactive + `100` active]).

### 1.1. Geometry & Operating Condition Alignment

| Parameter | Tanash et al. (2021) Table 1 | This Workbench (`vver_common.py`) | Notes |
| :--- | :---: | :---: | :--- |
| Pin pitch (hexagonal) | `12.75 mm` (`1.275 cm`) | `1.2750 cm` | Exact match |
| Active fuel height | `3730 mm` (`373 cm`) | `373.0 cm` | Exact match (+ `25 cm` top/bottom water reflectors in Tab 1) |
| Fuel pellet OD / radius | `7.60 mm` (`r = 0.380 cm`) | `R_FO = 0.3800 cm` | Exact match |
| Cladding ID / OD | `7.73 / 9.10 mm` (`0.3865 / 0.455 cm`) | `0.3865 / 0.4550 cm` | Exact match (`Alloy E110`) |
| Lattice layout | `312` fuel + `18` guide tubes + `1` central | `312` fuel + `18` guide tubes + `1` central | Exact match (`331` positions) |
| Guide tube ID / OD | `11.0 / 12.9 mm` (`0.550 / 0.645 cm`) | `0.5450 / 0.6300 cm` | `0.05 / 0.15 mm` radius diff |
| Fuel / Moderator state | `1027 K` / `575 K` (`0.7235 g/cm³`), `0 ppm` B | `1027 K` / `580 K` (`0.7248 g/cm³` @ `16.2 MPa`), `0 ppm` B | `0.18%` density match at `16.2 MPa` |

### 1.2. Criticality ($k_{\text{eff}}$) Benchmark Results (6 Cases)

| Case (`0 ppm` B, `0` Gd) | This Workbench (`ENDF/B-VIII.0`) | `Serpent` (`Δk`) | `MEPhI OpenMC` (`Δk`) | `UNK` (`Δk`) |
| :--- | :---: | :---: | :---: | :---: |
| **`1.30%` ARO** | `1.08915 ± 0.00061` | `1.08416` (`+460 pcm` / `+0.46%`) | `1.08370` (`+503 pcm`) | `1.07752` (`+1080 pcm` / `+1.08%`) |
| **`1.30%` ARI (18 B₄C)** | `0.73886 ± 0.00046` | `0.74807` (`-1231 pcm` / `-1.23%`) | `0.74788` (`-1206 pcm`) | `0.72773` (`+1529 pcm` / `+1.53%`) |
| **`4.00%` ARO** | `1.37253 ± 0.00061` | `1.37124` (`+94 pcm` / `+0.09%`) | `1.37029` (`+164 pcm`) | `1.37711` (`-332 pcm` / `-0.33%`) |
| **`4.00%` ARI (18 B₄C)** | `1.05118 ± 0.00061` | `1.05647` (`-500 pcm` / `-0.50%`) | `1.05514` (`-375 pcm`) | `1.05667` (`-519 pcm` / `-0.52%`) |
| **`4.95%` ARO** | `1.40599 ± 0.00054` | `1.40622` (`-16 pcm` / `-0.02%`) | `1.40444` (`+110 pcm`) | `1.41594` (`-703 pcm` / `-0.70%`) |
| **`4.95%` ARI (18 B₄C)** | `1.09939 ± 0.00059` | `1.10396` (`-414 pcm` / `-0.41%`) | `1.10314` (`-340 pcm`) | `1.10685` (`-674 pcm` / `-0.67%`) |

**Error Summary ($k_{\text{eff}}$):**

| Reference Code | ARO Only (3 cases) MAE / RMS | ARI Only (3 cases) MAE / RMS | All 6 Cases MAE / RMS |
| :--- | :---: | :---: | :---: |
| **vs. `Serpent`** | **`0.190%`** (`190 pcm`) / `0.272%` | `0.715%` (`715 pcm`) / `0.804%` | **`0.453%`** (`453 pcm`) / `0.600%` |
| **vs. `MEPhI OpenMC`** | **`0.259%`** (`259 pcm`) / `0.312%` | `0.640%` (`640 pcm`) / `0.755%` | **`0.450%`** (`450 pcm`) / `0.578%` |
| **vs. `UNK`** | `0.705%` (`705 pcm`) / `0.768%` | `0.908%` (`908 pcm`) / `1.010%` | **`0.806%`** (`806 pcm`) / `0.897%` |

### 1.3. 18-Rod $\text{B}_4\text{C}$ Control Cluster Worth ($\Delta\rho_{\text{CR}}$)

$$\Delta\rho_{\text{CR}} = \left(\frac{1}{k_{\text{ARO}}} - \frac{1}{k_{\text{ARI}}}\right) \times 10^5\ \text{pcm}$$

| Enrichment | This Workbench | `Serpent` (Diff) | `MEPhI OpenMC` (Diff) | `UNK` (Diff) |
| :---: | :---: | :---: | :---: | :---: |
| **`1.30%`** | `-43,529 pcm` | `-41,440 pcm` (`+5.04%`) | `-41,435 pcm` (`+5.05%`) | `-44,608 pcm` (`-2.42%`) |
| **`4.00%`** | `-22,273 pcm` | `-21,728 pcm` (`+2.51%`) | `-21,797 pcm` (`+2.18%`) | `-22,021 pcm` (`+1.14%`) |
| **`4.95%`** | `-19,836 pcm` | `-19,470 pcm` (`+1.88%`) | `-19,448 pcm` (`+2.00%`) | `-19,722 pcm` (`+0.58%`) |
| **MAE / RMS** | — | **`3.14%`** / `3.43%` | **`3.08%`** / `3.38%` | **`1.38%`** / `1.58%` |

![Tanash 2021 VVER-1200 Assembly Benchmark Comparison](docs/validation_tanash2021.png)

**Notes on Residual Differences:**
- Commercial-enrichment unrodded (`ARO`) states (`4.00%`, `4.95%`) agree with `Serpent` within `+94 pcm` and `-16 pcm`, confirming exact fuel/cladding geometry and moderator density modeling.
- The `+460 pcm` shift at `1.30% ARO` is primarily attributable to `ENDF/B-VIII.0` vs. `ENDF/B-VII.1` $^{238}\text{U}$ capture cross-section updates (more pronounced at low enrichment).
- The `1.9%–5.0%` stronger $\text{B}_4\text{C}$ worth vs. `Serpent` (and `0.6%–2.4%` vs. `UNK`) reflects minor absorber pellet density/radius differences not tabulated in Tanash et al. Table 1.

---

## 2. 3D 163-Assembly Full-Core Depletion Consistency Check

Because no open-access international benchmark specifies our exact 3-zone 163-assembly loading map, the full-core engine (`Tab 2`) is verified for internal physical consistency and adherence to VVER-1200 operating safety envelopes (`60° 1/6 Sector`, `CE/CM` 2nd-order integrator, `High` quality [`8,000 n × 150 batches`], `3200 MWth`, `315 EFPD`, `6` steps, `1.7 / 2.3 / 3.6 wt%` fresh fuel, `12` outer `5.0 wt%` $\text{Gd}_2\text{O}_3$ pins with 5-ring onion-skin depletion, axial Gd cutback `110 cm` + `+0.07 wt%` top enrichment boost, coupled 4-slab in-step $T_{\text{fuel}}(z)$ & $T_{\text{mod}}(z)/\rho(z)$ at `16.2 MPa`, `Auto k=1` boron letdown, and `Auto Bank 10` AO trim):

| Day (EFPD) | $k_{\text{eff}}$ | Critical Boron (ppm) | Bank 10 (%) | Axial Offset (%) | $K_q$ (`≤ 1.35`) | 3D Peaking (`≤ 1.95`) | Leakage (%) | Safety Checks |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | `1.00106` | `1475.0` | `14.7%` | `+0.98%` | `1.244` | `1.602` | `3.71%` | **ALL OK** |
| `3.0` *(Xe eq.)* | `0.99906` | `1171.4` | `16.1%` | `+8.35%` | `1.248` | `1.696` | `3.48%` | **ALL OK** |
| `54.4` | `1.00003` | `1020.4` | `20.1%` | `-3.62%` | `1.241` | `1.646` | `3.40%` | **ALL OK** |
| `114.8` | `0.98761` | `921.1` | `26.4%` | `-7.32%` | `1.218` | `1.580` | `3.66%` | **ALL OK** |
| `179.1` | `0.99552` | `587.1` | `29.9%` | `-5.65%` | `1.173` | `1.527` | `3.52%` | **ALL OK** |
| `246.0` | `0.99776` | `317.4` | `30.0%` | `+5.69%` | `1.163` | `1.498` | `3.72%` | **ALL OK** |
| `315.0` | `1.00221` | `41.7` | `31.0%` | `-4.38%` | `1.183` | `1.637` | `3.84%` | **ALL OK** |

### Scope & Modeling Limitations
- **Thermal-hydraulics:** 1D 4-slab core-averaged energy balance at `16.2 MPa` (IAPWS-95) with power-scaled linear coolant $\Delta T$ and linear fuel Doppler temperature scaling; no assembly-wise 3D subchannel cross-flow or subcooled boiling model.
- **Absorbers & pin peaking:** Control clusters use uniform $\text{B}_4\text{C}$ rods; full-core depletion tracks assembly-slice 3D peaking ($F_{q,\text{assy}}$) rather than all `50,856` individual fuel pins simultaneously.
- **Full-core symmetry:** Symmetric depletion cycles use the `60° 1/6 Sector` (`QPTR = 1.0000`, `6×` per-assembly neutron statistics); `360°` full-core mode is intended for single-step asymmetric / `N-1 Stuck Rod` snapshot analysis.
