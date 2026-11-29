# VVER-1200 Interactive OpenMC Workbench — Interface Contract (`SPEC.md`)

All workbench files live under `workbench/`.

All UI labels, titles, axes, legends, and JSON notes MUST be in clean technical **English**.

---

## 1. Shared Module (`vver_common.py`)
Already created. Provides:
- Geometry constants (`R_FO`, `R_CI`, `R_CO`, `R_CR_ABS`, `R_CR_CLAD`, `R_GT_IN`, `R_GT_OUT`, `PIN_PITCH`, `ASSY_PITCH`, `ACTIVE_H`, `REFL_H`, `HALF_H`, `TOTAL_HALF_H`, `LHGR_AVG_W_CM`, `DEFAULT_XS_PATH`, `DEFAULT_CHAIN_PATH`)
- `get_assembly_layout(n_gd=0, outer_ring_mode="ring10")` -> 331 dicts with `role` in `{'CT','GT','F_IN','F_OUT','F_GD'}` and `gt_id` `0..17`
- `get_guide_tube_metadata()` -> 18 dicts `{gt_id, ring, idx, x, y, group}`
- `make_uo2_fuel`, `make_borated_water`, `make_structural_materials`
- `map_hex_distribcell_xy`, `evaluate_assembly_safety`, `evaluate_fullcore_safety`, `ensure_cross_sections_env`

---

## 2. Engine 1: `engine_assembly.py` (Single 3D VVER-1200 Assembly Sandbox)
Must expose:
```python
def run_assembly_simulation(params: dict, work_dir: str, progress_cb=None) -> dict
```
### Input `params` (with defaults):
- `selected_rods`: `list[int]` of guide tube IDs in `0..17` (default `[]`, e.g., `[0,1,2,3,4,5]` for 1/3 rods, or any 7 chosen IDs)
- `rod_insertion_pct`: `float` in `0.0..100.0` (0 = fully withdrawn at top `z = +HALF_H`, 100 = fully inserted down to `z = -HALF_H`; inserted rod spans `[+HALF_H - (pct/100)*ACTIVE_H, +HALF_H]`)
- `inner_enrichment_wt`: `float` in `1.5..5.0` (default `4.4`)
- `outer_enrichment_wt`: `float` in `1.5..5.0` (default `4.4`)
- `outer_ring_mode`: `"ring10"` | `"ring9_10"` | `"none"` (default `"ring10"`)
- `n_gd_pins`: `int` in `0..18` (default `0`, e.g. `0, 6, 8, 12`)
- `gd_wt_pct`: `float` in `0.0..10.0` (default `5.0`)
- `boron_ppm`: `float` in `0.0..2500.0` (default `600.0`)
- `t_fuel_k`: `float` in `600.0..1500.0` (default `900.0`)
- `void_pct`: `float` in `0.0..60.0` (default `0.0`)
- `axial_density_profile`: `bool` (default `False` — when `True`, splits active height into 8 axial water zones varying linearly from `0.73*(1-void)` at bottom to `0.65*(1-void)` at top, with matching temperatures 570 K -> 602 K)
- `quality`: `"fast"` | `"high"` (default `"fast"`: `batches=80, inactive=30, particles=10000` ~15–25s; `"high"`: `batches=150, inactive=50, particles=25000` ~55–75s)
- `ref_rho_pcm`: `float | None` (optional reference reactivity in pcm to compute `delta_rho_pcm` relative to a baseline run)

### Output `dict` (JSON-serializable):
```json
{
  "kind": "assembly",
  "params": { ... },
  "k_eff": 1.3205,
  "k_std": 0.0008,
  "rho_pcm": 24271.1,
  "rho_std_pcm": 45.9,
  "delta_rho_pcm": -605.0,
  "f_pin": 1.087,
  "f_q_3d": 1.625,
  "lhgr_max_w_cm": 274.1,
  "axial_offset_pct": -0.21,
  "leakage_pct": 0.35,
  "n_axial": 16,
  "z_edges": [...],
  "z_centers": [...],
  "axial_power": [...],
  "axial_power_std": [...],
  "pins": [
    {"x": 0.0, "y": 1.275, "role": "F_IN"|"F_OUT"|"F_GD", "power_2d": 1.012, "power_z": [16 floats]}
  ],
  "guide_tubes": [
    {"gt_id": 0, "x": 3.825, "y": 0.0, "inserted": true, "z_tip": -74.6}
  ],
  "central_tube": {"x": 0.0, "y": 0.0},
  "safety_checks": [ ... ],
  "elapsed_s": 18.4
}
```

---

## 3. Engine 2: `engine_depletion.py` (Time Evolution / Burnup via `openmc.deplete`)
Must expose:
```python
def run_depletion_simulation(params: dict, work_dir: str, progress_cb=None) -> dict
```
### Input `params` (with defaults):
- `inner_enrichment_wt`: `float` (default `4.4`)
- `outer_enrichment_wt`: `float` (default `4.0`)
- `outer_ring_mode`: `"ring10"` | `"none"` (default `"ring10"`)
- `n_gd_pins`: `int` in `0..18` (default `12`)
- `gd_wt_pct`: `float` in `0.0..10.0` (default `5.0`)
- `boron_ppm`: `float` (default `600.0`)
- `t_fuel_k`: `float` (default `900.0`)
- `cycle_days`: `float` in `30..1000` (default `450.0` EFPD — ~15–18 month cycle)
- `n_steps`: `int` in `4..12` (default `8`; always include an early 3-day xenon-equilibrium step!)
- `power_mw_assy`: `float` (default `19.632` MW_th per VVER-1200 assembly)
- `quality`: `"fast"` | `"high"` (default `"fast"`: 2D infinite-axial slice of the 331-pin assembly so `openmc.deplete` runs fast ~2–4 min for 8 steps with `batches=50, inactive=15, particles=4000`; `"high"`: `batches=80, inactive=20, particles=10000`)

### Output `dict` (JSON-serializable):
```json
{
  "kind": "depletion",
  "params": { ... },
  "days": [0.0, 3.0, ...],
  "burnup_gwd_tu": [0.0, 0.12, ...],
  "k_inf": [...],
  "k_std": [...],
  "rho_pcm": [...],
  "nuclides": {
    "U235": [...], "U238": [...], "Pu239": [...], "Pu240": [...],
    "Xe135": [...], "Sm149": [...], "Gd155": [...], "Gd157": [...]
  },
  "cycle_summary": {
    "boc_k": 1.245, "xe_eq_drop_pcm": -2850, "eoc_k": 0.985,
    "critical_days_efpd": 412.0, "critical_burnup_gwd_tu": 16.5,
    "gd157_depleted_day": 180.0
  },
  "safety_checks": [ ... ],
  "elapsed_s": 145.2
}
```
Note: `nuclides` values are total atom density in fuel (atoms/barn-cm) OR relative/kg mass — specify explicitly in `nuclide_units = "atoms/barn-cm"`!

---

## 4. Engine 3: `engine_fullcore.py` (Full 3D 163-Assembly VVER-1200 Core + Steel Baffle + Vacuum BC)
Must expose:
```python
def run_fullcore_simulation(params: dict, work_dir: str, progress_cb=None) -> dict
```
### Input `params` (with defaults):
- `enr_zone1_wt`: `float` (default `1.6` — inner low-enrichment checker assemblies, realistic BOC 3-zone VVER-1200 core!)
- `enr_zone2_wt`: `float` (default `2.4` — middle enrichment assemblies)
- `enr_zone3_wt`: `float` (default `3.6` — outer high-enrichment ring to flatten core radial power!)
- `n_gd_outer`: `int` (default `6`, Gd pins in high-enrichment outer assemblies)
- `gd_wt_pct`: `float` (default `5.0`)
- `boron_ppm`: `float` (default `600.0`)
- `t_fuel_k`: `float` (default `900.0`)
- `void_pct`: `float` (default `0.0`)
- `axial_density_profile`: `bool` (default `True`)
- `bank_mode`: `"ARO"` | `"BANK10_HALF"` | `"BANKS_HALF"` | `"SCRAM_ALL"` | `"SCRAM_STUCK_ROD"` (default `"ARO"`)
- `bank_insertion_pct`: `float` in `0.0..100.0` (default `0.0` for ARO, `50.0` for BANK10_HALF/BANKS_HALF, `100.0` for SCRAM)
- `baffle_thickness_cm`: `float` (default `6.0` cm stainless steel core baffle around the 163-assembly core, followed by `25.0` cm water reflector + `vacuum` outer cylindrical boundary!)
- `quality`: `"fast"` | `"high"` (default `"fast"`: `batches=70, inactive=25, particles=10000` ~45–75s; `"high"`: `batches=120, inactive=40, particles=25000` ~2.5 min)

### Output `dict` (JSON-serializable):
```json
{
  "kind": "fullcore",
  "params": { ... },
  "k_eff": 1.0082,
  "k_std": 0.0009,
  "rho_pcm": 813.3,
  "rho_std_pcm": 88.5,
  "leakage_pct": 3.42,
  "kq_max": 1.29,
  "fq_core_3d": 1.84,
  "axial_offset_pct": -3.5,
  "n_axial": 12,
  "z_edges": [...],
  "z_centers": [...],
  "axial_power": [...],
  "axial_power_std": [...],
  "assemblies": [
    {"assy_id": 0, "ring": 0, "x": 0.0, "y": 0.0, "zone": 1, "rodded": false, "insertion_pct": 0.0, "power_2d": 1.12, "power_z": [12 floats]}
  ],
  "baffle_inner_r_cm": 161.0,
  "baffle_outer_r_cm": 167.0,
  "reflector_outer_r_cm": 192.0,
  "safety_checks": [ ... ],
  "elapsed_s": 58.2
}
```

---

## 5. Server & Frontend (`server.py`, `static/index.html`, `start_workbench.bat`)
- Server runs inside WSL (`openmc-env`) on `127.0.0.1:8080` (configurable via `--port`).
- Endpoints:
  - `GET /` -> `static/index.html`
  - `GET /plotly.min.js` -> serves local `plotly/package_data/plotly.min.js`
  - `GET /api/defaults` -> guide tubes metadata, 331-pin preview coordinates, presets, depletion chain availability
  - `POST /api/run_assembly`, `POST /api/run_depletion`, `POST /api/run_fullcore` -> returns `{"job_id": "..."}`
  - `GET /api/job/<job_id>` -> live progress, elapsed time, and `result` JSON
  - `GET /api/history` -> saved session runs
- Frontend (`static/index.html`) requirements:
  - Clean light engineering theme, 100% English, zero CSS specificity collisions (`.plotly-host` separate from floating HUD!).
  - 3 tabs: **1. Assembly Sandbox** (~15–25s), **2. Burnup & Depletion** (~2–4 min), **3. Full 163-Assembly Core** (~1 min).
  - Tab 1 includes interactive clickable SVG hexagonal map of the 18 guide tubes + quick-select buttons (`None`, `1/3 (6 Inner)`, `1/3 (6 Outer)`, `2/3 (12)`, `All (18)`, `7 Asymmetric`), slider for rod insertion `0–100%`, radial enrichment controls, Gd rod count (`0–18`) & wt%, boron/temp/void, optional axial water density toggle, presets, live progress bar, VVER-1200 Safety Limits Panel (`OK` / `WARNING` / `EXCEEDED`), 2D radial + axial Plotly charts, and rotatable 3D Plotly WebGL assembly with independent **Full / Cutaway** toggle and bottom-left HUD card!
  - Tab 2 includes burnup controls, $k_\infty(t)$ curve, and interactive multi-nuclide concentration curves ($^{235}\text{U}, ^{239}\text{Pu}, ^{155}\text{Gd}, ^{157}\text{Gd}, ^{135}\text{Xe}, ^{149}\text{Sm}$).
  - Tab 3 includes 3-zone enrichments, control bank selector (`ARO`, `BANK10_HALF`, `BANKS_HALF`, `SCRAM_ALL`, `SCRAM_STUCK_ROD`), baffle thickness, axial water profile, 2D 163-assembly hexagonal power map + rotatable 3D 163-assembly core (with Full / Cutaway toggle + steel baffle cylinder wireframe!).


---

## 6. Phase 2 Unified Upgrade Contract (2-Tab Layout: Full-Core Clickable 121 Clusters + 3D Full-Core Depletion)

### A. `engine_fullcore.py` additions
1. `get_fullcore_layout_metadata() -> dict`:
   Returns:
   ```json
   {
     "assemblies": [
       {"assy_id": 0, "ring": 0, "idx": 0, "x": 0.0, "y": 0.0, "zone": 2, "has_crdm": true, "bank_id": 10}
     ],
     "crdm_ids": [ ... 121 ints ... ],
     "cluster_presets": {
       "ARO": [],
       "BANK10": [ ... 12 symmetric CRDM assy_ids ... ],
       "HALF_BANKS": [ ... 61 symmetric CRDM assy_ids ... ],
       "SCRAM_ALL": [ ... all 121 CRDM assy_ids ... ],
       "SCRAM_STUCK_ROD": [ ... 120 CRDM assy_ids excluding stuck rod ... ]
     },
     "baffle_inner_r_cm": 168.0
   }
   ```
   - `has_crdm` is `True` for the 121 interior assemblies (Rings 0..5 + non-corner Ring 6), `False` for the 42 baffle-facing Zone-3 assemblies.

2. `run_fullcore_simulation(params: dict, work_dir: str, progress_cb=None) -> dict`:
   - Supports new optional input `selected_clusters: list[int] | None` (subset of `crdm_ids`, `0..162`).
   - If `selected_clusters is not None`, those exact `assy_id`s are rodded at `bank_insertion_pct` (`0..100%`), overriding `bank_mode`!
   - Each item in output `assemblies` includes `has_crdm: bool` in addition to existing keys (`assy_id, ring, x, y, zone, rodded, insertion_pct, power_2d, power_z`).
   - Also supports optional `ref_rho_pcm: float | None` -> returns `delta_rho_pcm: float | None`.

3. `run_fullcore_depletion(params: dict, work_dir: str, progress_cb=None) -> dict`:
   - Runs real 3D 163-assembly VVER-1200 depletion using `openmc.deplete` (`CoupledOperator` + `PredictorIntegrator`) at `core_power_mw` (default `3200.0` MW_th).
   - Accepts all `run_fullcore_simulation` params (`selected_clusters`, `bank_mode`, `bank_insertion_pct`, `enr_zone1_wt`, `enr_zone2_wt`, `enr_zone3_wt`, `n_gd_outer`, `gd_wt_pct`, `boron_ppm`, `t_fuel_k`, `void_pct`, `axial_density_profile`, `baffle_thickness_cm`, `quality`) PLUS:
     - `cycle_days`: `float` (`30..900`, default `360.0`)
     - `n_steps`: `int` (`3..10`, default `6`, always starts with `3.0`-day Xe-135 equilibrium step)
     - `core_power_mw`: `float` (default `3200.0`)
   - Quality modes:
     - `"fast"`: `batches=50, inactive=15, particles=4000`, `chain_casl_pwr.xml` + `reaction_rate_mode="flux"` with direct continuous-energy tallying of `["fission", "(n,gamma)"]` for `U235, U238, Pu239, Pu240, Pu241, Xe135, Sm149, Gd155, Gd157` (~15–25 s/step).
     - `"high"`: `batches=80, inactive=25, particles=10000`, `chain_endfb80_pwr.xml`, `reaction_rate_mode="direct"`.
   - Sets exact 3D volumes (`n_pins * pi * R_FO^2 * ACTIVE_H`) on each depletable zone fuel material (`fuel_z1`, `fuel_z2`, `fuel_z3`, and `fuel_z3_gd` when active).
   - Reads `openmc_simulation_n{step}.h5` for every step `0..n_steps` to populate `step_snapshots` (each snapshot has full 163-assembly 3D `power_z`, `power_2d`, `axial_power`, `axial_power_std`, `k_eff`, `k_std`, `rho_pcm`, `leakage_pct`, `kq_max`, `fq_core_3d`, `axial_offset_pct`, and `safety_checks`).
   - Returns exact JSON keys:
     `kind: "fullcore_depletion"`, `params`, `days`, `burnup_gwd_tu`, `k_eff`, `k_std`, `rho_pcm`, `leakage_pct`, `kq_max`, `axial_offset_pct`, `nuclide_units: "atoms/barn-cm"`, `nuclides_core`, `nuclides_by_zone` (dict with keys `"Core Average"`, `"Zone 1 (Inner)"`, `"Zone 2 (Middle)"`, `"Zone 3 (Outer UO2)"`, and optionally `"Zone 3 (Outer Gd)"`), `cycle_summary` (`boc_k`, `xe_eq_drop_pcm`, `eoc_k`, `critical_days_efpd`, `critical_burnup_gwd_tu`, `gd157_depleted_day`, `boc_leakage_pct`, `eoc_leakage_pct`), `n_axial`, `z_edges`, `z_centers`, `baffle_inner_r_cm`, `baffle_outer_r_cm`, `reflector_outer_r_cm`, `step_snapshots`, `safety_checks`, `elapsed_s`.

### B. `server.py` & `static/index.html` 2-Tab Upgrade
- `GET /api/defaults` adds `"fullcore_layout": engine_fullcore.get_fullcore_layout_metadata()`.
- `POST /api/run_fullcore` accepts `selected_clusters` (`list[int] | None`) and `ref_rho_pcm`.
- `POST /api/run_fullcore_depletion` starts a background `engine_fullcore.run_fullcore_depletion` job under `SIM_LOCK` and persists summaries in `history.json` (with `kind = "fullcore_depletion"`).
- `static/index.html` uses **2 clean top-level tabs**:
  1. `1. Assembly Sandbox (~15–25s)` — unchanged Tab 1 single-assembly sandbox.
  2. `2. Realistic 3D VVER-1200 Core (163 Assemblies)` — unified realistic 3D core with:
     - Interactive clickable 163-assembly SVG Core Cluster Selector (121 clickable interior CRDM clusters + quick buttons `ARO (0)`, `Bank 10 (12)`, `Half (61)`, `All 121 (SCRAM)`, `SCRAM - 1 Stuck`, plus `Cluster Insertion Depth 0–100%` slider).
     - Mode toggle: `Static 3D Snapshot (~20s)` vs `3D Time Evolution / Depletion (~2 min)` (exposing `Cycle Length (days)`, `Time Steps`, `Core Power (MWth)` when Time Evolution is selected).
     - Time-Step Scrubber Bar (slider + clickable day chips + Play/Pause button) above the 3D 163-assembly viewer whenever a `fullcore_depletion` result is loaded, live-updating the 3D Full/Cutaway core, HUD card, Safety Limits cards, 2D 163-assembly power map, and Core Axial Power Profile!
     - Below the 2D charts (visible for `fullcore_depletion`): Cycle Summary strip + `k_eff(t) & Reactivity` chart + `Isotopic & Decay Chain Evolution` chart with Zone Selector (`Core Average`, `Zone 1 (Inner)`, `Zone 2 (Middle)`, `Zone 3 (Outer UO2)`, `Zone 3 (Outer Gd)`), nuclide checkboxes, and Log Y-axis toggle!
