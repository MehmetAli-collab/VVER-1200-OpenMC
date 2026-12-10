"""
VVER-1200 Interactive OpenMC Workbench — Local HTTP Server.

Zero third-party web framework dependencies (Python 3.11 standard library only).
Serves the interactive workbench UI, local Plotly.js bundle, defaults/presets,
asynchronous single-locked OpenMC simulation jobs, and persistent run history.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Ensure workbench directory is on sys.path before importing vver_common
WORKBENCH_DIR = Path(__file__).resolve().parent
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

import vver_common  # noqa: E402

# Configure ENDF/B-VIII.0 cross sections environment at startup
vver_common.ensure_cross_sections_env()

STATIC_DIR = WORKBENCH_DIR / "static"
RUNS_DIR = WORKBENCH_DIR / "runs"
HISTORY_FILE = RUNS_DIR / "history.json"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,80}$")

# Concurrency & state management
SIM_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
ACTIVE_JOB_ID: str | None = None
ACTIVE_PROC: subprocess.Popen | None = None
CANCELLED_JOBS: set[str] = set()
HISTORY: list[dict[str, Any]] = []
MAX_HISTORY_ITEMS = 100

_PLOTLY_JS_PATH: Path | None = None


def _find_plotly_js() -> Path | None:
    """Locate plotly/package_data/plotly.min.js from the installed plotly package."""
    global _PLOTLY_JS_PATH
    if _PLOTLY_JS_PATH is not None and _PLOTLY_JS_PATH.exists():
        return _PLOTLY_JS_PATH
    try:
        import plotly  # type: ignore

        candidate = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if candidate.exists():
            _PLOTLY_JS_PATH = candidate
            return candidate
    except Exception:
        pass
    return None


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and non-native numeric scalars to JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    # Handle numpy scalars / arrays gracefully if an engine leaves any
    if hasattr(obj, "tolist"):
        return _sanitize_json(obj.tolist())
    if hasattr(obj, "item"):
        return _sanitize_json(obj.item())
    return str(obj)


def _load_history_from_disk() -> list[dict[str, Any]]:
    """Load saved run summaries from workbench/runs/history.json."""
    if not HISTORY_FILE.exists():
        return []
    try:
        with HISTORY_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return data[:MAX_HISTORY_ITEMS]
    except Exception as exc:
        print(f"[server] Warning: could not read {HISTORY_FILE}: {exc}", flush=True)
    return []


def _save_history_to_disk(items: list[dict[str, Any]]) -> None:
    """Atomically persist run history summaries to workbench/runs/history.json."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = HISTORY_FILE.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(items[:MAX_HISTORY_ITEMS]), fh, indent=2)
    os.replace(tmp_path, HISTORY_FILE)


HISTORY = _load_history_from_disk()


def _build_presets() -> list[dict[str, Any]]:
    """Return the 5 canonical one-click Tab 1 assembly sandbox presets."""
    return [
        {
            "id": "nominal_aro",
            "name": "Nominal ARO (All Rods Out)",
            "description": "Uniform 4.4 wt% UO2 assembly, all 18 control rods withdrawn, 600 ppm boron.",
            "params": {
                "selected_rods": [],
                "rod_insertion_pct": 0.0,
                "inner_enrichment_wt": 4.4,
                "outer_enrichment_wt": 4.4,
                "outer_ring_mode": "ring10",
                "n_gd_pins": 0,
                "gd_wt_pct": 5.0,
                "boron_ppm": 600.0,
                "t_fuel_k": 900.0,
                "void_pct": 0.0,
                "axial_density_profile": False,
                "quality": "fast",
            },
        },
        {
            "id": "half_bank_all18",
            "name": "Half-Inserted Bank (All 18 @ 50%)",
            "description": "All 18 B4C control rods inserted to assembly midplane (z_tip = 0 cm).",
            "params": {
                "selected_rods": list(range(18)),
                "rod_insertion_pct": 50.0,
                "inner_enrichment_wt": 4.4,
                "outer_enrichment_wt": 4.4,
                "outer_ring_mode": "ring10",
                "n_gd_pins": 0,
                "gd_wt_pct": 5.0,
                "boron_ppm": 600.0,
                "t_fuel_k": 900.0,
                "void_pct": 0.0,
                "axial_density_profile": False,
                "quality": "fast",
            },
        },
        {
            "id": "seven_asym_profiled_gd",
            "name": "7 Asymmetric Rods @ 70% + Profiled + 8 Gd",
            "description": "Asymmetric 7-rod insertion at 70% depth, 4.4/3.8 wt% radial profiling, 8 Gd2O3 pins, 8-zone axial water density.",
            "params": {
                "selected_rods": [0, 1, 2, 6, 7, 12, 13],
                "rod_insertion_pct": 70.0,
                "inner_enrichment_wt": 4.4,
                "outer_enrichment_wt": 3.8,
                "outer_ring_mode": "ring10",
                "n_gd_pins": 8,
                "gd_wt_pct": 5.0,
                "boron_ppm": 600.0,
                "t_fuel_k": 900.0,
                "void_pct": 0.0,
                "axial_density_profile": True,
                "quality": "fast",
            },
        },
        {
            "id": "third_inner_profiled_gd",
            "name": "1/3 Rods (6 Inner) @ 80% + Profiled + 8 Gd",
            "description": "6 inner-ring control rods at 80% insertion, 4.4/3.8 wt% radial profiling, 8 Gd2O3 pins, 8-zone axial water density.",
            "params": {
                "selected_rods": [0, 1, 2, 3, 4, 5],
                "rod_insertion_pct": 80.0,
                "inner_enrichment_wt": 4.4,
                "outer_enrichment_wt": 3.8,
                "outer_ring_mode": "ring10",
                "n_gd_pins": 8,
                "gd_wt_pct": 5.0,
                "boron_ppm": 600.0,
                "t_fuel_k": 900.0,
                "void_pct": 0.0,
                "axial_density_profile": True,
                "quality": "fast",
            },
        },
        {
            "id": "full_scram_ari",
            "name": "Full Scram ARI (All 18 @ 100%)",
            "description": "Emergency full scram: all 18 B4C control rods inserted to active core bottom.",
            "params": {
                "selected_rods": list(range(18)),
                "rod_insertion_pct": 100.0,
                "inner_enrichment_wt": 4.4,
                "outer_enrichment_wt": 4.4,
                "outer_ring_mode": "ring10",
                "n_gd_pins": 0,
                "gd_wt_pct": 5.0,
                "boron_ppm": 600.0,
                "t_fuel_k": 900.0,
                "void_pct": 0.0,
                "axial_density_profile": False,
                "quality": "fast",
            },
        },
    ]


def _fallback_fullcore_layout_metadata() -> dict[str, Any]:
    """Deterministic VVER-1200 163-assembly & 121-CRDM fallback layout matching SPEC.md Section 6A."""
    pitch = float(vver_common.ASSY_PITCH)
    ring7_baffle_corners = {0, 7, 14, 21, 28, 35}
    stuck_rod_pos = (2, 1)

    def _xy(r: int, k: int) -> tuple[float, float]:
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

    def _zone(r: int, k: int) -> int:
        if r == 7:
            return 3
        if r == 6:
            if k % 6 == 0:
                return 3
            return 1 if (k % 6 == 3) else 2
        if r == 5:
            return 1 if (k % 5) in (1, 4) else 2
        if r in (4, 2):
            return 1 if (k % 2 == 0) else 2
        if r == 3:
            return 2 if (k % 3 == 0) else 1
        if r == 1:
            return 1
        return 2

    assemblies: list[dict[str, Any]] = []
    crdm_ids: list[int] = []
    bank10_ids: list[int] = []
    half_bank_ids: list[int] = []
    stuck_id: int | None = None
    assy_id = 0

    for r in range(8):
        n_pos = 1 if r == 0 else 6 * r
        for k in range(n_pos):
            if r == 7 and k in ring7_baffle_corners:
                continue
            x, y = _xy(r, k)
            zone = _zone(r, k)
            has_crdm = not (r == 7 or (r == 6 and k % 6 == 0))
            is_bank10 = (r == 3 and (k % 3 == 0)) or (r == 5 and (k % 5 == 0))
            bank_id = 10 if is_bank10 else (0 if not has_crdm else ((r + k) % 9) + 1)
            assemblies.append({
                "assy_id": assy_id,
                "ring": r,
                "idx": k,
                "x": round(x, 3),
                "y": round(y, 3),
                "zone": zone,
                "has_crdm": has_crdm,
                "bank_id": bank_id,
            })
            if has_crdm:
                crdm_ids.append(assy_id)
                if is_bank10:
                    bank10_ids.append(assy_id)
                if (r, k) == stuck_rod_pos:
                    stuck_id = assy_id
                if r == 0 or (r % 2 == 1 and k % 2 == 0) or (r % 2 == 0 and k % 2 == 1):
                    half_bank_ids.append(assy_id)
            assy_id += 1

    # Ensure deterministic 61-cluster symmetric HALF_BANKS preset
    if len(half_bank_ids) != 61:
        half_bank_ids = sorted(crdm_ids[::2])[:61]

    scram_stuck = [cid for cid in crdm_ids if cid != stuck_id]
    if len(scram_stuck) == len(crdm_ids) and crdm_ids:
        scram_stuck = crdm_ids[:-1]

    return {
        "assemblies": assemblies,
        "crdm_ids": crdm_ids,
        "cluster_presets": {
            "ARO": [],
            "BANK10": sorted(bank10_ids),
            "HALF_BANKS": sorted(half_bank_ids),
            "SCRAM_ALL": list(crdm_ids),
            "SCRAM_STUCK_ROD": scram_stuck,
        },
        "baffle_inner_r_cm": 168.0,
    }


def _get_fullcore_layout_metadata() -> dict[str, Any]:
    """Fetch 163-assembly / 121-CRDM metadata from engine_fullcore with safe fallback."""
    try:
        mod = importlib.import_module("engine_fullcore")
        fn = getattr(mod, "get_fullcore_layout_metadata", None)
        if callable(fn):
            meta = fn()
            if isinstance(meta, dict) and "assemblies" in meta:
                return meta
    except Exception as exc:
        print(f"[server] Warning: engine_fullcore.get_fullcore_layout_metadata unavailable ({exc}); using fallback", flush=True)
    return _fallback_fullcore_layout_metadata()


def _build_defaults_payload() -> dict[str, Any]:
    """Assemble GET /api/defaults payload strictly matching SPEC.md."""
    layout = vver_common.get_assembly_layout(n_gd=0, outer_ring_mode="ring10")
    preview_pins = [
        {
            "x": round(float(p["x"]), 3),
            "y": round(float(p["y"]), 3),
            "role": p["role"],
            "gt_id": p["gt_id"],
            "ring": p["ring"],
            "idx": p["idx"],
        }
        for p in layout
    ]
    with STATE_LOCK:
        active_id = ACTIVE_JOB_ID

    casl_chain_path = os.path.join(os.path.dirname(vver_common.DEFAULT_CHAIN_PATH), "chain_casl_pwr.xml")
    chain_available = os.path.exists(vver_common.DEFAULT_CHAIN_PATH) or os.path.exists(casl_chain_path)

    return {
        "guide_tubes": vver_common.get_guide_tube_metadata(),
        "assembly_preview_pins": preview_pins,
        "gd_candidate_positions": [[r, i] for r, i in vver_common.GD_CANDIDATE_POSITIONS],
        "fullcore_layout": _get_fullcore_layout_metadata(),
        "chain_available": chain_available,
        "cross_sections_available": os.path.exists(
            os.environ.get("OPENMC_CROSS_SECTIONS", vver_common.DEFAULT_XS_PATH)
        ),
        "constants": {
            "pin_pitch": vver_common.PIN_PITCH,
            "assy_pitch": vver_common.ASSY_PITCH,
            "active_h": vver_common.ACTIVE_H,
            "half_h": vver_common.HALF_H,
            "r_co": vver_common.R_CO,
            "r_cr_clad": vver_common.R_CR_CLAD,
            "r_gt_out": vver_common.R_GT_OUT,
            "lhgr_avg_w_cm": round(vver_common.LHGR_AVG_W_CM, 2),
            "assy_power_mw": round(vver_common.ASSY_POWER_MW, 3),
            "core_power_mw": round(vver_common.CORE_POWER_MW, 1),
        },
        "presets": _build_presets(),
        "active_job_id": active_id,
    }


def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return default
        return max(lo, min(hi, v))
    except (TypeError, ValueError):
        return default


def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _normalize_assembly_params(raw: dict[str, Any]) -> dict[str, Any]:
    rods_raw = raw.get("selected_rods", [])
    if not isinstance(rods_raw, list):
        rods_raw = []
    rods = sorted({int(r) for r in rods_raw if isinstance(r, (int, float)) and 0 <= int(r) <= 17})

    outer_mode = str(raw.get("outer_ring_mode", "ring10"))
    if outer_mode not in ("ring10", "ring9_10", "none"):
        outer_mode = "ring10"

    quality = str(raw.get("quality", "fast"))
    if quality not in ("fast", "high"):
        quality = "fast"

    ref_rho = raw.get("ref_rho_pcm", None)
    if ref_rho is not None:
        try:
            ref_rho_val = float(ref_rho)
            ref_rho = None if (math.isnan(ref_rho_val) or math.isinf(ref_rho_val)) else ref_rho_val
        except (TypeError, ValueError):
            ref_rho = None

    return {
        "selected_rods": rods,
        "rod_insertion_pct": _clamp_float(raw.get("rod_insertion_pct"), 0.0, 100.0, 0.0),
        "inner_enrichment_wt": _clamp_float(raw.get("inner_enrichment_wt"), 1.0, 5.0, 4.4),
        "outer_enrichment_wt": _clamp_float(raw.get("outer_enrichment_wt"), 1.0, 5.0, 4.4),
        "outer_ring_mode": outer_mode,
        "n_gd_pins": _clamp_int(raw.get("n_gd_pins"), 0, 18, 0),
        "gd_wt_pct": _clamp_float(raw.get("gd_wt_pct"), 0.0, 10.0, 5.0),
        "boron_ppm": _clamp_float(raw.get("boron_ppm"), 0.0, 2500.0, 600.0),
        "t_fuel_k": _clamp_float(raw.get("t_fuel_k"), 600.0, 1500.0, 900.0),
        "t_mod_k": _clamp_float(raw.get("t_mod_k"), 540.0, 615.0, 586.0),
        "void_pct": _clamp_float(raw.get("void_pct"), 0.0, 60.0, 0.0),
        "axial_density_profile": bool(raw.get("axial_density_profile", False)),
        "quality": quality,
        "ref_rho_pcm": ref_rho,
    }


def _normalize_depletion_params(raw: dict[str, Any]) -> dict[str, Any]:
    outer_mode = str(raw.get("outer_ring_mode", "ring10"))
    if outer_mode not in ("ring10", "none"):
        outer_mode = "ring10"
    quality = str(raw.get("quality", "fast"))
    if quality not in ("fast", "high"):
        quality = "fast"

    return {
        "inner_enrichment_wt": _clamp_float(raw.get("inner_enrichment_wt"), 1.0, 5.0, 4.4),
        "outer_enrichment_wt": _clamp_float(raw.get("outer_enrichment_wt"), 1.0, 5.0, 4.0),
        "outer_ring_mode": outer_mode,
        "n_gd_pins": _clamp_int(raw.get("n_gd_pins"), 0, 18, 12),
        "gd_wt_pct": _clamp_float(raw.get("gd_wt_pct"), 0.0, 10.0, 5.0),
        "boron_ppm": _clamp_float(raw.get("boron_ppm"), 0.0, 2500.0, 600.0),
        "t_fuel_k": _clamp_float(raw.get("t_fuel_k"), 600.0, 1500.0, 900.0),
        "cycle_days": _clamp_float(raw.get("cycle_days"), 30.0, 1000.0, 450.0),
        "n_steps": _clamp_int(raw.get("n_steps"), 4, 12, 8),
        "power_mw_assy": _clamp_float(raw.get("power_mw_assy"), 1.0, 40.0, 19.632),
        "quality": quality,
    }


def _parse_optional_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    except (TypeError, ValueError):
        return None


def _normalize_selected_clusters(raw_val: Any) -> list[int] | None:
    if raw_val is None:
        return None
    if not isinstance(raw_val, (list, tuple)):
        return None
    cleaned: set[int] = set()
    for item in raw_val:
        if isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            ival = int(item)
            if 0 <= ival <= 162:
                cleaned.add(ival)
    return sorted(cleaned)


def _normalize_fullcore_params(raw: dict[str, Any]) -> dict[str, Any]:
    bank_mode = str(raw.get("bank_mode", "ARO")).upper()
    if bank_mode not in ("ARO", "BANK10_HALF", "BANKS_HALF", "SCRAM_ALL", "SCRAM_STUCK_ROD"):
        bank_mode = "ARO"

    selected_clusters = _normalize_selected_clusters(raw.get("selected_clusters", None))
    if selected_clusters is not None:
        default_ins = 0.0 if len(selected_clusters) == 0 else 50.0
    else:
        default_ins = 0.0 if bank_mode == "ARO" else (50.0 if "HALF" in bank_mode else 100.0)

    quality = str(raw.get("quality", "fast")).lower()
    if quality not in ("fast", "high", "ultra"):
        quality = "fast"

    ref_rho = _parse_optional_float(raw.get("ref_rho_pcm", None))

    boron_mode = str(raw.get("boron_mode", "fixed")).strip().lower()
    if boron_mode not in ("fixed", "critical_letdown"):
        boron_mode = "fixed"

    valid_ages = set(getattr(vver_common, "VALID_FUEL_AGES", ("fresh", "cycle1_15", "cycle2_30", "cycle3_45")))
    def _clean_age(val: Any) -> str:
        s = str(val or "fresh").strip().lower()
        return s if s in valid_ages else "fresh"

    core_symmetry = str(raw.get("core_symmetry", "full_360")).strip().lower()
    if core_symmetry not in ("full_360", "sector_60"):
        core_symmetry = "full_360"

    return {
        "enr_zone1_wt": _clamp_float(raw.get("enr_zone1_wt"), 1.0, 5.0, 1.6),
        "enr_zone2_wt": _clamp_float(raw.get("enr_zone2_wt"), 1.0, 5.0, 2.4),
        "enr_zone3_wt": _clamp_float(raw.get("enr_zone3_wt"), 1.0, 5.0, 3.6),
        "fuel_age_zone1": _clean_age(raw.get("fuel_age_zone1", "fresh")),
        "fuel_age_zone2": _clean_age(raw.get("fuel_age_zone2", "fresh")),
        "fuel_age_zone3": _clean_age(raw.get("fuel_age_zone3", "fresh")),
        "n_gd_outer": _clamp_int(raw.get("n_gd_outer"), 0, 18, 6),
        "gd_wt_pct": _clamp_float(raw.get("gd_wt_pct"), 0.0, 10.0, 5.0),
        "gd_radial_rings": bool(raw.get("gd_radial_rings", True)),
        "axial_fuel_shaping": bool(raw.get("axial_fuel_shaping", False)),
        "axial_cutback_half_cm": _clamp_float(raw.get("axial_cutback_half_cm"), 80.0, 150.0, 110.0),
        "axial_top_enr_boost_wt": _clamp_float(raw.get("axial_top_enr_boost_wt"), 0.0, 0.15, 0.03),
        "core_symmetry": core_symmetry,
        "boron_ppm": _clamp_float(raw.get("boron_ppm"), 0.0, 2500.0, 600.0),
        "boron_mode": boron_mode,
        "t_fuel_k": _clamp_float(raw.get("t_fuel_k"), 600.0, 1500.0, 900.0),
        "t_mod_k": _clamp_float(raw.get("t_mod_k"), 540.0, 615.0, 586.0),
        "void_pct": _clamp_float(raw.get("void_pct"), 0.0, 60.0, 0.0),
        "axial_density_profile": bool(raw.get("axial_density_profile", True)),
        "dynamic_fuel_temp": bool(raw.get("dynamic_fuel_temp", False)),
        "dynamic_mod_density": bool(raw.get("dynamic_mod_density", False)),
        "auto_bank10_ao": bool(raw.get("auto_bank10_ao", False)),
        "selected_clusters": selected_clusters,
        "bank_mode": bank_mode,
        "bank_insertion_pct": _clamp_float(raw.get("bank_insertion_pct"), 0.0, 100.0, default_ins),
        "baffle_thickness_cm": _clamp_float(raw.get("baffle_thickness_cm"), 1.0, 20.0, 6.0),
        "quality": quality,
        "ref_rho_pcm": ref_rho,
    }


def _normalize_fullcore_depletion_params(raw: dict[str, Any]) -> dict[str, Any]:
    base = _normalize_fullcore_params(raw)
    base["cycle_days"] = _clamp_float(raw.get("cycle_days"), 30.0, 900.0, 360.0)
    base["n_steps"] = _clamp_int(raw.get("n_steps"), 3, 10, 6)
    base["core_power_mw"] = _clamp_float(raw.get("core_power_mw"), 500.0, 4500.0, 3200.0)
    integrator = str(raw.get("integrator", "predictor")).strip().lower()
    if integrator not in ("predictor", "cecm"):
        integrator = "predictor"
    base["integrator"] = integrator
    return base


def _format_core_cluster_tag(params: dict[str, Any]) -> str:
    sel = params.get("selected_clusters")
    ins = float(params.get("bank_insertion_pct", 0.0))
    if isinstance(sel, list):
        n_cl = len(sel)
        if n_cl == 0 or ins <= 0.0:
            return "ARO"
        return f"{n_cl} Clust @ {ins:.0f}%"
    bm = str(params.get("bank_mode", "ARO"))
    if bm == "ARO" or ins <= 0.0:
        return "ARO"
    return f"{bm} @ {ins:.0f}%"


def _auto_label(kind: str, params: dict[str, Any], user_label: str | None) -> str:
    if user_label and isinstance(user_label, str) and user_label.strip():
        return user_label.strip()[:96]
    if kind == "assembly":
        n_rods = len(params.get("selected_rods", []))
        ins = float(params.get("rod_insertion_pct", 0.0))
        rod_str = "ARO" if (n_rods == 0 or ins <= 0.0) else f"{n_rods}R @ {ins:.0f}%"
        enr_in = float(params.get("inner_enrichment_wt", 4.4))
        enr_out = float(params.get("outer_enrichment_wt", 4.4))
        enr_str = (
            f"{enr_in:.1f}%"
            if (params.get("outer_ring_mode") == "none" or abs(enr_in - enr_out) < 1e-6)
            else f"{enr_in:.1f}/{enr_out:.1f}%"
        )
        n_gd = int(params.get("n_gd_pins", 0))
        gd_str = f" · {n_gd} Gd" if n_gd > 0 else ""
        prof_str = " · AxDens" if params.get("axial_density_profile") else ""
        return f"{rod_str} · {enr_str}{gd_str}{prof_str}"
    if kind == "depletion":
        days = float(params.get("cycle_days", 450.0))
        n_gd = int(params.get("n_gd_pins", 0))
        enr_in = float(params.get("inner_enrichment_wt", 4.4))
        return f"Burnup {days:.0f}d · {enr_in:.1f}% · {n_gd} Gd"
    if kind == "fullcore":
        rod_tag = _format_core_cluster_tag(params)
        z1 = float(params.get("enr_zone1_wt", 1.6))
        z2 = float(params.get("enr_zone2_wt", 2.4))
        z3 = float(params.get("enr_zone3_wt", 3.6))
        sym_tag = " · 60°" if params.get("core_symmetry") == "sector_60" else ""
        eq_tag = " · EqCore" if any(params.get(f"fuel_age_zone{i}", "fresh") != "fresh" for i in (1, 2, 3)) else ""
        ax_tag = " · AxShape" if params.get("axial_fuel_shaping") else ""
        if rod_tag == "ARO":
            return f"163-Core ARO · {z1:.1f}/{z2:.1f}/{z3:.1f}%{sym_tag}{eq_tag}{ax_tag}"
        return f"163-Core · {rod_tag} · {z1:.1f}/{z2:.1f}/{z3:.1f}%{sym_tag}{eq_tag}{ax_tag}"
    if kind == "fullcore_depletion":
        days = float(params.get("cycle_days", 360.0))
        n_steps = int(params.get("n_steps", 6))
        rod_tag = _format_core_cluster_tag(params)
        sym_tag = " · 60°" if params.get("core_symmetry") == "sector_60" else ""
        int_tag = " · CE/CM" if params.get("integrator") == "cecm" else ""
        b_tag = " · Auto-B" if params.get("boron_mode") == "critical_letdown" else ""
        eq_tag = " · EqCore" if any(params.get(f"fuel_age_zone{i}", "fresh") != "fresh" for i in (1, 2, 3)) else ""
        ax_tag = " · AxShape" if params.get("axial_fuel_shaping") else ""
        dyn_tf = bool(params.get("dynamic_fuel_temp", False))
        dyn_tm = bool(params.get("dynamic_mod_density", False))
        auto_b10 = bool(params.get("auto_bank10_ao", False))
        th_tag = " · DynTH" if (dyn_tf and dyn_tm) else (" · DynTf" if dyn_tf else (" · DynTm" if dyn_tm else ""))
        b10_tag = " · AutoB10" if auto_b10 else ""
        return f"163-Core Depl · {days:.0f}d ({n_steps} steps){sym_tag}{int_tag}{b_tag}{eq_tag}{ax_tag}{th_tag}{b10_tag} · {rod_tag}"
    return kind


def _extract_summary(kind: str, params: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Extract compact summary metrics from full engine result for history.json."""
    if kind == "assembly":
        return {
            "k_eff": result.get("k_eff"),
            "k_std": result.get("k_std"),
            "rho_pcm": result.get("rho_pcm"),
            "rho_std_pcm": result.get("rho_std_pcm"),
            "delta_rho_pcm": result.get("delta_rho_pcm"),
            "f_pin": result.get("f_pin"),
            "f_q_3d": result.get("f_q_3d"),
            "lhgr_max_w_cm": result.get("lhgr_max_w_cm"),
            "axial_offset_pct": result.get("axial_offset_pct"),
            "n_rods": len(params.get("selected_rods", [])),
            "rod_insertion_pct": params.get("rod_insertion_pct", 0.0),
            "n_gd_pins": params.get("n_gd_pins", 0),
        }
    if kind == "depletion":
        cs = result.get("cycle_summary") or {}
        return {
            "boc_k": cs.get("boc_k"),
            "eoc_k": cs.get("eoc_k"),
            "xe_eq_drop_pcm": cs.get("xe_eq_drop_pcm"),
            "critical_days_efpd": cs.get("critical_days_efpd"),
            "critical_burnup_gwd_tu": cs.get("critical_burnup_gwd_tu"),
            "gd157_depleted_day": cs.get("gd157_depleted_day"),
            "cycle_days": params.get("cycle_days"),
            "n_gd_pins": params.get("n_gd_pins"),
        }
    if kind == "fullcore":
        sel = params.get("selected_clusters")
        if isinstance(sel, list):
            n_clusters = len(sel)
        else:
            assemblies = result.get("assemblies") or []
            n_clusters = sum(1 for a in assemblies if a.get("rodded"))
        return {
            "k_eff": result.get("k_eff"),
            "k_std": result.get("k_std"),
            "rho_pcm": result.get("rho_pcm"),
            "rho_std_pcm": result.get("rho_std_pcm"),
            "delta_rho_pcm": result.get("delta_rho_pcm"),
            "kq_max": result.get("kq_max"),
            "fq_core_3d": result.get("fq_core_3d"),
            "axial_offset_pct": result.get("axial_offset_pct"),
            "leakage_pct": result.get("leakage_pct"),
            "n_clusters": n_clusters,
            "bank_mode": params.get("bank_mode"),
            "bank_insertion_pct": params.get("bank_insertion_pct"),
        }
    if kind == "fullcore_depletion":
        cs = result.get("cycle_summary") or {}
        k_arr = result.get("k_eff") or []
        k_std_arr = result.get("k_std") or []
        rho_arr = result.get("rho_pcm") or []
        kq_arr = result.get("kq_max") or []
        leak_arr = result.get("leakage_pct") or []

        boc_k = cs.get("boc_k") if cs.get("boc_k") is not None else (k_arr[0] if k_arr else None)
        eoc_k = cs.get("eoc_k") if cs.get("eoc_k") is not None else (k_arr[-1] if k_arr else None)
        boc_rho = rho_arr[0] if rho_arr else None
        boc_k_std = k_std_arr[0] if k_std_arr else None
        boc_rho_std = (
            round((float(boc_k_std) / (float(boc_k) ** 2)) * 1e5, 1)
            if (boc_k and boc_k_std)
            else None
        )
        boc_leak = cs.get("boc_leakage_pct") if cs.get("boc_leakage_pct") is not None else (leak_arr[0] if leak_arr else None)
        eoc_leak = cs.get("eoc_leakage_pct") if cs.get("eoc_leakage_pct") is not None else (leak_arr[-1] if leak_arr else None)
        sel = params.get("selected_clusters")
        n_clusters = len(sel) if isinstance(sel, list) else None

        return {
            "boc_k": boc_k,
            "eoc_k": eoc_k,
            "k_eff": boc_k,
            "rho_pcm": boc_rho,
            "rho_std_pcm": boc_rho_std,
            "xe_eq_drop_pcm": cs.get("xe_eq_drop_pcm"),
            "critical_days_efpd": cs.get("critical_days_efpd"),
            "critical_burnup_gwd_tu": cs.get("critical_burnup_gwd_tu"),
            "gd157_depleted_day": cs.get("gd157_depleted_day"),
            "boc_leakage_pct": boc_leak,
            "eoc_leakage_pct": eoc_leak,
            "kq_max": max(kq_arr) if kq_arr else None,
            "cycle_days": params.get("cycle_days"),
            "n_steps": params.get("n_steps"),
            "core_power_mw": params.get("core_power_mw"),
            "n_clusters": n_clusters,
            "bank_insertion_pct": params.get("bank_insertion_pct"),
        }
    return {}


def _terminate_process_group(proc: subprocess.Popen | None) -> None:
    """Terminate an isolated OpenMC worker subprocess and all its OpenMP child threads."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=1.5)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _exec_isolated_job(kind: str, work_dir_str: str) -> int:
    """Subprocess entrypoint (`server.py --exec-job <kind> <work_dir>`)."""
    work_dir = Path(work_dir_str).resolve()
    params_path = work_dir / "_params.json"
    progress_path = work_dir / "_progress.json"
    log_path = work_dir / "_log.txt"
    raw_out_path = work_dir / "_raw_result.json"
    err_path = work_dir / "_error.json"
    started_at = time.time()
    last_logged_stage = {"val": ""}
    batch_line_re = re.compile(r"batch\s+(\d+)/(\d+)", re.IGNORECASE)

    with params_path.open("r", encoding="utf-8") as fh:
        params = json.load(fh)

    def progress_cb(pct: float, stage: str = "") -> None:
        elapsed = round(time.time() - started_at, 1)
        stage_s = str(stage or "").strip()
        payload = {
            "progress_pct": max(0.0, min(100.0, round(float(pct), 1))),
            "stage": stage_s,
            "elapsed_s": elapsed,
        }
        tmp = progress_path.with_suffix(".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as pfh:
                json.dump(payload, pfh)
            os.replace(tmp, progress_path)
        except Exception:
            pass

        if stage_s and stage_s != last_logged_stage["val"]:
            should_log = True
            bm = batch_line_re.search(stage_s)
            if bm:
                b_cur, b_tot = int(bm.group(1)), int(bm.group(2))
                if b_cur not in (1, b_tot) and (b_cur % 20 != 0):
                    should_log = False
            if should_log:
                last_logged_stage["val"] = stage_s
                mins = int(elapsed // 60)
                secs = elapsed - mins * 60
                line = f"[{mins:02d}:{secs:04.1f}] {stage_s}\n"
                try:
                    with log_path.open("a", encoding="utf-8") as lfh:
                        lfh.write(line)
                except Exception:
                    pass

    try:
        progress_cb(3.0, f"Loading {kind} engine...")
        if kind == "assembly":
            mod = importlib.import_module("engine_assembly")
            raw_result = mod.run_assembly_simulation(params, str(work_dir), progress_cb=progress_cb)
        elif kind == "depletion":
            mod = importlib.import_module("engine_depletion")
            raw_result = mod.run_depletion_simulation(params, str(work_dir), progress_cb=progress_cb)
        elif kind == "fullcore":
            mod = importlib.import_module("engine_fullcore")
            raw_result = mod.run_fullcore_simulation(params, str(work_dir), progress_cb=progress_cb)
        elif kind == "fullcore_depletion":
            mod = importlib.import_module("engine_fullcore")
            raw_result = mod.run_fullcore_depletion(params, str(work_dir), progress_cb=progress_cb)
        else:
            raise ValueError(f"Unknown simulation kind: {kind}")

        sanitized = _sanitize_json(raw_result)
        tmp_out = raw_out_path.with_suffix(".tmp")
        with tmp_out.open("w", encoding="utf-8") as ofh:
            json.dump(sanitized, ofh)
        os.replace(tmp_out, raw_out_path)
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        try:
            with err_path.open("w", encoding="utf-8") as efh:
                json.dump({"error": f"{type(exc).__name__}: {exc}", "traceback": tb}, efh)
        except Exception:
            pass
        sys.stderr.write(tb + "\n")
        sys.stderr.flush()
        return 1


def _run_job_worker(job_id: str, kind: str, params: dict[str, Any], label: str) -> None:
    """Supervise one OpenMC simulation in an isolated child process group for instant cancellation."""
    global ACTIVE_JOB_ID, ACTIVE_PROC
    work_dir = RUNS_DIR / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()

    params_path = work_dir / "_params.json"
    progress_path = work_dir / "_progress.json"
    log_path = work_dir / "_log.txt"
    raw_out_path = work_dir / "_raw_result.json"
    err_path = work_dir / "_error.json"

    def _read_log_lines() -> list[str]:
        if not log_path.exists():
            return []
        try:
            with log_path.open("r", encoding="utf-8") as lfh:
                lines = [ln.rstrip("\r\n") for ln in lfh if ln.strip()]
            return lines[-500:]
        except Exception:
            return []

    with params_path.open("w", encoding="utf-8") as fh:
        json.dump(_sanitize_json(params), fh)

    print(f"[server] Starting job {job_id} ({kind}): {label}", flush=True)
    proc: subprocess.Popen | None = None
    try:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--exec-job", kind, str(work_dir)]
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORKBENCH_DIR),
            env=os.environ.copy(),
            start_new_session=True,
        )
        with STATE_LOCK:
            ACTIVE_PROC = proc

        # Poll child process and progress file until exit or cancellation
        while proc.poll() is None:
            with STATE_LOCK:
                is_cancelled = job_id in CANCELLED_JOBS
            if is_cancelled:
                _terminate_process_group(proc)
                break

            if progress_path.exists():
                try:
                    with progress_path.open("r", encoding="utf-8") as pfh:
                        pdata = json.load(pfh)
                    log_lines = _read_log_lines()
                    with STATE_LOCK:
                        job = JOBS.get(job_id)
                        if job is not None and job["status"] == "running":
                            job["progress_pct"] = pdata.get("progress_pct", job["progress_pct"])
                            if pdata.get("stage"):
                                job["stage"] = pdata["stage"]
                            job["elapsed_s"] = round(time.time() - started_at, 1)
                            job["logs"] = log_lines
                except Exception:
                    pass
            time.sleep(0.25)

        elapsed_s = round(time.time() - started_at, 2)
        with STATE_LOCK:
            was_cancelled = job_id in CANCELLED_JOBS

        if was_cancelled:
            print(f"[server] Job {job_id} CANCELLED by user after {elapsed_s:.1f}s", flush=True)
            with STATE_LOCK:
                job = JOBS[job_id]
                job["status"] = "cancelled"
                job["stage"] = "Cancelled by user"
                job["elapsed_s"] = elapsed_s
                job["error"] = None
            return

        rc = proc.returncode
        if rc != 0 or not raw_out_path.exists():
            err_msg = f"OpenMC worker exited with code {rc}"
            if err_path.exists():
                try:
                    with err_path.open("r", encoding="utf-8") as efh:
                        edata = json.load(efh)
                    err_msg = edata.get("error") or err_msg
                except Exception:
                    pass
            raise RuntimeError(err_msg)

        with raw_out_path.open("r", encoding="utf-8") as ofh:
            result = json.load(ofh)
        if isinstance(result, dict) and "elapsed_s" not in result:
            result["elapsed_s"] = elapsed_s

        final_logs = _read_log_lines()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        saved_envelope = {
            "job_id": job_id,
            "kind": kind,
            "label": label,
            "timestamp": timestamp,
            "elapsed_s": elapsed_s,
            "params": params,
            "result": result,
            "logs": final_logs,
        }
        result_path = work_dir / "result.json"
        with result_path.open("w", encoding="utf-8") as fh:
            json.dump(saved_envelope, fh, indent=2)

        hist_entry = {
            "job_id": job_id,
            "kind": kind,
            "label": label,
            "timestamp": timestamp,
            "elapsed_s": elapsed_s,
            "params": params,
            "summary": _extract_summary(kind, params, result if isinstance(result, dict) else {}),
        }

        with STATE_LOCK:
            job = JOBS[job_id]
            job["status"] = "done"
            job["progress_pct"] = 100.0
            job["stage"] = "Completed"
            job["elapsed_s"] = elapsed_s
            job["result"] = result
            job["logs"] = final_logs
            job["error"] = None
            HISTORY.insert(0, hist_entry)
            del HISTORY[MAX_HISTORY_ITEMS:]
            _save_history_to_disk(HISTORY)

        print(f"[server] Finished job {job_id} in {elapsed_s:.1f}s", flush=True)

    except Exception as exc:
        elapsed_s = round(time.time() - started_at, 2)
        with STATE_LOCK:
            was_cancelled = job_id in CANCELLED_JOBS
        if was_cancelled:
            with STATE_LOCK:
                job = JOBS[job_id]
                job["status"] = "cancelled"
                job["stage"] = "Cancelled by user"
                job["elapsed_s"] = elapsed_s
                job["error"] = None
        else:
            tb = traceback.format_exc()
            print(f"[server] Job {job_id} FAILED after {elapsed_s:.1f}s:\n{tb}", flush=True)
            with STATE_LOCK:
                job = JOBS[job_id]
                job["status"] = "error"
                job["stage"] = "Simulation failed"
                job["elapsed_s"] = elapsed_s
                job["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _terminate_process_group(proc)
        with STATE_LOCK:
            if ACTIVE_JOB_ID == job_id:
                ACTIVE_JOB_ID = None
            if ACTIVE_PROC is proc:
                ACTIVE_PROC = None
            CANCELLED_JOBS.discard(job_id)
        SIM_LOCK.release()


def _load_saved_job_from_disk(job_id: str) -> dict[str, Any] | None:
    """Reload a saved run's full envelope from workbench/runs/<job_id>/result.json."""
    if not JOB_ID_RE.match(job_id):
        return None
    result_path = RUNS_DIR / job_id / "result.json"
    if not result_path.exists():
        return None
    try:
        with result_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data
    except Exception as exc:
        print(f"[server] Error loading {result_path}: {exc}", flush=True)
        return None


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy polling logs for /api/job/* and /api/history
        path = getattr(self, "path", "")
        if path.startswith("/api/job/") or path == "/api/history":
            return
        sys.stdout.write(f"[http] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        cache_control: str = "no-cache",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(_sanitize_json(payload), ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header"}, HTTPStatus.BAD_REQUEST)
            return None
        if length < 0 or length > 2_000_000:
            self._send_json({"error": "Request body size out of bounds"}, HTTPStatus.BAD_REQUEST)
            return None
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Malformed JSON payload: {exc}"}, HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(data, dict):
            self._send_json({"error": "JSON payload must be an object"}, HTTPStatus.BAD_REQUEST)
            return None
        return data

    def _stream_file(self, path: Path, content_type: str, cache_control: str) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": f"File not found: {path.name}"}, HTTPStatus.NOT_FOUND)
            return
        try:
            size = path.stat().st_size
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._stream_file(
                STATIC_DIR / "index.html",
                "text/html; charset=utf-8",
                cache_control="no-cache",
            )
            return

        if path == "/plotly.min.js":
            pjs = _find_plotly_js()
            if pjs is None:
                self._send_json(
                    {"error": "Local plotly.min.js not found in Python environment"},
                    HTTPStatus.NOT_FOUND,
                )
                return
            self._stream_file(
                pjs,
                "application/javascript; charset=utf-8",
                cache_control="public, max-age=86400",
            )
            return

        if path == "/api/defaults":
            self._send_json(_build_defaults_payload())
            return

        if path == "/api/history":
            with STATE_LOCK:
                items = list(HISTORY)
            self._send_json(items)
            return

        if path.startswith("/api/history/"):
            job_id = path[len("/api/history/") :].strip("/")
            saved = _load_saved_job_from_disk(job_id)
            if saved is None:
                self._send_json({"error": f"Saved run not found: {job_id}"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(saved)
            return

        if path.startswith("/api/job/"):
            job_id = path[len("/api/job/") :].strip("/")
            with STATE_LOCK:
                job = JOBS.get(job_id)
                if job is not None:
                    elapsed = (
                        round(time.time() - job["started_at"], 1)
                        if job["status"] == "running"
                        else job["elapsed_s"]
                    )
                    payload = {
                        "job_id": job["job_id"],
                        "kind": job["kind"],
                        "status": job["status"],
                        "progress_pct": job["progress_pct"],
                        "stage": job["stage"],
                        "elapsed_s": elapsed,
                        "result": job["result"],
                        "logs": job.get("logs", []),
                        "error": job["error"],
                    }
                    self._send_json(payload)
                    return

            # Fallback to persisted job on disk if server restarted
            saved = _load_saved_job_from_disk(job_id)
            if saved is not None:
                self._send_json(
                    {
                        "job_id": saved.get("job_id", job_id),
                        "kind": saved.get("kind"),
                        "status": "done",
                        "progress_pct": 100.0,
                        "stage": "Completed",
                        "elapsed_s": saved.get("elapsed_s", 0.0),
                        "result": saved.get("result"),
                        "logs": saved.get("logs", []),
                        "error": None,
                    }
                )
                return

            self._send_json({"error": f"Job not found: {job_id}"}, HTTPStatus.NOT_FOUND)
            return

        self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        global ACTIVE_JOB_ID
        parsed = urlparse(self.path)
        path = parsed.path

        # Cancel active OpenMC simulation cleanly
        if path == "/api/cancel" or path.startswith("/api/cancel/"):
            req_id = path[len("/api/cancel/") :].strip("/") if path.startswith("/api/cancel/") else ""
            with STATE_LOCK:
                target_id = req_id or ACTIVE_JOB_ID
                proc_to_kill = ACTIVE_PROC if (target_id and target_id == ACTIVE_JOB_ID) else None
                if target_id and target_id == ACTIVE_JOB_ID:
                    CANCELLED_JOBS.add(target_id)
                    job = JOBS.get(target_id)
                    if job is not None and job["status"] == "running":
                        job["stage"] = "Cancelling OpenMC process..."
            if not target_id or proc_to_kill is None:
                self._send_json({"status": "idle", "message": "No running simulation to cancel"})
                return
            _terminate_process_group(proc_to_kill)
            self._send_json({"job_id": target_id, "status": "cancelling"})
            return

        endpoint_map = {
            "/api/run_assembly": ("assembly", _normalize_assembly_params),
            "/api/run_depletion": ("depletion", _normalize_depletion_params),
            "/api/run_fullcore": ("fullcore", _normalize_fullcore_params),
            "/api/run_fullcore_depletion": ("fullcore_depletion", _normalize_fullcore_depletion_params),
        }
        if path not in endpoint_map:
            self._send_json({"error": f"Unknown POST endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            return

        body = self._read_json_body()
        if body is None:
            return

        kind, normalizer = endpoint_map[path]
        user_label = body.get("_label") or body.get("label")
        params = normalizer(body)
        label = _auto_label(kind, params, user_label)

        # Single OpenMC execution lock: reject concurrent simulation with HTTP 409
        if not SIM_LOCK.acquire(blocking=False):
            with STATE_LOCK:
                active_id = ACTIVE_JOB_ID
            self._send_json(
                {
                    "error": "Another OpenMC simulation is currently running",
                    "active_job_id": active_id,
                },
                status=HTTPStatus.CONFLICT,
            )
            return

        job_id = f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now = time.time()
        with STATE_LOCK:
            ACTIVE_JOB_ID = job_id
            JOBS[job_id] = {
                "job_id": job_id,
                "kind": kind,
                "label": label,
                "status": "running",
                "progress_pct": 1.0,
                "stage": "Queued for OpenMC execution...",
                "started_at": now,
                "elapsed_s": 0.0,
                "params": params,
                "result": None,
                "logs": [],
                "error": None,
            }

        worker = threading.Thread(
            target=_run_job_worker,
            args=(job_id, kind, params, label),
            name=f"openmc-{job_id}",
            daemon=True,
        )
        worker.start()

        self._send_json({"job_id": job_id, "kind": kind, "status": "running"})


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="VVER-1200 Interactive OpenMC Workbench Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--exec-job", nargs=2, metavar=("KIND", "WORK_DIR"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.exec_job:
        rc = _exec_isolated_job(args.exec_job[0], args.exec_job[1])
        sys.exit(rc)

    pjs = _find_plotly_js()
    xs_path = os.environ.get("OPENMC_CROSS_SECTIONS", "<unset>")
    chain_ok = os.path.exists(vver_common.DEFAULT_CHAIN_PATH)

    print("=" * 78, flush=True)
    print("  VVER-1200 OpenMC Interactive Reactor Workbench Server", flush=True)
    print("=" * 78, flush=True)
    print(f"  Listening on     : http://{args.host}:{args.port}", flush=True)
    print(f"  Cross sections   : {xs_path}", flush=True)
    print(f"  Depletion chain  : {'OK (' + vver_common.DEFAULT_CHAIN_PATH + ')' if chain_ok else 'NOT FOUND'}", flush=True)
    print(f"  Local Plotly.js  : {pjs if pjs else 'NOT FOUND'}", flush=True)
    print(f"  Saved runs       : {len(HISTORY)} loaded from {HISTORY_FILE}", flush=True)
    print("=" * 78, flush=True)

    server = ReusableThreadingHTTPServer((args.host, args.port), WorkbenchRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down cleanly...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
