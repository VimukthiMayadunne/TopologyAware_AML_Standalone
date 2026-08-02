"""
Central configuration for TopologyAware_AML_Standalone.

All paths are relative to the package root (parent of this ``config/`` directory).
No machine-specific absolute paths.

Import from application code as::

    from config.settings import (
        PROJECT_ROOT, MODEL_DIR, FEATURE_COLS, DEFAULT_THRESHOLD,
        MODEL_REGISTRY, ACTIVE_MODEL_KEY, get_model_entry, resolve_model_paths,
    )
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Package layout (relative to this file)
# ---------------------------------------------------------------------------
# config/settings.py  →  package root is one level up
_CONFIG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _CONFIG_DIR.parent

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_SAMPLE = DATA_DIR / "sample"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DOCS_DIR = PROJECT_ROOT / "docs"
APP_DIR = PROJECT_ROOT / "app"
SRC_DIR = PROJECT_ROOT / "src"

# Raw IBM HI-Small dataset (place via scripts/download_data.py or manual copy)
RAW_TRANS_PATH = DATA_RAW / "HI-Small_Trans.csv"
ACCOUNTS_PATH = DATA_RAW / "HI-Small_accounts.csv"

# Optional small sample CSVs for offline / CI demos
SAMPLE_TRANS_PATH = DATA_SAMPLE / "HI-Small_Trans_sample.csv"
SAMPLE_ACCOUNTS_PATH = DATA_SAMPLE / "HI-Small_accounts_sample.csv"

# ---------------------------------------------------------------------------
# Feature schema — exact 19 v3 tabular features (Stage-1 / demo XGBoost)
# Must stay aligned with preprocessor and Phase 17/18 Stage-1 training.
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "Amount_log",
    "Amount_Received_log",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "Payment Currency",
    "Receiving Currency",
    "Payment Format",
    "From_Bank_Freq",
    "From_Entity_Type",
    "To_Entity_Type",
    "Currency_Mismatch",
    "Same_Bank",
    "High_Risk_Payment_Format",
    "Mismatch_x_Amount",
    "SameBank_x_Freq",
    "Entity_Risk",
    "Amount_Ratio",
    "Amount_Diff",
]

# ---------------------------------------------------------------------------
# Decision threshold (single source of truth)
#
# Historical demo bug: config.DEFAULT_THRESHOLD=0.002 was unused while
# model_utils hard-coded proba > 0.02. We unify on 0.02 for the Streamlit
# prototype (alert-friendly). Thesis F1-optimal for the Phase-18 champion
# was ≈0.069 (see Phase_20 notebook); override in the UI or env when needed.
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLD = 0.02

# Thesis reference operating points (documentation only; not used unless selected)
THRESHOLD_F1_OPT_CHAMPION = 0.0692625
THRESHOLD_HIGH_PRECISION = 0.5

# ---------------------------------------------------------------------------
# Model registry — keys the demo / scripts can select
#
# "path" / component paths are relative filenames under MODEL_DIR.
# "kind":
#   tabular_xgb  — single joblib XGBoost (demo / SHAP path)
#   cascade      — Stage-1 XGB + specialised GraphSAGE + fusion (full pipeline)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Plain WGAN-GP augmented XGBoost (~0.1788 PR-AUC); set ACTIVE_MODEL=wgangp_xgb
    "wgangp_xgb": {
        "label": "WGAN-GP + XGBoost (tabular champion)",
        "kind": "tabular_xgb",
        "path": "xgb_v3_wgangp_augmented.pkl",
        "test_pr_auc": 0.1788,
        "notebook": "Phase_3_2_CGAN.ipynb / Phase_6_Champion_SHAP_Thesis.ipynb",
        "sidecars": {
            "scaler": "wgangp_scaler_v3.pkl",
        },
    },
    # Strong Stage-1 Optuna-tuned WGAN-GP XGBoost (~0.2107 PR-AUC)
    "stage1_optuna_wgangp": {
        "label": "Stage-1 Optuna WGAN-GP + XGBoost",
        "kind": "tabular_xgb",
        "path": "phase17_stage1_xgb_tuned.pkl",
        "test_pr_auc": 0.2107,
        "notebook": "Phase_17_Stage1_XGBoost_Tuning.ipynb",
        "sidecars": {
            "best_params": "phase17_stage1_xgb_best_params.pkl",
        },
    },
    # Alias: frozen Stage-1 weights shipped with the final champion
    "stage1_champion": {
        "label": "Phase-18 Stage-1 (frozen Optuna XGB)",
        "kind": "tabular_xgb",
        "path": "phase18_stage1_xgb_champion.pkl",
        "test_pr_auc": 0.2107,
        "notebook": "Phase_18_Final_Champion_Pipeline.ipynb",
        "sidecars": {},
    },
    # Final proposed topology-aware ensemble / cascade (~0.2221 PR-AUC)
    "final_ensemble": {
        "label": "Topology-aware cascade (final champion)",
        "kind": "cascade",
        "path": "phase18_stage1_xgb_champion.pkl",  # Stage-1 entry point
        "test_pr_auc": 0.2221,
        "notebook": "Phase_18_Final_Champion_Pipeline.ipynb",
        "sidecars": {
            "stage1": "phase18_stage1_xgb_champion.pkl",
            "graphsage": "phase18_specialized_graphsage.pt",
            "graph_meta": "phase18_graph_meta.pkl",
            "config": "phase18_champion_config.json",
        },
        "fusion": {
            "method": "original_boost",
            "top_k_frac": 0.06,
            "boost_beta": 0.8,
        },
    },
    # Explicit alias for the same cascade system
    "topology_aware_cascade": {
        "label": "Topology-aware cascade (alias of final_ensemble)",
        "kind": "cascade",
        "path": "phase18_stage1_xgb_champion.pkl",
        "test_pr_auc": 0.2221,
        "notebook": "Phase_18_Final_Champion_Pipeline.ipynb",
        "sidecars": {
            "stage1": "phase18_stage1_xgb_champion.pkl",
            "graphsage": "phase18_specialized_graphsage.pt",
            "graph_meta": "phase18_graph_meta.pkl",
            "config": "phase18_champion_config.json",
        },
        "fusion": {
            "method": "original_boost",
            "top_k_frac": 0.06,
            "boost_beta": 0.8,
        },
    },
}

# Which model the demo / scripts use by default (override via env ACTIVE_MODEL).
# Default: Phase-18 topology-aware cascade (Stage-1 + GraphSAGE + original_boost).
ACTIVE_MODEL_KEY = os.environ.get("ACTIVE_MODEL", "final_ensemble")


def get_model_entry(key: Optional[str] = None) -> Dict[str, Any]:
    """Return a MODEL_REGISTRY entry. Raises KeyError if unknown."""
    k = key or ACTIVE_MODEL_KEY
    if k not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key {k!r}. Choose one of: {known}")
    return MODEL_REGISTRY[k]


def resolve_model_paths(key: Optional[str] = None) -> Dict[str, Path]:
    """
    Resolve absolute Path objects for a registry entry.

    Always includes ``primary`` (main scorer / Stage-1). Cascade entries also
    include stage1, graphsage, graph_meta, config when listed under sidecars.
    """
    entry = get_model_entry(key)
    paths: Dict[str, Path] = {
        "primary": MODEL_DIR / entry["path"],
    }
    for name, filename in (entry.get("sidecars") or {}).items():
        paths[name] = MODEL_DIR / filename
    return paths


# Convenience: primary path for the active model (demo drop-in for MODEL_PATH)
MODEL_PATH = resolve_model_paths(ACTIVE_MODEL_KEY)["primary"]


def package_paths_summary() -> str:
    """Human-readable path check for scripts / debugging."""
    lines = [
        f"PROJECT_ROOT = {PROJECT_ROOT}",
        f"MODEL_DIR    = {MODEL_DIR}",
        f"DATA_RAW     = {DATA_RAW}",
        f"DATA_SAMPLE  = {DATA_SAMPLE}",
        f"ACTIVE_MODEL = {ACTIVE_MODEL_KEY}",
        f"MODEL_PATH   = {MODEL_PATH}",
        f"DEFAULT_THRESHOLD = {DEFAULT_THRESHOLD}",
        f"RAW_TRANS exists: {RAW_TRANS_PATH.exists()}",
        f"ACCOUNTS exists:  {ACCOUNTS_PATH.exists()}",
        f"MODEL exists:     {MODEL_PATH.exists()}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(package_paths_summary())
    print("\nRegistry keys:", ", ".join(MODEL_REGISTRY))
