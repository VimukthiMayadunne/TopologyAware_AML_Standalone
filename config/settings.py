"""Paths, feature list, model registry."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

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

RAW_TRANS_PATH = DATA_RAW / "HI-Small_Trans.csv"
ACCOUNTS_PATH = DATA_RAW / "HI-Small_accounts.csv"

SAMPLE_TRANS_PATH = DATA_SAMPLE / "HI-Small_Trans_sample.csv"
SAMPLE_ACCOUNTS_PATH = DATA_SAMPLE / "HI-Small_accounts_sample.csv"

# 19 v3 features (Stage-1 / demo)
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

DEFAULT_THRESHOLD = 0.02  # demo alert cut; Phase-20 F1-opt ≈ 0.069
THRESHOLD_F1_OPT_CHAMPION = 0.0692625
THRESHOLD_HIGH_PRECISION = 0.5

# paths under MODEL_DIR; kind = tabular_xgb | cascade
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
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
    "stage1_champion": {
        "label": "Phase-18 Stage-1 (frozen Optuna XGB)",
        "kind": "tabular_xgb",
        "path": "phase18_stage1_xgb_champion.pkl",
        "test_pr_auc": 0.2107,
        "notebook": "Phase_18_Final_Champion_Pipeline.ipynb",
        "sidecars": {},
    },
    "final_ensemble": {
        "label": "Topology-aware cascade (final champion)",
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

# override with ACTIVE_MODEL env
ACTIVE_MODEL_KEY = os.environ.get("ACTIVE_MODEL", "final_ensemble")


def get_model_entry(key: Optional[str] = None) -> Dict[str, Any]:
    k = key or ACTIVE_MODEL_KEY
    if k not in MODEL_REGISTRY:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model key {k!r}. Choose one of: {known}")
    return MODEL_REGISTRY[k]


def resolve_model_paths(key: Optional[str] = None) -> Dict[str, Path]:
    entry = get_model_entry(key)
    paths: Dict[str, Path] = {
        "primary": MODEL_DIR / entry["path"],
    }
    for name, filename in (entry.get("sidecars") or {}).items():
        paths[name] = MODEL_DIR / filename
    return paths


MODEL_PATH = resolve_model_paths(ACTIVE_MODEL_KEY)["primary"]


def package_paths_summary() -> str:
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
