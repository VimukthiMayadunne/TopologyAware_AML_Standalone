# src/model_utils.py
"""Model loading, prediction, and SHAP for tabular and cascade (Phase-18) models."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd
import shap

from config import (
    ACTIVE_MODEL_KEY,
    DEFAULT_THRESHOLD,
    FEATURE_COLS,
    MODEL_PATH,
    get_model_entry,
    resolve_model_paths,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Cached state
# ---------------------------------------------------------------------------
_model = None
_explainer = None
_active_key: Optional[str] = None
_kind: Optional[str] = None
_cascade = None


def _reset_cache() -> None:
    global _model, _explainer, _active_key, _kind, _cascade
    _model = None
    _explainer = None
    _active_key = None
    _kind = None
    _cascade = None


def load_model(model_key: Optional[str] = None):
    """
    Load the active model from MODEL_REGISTRY.

    Returns
    -------
    For tabular_xgb: (xgb_model, shap_explainer)
    For cascade: (cascade_ensemble, shap_explainer_on_stage1)
    """
    global _model, _explainer, _active_key, _kind, _cascade

    key = model_key or ACTIVE_MODEL_KEY
    if _model is not None and _active_key == key:
        return _model, _explainer

    _reset_cache()
    entry = get_model_entry(key)
    kind = entry.get("kind", "tabular_xgb")
    _kind = kind
    _active_key = key

    if kind == "cascade":
        from src.cascade_inference import CascadeEnsemble

        print(f"📦 Loading cascade model key={key!r}")
        cascade = CascadeEnsemble(model_key=key)
        cascade.load()
        _cascade = cascade
        _model = cascade
        # SHAP on Stage-1 XGBoost (tree model)
        print("🧪 Creating SHAP TreeExplainer on Stage-1…")
        _explainer = shap.TreeExplainer(cascade.stage1)
        print("✅ Cascade + SHAP ready")
        return _model, _explainer

    # tabular XGBoost
    paths = resolve_model_paths(key)
    path = paths.get("primary", MODEL_PATH)
    print("📦 Loading model:", path)
    _model = joblib.load(path)
    print(f"✅ Model loaded successfully! Type: {type(_model).__name__}")
    print("🧪 Creating SHAP TreeExplainer…")
    _explainer = shap.TreeExplainer(_model)
    print("✅ SHAP explainer ready!")
    return _model, _explainer


def predict_and_explain(
    tx: dict,
    threshold: float | None = None,
    model_key: Optional[str] = None,
) -> Tuple[bool, float, Any, pd.DataFrame]:
    """
    Full pipeline: raw transaction → prediction + SHAP explanation.

    Returns
    -------
    is_flagged, probability, shap_values, feature_df

    For cascade models, ``probability`` is the **fused final score**.
    Extra cascade fields are attached as attributes on the returned feature_df
    via ``feature_df.attrs`` for the UI.
    """
    from src.preprocessor import preprocess_transaction

    key = model_key or ACTIVE_MODEL_KEY
    entry = get_model_entry(key)
    kind = entry.get("kind", "tabular_xgb")

    # 1. Preprocess
    X = preprocess_transaction(tx)

    # 2. Load
    model, explainer = load_model(key)
    cut = DEFAULT_THRESHOLD if threshold is None else threshold

    # 3. Predict
    details: Dict[str, Any] = {"model_key": key, "kind": kind}
    if kind == "cascade":
        out = model.predict(X, tx=tx)
        proba = float(out["final_proba"])
        details.update(out)
        # SHAP on Stage-1 features
        shap_values = explainer(X)
    else:
        proba = float(model.predict_proba(X)[0][1])
        details["stage1_proba"] = proba
        details["final_proba"] = proba
        details["graphsage_proba"] = None
        details["is_candidate"] = None
        details["fusion"] = "tabular"
        shap_values = explainer(X)

    is_flagged = proba > cut
    X.attrs["predict_details"] = details
    return is_flagged, proba, shap_values, X


def get_predict_details(feature_df: pd.DataFrame) -> Dict[str, Any]:
    """Helper to read cascade/tabular details stored on the feature frame."""
    return dict(getattr(feature_df, "attrs", {}).get("predict_details") or {})
