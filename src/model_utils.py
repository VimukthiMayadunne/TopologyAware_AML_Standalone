# model load / predict / SHAP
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
    """Load active registry model + SHAP explainer."""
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
        print("🧪 Creating SHAP TreeExplainer on Stage-1…")
        _explainer = shap.TreeExplainer(cascade.stage1)
        print("✅ Cascade + SHAP ready")
        return _model, _explainer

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
    """Preprocess → score → SHAP. Returns (flagged, proba, shap, features)."""
    from src.preprocessor import preprocess_transaction

    key = model_key or ACTIVE_MODEL_KEY
    entry = get_model_entry(key)
    kind = entry.get("kind", "tabular_xgb")

    X = preprocess_transaction(tx)
    model, explainer = load_model(key)
    cut = DEFAULT_THRESHOLD if threshold is None else threshold

    details: Dict[str, Any] = {"model_key": key, "kind": kind}
    gs_edge_table = None
    if kind == "cascade":
        out = model.predict(X, tx=tx)
        proba = float(out["final_proba"])
        details.update(out)
        shap_values = explainer(X)
        if out.get("edge_attr") is not None and out.get("edge_raw") is not None:
            from src.explain import graphsage_edge_table

            gs_edge_table = graphsage_edge_table(
                list(out["edge_raw"].keys()),
                out["edge_raw"],
                out["edge_attr"],
                raw_tx=tx,
                graphsage_proba=out.get("graphsage_proba"),
            )
    else:
        proba = float(model.predict_proba(X)[0][1])
        details["stage1_proba"] = proba
        details["final_proba"] = proba
        details["graphsage_proba"] = None
        details["is_candidate"] = None
        details["fusion"] = "tabular"
        details["fusion_lift"] = 0.0
        shap_values = explainer(X)

    from src.explain import build_explanation

    explanation = build_explanation(
        shap_values, X, details, gs_edge_table=gs_edge_table, raw_tx=tx
    )

    is_flagged = proba > cut
    X.attrs["predict_details"] = details
    X.attrs["explanation"] = explanation
    return is_flagged, proba, shap_values, X


def get_predict_details(feature_df: pd.DataFrame) -> Dict[str, Any]:
    return dict(getattr(feature_df, "attrs", {}).get("predict_details") or {})


def get_explanation(feature_df: pd.DataFrame) -> Dict[str, Any]:
    return dict(getattr(feature_df, "attrs", {}).get("explanation") or {})
