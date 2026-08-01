# src/model_utils.py
import joblib
import shap
import pandas as pd
from config import MODEL_PATH, FEATURE_COLS, DEFAULT_THRESHOLD
import warnings

warnings.filterwarnings('ignore')

# Load model once (cached)
_model = None
_explainer = None


def load_model():
    """Load the active registry model (default: WGAN-GP + XGBoost)."""
    global _model, _explainer
    if _model is None:
        path = str(MODEL_PATH)
        print("📦 Loading model:", path)
        _model = joblib.load(path)
        print(f"✅ Model loaded successfully! Type: {type(_model).__name__}")

        # Create SHAP explainer (TreeExplainer is very fast for XGBoost)
        print("🧪 Creating SHAP TreeExplainer...")
        _explainer = shap.TreeExplainer(_model)
        print("✅ SHAP explainer ready!")
    return _model, _explainer


def predict_and_explain(tx: dict, threshold: float | None = None):
    """
    Full pipeline: raw transaction → prediction + SHAP explanation
    Returns: (is_flagged, probability, shap_values, feature_df)
    """
    from src.preprocessor import preprocess_transaction

    # 1. Preprocess
    X = preprocess_transaction(tx)

    # 2. Load model + explainer
    model, explainer = load_model()

    # 3. Predict probability
    proba = model.predict_proba(X)[0][1]  # probability of being illicit
    cut = DEFAULT_THRESHOLD if threshold is None else threshold
    is_flagged = proba > cut

    # 4. Get SHAP values
    shap_values = explainer(X)

    return is_flagged, proba, shap_values, X