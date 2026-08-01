# src/test_model.py
import pandas as pd
from src.model_utils import predict_and_explain
from datetime import datetime

print("🚀 Testing **VERY HIGH-RISK AML** Transaction...")

# === EXTREMELY SUSPICIOUS AML TRANSACTION (designed to trigger higher probability) ===
aml_tx = {
    "Timestamp": datetime.now(),
    "Account": "ACC777777777",           # suspicious new account
    "From Bank": "UnknownBank",          # low frequency / suspicious bank
    "Account.1": "ACC888888888",
    "To Bank": "ForeignBank",            # cross-border feel
    "Amount Paid": 2450000.75,           # VERY large amount
    "Amount Received": 2448500.00,       # slight difference (structuring pattern)
    "Payment Currency": "USD",
    "Receiving Currency": "EUR",         # currency mismatch
    "Payment Format": 6                  # high-risk format
}

is_flagged, proba, shap_values, X = predict_and_explain(aml_tx)

print(f"\n✅ HIGH-RISK AML TEST COMPLETE!")
print(f"   Probability of AML: {proba:.4f} ({proba*100:.2f}%)")
print(f"   Flagged: {'🔴 YES' if is_flagged else '🟢 NO'}")

print("\n🔍 Feature values the model saw:")
print(X.round(4).to_string())

# Top SHAP contributors
print("\n🏆 Top SHAP contributors (why it was/wasn't flagged):")
shap_df = pd.DataFrame({
    'feature': X.columns,
    'value': X.iloc[0].values,
    'shap': shap_values.values[0]
}).sort_values('shap', key=abs, ascending=False)

print(shap_df.head(10))