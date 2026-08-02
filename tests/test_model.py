import pandas as pd
from src.model_utils import predict_and_explain
from datetime import datetime

print("Testing high-risk transaction...")

aml_tx = {
    "Timestamp": datetime.now(),
    "Account": "ACC777777777",
    "From Bank": "UnknownBank",
    "Account.1": "ACC888888888",
    "To Bank": "ForeignBank",
    "Amount Paid": 2450000.75,
    "Amount Received": 2448500.00,
    "Payment Currency": "USD",
    "Receiving Currency": "EUR",
    "Payment Format": 6,
}

is_flagged, proba, shap_values, X = predict_and_explain(aml_tx)

print(f"\nDone. proba={proba:.4f} flagged={is_flagged}")
print(X.round(4).to_string())

shap_df = pd.DataFrame({
    'feature': X.columns,
    'value': X.iloc[0].values,
    'shap': shap_values.values[0]
}).sort_values('shap', key=abs, ascending=False)

print("\nTop SHAP:")
print(shap_df.head(10))
