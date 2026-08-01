from src.preprocessor import preprocess_transaction
import pandas as pd
from datetime import datetime

sample_tx = {
    "Timestamp": datetime.now(),
    "Account": "ACC123456",
    "From Bank": "BankA",
    "Account.1": "ACC654321",
    "To Bank": "BankB",
    "Amount Paid": 12500.75,
    "Amount Received": 12500.75,
    "Payment Currency": "USD",
    "Receiving Currency": "USD",
    "Payment Format": 4
}

X = preprocess_transaction(sample_tx)
print("✅ Success! Features shape:", X.shape)
print(X.columns.tolist())