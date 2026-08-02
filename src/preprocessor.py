# src/preprocessor.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from config import RAW_TRANS_PATH, ACCOUNTS_PATH, FEATURE_COLS

# Load once at module level (cached)
_accounts = None
_bank_freq = None


def _load_accounts():
    global _accounts
    if _accounts is None:
        _accounts = pd.read_csv(str(ACCOUNTS_PATH))
        _accounts['Entity_Type'] = _accounts['Entity Name'].str.split('#').str[0].str.strip()
    return _accounts


def _load_bank_freq():
    global _bank_freq
    if _bank_freq is None:
        _bank_freq = pd.read_csv(str(RAW_TRANS_PATH), usecols=['From Bank'])['From Bank'].value_counts()
    return _bank_freq


def merge_entity_types(df: pd.DataFrame) -> pd.DataFrame:
    """Add From_Entity_Type and To_Entity_Type"""
    accounts = _load_accounts().copy()
    df = df.copy()

    df = df.merge(
        accounts[['Account Number', 'Entity_Type']].rename(columns={'Entity_Type': 'From_Entity_Type'}),
        left_on='Account', right_on='Account Number', how='left'
    ).drop(columns=['Account Number'], errors='ignore')

    df = df.merge(
        accounts[['Account Number', 'Entity_Type']].rename(columns={'Entity_Type': 'To_Entity_Type'}),
        left_on='Account.1', right_on='Account Number', how='left', suffixes=('', '_to')
    ).drop(columns=['Account Number_to'], errors='ignore')

    df['From_Entity_Type'] = df['From_Entity_Type'].fillna('Unknown')
    df['To_Entity_Type'] = df['To_Entity_Type'].fillna('Unknown')
    return df


def add_v3_features(df: pd.DataFrame) -> pd.DataFrame:
    """Exact v3 feature engineering from your Phase 3 notebook"""
    df = df.copy()
    bank_freq = _load_bank_freq()

    # Time features
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)

    # Amount features
    df['Amount_log'] = np.log1p(df['Amount Paid'])
    df['Amount_Received_log'] = np.log1p(df['Amount Received'])

    # Mismatch & bank features
    df['Currency_Mismatch'] = (df['Payment Currency'] != df['Receiving Currency']).astype(int)
    df['Same_Bank'] = (df['From Bank'] == df['To Bank']).astype(int)
    df['From_Bank_Freq'] = df['From Bank'].map(bank_freq).fillna(0)

    # Entity encoding (safe)
    le_from = LabelEncoder()
    le_to = LabelEncoder()
    df['From_Entity_Type'] = le_from.fit_transform(df['From_Entity_Type'].astype(str))
    df['To_Entity_Type'] = le_to.fit_transform(df['To_Entity_Type'].astype(str))

    # Interaction & risk features
    df['High_Risk_Payment_Format'] = df['Payment Format'].isin([0, 1, 2, 5, 6]).astype(int)
    df['Mismatch_x_Amount'] = df['Currency_Mismatch'] * df['Amount_log']
    df['SameBank_x_Freq'] = df['Same_Bank'] * df['From_Bank_Freq']
    df['Entity_Risk'] = (df['From_Entity_Type'] * 2 + df['To_Entity_Type']).astype(float)
    df['Amount_Ratio'] = df['Amount Received'] / (df['Amount Paid'] + 1e-8)
    df['Amount_Diff'] = abs(df['Amount Received'] - df['Amount Paid'])

    return df


def preprocess_transaction(tx: dict) -> pd.DataFrame:
    """
    Main function: raw transaction dict → exact 19-feature DataFrame ready for model
    """
    df = pd.DataFrame([tx])

    # Minimal preprocessing (Timestamp must be datetime)
    if 'Timestamp' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['Timestamp']):
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    df = merge_entity_types(df)
    df = add_v3_features(df)

    # Payment Format is a numeric code in HI-Small (0–10); keep as float.
    # Only string currency fields need encoding. Per-row LabelEncoder is a
    # prototype stand-in (no training encoder artefact is shipped).
    if "Payment Format" in df.columns:
        df["Payment Format"] = pd.to_numeric(df["Payment Format"], errors="coerce").fillna(0)

    for col in ("Payment Currency", "Receiving Currency"):
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))

    # Return only the exact features the model expects
    return df[FEATURE_COLS].astype(float)