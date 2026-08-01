# app/main.py
import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
import random
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model_utils import predict_and_explain
from config import RAW_TRANS_PATH, DEFAULT_THRESHOLD, ACTIVE_MODEL_KEY

st.set_page_config(page_title="AML Regulator Dashboard", layout="wide")
st.title("🛡️ AML Regulator Dashboard - Live Transaction Monitor")
st.caption(
    f"TopologyAware AML • model=`{ACTIVE_MODEL_KEY}` • "
    f"threshold={DEFAULT_THRESHOLD} • SHAP Explainability"
)

# ====================== SIDEBAR ======================
st.sidebar.header("Simulation Settings")

demo_mode = st.sidebar.checkbox("🔥 Demo Mode (More Alerts)", value=True,
                                help="Enables higher AML rate + stronger suspicious patterns for better demo")

interval_seconds = st.sidebar.slider("Batch Interval (seconds)", 5, 300, 8, 5)
batch_size = st.sidebar.slider("Transactions per batch", 1, 10, 4)

col_start, col_stop = st.sidebar.columns(2)
if col_start.button("▶️ Start Simulation", type="primary", use_container_width=True):
    st.session_state.running = True
if col_stop.button("⏹️ Stop Simulation", type="secondary", use_container_width=True):
    st.session_state.running = False

# ====================== SESSION STATE ======================
if "transactions" not in st.session_state:
    st.session_state.transactions = []
if "flagged" not in st.session_state:
    st.session_state.flagged = []
if "running" not in st.session_state:
    st.session_state.running = False


# Load real banks
@st.cache_data
def load_real_banks():
    df = pd.read_csv(str(RAW_TRANS_PATH), usecols=["From Bank"]).drop_duplicates()
    return df["From Bank"].tolist()


real_banks = load_real_banks()


def generate_transaction(is_aml: bool = False):
    bank = random.choice(real_banks)

    if is_aml:
        amount = random.uniform(450000, 2800000)  # very large
        to_bank = random.choice(real_banks)
        receiving_currency = "EUR" if random.random() < 0.8 else "USD"
        payment_format = random.choice([0, 1, 2, 5, 6])  # high-risk formats
    else:
        amount = random.uniform(80, 45000)
        to_bank = bank if random.random() > 0.4 else random.choice(real_banks)
        receiving_currency = random.choice(["USD", "EUR", "GBP"])
        payment_format = random.randint(0, 10)

    tx = {
        "Timestamp": datetime.now(),
        "Account": f"ACC{random.randint(100000000, 999999999)}",
        "From Bank": bank,
        "Account.1": f"ACC{random.randint(100000000, 999999999)}",
        "To Bank": to_bank,
        "Amount Paid": round(amount, 2),
        "Amount Received": round(amount * (0.97 if is_aml else 1 + random.uniform(-0.01, 0.01)), 2),
        "Payment Currency": "USD",
        "Receiving Currency": receiving_currency,
        "Payment Format": payment_format,
    }
    return tx


# ====================== LIVE SIMULATION ======================
if st.session_state.running:
    placeholder = st.empty()
    aml_rate = 0.35 if demo_mode else 0.18

    while st.session_state.running:
        for _ in range(batch_size):
            is_aml = random.random() < aml_rate
            tx = generate_transaction(is_aml)

            is_flagged, proba, shap_values, X = predict_and_explain(tx)

            tx_record = {
                "timestamp": tx["Timestamp"],
                "transaction_id": f"TX{int(time.time() * 1000)}",
                "amount": tx["Amount Paid"],
                "from_bank": tx["From Bank"],
                "to_bank": tx["To Bank"],
                "probability": proba,
                "flagged": is_flagged,
                "is_aml_ground_truth": is_aml,
                "raw_tx": tx,
                "shap_values": shap_values,
                "features": X
            }

            st.session_state.transactions.append(tx_record)
            if is_flagged:
                st.session_state.flagged.append(tx_record)

            with placeholder.container():
                status = "🔴 FLAGGED" if is_flagged else "🟢 Normal"
                st.write(
                    f"{status} | {tx['From Bank']} → {tx['To Bank']} | ${tx['Amount Paid']:,.2f} | Prob: {proba:.4f}")

        time.sleep(interval_seconds)
        st.rerun()

# ====================== METRICS & FEED ======================
col1, col2, col3 = st.columns(3)
with col1: st.metric("Total Transactions", len(st.session_state.transactions))
with col2:
    flagged_count = len(st.session_state.flagged)
    st.metric("Flagged", flagged_count,
              f"{flagged_count / len(st.session_state.transactions) * 100:.1f}% " if st.session_state.transactions else "0%")
with col3:
    avg_prob = np.mean(
        [t["probability"] for t in st.session_state.transactions]) if st.session_state.transactions else 0
    st.metric("Avg Risk Score", f"{avg_prob:.4f}")

st.subheader("📡 Live Transaction Feed")
if st.session_state.transactions:
    df_live = pd.DataFrame([{
        "Time": t["timestamp"].strftime("%H:%M:%S"),
        "Amount": f"${t['amount']:,.2f}",
        "From → To": f"{t['from_bank']} → {t['to_bank']}",
        "Probability": f"{t['probability']:.4f}",
        "Status": "🔴 FLAGGED" if t["flagged"] else "🟢 Normal"
    } for t in st.session_state.transactions[-15:]])
    st.dataframe(df_live, use_container_width=True)

# ====================== AML COMPLIANCE VIEW ======================
st.subheader("🚨 Flagged Transactions - AML Officer View")
if st.session_state.flagged:
    for tx in st.session_state.flagged[-10:]:
        prob = tx["probability"]
        with st.container(border=True):
            col_a, col_b = st.columns([1, 4])
            with col_a:
                st.metric("Risk Score", f"{prob:.1%}", delta="HIGH RISK", delta_color="inverse")
            with col_b:
                st.write(f"**{tx['timestamp'].strftime('%H:%M:%S')}** — ${tx['amount']:,.2f}")
                st.write(f"**{tx['from_bank']} → {tx['to_bank']}**")

            # Natural language reasons
            shap_df = pd.DataFrame({
                "Feature": tx["features"].columns,
                "Value": tx["features"].iloc[0],
                "SHAP": tx["shap_values"].values[0]
            }).sort_values("SHAP", key=abs, ascending=False)

            reasons = [f"**{row['Feature']}** = {row['Value']:.2f}" for _, row in shap_df.head(5).iterrows() if
                       row["SHAP"] > 0]
            if reasons:
                st.write("**Why flagged:** " + " • ".join(reasons[:4]))

            with st.expander("Full SHAP Explanation"):
                st.dataframe(shap_df.head(12), use_container_width=True)
else:
    st.info("No flagged transactions yet. Turn on **Demo Mode** and start simulation.")

st.caption("✅ Demo Mode enabled → higher number of realistic alerts for presentation")