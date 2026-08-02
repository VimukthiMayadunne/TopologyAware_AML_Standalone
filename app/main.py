import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
import random
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model_utils import (
    predict_and_explain,
    get_predict_details,
    get_explanation,
    load_model,
)
from config import (
    RAW_TRANS_PATH,
    ACTIVE_MODEL_KEY,
    THRESHOLD_F1_OPT_CHAMPION,
    THRESHOLD_HIGH_PRECISION,
    get_model_entry,
)

st.set_page_config(page_title="AML Regulator Dashboard", layout="wide")

_entry = get_model_entry(ACTIVE_MODEL_KEY)
_kind = _entry.get("kind", "tabular_xgb")
_label = _entry.get("label", ACTIVE_MODEL_KEY)

st.title("AML Regulator Dashboard — Live Transaction Monitor")


@st.cache_resource
def _warm_model():
    return load_model(ACTIVE_MODEL_KEY)


try:
    _warm_model()
except Exception as e:
    st.error(f"Failed to load model `{ACTIVE_MODEL_KEY}`: {e}")
    st.stop()

# sidebar
st.sidebar.header("Simulation Settings")
st.sidebar.markdown(f"**Active model:** `{ACTIVE_MODEL_KEY}`")
if _kind == "cascade":
    st.sidebar.info(
        "Cascade scores: Stage-1 XGBoost + GraphSAGE + original_boost. "
        "SHAP explains Stage-1; GraphSAGE shows edge-feature sensitivity."
    )

demo_mode = st.sidebar.checkbox(
    "Demo Mode (More Alerts)",
    value=True,
    help=(
        "On: F1-optimal threshold ~6.9% + higher AML rate. "
        "Off: high-precision threshold 50%."
    ),
)

# Demo → Phase-20 F1-opt (~6.9%); normal → high-precision 50%
active_threshold = (
    float(THRESHOLD_F1_OPT_CHAMPION) if demo_mode else float(THRESHOLD_HIGH_PRECISION)
)

st.sidebar.markdown(
    f"**Alert threshold:** `{active_threshold:.2%}` "
    f"({'F1-opt / demo' if demo_mode else 'high precision'})"
)

interval_seconds = st.sidebar.slider("Batch Interval (seconds)", 5, 300, 8, 5)
batch_size = st.sidebar.slider("Transactions per batch", 1, 5000, 100, 50)

st.caption(
    f"model=`{ACTIVE_MODEL_KEY}` ({_label}) • kind={_kind} • "
    f"threshold={active_threshold:.2%} • "
    f"Stage-1 SHAP + GraphSAGE edge drivers"
)

col_start, col_stop = st.sidebar.columns(2)
if col_start.button("Start Simulation", type="primary", use_container_width=True):
    st.session_state.running = True
if col_stop.button("Stop Simulation", type="secondary", use_container_width=True):
    st.session_state.running = False

# session state
if "transactions" not in st.session_state:
    st.session_state.transactions = []
if "flagged" not in st.session_state:
    st.session_state.flagged = []
if "running" not in st.session_state:
    st.session_state.running = False


@st.cache_data
def load_real_banks():
    df = pd.read_csv(str(RAW_TRANS_PATH), usecols=["From Bank"]).drop_duplicates()
    return df["From Bank"].tolist()


real_banks = load_real_banks()


def generate_transaction(is_aml: bool = False):
    bank = random.choice(real_banks)

    if is_aml:
        amount = random.uniform(450000, 2800000)
        to_bank = random.choice(real_banks)
        receiving_currency = "EUR" if random.random() < 0.8 else "USD"
        payment_format = random.choice([0, 1, 2, 5, 6])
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
        "Amount Received": round(
            amount * (0.97 if is_aml else 1 + random.uniform(-0.01, 0.01)), 2
        ),
        "Payment Currency": "USD",
        "Receiving Currency": receiving_currency,
        "Payment Format": payment_format,
    }
    return tx


def _score_bar_chart(s1, sg, final):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Stage-1", "GraphSAGE", "Final"],
                y=[s1, sg, final],
                marker_color=["#5DADE2", "#AF7AC5", "#E74C3C"],
                text=[f"{s1:.4f}", f"{sg:.4f}", f"{final:.4f}"],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Score",
        yaxis_range=[0, max(1.0, final, s1, sg) * 1.05],
        showlegend=False,
        title="Cascade score breakdown",
    )
    return fig


def _shap_bar_chart(shap_df: pd.DataFrame, title: str = "Stage-1 SHAP (top features)"):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    top = shap_df.head(10).iloc[::-1]
    colors = ["#E74C3C" if v > 0 else "#27AE60" for v in top["shap"]]
    fig = go.Figure(
        go.Bar(
            x=top["shap"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in top["shap"]],
            textposition="auto",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="SHAP (log-odds)",
        title=title,
    )
    return fig


def _gs_bar_chart(gs_df: pd.DataFrame):
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None
    top = gs_df.head(5).iloc[::-1]
    colors = ["#AF7AC5" if v > 0 else "#1ABC9C" for v in top["attribution"]]
    fig = go.Figure(
        go.Bar(
            x=top["attribution"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in top["attribution"]],
            textposition="auto",
        )
    )
    fig.update_layout(
        height=240,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Edge attribution (grad × value)",
        title="GraphSAGE edge drivers",
    )
    return fig


# live sim
if st.session_state.running:
    placeholder = st.empty()
    aml_rate = 0.35 if demo_mode else 0.18

    while st.session_state.running:
        for _ in range(batch_size):
            is_aml = random.random() < aml_rate
            tx = generate_transaction(is_aml)

            is_flagged, proba, shap_values, X = predict_and_explain(
                tx, threshold=active_threshold
            )
            details = get_predict_details(X)
            explanation = get_explanation(X)

            tx_record = {
                "timestamp": tx["Timestamp"],
                "transaction_id": f"TX{int(time.time() * 1000)}",
                "amount": tx["Amount Paid"],
                "from_bank": tx["From Bank"],
                "to_bank": tx["To Bank"],
                "probability": proba,
                "threshold": active_threshold,
                "stage1_proba": details.get("stage1_proba"),
                "graphsage_proba": details.get("graphsage_proba"),
                "is_candidate": details.get("is_candidate"),
                "fusion": details.get("fusion"),
                "fusion_lift": details.get("fusion_lift"),
                "src_known": details.get("src_known"),
                "dst_known": details.get("dst_known"),
                "flagged": is_flagged,
                "is_aml_ground_truth": is_aml,
                "raw_tx": tx,
                "shap_values": shap_values,
                "features": X,
                "explanation": explanation,
                "details": details,
            }

            st.session_state.transactions.append(tx_record)
            if is_flagged:
                st.session_state.flagged.append(tx_record)

            with placeholder.container():
                status = "FLAGGED" if is_flagged else "Normal"
                extra = ""
                if _kind == "cascade":
                    s1 = details.get("stage1_proba")
                    sg = details.get("graphsage_proba")
                    if s1 is not None and sg is not None:
                        extra = f" | S1={s1:.4f} GS={sg:.4f}"
                st.write(
                    f"{status} | {tx['From Bank']} → {tx['To Bank']} | "
                    f"${tx['Amount Paid']:,.2f} | Final: {proba:.4f}{extra}"
                )

        time.sleep(interval_seconds)
        st.rerun()

# metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Transactions", len(st.session_state.transactions))
with col2:
    flagged_count = len(st.session_state.flagged)
    st.metric(
        "Flagged",
        flagged_count,
        f"{flagged_count / len(st.session_state.transactions) * 100:.1f}% "
        if st.session_state.transactions
        else "0%",
    )
with col3:
    avg_prob = (
        np.mean([t["probability"] for t in st.session_state.transactions])
        if st.session_state.transactions
        else 0
    )
    st.metric("Avg Risk Score", f"{avg_prob:.4f}")

st.subheader("Live Transaction Feed")
if st.session_state.transactions:
    rows = []
    for t in st.session_state.transactions[-15:]:
        row = {
            "Time": t["timestamp"].strftime("%H:%M:%S"),
            "Amount": f"${t['amount']:,.2f}",
            "From → To": f"{t['from_bank']} → {t['to_bank']}",
            "Final": f"{t['probability']:.4f}",
            "Status": "FLAGGED" if t["flagged"] else "Normal",
        }
        if _kind == "cascade":
            s1 = t.get("stage1_proba")
            sg = t.get("graphsage_proba")
            row["Stage-1"] = f"{s1:.4f}" if s1 is not None else "—"
            row["GraphSAGE"] = f"{sg:.4f}" if sg is not None else "—"
            row["Pool"] = "yes" if t.get("is_candidate") else "no"
            lift = t.get("fusion_lift")
            row["Lift"] = f"{lift:+.4f}" if lift is not None else "—"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# flagged view
st.subheader("Flagged Transactions — AML Officer View")
if st.session_state.flagged:
    for tx in st.session_state.flagged[-10:]:
        prob = tx["probability"]
        expl = tx.get("explanation") or {}
        shap_df = expl.get("stage1_shap")
        gs_df = expl.get("graphsage_edges")
        drivers = expl.get("drivers") or []

        # fallback if old session records lack explanation
        if shap_df is None and tx.get("shap_values") is not None:
            from src.explain import stage1_shap_table

            shap_df = stage1_shap_table(tx["shap_values"], tx["features"])

        with st.container(border=True):
            col_a, col_b = st.columns([1, 4])
            with col_a:
                st.metric(
                    "Final risk",
                    f"{prob:.1%}",
                    delta="HIGH RISK",
                    delta_color="inverse",
                )
            with col_b:
                st.write(
                    f"**{tx['timestamp'].strftime('%H:%M:%S')}** — ${tx['amount']:,.2f}"
                )
                st.write(f"**{tx['from_bank']} → {tx['to_bank']}**")

            # cascade score strip
            if _kind == "cascade":
                s1 = float(tx.get("stage1_proba") or 0.0)
                sg = float(tx.get("graphsage_proba") or 0.0)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Stage-1", f"{s1:.4f}")
                c2.metric("GraphSAGE", f"{sg:.4f}")
                c3.metric("Final", f"{prob:.4f}")
                lift = tx.get("fusion_lift")
                c4.metric(
                    "Fusion lift",
                    f"{lift:+.4f}" if lift is not None else "—",
                    help="final − Stage-1. Boost only: Stage-1×(1+β×GraphSAGE). 0 if GraphSAGE=0 or below pool thr.",
                )
                fig_sc = _score_bar_chart(s1, sg, float(prob))
                if fig_sc is not None:
                    st.plotly_chart(fig_sc, use_container_width=True)

            if drivers:
                st.write("**Risk drivers (Stage-1 + GraphSAGE)**")
                for line in drivers[:8]:
                    st.markdown(f"- {line}")

            tabs = st.tabs(
                ["Stage-1 SHAP", "GraphSAGE edges", "Combined table"]
                if _kind == "cascade"
                else ["Stage-1 SHAP"]
            )

            with tabs[0]:
                if shap_df is not None and len(shap_df):
                    fig = _shap_bar_chart(shap_df)
                    if fig is not None:
                        st.plotly_chart(fig, use_container_width=True)
                    cols = ["label", "value_fmt", "shap", "direction", "share_pct"]
                    rename = {
                        "label": "Feature",
                        "value_fmt": "Value (original)",
                        "shap": "SHAP",
                        "direction": "Effect",
                        "share_pct": "% of |SHAP|",
                    }
                    if "model_value" in shap_df.columns:
                        cols = [
                            "label",
                            "value_fmt",
                            "model_value",
                            "shap",
                            "direction",
                            "share_pct",
                        ]
                        rename["model_value"] = "Model input"
                    show = shap_df[cols].rename(columns=rename)
                    st.dataframe(show.head(12), use_container_width=True)
                    st.caption(
                        "Values are shown in original form (e.g. Monday, US Dollar, Wire). "
                        "“Model input” is the numeric encoding used by XGBoost. "
                        "SHAP is TreeSHAP on Stage-1 (log-odds); ↑ risk raises Stage-1 score."
                    )
                else:
                    st.info("No Stage-1 SHAP table for this record.")

            if _kind == "cascade":
                with tabs[1]:
                    if gs_df is not None and len(gs_df):
                        fig_g = _gs_bar_chart(gs_df)
                        if fig_g is not None:
                            st.plotly_chart(fig_g, use_container_width=True)
                        gcols = [
                            "label",
                            "value_fmt",
                            "attribution",
                            "direction",
                            "share_pct",
                        ]
                        grename = {
                            "label": "Edge feature",
                            "value_fmt": "Value (original)",
                            "attribution": "Attribution",
                            "direction": "Effect",
                            "share_pct": "% of |attr|",
                        }
                        if "model_value" in gs_df.columns:
                            gcols.insert(2, "model_value")
                            grename["model_value"] = "Model input"
                        show_g = gs_df[gcols].rename(columns=grename)
                        st.dataframe(show_g, use_container_width=True)
                        sk = tx.get("src_known")
                        dk = tx.get("dst_known")
                        unreliable = bool(
                            getattr(gs_df, "attrs", {}).get("unreliable")
                        ) or (float(tx.get("graphsage_proba") or 0) < 1e-8)
                        if unreliable:
                            st.warning(
                                "GraphSAGE score is ~0, so edge ↑/↓ labels are not reliable "
                                "(common for demo accounts outside the training graph)."
                            )
                        st.caption(
                            "GraphSAGE edge effect = score(actual) − score(baseline) "
                            "(flip for mismatch/same-bank; train mean for other fields). "
                            f"Sender node {'in' if sk else 'not in'} training graph; "
                            f"receiver {'in' if dk else 'not in'} training graph."
                        )
                    else:
                        st.info("No GraphSAGE edge attributions for this record.")

                with tabs[2]:
                    # side-by-side top drivers
                    left, right = st.columns(2)
                    with left:
                        st.markdown("**Top Stage-1 (tabular)**")
                        if shap_df is not None:
                            st.dataframe(
                                shap_df[["label", "value_fmt", "shap", "share_pct"]]
                                .head(6)
                                .rename(
                                    columns={
                                        "label": "Feature",
                                        "value_fmt": "Value",
                                        "shap": "SHAP",
                                        "share_pct": "%",
                                    }
                                ),
                                use_container_width=True,
                            )
                    with right:
                        st.markdown("**Top GraphSAGE (edge)**")
                        if gs_df is not None:
                            st.dataframe(
                                gs_df[
                                    ["label", "value_fmt", "attribution", "share_pct"]
                                ]
                                .head(5)
                                .rename(
                                    columns={
                                        "label": "Feature",
                                        "value_fmt": "Value",
                                        "attribution": "Attr",
                                        "share_pct": "%",
                                    }
                                ),
                                use_container_width=True,
                            )
                        else:
                            st.write("—")
                    pool = "yes" if tx.get("is_candidate") else "no"
                    st.caption(
                        f"Fusion=`{tx.get('fusion')}` • in candidate pool={pool}. "
                        "Final score uses original_boost only when Stage-1 ≥ pool threshold."
                    )
else:
    st.info("No flagged transactions yet. Turn on **Demo Mode** and start simulation.")

st.caption(
    "Demo Mode on → threshold ~6.9% (F1-opt) + more suspicious traffic. "
    "Demo Mode off → threshold 50% (high precision)."
)
