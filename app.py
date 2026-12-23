import json
import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0")
DOCS_URL = API_URL.replace("/predict", "/docs")

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="🛡️", layout="centered")

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Inference Controls")
primary_model = st.sidebar.radio(
    "Primary Active Model",
    options=["Tuned PyTorch MLP", "Random Forest + SMOTE"],
    index=0,
)

default_cutoff = 0.85 if primary_model == "Tuned PyTorch MLP" else 0.50
cutoff = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.10,
    max_value=0.95,
    value=default_cutoff,
    step=0.05,
    help="Transactions with fraud probability >= threshold are flagged as Fraud.",
)

st.sidebar.divider()
st.sidebar.markdown("**Backend API & Architecture**")
st.sidebar.link_button("📄 Inspect FastAPI Swagger Docs", DOCS_URL, use_container_width=True)

# --- Main Header ---
st.title("🛡️ Credit Card Fraud Detection")
st.write("End-to-end fraud scoring comparing **Tuned PyTorch MLP** & **Random Forest + SMOTE** via **FastAPI**.")

with open("artifacts/sample_transactions.json", "r") as f:
    samples = json.load(f)

if "tx_data" not in st.session_state:
    st.session_state.tx_data = samples["sample_normal"].copy()

# --- Sample Profile Buttons ---
col1, col2 = st.columns(2)
with col1:
    if st.button("Load Normal Sample", use_container_width=True):
        st.session_state.tx_data = samples["sample_normal"].copy()

with col2:
    if st.button("Load Fraud Sample", use_container_width=True):
        st.session_state.tx_data = samples["sample_fraud"].copy()

# --- Editable Transaction Inputs ---
st.session_state.tx_data["Amount"] = st.number_input(
    "Transaction Amount ($)",
    min_value=0.0,
    value=float(st.session_state.tx_data["Amount"]),
    step=5.0,
)

st.session_state.tx_data["Hour"] = st.slider(
    "Hour of Day (0-23)",
    min_value=0,
    max_value=23,
    value=int(st.session_state.tx_data["Hour"]),
)

# --- Run Inference ---
if st.button("Analyze Transaction", type="primary", use_container_width=True):
    payload = st.session_state.tx_data.copy()
    payload["threshold"] = cutoff

    try:
        response = requests.post(API_URL, json=payload, timeout=30)
    except requests.RequestException as exc:
        st.error(f"Could not reach FastAPI backend: {exc}")
        st.stop()

    if response.status_code == 200:
        result = response.json()
        mlp_prob = result["fraud_probability"]
        rf_prob = result.get("rf_probability", 0.0)

        active_prob = mlp_prob if primary_model == "Tuned PyTorch MLP" else rf_prob
        is_fraud = active_prob >= cutoff

        if is_fraud:
            st.error(
                f"**FRAUD DETECTED** ({primary_model}) — Fraud Probability: **{active_prob:.2%}** (Cutoff: {cutoff:.0%})"
            )
        else:
            st.success(
                f"**LEGITIMATE TRANSACTION** ({primary_model}) — Fraud Probability: **{active_prob:.2%}** (Cutoff: {cutoff:.0%})"
            )

        # Side-by-side model comparison
        m1, m2 = st.columns(2)
        m1.metric(
            label="Tuned PyTorch MLP",
            value=f"{mlp_prob:.2%}",
            delta="Flagged Fraud" if mlp_prob >= cutoff else "Legitimate",
            delta_color="inverse" if mlp_prob >= cutoff else "normal",
        )
        m2.metric(
            label="Random Forest + SMOTE",
            value=f"{rf_prob:.2%}",
            delta="Flagged Fraud" if rf_prob >= cutoff else "Legitimate",
            delta_color="inverse" if rf_prob >= cutoff else "normal",
        )

        # Underlying PCA signals & gradient attributions
        with st.expander("🔍 Inspect Underlying PCA Signals & Feature Attributions", expanded=True):
            attributions = result.get("top_contributing_features", [])
            if attributions:
                st.caption("Top 5 Risk-Driving Features (PyTorch Gradient × Input Attribution)")
                attr_df = pd.DataFrame(attributions).set_index("feature")
                st.bar_chart(attr_df["impact"])

            st.caption("Key Correlated PCA Components from Active Sample (V1–V28 Hidden State)")
            key_pca = ["V14", "V17", "V12", "V11", "V4"]
            pca_cols = st.columns(len(key_pca))
            for idx, feat in enumerate(key_pca):
                pca_cols[idx].metric(feat, f"{st.session_state.tx_data.get(feat, 0.0):.2f}")
    else:
        st.error(f"API Error ({response.status_code}): {response.text}")

# --- Test-Set Benchmarks Section ---
with st.expander("📊 Model Experimentation & Test-Set Benchmarks (56,746 Samples)"):
    benchmark_df = pd.DataFrame(
        [
            {"Model": "Logistic Regression", "Imbalance Strategy": "class_weight='balanced'", "PR-AUC": 0.6731, "Precision": 0.28, "Recall": 0.82, "F1-Score": 0.42},
            {"Model": "Random Forest", "Imbalance Strategy": "class_weight='balanced'", "PR-AUC": 0.8090, "Precision": 0.99, "Recall": 0.71, "F1-Score": 0.82},
            {"Model": "Random Forest + SMOTE", "Imbalance Strategy": "ImbPipeline + SMOTE", "PR-AUC": 0.8142, "Precision": 0.92, "Recall": 0.77, "F1-Score": 0.84},
            {"Model": "Tuned PyTorch MLP", "Imbalance Strategy": "pos_weight + Cutoff 0.85", "PR-AUC": 0.7259, "Precision": 0.87, "Recall": 0.77, "F1-Score": 0.82},
        ]
    )
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)
