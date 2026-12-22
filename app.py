import streamlit as st
import requests
import json
import os
API_URL=os.getenv("API_URL","http://127.0.0.1:8000/predict")

st.set_page_config(page_title="Credit Card Fraud Detector",page_icon="🛡️")
st.title("🛡️ Credit Card Fraud Detection")
st.write("Powered by **Pytorch MLP + SMOTE** served via **FastAPI**.")

with open("artifacts/sample_transactions.json","r") as f:
    samples=json.load(f)

if "tx_data" not in st.session_state:
    st.session_state.tx_data=samples["sample_normal"].copy()

col1,col2 =st.columns(2)
with col1:
    if st.button("Load Normal Sample",use_container_width=True):
        st.session_state.tx_data=samples["sample_normal"].copy()

with col2:
    if st.button("Load Fraud Sample",use_container_width=True):
        st.session_state.tx_data=samples["sample_fraud"].copy()

st.session_state.tx_data["Amount"]=st.number_input("Transaction Amount($)",min_value=0.0,value=float(st.session_state.tx_data["Amount"]),step=5.0)

st.session_state.tx_data["Hour"]=st.slider("Hour of Day(0-23)",min_value=0,max_value=23,value=int(st.session_state.tx_data["Hour"]))

if st.button("Analyze Transactions",type="primary",use_container_width=True):
    response=requests.post(API_URL,json=st.session_state.tx_data)
    if response.status_code == 200:
        result=response.json()
        prob=result["fraud_probability"]
        if result["prediction"]=="Fraud":
            st.error(f"**FRAUD DETECTED** - Fraud Probability: {prob:.2%}")
        else:
            st.success(f"**LEGITIMATE TRANSACTION** - Fraud Probability: {prob:.2%}")
    else:
        st.error(f"API Error ({response.status_code}): {response.text}")

