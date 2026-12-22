from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from model import Fraud
import torch
import joblib

app=FastAPI(title="credit card Fraud")

preprocessor=joblib.load("artifacts/preprocessor.joblib")
model=Fraud()
model.load_state_dict(torch.load("artifacts/best_model.pth",map_location="cpu"))
model.eval()

class Transaction(BaseModel):
    V1: float;  V2: float;  V3: float;  V4: float;  V5: float;
    V6: float;  V7: float;  V8: float;  V9: float;  V10: float;
    V11: float;  V12: float;  V13: float;  V14: float;  V15: float;
    V16: float;  V17: float;  V18: float;  V19: float;  V20: float;
    V21: float;  V22: float;  V23: float;  V24: float;  V25: float;
    V26: float;  V27: float;  V28: float;
    Amount: float
    Hour: float

@app.get("/")
def health_check():
    return {"status":"API is live"}

@app.post("/predict")
def predict(tx:Transaction):
    df=pd.DataFrame([tx.model_dump()])
    x_processed=preprocessor.transform(df)
    tensor_x=torch.tensor(x_processed,dtype=torch.float32)
    with torch.no_grad():
        prob=torch.sigmoid(model(tensor_x)).item()

    return{
        "fraud_probability": round(prob,4),
        "prediction": "Fraud" if prob>=0.85 else "Legitimate"
    }