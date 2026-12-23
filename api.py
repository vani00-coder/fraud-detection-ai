from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from model import Fraud
import torch
import joblib

app = FastAPI(title="Credit Card Fraud Detection API")

# Load lightweight artifacts immediately so Render binds the port in <3 seconds
preprocessor = joblib.load("artifacts/preprocessor.joblib")

model = Fraud()
model.load_state_dict(torch.load("artifacts/best_model.pth", map_location="cpu"))
model.eval()

# Lazy-load heavy Random Forest pipeline on first /predict request to avoid Render port timeout
rf_model = None

def get_rf_model():
    global rf_model
    if rf_model is None:
        rf_model = joblib.load("artifacts/rf_model.joblib")
    return rf_model

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Hour"]

class Transaction(BaseModel):
    V1: float;  V2: float;  V3: float;  V4: float;  V5: float;
    V6: float;  V7: float;  V8: float;  V9: float;  V10: float;
    V11: float; V12: float; V13: float; V14: float; V15: float;
    V16: float; V17: float; V18: float; V19: float; V20: float;
    V21: float; V22: float; V23: float; V24: float; V25: float;
    V26: float; V27: float; V28: float;
    Amount: float
    Hour: float
    threshold: float = 0.85

def compute_top_attributions(tensor_x: torch.Tensor, top_k: int = 5):
    x = tensor_x.clone().detach().requires_grad_(True)
    logit = model(x)
    logit.backward()

    attributions = (x.grad * x).squeeze(0).detach().numpy()
    ranked = sorted(
        zip(FEATURE_COLUMNS, attributions),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_k]

    return [
        {
            "feature": name,
            "impact": round(float(score), 4),
            "direction": "Increases Risk" if score > 0 else "Lowers Risk",
        }
        for name, score in ranked
    ]

@app.get("/")
def health_check():
    return {"status": "API is live"}

@app.post("/predict")
def predict(tx: Transaction):
    payload = tx.model_dump()
    threshold = payload.pop("threshold", 0.85)

    df = pd.DataFrame([payload])[FEATURE_COLUMNS]
    x_processed = preprocessor.transform(df)
    tensor_x = torch.tensor(x_processed, dtype=torch.float32)

    with torch.no_grad():
        mlp_prob = torch.sigmoid(model(tensor_x)).item()

    rf_prob = float(get_rf_model().predict_proba(df)[0][1])
    top_features = compute_top_attributions(tensor_x, top_k=5)

    return {
        "fraud_probability": round(mlp_prob, 4),
        "prediction": "Fraud" if mlp_prob >= threshold else "Legitimate",
        "rf_probability": round(rf_prob, 4),
        "rf_prediction": "Fraud" if rf_prob >= 0.50 else "Legitimate",
        "threshold": threshold,
        "top_contributing_features": top_features,
    }
