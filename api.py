from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import torch
import joblib
from model import Fraud

app = FastAPI(title="Credit Card Fraud Detection API")

# Load preprocessing pipeline and PyTorch MLP
preprocessor = joblib.load("artifacts/preprocessor.joblib")
mlp_model = Fraud()
mlp_model.load_state_dict(torch.load("artifacts/best_model.pth", map_location="cpu"))
mlp_model.eval()

# Load Random Forest + SMOTE pipeline
rf_model = joblib.load("artifacts/rf_model.joblib")


class Transaction(BaseModel):
    V1: float;  V2: float;  V3: float;  V4: float;  V5: float
    V6: float;  V7: float;  V8: float;  V9: float;  V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount: float
    Hour: float


def get_top_feature_contributions(tensor_x: torch.Tensor, feature_names: list[str], top_k: int = 5):
    """Computes lightweight Gradient x Input feature attribution for the PyTorch MLP."""
    x = tensor_x.clone().detach().requires_grad_(True)
    logit = mlp_model(x)
    logit.backward()

    attributions = (x.grad * x).squeeze(0).detach().numpy()
    ranked = sorted(
        zip(feature_names, attributions),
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
    return {"status": "API is live", "models": ["PyTorch MLP", "Random Forest + SMOTE"]}


@app.post("/predict")
def predict(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    feature_names = list(df.columns)

    # 1. PyTorch MLP inference
    x_processed = preprocessor.transform(df)
    tensor_x = torch.tensor(x_processed, dtype=torch.float32)
    with torch.no_grad():
        mlp_prob = torch.sigmoid(mlp_model(tensor_x)).item()

    # 2. Random Forest + SMOTE inference
    rf_prob = float(rf_model.predict_proba(df)[0][1])

    # 3. Local feature attribution (top 5 driving variables)
    top_features = get_top_feature_contributions(tensor_x, feature_names, top_k=5)

    return {
        "fraud_probability": round(mlp_prob, 4),
        "prediction": "Fraud" if mlp_prob >= 0.85 else "Legitimate",
        "rf_fraud_probability": round(rf_prob, 4),
        "rf_prediction": "Fraud" if rf_prob >= 0.50 else "Legitimate",
        "top_features": top_features,
    }
