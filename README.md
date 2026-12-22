# 🛡️ Credit Card Fraud Detection — End-to-End ML System

An end-to-end machine learning application built to detect fraudulent credit card transactions on highly imbalanced financial data. This project spans exploratory data analysis (EDA), leakage-free preprocessing, systematic model experimentation across **Logistic Regression**, **Random Forest**, **Random Forest + SMOTE**, and a **Tuned PyTorch MLP**, REST API serving with **FastAPI**, and an interactive **Streamlit** monitoring dashboard.

---

## 📌 Problem Statement & Dataset

Credit card fraud detection is a classic **extreme class-imbalance** problem. Using the [Kaggle Credit Card Fraud Detection Dataset](https://kaggle.com), the raw dataset contains **284,807 transactions**, of which only **492 (~0.172%)** are fraudulent (`284,315` legitimate).

* **Features:**
  * `V1` – `V28`: Principal Component Analysis (PCA) transformed features protecting cardholder privacy.
  * `Amount`: Transaction monetary value.
  * `Hour`: Engineered from `Time` (`(Time // 3600) % 24`) before dropping raw `Time` to capture cyclical time-of-day fraud patterns.
* **Why Accuracy Fails:** A naive classifier predicting "Legitimate" for every transaction achieves **99.83% accuracy** while catching **0% of fraud**. Models were therefore evaluated using **Precision-Recall AUC (PR-AUC)** alongside minority-class **Precision**, **Recall**, and **F1-Score**.

---

## 🔍 Exploratory Data Analysis (EDA) & Preprocessing

1. **Data Cleaning:** Checked for and removed duplicate rows (`df.drop_duplicates()`), leaving **56,746 test samples** (`56,651` legitimate, `95` fraud) after an 80/20 stratified split (`random_state=42`).
2. **Correlation & Distribution Analysis:**
   * Plotted feature correlations against `Class`, identifying strong positive signals (`V11`, `V4`, `V2`, `V21`) and strong negative shifts (`V17`, `V14`, `V12`, `V10`).
   * Inspected summary statistics and class-wise boxplots across `V17`, `V14`, `V12`, `V10`, `V2`, and `Amount`.
   * Visualized Kernel Density Estimation (KDE) curves for `Hour`, revealing distinct late-night/early-morning spikes in fraudulent activity compared to normal daytime spending.
3. **Leakage-Free Preprocessing Pipeline:**
   * Used `ColumnTransformer` (`preprocessor.joblib`) applying `RobustScaler()` specifically to `["Amount", "Hour"]` (handling heavy outliers) with `remainder="passthrough"` for `V1`–`V28`.
   * Applied **SMOTE** exclusively inside `imblearn.pipeline.Pipeline` during training so test evaluation remains strictly unbiased.

---

## 🧪 Model Experimentation & Test-Set Comparison

Four modeling approaches were trained and evaluated on the stratified test set (**Class 1 — Fraud metrics**):

| Model | Imbalance & Training Setup | PR-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `class_weight="balanced"`, `cutoff=0.90` | `0.6731` | `0.28` | `0.82` | `0.42` |
| **Random Forest** | `n_estimators=100`, `class_weight="balanced"` | `0.8090` | `0.99` | `0.71` | `0.82` |
| **Random Forest + SMOTE** | `ImbPipeline` (`RobustScaler` → `SMOTE` → `RF`) | **`0.8142`** | `0.92` | `0.77` | **`0.84`** |
| **Tuned PyTorch MLP (Deployed)** | `Linear(30→32) → BatchNorm1d → ReLU → Dropout(0.2) → Linear(32→1)`, `BCEWithLogitsLoss(pos_weight)`, Adam (`lr=0.001`, `weight_decay=1e-4`), Early Stopping (`patience=5`), `cutoff=0.85` | `0.7259` | `0.87` | `0.77` | `0.82` |

### Key Takeaways from Experiments
* **Tree Ensembles vs. Neural Network:** **Random Forest + SMOTE** achieved the highest overall PR-AUC (`0.8142`) and F1-score (`0.84`), boosting recall from `0.71` to `0.77` over class-weighted Random Forest.
* **Why PyTorch MLP Was Deployed:** Building and tuning the custom PyTorch `Fraud` neural network—incorporating `BatchNorm1d`, `Dropout(0.2)`, positive-class loss weighting (`pos_weight`), early stopping (`best test loss: 0.0401`), and decision threshold calibration (`cutoff=0.85`)—matched the `0.77` fraud recall while demonstrating end-to-end deep learning serialization (`best_model.pth`) and fast CPU inference in FastAPI.

---

## 🏗️ System Architecture & Tech Stack

* **Deep Learning & ML:** PyTorch, scikit-learn (`1.6.1`), imbalanced-learn (SMOTE), Pandas, NumPy, Matplotlib, Seaborn
* **Backend Inference API:** FastAPI + Uvicorn + Pydantic (`api.py`)
* **Frontend Dashboard:** Streamlit (`app.py`) with scenario profiles, threshold-calibrated predictions, and interactive swipe location mapping

```text
fraud-detection-ai/
├── artifacts/
│   ├── best_model.pth             # Saved PyTorch Fraud MLP weights
│   ├── preprocessor.joblib        # Fitted ColumnTransformer (RobustScaler)
│   ├── rf_model.joblib            # Saved Random Forest + SMOTE pipeline
│   └── sample_transactions.json   # Real test-set profiles (normal & fraud)
├── notebooks/
│   └── fraud_detection_experiments.ipynb
├── api.py                         # FastAPI inference service (/predict)
├── app.py                         # Streamlit interactive dashboard
├── model.py                       # PyTorch Fraud MLP module definition
├── requirements.txt               # Project dependencies
├── runtime.txt                    # Python 3.12 runtime specification
└── README.md
```

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/vani00-coder/fraud-detection-ai
   cd fraud-detection-ai
   ```

2. **Create a Python 3.12 virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Start the FastAPI backend (Terminal 1):**
   ```bash
   uvicorn api:app --reload
   ```
   *(Swagger API docs available at `http://127.0.0.1:8000/docs`.)*

4. **Start the Streamlit dashboard (Terminal 2):**
   ```bash
   streamlit run app.py
   ```

---

## ⚠️ Limitations & Future Improvements

* **PCA Feature Abstraction:** Because the public dataset anonymizes cardholder behavior into `V1`–`V28`, the Streamlit UI simulates realistic transaction contexts behind the scenes while allowing users to adjust `Amount` and `Hour`. In a real banking pipeline, these would be replaced by live behavioral features (merchant category, transaction velocity, device fingerprint, geolocation distance).
* **Future Roadmap:** Add a model-switcher dropdown in the UI to compare the **PyTorch MLP** and **Random Forest + SMOTE** (`rf_model.joblib`) side by side, plus real-time streaming ingestion.
