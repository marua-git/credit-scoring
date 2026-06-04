<div align="center">

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-0.110-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/XGBoost-2.0-FF6600?style=for-the-badge"/>
<img src="https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react&logoColor=black"/>
<img src="https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
<img src="https://img.shields.io/badge/SHAP-explainable-blueviolet?style=for-the-badge"/>

# 💳 Credit Scoring System

**Production-grade ML system for loan default prediction**  
Predicts probability of borrower default with explainable AI decisions

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [API Docs](#-api-reference) · [Model](#-model-performance)

</div>

---

## 🎯 Overview

Credit Scoring System is a full-stack machine learning application that predicts the probability of a borrower defaulting on a loan. Built to production standards — the same approach used by banks and MFOs for automated credit decisions.

The system doesn't just return a score — it **explains why**: which factors drove the decision (income level, debt ratio, payment history), making it compliant with explainability requirements in financial services.

**Dataset:** [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) — 150,000 real borrower records from Kaggle.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎯 **Default Prediction** | XGBoost model with AUC-ROC 0.87+ on held-out test set |
| 🔍 **Explainable AI** | SHAP values show which features drove each decision |
| ⚡ **REST API** | FastAPI with `/predict`, `/batch`, `/explain`, `/health` |
| 🖥️ **Web Interface** | React dashboard — input applicant data, see risk score instantly |
| 🗄️ **Prediction Logging** | Every prediction stored in PostgreSQL for audit trail |
| 📊 **Monitoring** | Track model performance and data drift over time |
| 🐳 **Docker Ready** | One-command deployment with docker-compose |
| ✅ **Tested** | Unit + integration tests across all layers |

---

## 🏗️ Architecture

```
                        ┌─────────────────┐
                        │   React Frontend │
                        │  (Risk Dashboard)│
                        └────────┬────────┘
                                 │ HTTP
                        ┌────────▼────────┐
                        │   FastAPI        │
                        │   REST API       │
                        └──┬──────────┬───┘
                           │          │
              ┌────────────▼──┐   ┌───▼────────────┐
              │  ML Pipeline  │   │   PostgreSQL    │
              │               │   │  (Predictions   │
              │  XGBoost      │   │   + Audit Log)  │
              │  + SHAP       │   └────────────────-┘
              │  Explainer    │
              └───────────────┘
```

---

## 📁 Project Structure

```
credit-scoring/
│
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── api/
│   │   ├── predict.py           # POST /predict — single prediction
│   │   ├── batch.py             # POST /batch  — batch predictions
│   │   └── explain.py           # GET  /explain/{id} — SHAP explanation
│   ├── ml/
│   │   ├── model.py             # Model loading + inference
│   │   ├── pipeline.py          # Feature engineering pipeline
│   │   └── explainer.py         # SHAP value computation
│   ├── db/
│   │   ├── database.py          # SQLAlchemy setup
│   │   └── models.py            # ORM models
│   └── schemas/
│       └── schemas.py           # Pydantic request/response schemas
│
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb   # Feature engineering
│   └── 03_training.ipynb        # Model training + evaluation
│
├── frontend/                    # React dashboard
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── ScoringForm.jsx  # Applicant data input form
│   │   │   ├── RiskGauge.jsx    # Visual risk score gauge
│   │   │   └── ShapChart.jsx    # SHAP feature importance chart
│   └── package.json
│
├── models/
│   └── xgboost_model.pkl        # Trained model artifact
│
├── tests/
│   ├── test_api.py              # API endpoint tests
│   ├── test_model.py            # Model inference tests
│   └── test_pipeline.py         # Feature pipeline tests
│
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### Docker (recommended)

```bash
git clone https://github.com/marua-git/credit-scoring.git
cd credit-scoring

docker-compose up --build
```

- **API:** `http://localhost:8000`
- **Swagger UI:** `http://localhost:8000/docs`
- **Frontend:** `http://localhost:3000`

### Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Train the model
python app/ml/train.py

# Start API
uvicorn app.main:app --reload

# Start frontend (separate terminal)
cd frontend && npm install && npm start
```

---

## 🔌 API Reference

### `POST /predict`

Predict default probability for a single applicant.

**Request**
```json
{
  "age": 45,
  "income": 6500,
  "debt_ratio": 0.35,
  "monthly_income": 6500,
  "open_credit_lines": 4,
  "times_late_30_59": 0,
  "times_late_60_89": 0,
  "times_late_90": 0,
  "revolving_utilization": 0.28,
  "real_estate_loans": 1,
  "dependents": 2
}
```

**Response**
```json
{
  "prediction_id": "pred_20240604_a3f9c1",
  "default_probability": 0.073,
  "risk_level": "LOW",
  "decision": "APPROVE",
  "confidence": 0.94,
  "shap_summary": {
    "top_positive_factors": ["low_late_payments", "stable_income"],
    "top_negative_factors": ["high_revolving_utilization"]
  }
}
```

### `POST /batch`
Batch scoring — accepts array of applicants, returns scores for all.

### `GET /explain/{prediction_id}`
Returns full SHAP breakdown for a specific prediction.

### `GET /health`
Returns model version, uptime, and prediction count.

---

## 📈 Model Performance

Trained on **150,000 borrower records** from the Give Me Some Credit dataset.

| Metric | Score |
|---|---|
| AUC-ROC | **0.872** |
| Precision (default class) | 0.71 |
| Recall (default class) | 0.68 |
| F1-Score | 0.69 |

**Model:** XGBoost with Optuna hyperparameter optimization (100 trials)  
**Class imbalance:** Handled with `scale_pos_weight`  
**Features:** 10 engineered features from raw borrower data  
**Explainability:** SHAP TreeExplainer — per-prediction feature attribution

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## ⚙️ Configuration

```env
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/credit_scoring

# Model
MODEL_PATH=./models/xgboost_model.pkl
DEFAULT_THRESHOLD=0.15

# Risk Levels
LOW_RISK_THRESHOLD=0.10
MEDIUM_RISK_THRESHOLD=0.25
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| ML Model | XGBoost + Optuna |
| Explainability | SHAP |
| API | FastAPI + Uvicorn |
| Frontend | React 18 |
| Database | PostgreSQL 15 |
| Containerization | Docker + docker-compose |
| CI/CD | GitHub Actions |
| Testing | pytest |

---

## 📄 License

MIT License

---

<div align="center">
Built for real-world credit risk assessment
</div>
