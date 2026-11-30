# Customer Churn Prediction Pipeline

## Project Overview
A modular, supervised machine learning application designed to predict customer churn for a subscription-based telecom business and expose predictions via a REST API (with an optional Streamlit presentation dashboard).

> **Current Status:** Phase 1 (Project Foundation and Environment Setup) is complete. Data ingestion/cleaning, feature engineering, model training, FastAPI endpoints, and the Streamlit dashboard will be implemented in subsequent phases.

## Objective
Build a reproducible, leakage-free ML pipeline on the IBM Telco Customer Churn dataset that:
- Cleans and validates customer subscription records.
- Engineers domain-driven features inside a `scikit-learn` `Pipeline` and `ColumnTransformer`.
- Trains, tunes, and evaluates Logistic Regression, Random Forest, and Gradient Boosting classifiers using stratified cross-validation and training-only out-of-fold threshold tuning.
- Exports the fitted preprocessing + prediction pipeline via `joblib` and serves predictions through a documented FastAPI service.

## Technology Stack
- **Language:** Python 3.11
- **Environment & Packaging:** `uv`, `venv`, `pyproject.toml`, `requirements.txt`
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **API & Validation:** `fastapi`, `uvicorn`, `pydantic`
- **Dashboard & HTTP Client:** `streamlit`, `httpx`
- **Configuration & Testing:** `pyyaml`, `pytest`

## Project Architecture

```text
edquest/
├── config/
│   └── config.yaml                  # Centralized settings, paths, CV & model parameters
├── data/
│   ├── raw/                         # Raw dataset storage (git-ignored)
│   └── processed/                   # Processed dataset snapshots (git-ignored)
├── artifacts/
│   └── reports/                     # Saved models & evaluation reports (git-ignored)
├── src/
│   └── churn_pipeline/
│       ├── __init__.py
│       ├── config.py                # Pathlib-based YAML config loader & validator
│       ├── logging_utils.py         # Console/file logging with PII redaction
│       └── api/
│           └── __init__.py
├── app/                             # Optional Streamlit presentation layer (upcoming)
├── tests/
│   ├── __init__.py
│   ├── test_config.py               # Configuration & path resolution tests
│   └── test_logging.py              # Logging & redaction tests
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation (Windows PowerShell)

1. **Create the virtual environment** using Python 3.11 and `uv`:
   ```powershell
   uv venv .venv --python "C:\Users\ACER\.local\bin\python3.11.exe"
   ```

2. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies and the local package in editable mode**:
   ```powershell
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   uv pip install --python .\.venv\Scripts\python.exe -e .
   ```

## Initial Execution & Verification

### Dataset Note
The raw IBM Telco Customer Churn CSV (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) is excluded from source control (`data/raw/`). The pre-trained pipeline (`artifacts/churn_pipeline.joblib`), metadata (`artifacts/model_metadata.json`), and evaluation reports (`artifacts/reports/`) are included in the repository so you can run the API, dashboard, and tests immediately. To re-run training from scratch, obtain the IBM Telco Customer Churn dataset (e.g., from Kaggle or IBM Sample Datasets) and place it at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

Verify configuration loading and path resolution from any directory:
```powershell
.\.venv\Scripts\python.exe -c "from churn_pipeline.config import load_config; cfg = load_config(); print(cfg.project.name, cfg.paths.model_path)"
```

Run the test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run EDA, cross-validated model tuning, threshold selection, holdout evaluation, and artifact export:
```powershell
.\.venv\Scripts\python.exe -m churn_pipeline.train
```

## Planned Implementation Phases
- **Phase 1 (Complete):** Project structure, Python 3.11 `.venv`, dependencies, YAML configuration loader, logging utilities, `.gitignore`, and initial README.
- **Phase 2 (Complete):** Dataset ingestion, cleaning, deduplication, stratified split, and leakage-free `TelcoFeatureEngineer` transformer.
- **Phase 3 & 3A (Complete):** Training-only EDA reporting, `ColumnTransformer` preprocessing, cross-validated hyperparameter tuning (Logistic Regression, Random Forest, Gradient Boosting), OOF threshold tuning, business-cost analysis, holdout evaluation, and `joblib` export.
- **Phase 4 (Complete):** FastAPI inference service (`GET /`, `GET /health`, `POST /predict`), Pydantic v2 schemas, and Swagger/OpenAPI docs.
- **Phase 5 (Complete):** Streamlit Customer Churn Prediction Dashboard consuming FastAPI over HTTP and displaying held-out test benchmarks.
- **Phase 6:** Full portfolio polish and final end-to-end verification.

## FastAPI Inference Service (Phase 4)

### Purpose
The FastAPI service loads the pre-trained `artifacts/churn_pipeline.joblib` pipeline and `artifacts/model_metadata.json` **once at startup** and performs **inference only**—it never retrains models or refits preprocessing transformers.

### Prerequisites
- Activated `.venv` with dependencies installed (see Installation above).
- Pre-trained artifacts present at `artifacts/churn_pipeline.joblib` and `artifacts/model_metadata.json` (generated by `.\.venv\Scripts\python.exe -m churn_pipeline.train`).

### Starting the API (Windows PowerShell)
From the repository root (`D:\edquest`):
```powershell
.\.venv\Scripts\python.exe -m uvicorn churn_pipeline.api.main:app --reload
```

Interactive documentation is available at:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

### Endpoints
- **`GET /`**: Returns API name, version, description, model readiness (`model_loaded`), loaded `model_name`, and `decision_threshold`.
- **`GET /health`**: Returns HTTP `200` (`status: "healthy"`) when the saved pipeline and metadata are loaded and validated, or HTTP `503` (`status: "unhealthy"`) if unavailable.
- **`POST /predict`**: Validates one customer subscription record (19 predictor fields; `customerID` and `Churn` excluded) and returns `churn_probability`, `churn_prediction` (`1` if `churn_probability >= decision_threshold` else `0`), `churn_label` (`Yes`/`No`), `decision_threshold`, and `model_name`.

### Example Request (`Invoke-RestMethod`)
```powershell
$payload = @{
    gender           = "Female"
    SeniorCitizen    = 0
    Partner          = "No"
    Dependents       = "No"
    tenure           = 3
    PhoneService     = "Yes"
    MultipleLines    = "No"
    InternetService  = "Fiber optic"
    OnlineSecurity   = "No"
    OnlineBackup     = "No"
    DeviceProtection = "No"
    TechSupport      = "No"
    StreamingTV      = "Yes"
    StreamingMovies  = "Yes"
    Contract         = "Month-to-month"
    PaperlessBilling = "Yes"
    PaymentMethod    = "Electronic check"
    MonthlyCharges   = 89.5
    TotalCharges     = 268.5
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $payload
```

Example response obtained from the saved `gradient_boosting` artifact (`decision_threshold: 0.33`):
```json
{
  "churn_probability": 0.779368,
  "churn_prediction": 1,
  "churn_label": "Yes",
  "decision_threshold": 0.33,
  "model_name": "gradient_boosting"
}
```

### Validation & Error Behavior
- **Extra fields policy (`extra="forbid"`):** Unexpected or misspelled fields (including `customerID` or `Churn`) are rejected with HTTP `422`.
- **Strict domain & type checks:** Rejects string-to-number coercion, booleans for integers/floats, `NaN`/`Infinity`, negative charges, out-of-domain `tenure` (`0–72`), invalid `SeniorCitizen` (must be `0` or `1`), and unrecognized categories with HTTP `422`.
- **Zero-tenure `TotalCharges`:** `TotalCharges` may be `null` or omitted only when `tenure == 0` (matching the blank `TotalCharges` values handled by the trained pipeline's median imputer and fallback logic); when `tenure > 0`, `TotalCharges` is required.
- **HTTP `503` / `500`:** Returns concise JSON error payloads without exposing stack traces, filesystem paths, or customer data in logs.

## Streamlit Dashboard (Phase 5)

### Purpose & Features
`app/dashboard.py` provides an interactive frontend for demonstrating the churn prediction system:
- Live FastAPI readiness indicator (`GET /health`).
- 19-field customer subscription input form (with zero-tenure `TotalCharges` null/0.0 support).
- Real-time churn probability bar and binary `Yes`/`No` prediction fetched strictly from FastAPI (`POST /predict`).
- Held-out test metrics (`ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `F1`, `Accuracy`, confusion matrix) and 3-model CV/OOF comparison loaded read-only from `artifacts/reports/` and `artifacts/model_metadata.json`.
- Plain-language interpretation guide explaining the `0.33` threshold and statistical limitations.

### Starting the Dashboard (Two-Terminal Workflow)
FastAPI must be running separately so the dashboard can submit prediction requests over HTTP.

1. **Terminal 1 — Start FastAPI:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn churn_pipeline.api.main:app --reload
   ```
2. **Terminal 2 — Start Streamlit:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
   ```

### API URL Configuration
- **Default:** `http://127.0.0.1:8000`
- **Environment variable:** Set `CHURN_API_BASE_URL` (e.g., `$env:CHURN_API_BASE_URL="http://127.0.0.1:8000"`).
- **Streamlit secrets:** Optionally set `api_base_url = "http://127.0.0.1:8000"` in `.streamlit/secrets.toml`.
- **Sidebar override:** Editable directly in the Streamlit sidebar for live demos.

### Example Prediction Workflow
1. Confirm the sidebar shows **API Status: Healthy & Model Ready** (`gradient_boosting`, threshold `0.33`).
2. Fill in the customer subscription form (or use the pre-populated Month-to-month Fiber optic profile) and click **Predict Churn**.
3. Review the returned probability percentage, binary prediction (`Yes` when `churn_probability >= 0.33`), and threshold explanation.

### Displayed Metrics & Known Limitations
- Displayed evaluation metrics (`ROC-AUC: 0.8455`, `PR-AUC: 0.6586`, `Precision: 0.5661`, `Recall: 0.7326`, `F1: 0.6387`, `Accuracy: 0.7800`) reflect **held-out test evaluation** on `1,409` unseen records, not live production accuracy.
- **Limitations:** Predictions reflect statistical patterns learned from historical IBM Telco records (not causal relationships); requires FastAPI to be running separately; does not store or log customer submissions to a database.
