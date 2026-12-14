# HMDA Mortgage Approval & Explainable Underwriting System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon%20Cloud-336791)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![License](https://img.shields.io/badge/License-MIT-green)

An **end-to-end** mortgage underwriting application trained on **29,929** Home Mortgage Disclosure Act (HMDA) loan records. Starting from **99 raw columns**, the dataset was pruned to **13 clean modeling features** (removing ~99%-missing columns, ECOA protected classes such as `sex`/`race`, and post-decision leakage columns like `denial_reason`). A loan officer submits an application via **Streamlit**, receives a real-time **XGBoost** risk decision from **FastAPI** at a **policy-tuned 70% cutoff**, inspects an interactive **SHAP `%` Waterfall chart**, and audits past decisions stored in **Neon Serverless PostgreSQL**.

![Single-Client SHAP Waterfall Audit](assets/shap_water_fall.png)

### Key Holdout Metrics (`X_test = 5,986` Loans | Policy-Tuned Cutoff = `0.70`)

| Metric | Score | Business Meaning |
| :--- | :---: | :--- |
| **Holdout ROC-AUC** | **0.8907** | Strong ranking separation on historical lender approvals/denials (5-Fold CV ROC-AUC: `0.8941`). |
| **Approved (`1`) Precision** | **90%** | 9 out of 10 predicted approvals match historical lender approvals (`TP=3,838`, `FP=419`). |
| **Approved (`1`) Recall** | **88%** | Captures 88% of historical lender approvals under the strict 70% cutoff (`TP=3,838`, `FN=540`). |
| **Denied (`0`) Recall** | **74%** | Risk shield catches nearly 3 out of 4 historical lender denials (`TN=1,189`, `FP=419`). |

*From the published run in [notebooks/TRAIN.ipynb](notebooks/TRAIN.ipynb).*

---

## Table of Contents
- [Architecture & Tech Stack](#architecture--tech-stack)
- [Engineering Challenges Solved](#engineering-challenges-solved)
- [Database Schema](#database-schema)
- [How to Install and Run Locally](#how-to-install-and-run-locally)
- [How to Use](#how-to-use)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## Architecture & Tech Stack
- **Preprocessing & Model (`transform.py`, `mortgage_pipeline.pkl`):** `scikit-learn` `Pipeline` + `ColumnTransformer` (`.set_output(transform='pandas')`, `verbose_feature_names_out=False`) paired with `XGBoost` (`tree_method='hist'`, `enable_categorical=True`).
- **Explainability:** `SHAP` `TreeExplainer` + `Plotly` converting log-odds into proportional percentage-point waterfall impacts per applicant.
- **Backend API (`main.py`):** `FastAPI` with Command-Query Separation (`POST /predict` for scoring + atomic DB writes, `GET /history/{national_id}` protected by fail-closed `X-API-Key` header validation via `secrets.compare_digest`).
- **Frontend UI (`app.py`):** `Streamlit` underwriting form (with auto-calculated `loan_to_value_ratio`), KPI verdict banner, interactive SHAP chart, and authenticated historical audit lookup.
- **Database (`database.py`, `schema.sql`):** `Neon Serverless PostgreSQL` via `psycopg2` using a 3-table normalized schema with `JSONB` SHAP storage.
- **Containerization (`Dockerfile`, `start.sh`, `.dockerignore`):** Non-root (`UID 1000`) `python:3.13-slim` + `libgomp1` image with `xgboost-cpu==3.4.1`, dependency layer caching, private FastAPI (`127.0.0.1:8000`), and public Streamlit (`0.0.0.0:7860`).

---

## Engineering Challenges Solved
1. **Custom Stateless Parser (`ConvertValues`):** Five HMDA numeric features arrived as mixed strings (`"Exempt"`, `"<20%"`, `">60%"`, `"20%-<30%"`, `"5-24"`). Built a `joblib`-safe `BaseEstimator`/`TransformerMixin` (zero anonymous `lambda` functions) mapping `"Exempt"` → `np.nan` for XGBoost Sparsity-Aware Splits, stripping inequality symbols, and midpoint-averaging ranges (`"20%-<30%"` → `25.0`).
2. **Custom Stateful Categorical Locker (`CastCategories`):** Rare categories (e.g., `loan_purpose = 5` appearing once in `X_train`) crashed 5-Fold CV and 1-row live inference. Built a stateful transformer that locks exact category vocabularies in `.fit()` and enforces identical `pd.Categorical` schemas in `.transform()`.
3. **Class Imbalance & Policy Threshold Tuning (73.14% Approved vs. 26.86% Denied):** Tuned class weighting via 5-Fold `RandomizedSearchCV` (`scale_pos_weight ∈ {1.0, 0.5, 0.37}`, selecting `1.0` for peak CV ROC-AUC `0.8941`), then raised the policy decision cutoff from `0.50` → `0.70`, lifting historical denial detection (Denied Recall) from 60% → **74%** while preserving **90%** Approved Precision.
4. **Cross-OS XGBoost Serialization (`Linux` Kaggle → `Windows` Local):** Fixed `XGBoosterUnserializeFromBuffer` OS-header corruption by extracting the untouched 300-tree UBJ `"Model"` binary via `Booster.load_model()` and re-saving with a clean CPU `"Config"` (`0%` change to predictions or SHAP values).
5. **FastAPI Concurrency with Synchronous Libraries:** Implemented routes as standard `def` (not `async def`) so FastAPI offloads blocking `psycopg2` I/O and CPU-bound XGBoost/SHAP work to Starlette's worker threadpool instead of freezing the main event loop.

---

## Database Schema
Normalized 3-table PostgreSQL design defined in [schema.sql](schema.sql) (`borrowers` → `loan_applications` → `underwriting_predictions`):
1. **`borrowers`**: `borrower_id (PK)`, `national_id (UNIQUE)`, `full_name`, `created_at`
2. **`loan_applications`**: `application_id (PK)`, `borrower_id (FK)`, 13 point-in-time feature columns, `created_at`
3. **`underwriting_predictions`**: `prediction_id (PK)`, `application_id (UNIQUE FK)`, `approval_probability`, `decision`, `base_value`, `shap_values (JSONB)`, `created_at`

---

## How to Install and Run Locally

### Prerequisites
- Python `3.12+` (tested on Python `3.13`; required by `xgboost-cpu==3.4.1`)
- A PostgreSQL database (e.g., [Neon](https://neon.tech))

### 1. Clone the Repository
```bash
git clone https://github.com/68mohamedsimo-dev/hmda-mortgage-xgboost-app.git
cd hmda-mortgage-xgboost-app
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Set Environment Variables & Initialize Schema
```powershell
# Windows PowerShell:
$env:DATABASE_URL="postgresql://<user>:<password>@<host>/<dbname>?sslmode=require"
$env:API_KEY="your-officer-passcode"

# Create the 3 tables in PostgreSQL (or paste schema.sql into the Neon SQL Editor):
psql "$env:DATABASE_URL" -f schema.sql
```

### 4. Launch Backend & Frontend (Two Terminals)
```bash
# Terminal 1 — FastAPI Backend (Port 8000)
python -m uvicorn main:app --reload

# Terminal 2 — Streamlit Frontend (Port 8501)
python -m streamlit run app.py
```

### Option B — Run with Docker (Recommended)
Create a local `.env` file in the project root (ignored by `.gitignore` and `.dockerignore`):
```env
DATABASE_URL=postgresql://<user>:<password>@<host>/<dbname>?sslmode=require
API_KEY=your-officer-passcode
```
Then build and run the container:
```bash
docker build -t hmda-app .
docker run -d --name hmda-live -p 7860:7860 --env-file .env hmda-app
```
Open `http://localhost:7860` in your browser.

---

## How to Use
1. Open `http://localhost:8501` (or `http://localhost:7860` with Docker) in your browser.
2. **Live Underwriting (`POST /predict`):** Fill in borrower details and the 13 loan/property features to get the Approved/Denied verdict, KPI cards, and interactive `%` SHAP Waterfall. Every decision is saved atomically to PostgreSQL.
3. **Audit History (`GET /history/{national_id}`):** Enter the `Officer API Key` and a borrower's `National ID` to pull past applications, decisions, and stored `JSONB` SHAP attributions:

![Borrower Audit & History Lookup](assets/borrower_audit.png)

4. **Swagger API Docs:** Test `POST /predict` and `GET /history/{national_id}` directly at `http://127.0.0.1:8000/docs`.

---

## Limitations
- **Proxy Target (`action_taken` ≠ Loan Default):** The model predicts historical lender approval/denial decisions from HMDA filings, not post-origination loan repayment or credit default.
- **Uncalibrated Probabilities:** Model outputs are thresholded at a policy-tuned `0.70` cutoff. No Platt scaling, Isotonic calibration, or Brier score calibration check was performed, so raw scores should be interpreted as risk rankings rather than true empirical probabilities.
- **Shared API-Key Access Control:** `GET /history/{national_id}` enforces a shared officer `X-API-Key` header (`secrets.compare_digest`), closing unauthenticated IDOR access; multi-branch production deployment would upgrade to per-officer JWT + RBAC for individual audit attribution.
- **Static Training Snapshot:** Trained on a single historical HMDA snapshot (`29,929` rows) without automated feature-drift or concept-drift monitoring.

---

## Roadmap
- [x] Protect `GET /history/{national_id}` with server-side `X-API-Key` authentication (`secrets.compare_digest`).
- [x] Containerize FastAPI (`127.0.0.1:8000`) + Streamlit (`0.0.0.0:7860`) in a non-root `python:3.13-slim` Docker image with `xgboost-cpu`.
- [ ] Deploy live on **Hugging Face Spaces (Docker SDK)** and add a clickable Live Demo badge.
- [ ] Add `pytest` unit tests (`tests/test_transform.py`), a Champion (`v1.0`) vs. Challenger (`v2.0`) retraining script (`train.py`), and GitHub Actions CI.

---

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE).