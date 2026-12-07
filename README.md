# HMDA Mortgage Approval & Explainable Underwriting System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon%20Cloud-336791)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![License](https://img.shields.io/badge/License-MIT-green)

An **end-to-end** mortgage underwriting application trained on **29,929** Home Mortgage Disclosure Act (HMDA) loan records. Starting from **99 raw columns**, the dataset was pruned to **13 clean modeling features** (removing ~99%-missing columns, ECOA protected classes such as `sex`/`race`, and post-decision leakage columns like `denial_reason`). A loan officer submits an application via **Streamlit**, receives a real-time **XGBoost** risk decision from **FastAPI** at a calibrated **70% cutoff**, inspects an interactive **SHAP `%` Waterfall chart**, and audits past decisions stored in **Neon Serverless PostgreSQL**.

![Single-Client SHAP Waterfall Audit](assets/shap_water_fall.png)

### Key Holdout Metrics (`X_test = 5,986` Loans | Cutoff = `0.70`)

| Metric | Score | Business Meaning |
| :--- | :---: | :--- |
| **Holdout ROC-AUC** | **0.8903** | Strong ranking separation (5-Fold CV ROC-AUC: `0.8928`). |
| **Approved (`1`) Precision** | **90%** | 9 out of 10 approved loans are truly qualified (`TP=3,819`, `FP=410`). |
| **Approved (`1`) Recall** | **87%** | Captures 87% of all qualified applicants under the strict 70% cutoff. |
| **Denied (`0`) Recall** | **75%** | Risk shield catches 3 out of 4 unqualified loans (`TN=1,198`, `FN=559`). |

---

## Table of Contents
- [Architecture & Tech Stack](#architecture--tech-stack)
- [Engineering Challenges Solved](#engineering-challenges-solved)
- [Database Schema](#database-schema)
- [How to Install and Run Locally](#how-to-install-and-run-locally)
- [How to Use](#how-to-use)
- [Roadmap](#roadmap)
- [License](#license)

---

## Architecture & Tech Stack
- **Preprocessing & Model (`transform.py`, `mortgage_pipeline.pkl`):** `scikit-learn` `Pipeline` + `ColumnTransformer` (`.set_output(transform='pandas')`, `verbose_feature_names_out=False`) paired with `XGBoost` (`tree_method='hist'`, `enable_categorical=True`).
- **Explainability:** `SHAP` `TreeExplainer` + `Plotly` converting log-odds into proportional percentage-point waterfall impacts per applicant.
- **Backend API (`main.py`):** `FastAPI` with Command-Query Separation (`POST /predict` for scoring + atomic DB writes, `GET /history/{national_id}` for indexed audit reads).
- **Frontend UI (`app.py`):** `Streamlit` underwriting form (with auto-calculated `loan_to_value_ratio`), KPI verdict banner, interactive SHAP chart, and historical audit lookup.
- **Database (`database.py`):** `Neon Serverless PostgreSQL` via `psycopg2` using a 3-table normalized schema with `JSONB` SHAP storage.

---

## Engineering Challenges Solved
1. **Custom Stateless Parser (`ConvertValues`):** Five HMDA numeric features arrived as mixed strings (`"Exempt"`, `"<20%"`, `">60%"`, `"20%-<30%"`, `"5-24"`). Built a `joblib`-safe `BaseEstimator`/`TransformerMixin` (zero anonymous `lambda` functions) mapping `"Exempt"` → `np.nan` for XGBoost Sparsity-Aware Splits, stripping inequality symbols, and midpoint-averaging ranges (`"20%-<30%"` → `25.0`).
2. **Custom Stateful Categorical Locker (`CastCategories`):** Rare categories (e.g., `loan_purpose = 5` appearing once in `X_train`) crashed 5-Fold CV and 1-row live inference. Built a stateful transformer that locks exact category vocabularies in `.fit()` and enforces identical `pd.Categorical` schemas in `.transform()`.
3. **Class Imbalance & Threshold Tuning (73.14% Approved vs. 26.86% Denied):** Applied `scale_pos_weight = 0.5` and raised the decision cutoff to `0.70`, lifting bad-loan detection (Denied Recall) from 60% → **75%** while preserving **90%** Approved Precision.
4. **Cross-OS XGBoost Serialization (`Linux` Kaggle → `Windows` Local):** Fixed `XGBoosterUnserializeFromBuffer` OS-header corruption by extracting the untouched 300-tree UBJ `"Model"` binary via `Booster.load_model()` and re-saving with a clean CPU `"Config"` (`0%` change to predictions or SHAP values).
5. **FastAPI Concurrency with Synchronous Libraries:** Implemented routes as standard `def` (not `async def`) so FastAPI offloads blocking `psycopg2` I/O and CPU-bound XGBoost/SHAP work to Starlette's worker threadpool instead of freezing the main event loop.

---

## Database Schema
Normalized 3-table PostgreSQL design (`borrowers` → `loan_applications` → `underwriting_predictions`):
1. **`borrowers`**: `borrower_id (PK)`, `national_id (UNIQUE)`, `full_name`, `created_at`
2. **`loan_applications`**: `application_id (PK)`, `borrower_id (FK)`, 13 point-in-time feature columns, `created_at`
3. **`underwriting_predictions`**: `prediction_id (PK)`, `application_id (UNIQUE FK)`, `approval_probability`, `decision`, `base_value`, `shap_values (JSONB)`, `created_at`

---

## How to Install and Run Locally

### Prerequisites
- Python `3.11+` (tested on Python `3.13`)
- A PostgreSQL database (e.g., [Neon](https://neon.tech)) with the 3-table schema above created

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

pip install scikit-learn==1.6.1 xgboost==3.4.1 shap fastapi uvicorn streamlit plotly pandas numpy psycopg2-binary joblib requests
```

### 3. Set Database Connection String
```powershell
# Windows PowerShell:
$env:DATABASE_URL="postgresql://<user>:<password>@<host>/<dbname>?sslmode=require"
```

### 4. Launch Backend & Frontend (Two Terminals)
```bash
# Terminal 1 — FastAPI Backend (Port 8000)
python -m fastapi dev main.py

# Terminal 2 — Streamlit Frontend (Port 8501)
python -m streamlit run app.py
```

---

## How to Use
1. Open `http://localhost:8501` in your browser.
2. **Live Underwriting (`POST /predict`):** Fill in borrower details and the 13 loan/property features to get the Approved/Denied verdict, KPI cards, and interactive `%` SHAP Waterfall. Every decision is saved atomically to PostgreSQL.
3. **Audit History (`GET /history/{national_id}`):** Query any borrower by `National ID` to pull past applications, decisions, and stored `JSONB` SHAP attributions:

![Borrower Audit & History Lookup](assets/borrower_audit.png)

4. **Swagger API Docs:** Test `POST /predict` and `GET /history/{national_id}` directly at `http://127.0.0.1:8000/docs`.

---

## Roadmap
- Add `requirements.txt`, `schema.sql`, and the Kaggle training notebook for 1-command full reproducibility.
- Containerize FastAPI (`8000`) + Streamlit (`7860`) in Docker and deploy live on **Hugging Face Spaces (Docker SDK)**.
- Add a Champion (`v1.0`) vs. Challenger (`v2.0`) retraining script (`train.py`).

---

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE).