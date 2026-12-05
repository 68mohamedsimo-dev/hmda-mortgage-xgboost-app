# HMDA Mortgage Approval & Explainable Underwriting System

![Python](https://img.shields.io/badge/Python-3.13-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Neon%20Cloud-336791)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![License](https://img.shields.io/badge/License-MIT-green)

## Table of Contents
- [Project Description](#project-description)
  - [What It Does](#what-it-does)
  - [Why These Technologies](#why-these-technologies)
  - [Challenges Faced & How They Were Solved](#challenges-faced--how-they-were-solved)
  - [Future Features](#future-features)
- [Model Performance & Architecture](#model-performance--architecture)
- [How to Install and Run the Project](#how-to-install-and-run-the-project)
- [How to Use the Project](#how-to-use-the-project)
- [Credits](#credits)
- [License](#license)

---

## Project Description

### What It Does
An end-to-end, production-style mortgage underwriting application trained on **29,929** Home Mortgage Disclosure Act (HMDA) loan records. A loan officer enters 13 applicant and property features in a **Streamlit** UI, receives a real-time **Approved / Denied** risk decision from a **FastAPI** + **XGBoost** backend using a calibrated **70% risk threshold**, inspects an interactive **SHAP Plotly Waterfall chart** showing each feature's exact percentage-point impact, and audits every historical decision persisted in a normalized **Neon Serverless PostgreSQL** database.

Starting from **99 raw HMDA columns**, the feature set was pruned down to **13 clean modeling features** by removing ~99%-missing columns, protected demographic attributes (`sex`, `race`, etc.) for **Fair Lending / ECOA compliance**, and post-decision columns (`denial_reason`, etc.) to eliminate **Target Leakage**.

### Why These Technologies
- **`scikit-learn` (`Pipeline` & `ColumnTransformer`) + Custom Transformers (`transform.py`):** Encapsulates all cleaning (`ConvertValues`) and categorical schema locking (`CastCategories`) inside one `joblib`-serialized pipeline configured with `.set_output(transform='pandas')` and `verbose_feature_names_out=False`, ensuring identical preprocessing in training and 1-row live inference with human-readable feature names preserved for SHAP.
- **`XGBoost` (`tree_method='hist'`, `enable_categorical=True`):** Handles missing values natively via Sparsity-Aware Split Finding, neutralizes extreme income outliers via 256-bin quantile histograms + `min_child_weight = 3`, and requires no feature scaling—preserving real-world units (dollars, ratios) for explainability.
- **`SHAP` (`TreeExplainer`) + `Plotly`:** Translates raw log-odds attributions into proportional percentage-point waterfall charts so loan officers can see exactly which features pushed an applicant above or below the 70% cutoff.
- **`FastAPI` (`main.py`) + `psycopg2` (`database.py`):** Enforces Command-Query Separation across clean REST routes (`POST /predict` for atomic writes, `GET /history/{national_id}` for indexed audit reads).
- **`Neon Serverless PostgreSQL` (3-Table Normalized Schema):** Separates borrower identity (`borrowers`), point-in-time 13-feature snapshots (`loan_applications`), and immutable prediction + `JSONB` SHAP audit trails (`underwriting_predictions`).

### Challenges Faced & How They Were Solved
1. **Building a Custom Stateless Parser (`ConvertValues`):** Five HMDA numeric columns (`debt_to_income_ratio`, `loan_to_value_ratio`, `property_value`, `total_units`, `loan_term`) contained messy mixed strings (`"Exempt"`, `"<20%"`, `">60%"`, `"20%-<30%"`, `"5-24"`). Built `ConvertValues(BaseEstimator, TransformerMixin)` with `get_feature_names_out` to map `"Exempt"` $\rightarrow$ `np.nan` (for XGBoost Sparsity-Aware Splits), strip inequality symbols, and midpoint-average ranges (`"20%-<30%"` $\rightarrow$ `25.0`, `"5-24"` $\rightarrow$ `14.5`) cleanly inside the serialized pipeline with zero anonymous `lambda` functions.
2. **Building a Custom Stateful Categorical Locker (`CastCategories`):** Rare categories (e.g., `loan_purpose = 5` appearing once in `X_train`) caused unseen-category crashes during 5-Fold CV and broke 1-row live FastAPI/Streamlit inference. Built `CastCategories(BaseEstimator, TransformerMixin)` with `get_feature_names_out` to learn and lock exact unique categories per column in `.fit()` and enforce `pd.Categorical(..., ordered=False)` in `.transform()`.
3. **Class Imbalance & Risk Threshold Calibration (73.14% Approved vs. 26.86% Denied):** Balanced gradient/Hessian weights using `scale_pos_weight = 0.5` and tuned the decision cutoff to `0.70`, lifting bad-loan detection (Denied Recall) from 60% to **75%** while keeping Approved Precision at **90%**.
4. **Cross-OS XGBoost Serialization (`Linux` Kaggle $\rightarrow$ `Windows` Local) & SHAP Calibration:** `joblib`-serialized XGBoost buffers embedded Linux GPU `"Config"` headers that triggered `XGBoosterUnserializeFromBuffer` corruption on Windows CPU wheels. Extracted the untouched 300-tree UBJ `"Model"` binary via `Booster.load_model()` and re-saved with a clean CPU `"Config"` (`0%` change to probabilities or SHAP values).
5. **FastAPI Concurrency with Synchronous ML & DB Libraries:** Intentionally implemented endpoints as standard `def` (not `async def`) so FastAPI offloads blocking `psycopg2` network I/O and CPU-bound XGBoost/SHAP work to Starlette's 40-thread worker pool instead of freezing the main event loop.

### Future Features
- **Dockerized Cloud Deployment:** Package FastAPI (port `8000`) and Streamlit (port `7860`) in a `Dockerfile` for **Hugging Face Spaces (Docker SDK)** with `DATABASE_URL` injected via Space Secrets.
- **Production Retraining Lifecycle (`train.py`):** Champion (`v1.0`) vs. Challenger (`v2.0`) evaluation pipeline comparing Holdout ROC-AUC and `0.70` business metrics before promoting new model versions.

---

## Model Performance & Architecture

### Holdout Evaluation (`X_test = 5,986` loans, Threshold = `0.70`)
- **Holdout ROC-AUC:** `0.8903` (5-Fold CV ROC-AUC: `0.8928`)
- **Confusion Matrix:** `TN = 1,198` | `FP = 410` | `FN = 559` | `TP = 3,819`

| Metric | Score | Business Meaning |
| :--- | :---: | :--- |
| **Approved (`1`) Precision** | **90%** | When a loan is stamped APPROVED, it is truly qualified 9 out of 10 times. |
| **Approved (`1`) Recall** | **87%** | Captures 87% of all qualified, profitable applicants under the strict 70% cutoff. |
| **Denied (`0`) Recall** | **75%** | Risk shield blocks 3 out of every 4 unqualified/risky applications. |
| **Denied (`0`) Precision** | **68%** | Flags risky files while surfacing borderline cases for loan-officer SHAP review. |

### Relational Database Schema (Neon PostgreSQL)
1. `borrowers` (`borrower_id PK`, `national_id UNIQUE`, `full_name`, `created_at`)
2. `loan_applications` (`application_id PK`, `borrower_id FK`, 13 feature columns, `created_at`)
3. `underwriting_predictions` (`prediction_id PK`, `application_id UNIQUE FK`, `approval_probability`, `decision`, `base_value`, `shap_values JSONB`, `created_at`)

---

## How to Install and Run the Project

### Prerequisites
- Python `3.11+` (tested on Python `3.13`)
- A PostgreSQL database (e.g., free [Neon](https://neon.tech) Serverless PostgreSQL) with the 3-table schema created

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install scikit-learn==1.6.1 xgboost==3.4.1 shap fastapi uvicorn streamlit plotly pandas numpy psycopg2-binary joblib requests
```

### 3. Configure Environment Variable
Set `DATABASE_URL` to your PostgreSQL connection string:
```powershell
# Windows PowerShell (current session):
$env:DATABASE_URL="postgresql://<user>:<password>@<host>/<dbname>?sslmode=require"
```

### 4. Start the Backend & Frontend (Two Terminals)
- **Terminal 1 — FastAPI Backend (Port `8000`):**
  ```bash
  python -m fastapi dev main.py
  ```
- **Terminal 2 — Streamlit Frontend (Port `8501`):**
  ```bash
  python -m streamlit run app.py
  ```

---

## How to Use the Project

1. Open the Streamlit UI at `http://localhost:8501`.
2. **Score a New Applicant (`POST /predict`):**
   - Enter the borrower's `Full Name`, `National ID`, and the 13 loan/property features (`loan_to_value_ratio` is auto-calculated).
   - Submit to view the **Approved / Denied** banner, approval probability KPIs, and interactive **SHAP `%` Waterfall chart**.
   - Every submission is atomically saved to Neon PostgreSQL (`borrowers` $\rightarrow$ `loan_applications` $\rightarrow$ `underwriting_predictions`).
3. **Audit Past Decisions (`GET /history/{national_id}`):**
   - Scroll to **Borrower Audit & History Lookup**, enter a `National ID`, and click **Search Borrower History** to pull past applications, decisions, and stored `JSONB` SHAP data directly from PostgreSQL.
4. **Interactive API Docs:** Visit `http://127.0.0.1:8000/docs` for Swagger UI testing of `POST /predict` and `GET /history/{national_id}`.

---

## Credits
- **Dataset:** Home Mortgage Disclosure Act (HMDA) public mortgage lending records.
- **Core Open-Source Libraries:** `scikit-learn`, `XGBoost`, `SHAP`, `FastAPI`, `Streamlit`, `Plotly`, and `psycopg2`.

---

## License
This project is licensed under the **MIT License**.
