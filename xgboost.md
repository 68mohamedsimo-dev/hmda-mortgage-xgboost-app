# HMDA Mortgage Approval Project — State & Architecture (`xgboost.md`)

## 1. Strict Mentorship & Engineering Restrictions
- **Teaching Style:** Act as a direct, no-fluff ML Engineer mentor/teacher. Zero unnecessary compliments or filler—deliver honest technical critiques and simple real-world analogies backed by statistics, math, and programming concepts.
- **Code Delivery Rule:** Never write code unprompted. When asked for code, write and explain it **step-by-step / line-by-line**, waiting for confirmation before proceeding to the next line.
- **Database Command Agreement:** For every database command written, include a concrete **Button-Click Trace** showing exact data flowing from the Streamlit UI through FastAPI (`main.py` $\rightarrow$ `database.py`) into Neon PostgreSQL and back.
- **Production Pipeline Architecture:**
  - All preprocessing and modeling must be encapsulated inside a modular `scikit-learn` `Pipeline` and `ColumnTransformer` (configured with `.set_output(transform='pandas')` and `verbose_feature_names_out=False` to preserve feature names and `category` dtypes).
  - Custom data cleaning must inherit from `BaseEstimator` and `TransformerMixin` and implement `get_feature_names_out` for seamless downstream compatibility.
  - Model serialization uses `joblib` for deployment with a **FastAPI** backend (`main.py` + modular `transform.py` + modular `database.py` Data Access Layer), **Streamlit** frontend (`app.py`, no anonymous `lambda` functions inside the serialized pipeline), and a **3-Table Normalized PostgreSQL Database** (`borrowers`, `loan_applications`, `underwriting_predictions`).
- **Explainability:** Integrate **SHAP** (`TreeExplainer`) on the trained XGBoost pipeline with original human-readable feature names intact, focusing on **local single-client explanations (Interactive Plotly Waterfall in `%` probability points)** so an end user (loan officer) can input a client's 13 features and see the exact percentage impact of each feature, as well as query past historical SHAP explanations directly from PostgreSQL `JSONB`.
- **Compute & Deployment Environment:**
  - **Training & SHAP Experimentation:** Completed on **Kaggle Notebooks** (`scikit-learn==1.6.1`, `xgboost`, `joblib`, `shap`).
  - **Local Dev (`FastAPI` + `Streamlit` + `PostgreSQL`):**
    - **Code Execution:** Migrated off GitHub Codespaces (after hitting monthly free quota) to **Local Windows 11 + VS Code Desktop** (`C:\Users\SI7O\OneDrive\Desktop\FASTAPI\hmda_project\HMDA_XGBOOST_FULL_PROJECT`, Python `3.13`, `scikit-learn==1.6.1`, `xgboost==3.4.1`).
    - **Local Launch Commands (Windows):**
      - Backend (Port `8000`): `python -m fastapi dev main.py` (or `python -m uvicorn main:app --reload`)
      - Frontend (Port `8501`): `python -m streamlit run app.py`
    - **Database Hosting:** **Neon Serverless Cloud PostgreSQL** (`neon.tech`) connected simultaneously to local **`pgAdmin 4`**, Local Windows (`DATABASE_URL` saved permanently in Windows User Registry `HKEY_CURRENT_USER\Environment`), and upcoming Hugging Face Spaces via the `DATABASE_URL` secret.
  - **Target Free Hosting:** **Hugging Face Spaces (Docker SDK)** running both FastAPI (`port 8000`) and Streamlit (`port 7860`).

---

## 2. Dataset & Feature Engineering Decisions
- **Dataset Size:** `29,929` rows $\times$ `14` columns (`13` features + `1` target).
- **Dropped Columns (from original 99):**
  - Columns with ~99% missing values.
  - Demographic / protected class columns (`sex`, `race`, etc.) for Fair Lending / ECOA compliance.
  - Post-decision columns (`denial_reason`, etc.) to prevent **Target Leakage**.
- **Target Variable (`action_taken`):**
  - Mapped from raw HMDA codes (`1` = Approved, `3` = Denied) to binary integers: **`1` = Approved (73.14%, 21,889 rows)** and **`0` = Denied (26.86%, 8,040 rows)**.
  - Verified in `y_train`: `1` = `17,511` rows, `0` = `6,432` rows (`int64`).
- **Train/Test Split:**
  - Split using `stratify=y` prior to EDA to prevent test-set leakage, preserving the exact `73.14% / 26.86%` class distribution in both `y_train` (`23,943` rows) and `y_test` (`5,986` rows: `1,608` Denied, `4,378` Approved).

### The 13 Features (3 Pipeline Lanes)
1. **Lane 1 — Messy String/Range Columns (`convert_cols` $\rightarrow$ `ConvertValues` $\rightarrow$ `float64`):**
   - `['debt_to_income_ratio', 'loan_to_value_ratio', 'property_value', 'total_units', 'loan_term']`
   - Stateless transformation: converts `"Exempt"` strings to `np.nan` (for XGBoost's Sparsity-Aware Split Finding), strips inequality symbols (`"<20%"`, `">60%"`), and averages non-overlapping ranges (`"20%-<30%"` $\rightarrow$ `25.0`, `"5-24"` $\rightarrow$ `14.5`).
2. **Lane 2 — Categorical Columns (`categorical_cols` $\rightarrow$ `CastCategories` $\rightarrow$ `category` dtype):**
   - `['loan_type', 'loan_purpose', 'lien_status', 'occupancy_type', 'construction_method']`
   - Stateful transformation via `CastCategories(BaseEstimator, TransformerMixin)`:
     - `.fit()` learns and locks the exact unique categories per column into `self.categories_[col]`.
     - `.transform()` enforces `pd.Categorical(X_copy[col], categories=self.categories_[col], ordered=False)`.
     - Solves both the 5-Fold CV unseen category crash (`loan_purpose = 5` having only 1 row in `X_train`) and 1-row FastAPI/Streamlit inference.
3. **Lane 3 — Clean Continuous Columns (`remainder='passthrough'` $\rightarrow$ `float64`):**
   - `['loan_amount', 'income', 'tract_to_msa_income_percentage']`
   - No `StandardScaler` applied (tree splits are invariant to monotonic feature scaling, preserving real-world units for SHAP and Streamlit).
   - Negative `income` values kept (real business losses signaling loan denial). Extreme upper outliers (`132,000,000` and `89,000`) neutralized by `min_child_weight = 3` and `tree_method='hist'` binning.

---

## 3. Unlocked Technical "Black Boxes" & Business Metrics Translation

### A. `tree_method='hist'` & The 10-Hyperparameter Relay Story
- **`tree_method='hist'` vs. `exact`:** Instead of sorting all `23,943` continuous values at every node ($O(N \log N)$), `hist` groups each feature into at most `256` quantile bins **once** before Tree #1 starts ($O(N)$), required for `enable_categorical=True` and trapping extreme outliers (`$132M` income) inside the top bin (`Bin 255`).
- **Hyperparameter Roles (The 300-Inspector Relay Team):**
  - `n_estimators`: Total number of sequential trees (inspectors) in the relay.
  - `subsample` & `colsample_bytree`: Blindfold each tree to a random fraction of rows and columns to prevent clone trees (groupthink).
  - `scale_pos_weight = 0.5`: Multiplies the Gradient ($g_i$, shout direction) and Hessian ($h_i$, uncertainty body weight) of majority Approved (`1`) rows by `0.5` so the minority Denied (`0`) class is not drowned out 3-to-1.
  - `max_depth` & `min_child_weight`: Pre-pruning boundaries. `max_depth` caps the chain of yes/no questions; `min_child_weight` is the door bouncer requiring both child buckets to have a minimum total Hessian crowd weight ($H \ge \text{mcw}$), blocking 1-row outlier leaves.
  - `gamma` ($\gamma$): Post-pruning toll booth—chops off any split whose purity improvement (`Gain`) is smaller than $\gamma$.
  - `reg_alpha` ($\alpha$) & `reg_lambda` ($\lambda$): Regularizers inside leaf score $-\frac{G}{H + \lambda}$. `reg_alpha` mutes weak numerator shouts ($|G| - \alpha$) to zero; `reg_lambda` adds neutral ghost weight to the denominator ($H + \lambda$) to shrink jumps in small buckets with few rows.
  - `learning_rate` ($\eta$): Multiplies each leaf's log-odds recommendation by a small step (e.g., `5%`) so no single tree dominates.

### B. SHAP `base_value` (`57.6%` vs. `73.1%`) & Proportional `%` Waterfall Conversion
- **Why `57.6%` in Kaggle vs. `73.1%` locally/Codespaces:**
  - The raw unweighted approval rate in `y_train` is $\frac{17,511}{23,943} = \mathbf{73.14\%}$ (`+1.00` log-odds).
  - When `scale_pos_weight = 0.5` mutes Approved rows in half, the weighted tree center of gravity becomes $\frac{17,511 \times 0.5}{(17,511 \times 0.5) + 6,432} = \mathbf{57.65\%}$ (`+0.31` log-odds).
  - Older `shap`/`xgboost` on Kaggle computed `base_value` from the `scale_pos_weight`-weighted tree leaf expectations (`57.6%`), while newer `shap`/`xgboost` (`>= 2.0`) reads the raw unweighted dataset prior (`base_score = 0.7314` / `73.1%`) directly from the model header.
- **Log-Odds to `%` Points (`shap_pct`):** `app.py` computes `(prob - base_prob) * 100` and multiplies it by each feature's proportional share of the log-odds move `shap_vals / np.sum(shap_vals)`.
- **Plotly Waterfall Array Logic:** `order = np.argsort(np.abs(shap_pct))` sorts the 13 features by magnitude, and `measure = ["absolute"] + ["relative"] * 13 + ["total"]` stacks Baseline $\rightarrow$ 13 feature shifts $\rightarrow$ Final Approval Chance.

### C. Confusion Matrix & Precision/Recall Business Translations (`0.70` Threshold on `X_test = 5,986`)
- **Confusion Matrix:** `[[TN=1198, FP=410], [FN=559, TP=3819]]` | **Holdout ROC-AUC:** `0.8903` (vs. `0.8928` 5-Fold CV).
- **Approved (`1`) Precision = `90%` (`3819 / 4229`):** *"When the terminal stamps a loan APPROVED, you can trust it 90% of the time—only 1 in 10 approved files carries hidden risk."*
- **Approved (`1`) Recall = `87%` (`3819 / 4378`):** *"Even with our strict 70% cutoff, we automatically capture 87% of all qualified, profitable customers."*
- **Denied (`0`) Recall = `75%` (`1198 / 1608`):** *"Our risk shield catches and blocks 3 out of every 4 bad loans (75%, up from 60% at the default threshold)."*
- **Denied (`0`) Precision = `68%` (`1198 / 1757`):** *"When a file is flagged DENIED, 68% are truly unqualified and 32% are borderline good applicants where the loan officer uses the SHAP Waterfall to see which single factor pushed them under 70%."*

### D. FastAPI Concurrency (`def` vs. `async def` with Synchronous `psycopg2` & `XGBoost`)
- **Why `psycopg2` is synchronous:** Built on blocking OS C sockets with no `await` keyword—a thread calling `cur.execute(...)` pauses until Neon Cloud PostgreSQL replies over the network.
- **Why we intentionally use `def` (NOT `async def`) in `main.py`:**
  - Writing `async def` around synchronous `psycopg2` or CPU-bound `XGBoost`/`SHAP` blocks FastAPI's **single Main Event Loop thread**, freezing the entire server for all users.
  - Writing standard `def` tells FastAPI to automatically offload each request to Starlette's **40-thread external worker threadpool (`run_in_threadpool`)**, allowing concurrent users without rewriting the ML stack for async libraries.

### E. XGBoost `joblib` Internals (`XGBoosterUnserializeFromBuffer` vs. `load_model`)
- **Two UBJ boxes inside `mortgage_pipeline.pkl`:**
  - **Box 1 (`"Config"`):** Runtime OS/hardware settings (`9,361` bytes on Kaggle Linux GPU build vs. `8,158` bytes on Windows CPU wheel).
  - **Box 2 (`"Model"`):** The pure 300-tree mathematical model (`2,342,132` bytes).
- **Cross-OS Issue & Fix:** Moving `mortgage_pipeline.pkl` from Linux (Kaggle/Codespaces) to Windows triggered `XGBoostError: input stream corrupted` inside `XGBoosterUnserializeFromBuffer` (which unpacks both `"Config"` and `"Model"`). Fixed by loading the untouched `2,342,132`-byte `"Model"` slice directly via `Booster.load_model()` and re-saving `mortgage_pipeline.pkl` with a clean CPU `"Config"` (`0%` change to model math, probabilities, or SHAP values).
- **Windows PowerShell Env Var Quirk:** Saving `DATABASE_URL` to Windows User Registry (`[System.Environment]::SetEnvironmentVariable("DATABASE_URL", ..., "User")`) persists it permanently for all *future* terminals, while an *already-open* PowerShell tab must reload it via `$env:DATABASE_URL = [System.Environment]::GetEnvironmentVariable("DATABASE_URL", "User")`.

### F. Git Local 3-Room Architecture (In Progress)
- **The 3 Local Rooms:** `Room 1 (Working Directory)` $\leftrightarrow$ `Room 2 (Staging Area / Index)` $\leftrightarrow$ `Room 3 (Last Commit / HEAD)`.
  - **Key Insight:** `git commit` copies Room 2 $\rightarrow$ Room 3 and does **not** empty Room 2 (`git ls-files` proves all committed files remain in Room 2). Brand-new untracked files (`??`) exist only in Room 1 until their first `git add`.
- **`git diff` Variants:**
  - `git diff`: Room 2 (Staged) $\rightarrow$ Room 1 (Unstaged tracked edits).
  - `git diff --staged`: Room 3 (Last Commit) $\rightarrow$ Room 2 (Staged changes).
  - `git diff HEAD`: Room 3 (Last Commit) $\rightarrow$ Room 1 (All changes combined).
- **`git restore` Variants:**
  - `git restore <file>`: Copies Room 2 $\rightarrow$ Room 1 (overwrites/erases unsaved live edits).
  - `git restore --staged <file>`: Copies Room 3 $\rightarrow$ Room 2 (unstages changes without touching live edits in Room 1).
- **Visual Diff Config:** `git config --global diff.tool vscode` + `git config --global difftool.vscode.cmd "code --wait --diff $LOCAL $REMOTE"`.

---

## 4. Current Code State (All Core App Modules Completed & Verified End-to-End Locally!)

### A. `transform.py` — Custom Transformers Module (Completed)
- Contains `ConvertValues` and `CastCategories` inheriting from `BaseEstimator, TransformerMixin` with `get_feature_names_out`.

### B. `database.py` — PostgreSQL Data Access Layer (Completed — Command-Query Separated)
- **`save_prediction(application, prob, decision, base_value, shap_dict)`**: Pure **Write** — atomic transaction executing Step A (`borrowers` upsert), Step B (`loan_applications` 13-feature snapshot), Step C (`underwriting_predictions` with `Json(shap_dict)` `JSONB`), returning `prediction_id`.
- **`get_borrower_history(national_id: str)`**: Pure **Read** — 3-table `INNER JOIN` (`borrowers` $\bowtie$ `loan_applications` $\bowtie$ `underwriting_predictions`) filtered by indexed `WHERE b.national_id = %s`, ordered `DESC`, returning `full_name`, `national_id`, application details, `approval_probability`, `decision`, `up.base_value`, `up.shap_values` (`JSONB`), and `created_at` via `RealDictCursor`.

### C. `main.py` — FastAPI Backend (Completed — REST Write & Read Separated)
- **`@app.post("/predict")` (`def predict`):** Strips PII (`full_name`, `national_id`), runs XGBoost + `TreeExplainer`, calls `save_prediction(...)`, and returns live prediction + SHAP arrays.
- **`@app.get("/history/{national_id}")` (`def get_history`):** Read-only audit route calling `get_borrower_history(national_id)` and returning `{"history": history}`.

### D. `app.py` — Streamlit Frontend (Completed & Verified End-to-End!)
- **Top Form (`POST /predict`):** Validates `full_name` and `national_id`, auto-calculates `loan_to_value_ratio`, sends 13 features to `http://127.0.0.1:8000/predict`, renders verdict banner, 3 KPI metrics, and interactive proportional `%` Plotly SHAP Waterfall chart.
- **Independent Bottom Section (`GET /history/{national_id}`):** Unindented **"🔍 Borrower Audit & History Lookup"** section with `search_national_id` input + **"🔎 Search Borrower History"** button calling `GET /history/{national_id}`, displaying found count and historical dataframe table cleanly from Neon PostgreSQL.

---

## 5. PostgreSQL Relational Database Architecture (Verified & Live on Neon Cloud + `pgAdmin 4`)
- **3 Normalized Tables:**
  1. `borrowers` (`borrower_id PK`, `national_id UNIQUE`, `full_name`, `created_at`)
  2. `loan_applications` (`application_id PK`, `borrower_id FK`, 13 point-in-time feature columns, `created_at`)
  3. `underwriting_predictions` (`prediction_id PK`, `application_id UNIQUE FK`, `approval_probability`, `decision`, `base_value`, `shap_values JSONB`, `created_at`)

---

## 6. Next Roadmap (Exact Resume Point)
1. **Phase 1 — Git & GitHub Mastery (In Progress):**
   - Finish Git & GitHub tutorials (remaining local Git + freeCodeCamp GitHub remotes/branches from `1:01:14`).
   - Apply hands-on inside `HMDA_XGBOOST_FULL_PROJECT`: create `.gitignore` (ignoring `__pycache__/`, `.venv/`, `.env`), `.gitattributes` (`*.pkl binary` to prevent Windows/Linux binary corruption), `git init`, commit clean `v1.0`, and push to a clean GitHub repository.
2. **Phase 2 — Docker Basics & Free Cloud Deployment (Hugging Face Spaces — Docker SDK):**
   - Learn how Docker operates under the hood (Images vs. Containers, Layers, Ports, Env Vars).
   - Build `requirements.txt` (pinned `scikit-learn==1.6.1`, `xgboost==3.4.1`, etc.), `start.sh` (FastAPI on port `8000` + Streamlit on port `7860`), and `Dockerfile` step-by-step.
   - Deploy live to **Hugging Face Spaces** with `DATABASE_URL` configured in Space Secrets (ensuring cross-OS Linux compatibility for `mortgage_pipeline.pkl`).
3. **Phase 3 — Production XGBoost Retraining Lifecycle (`train.py`):**
   - Learn how to retrain `mortgage_pipeline.pkl` cleanly when new labeled loan outcomes arrive:
     - Re-fit full `Pipeline` (`ConvertValues` + `CastCategories` + `XGBClassifier`) without data leakage.
     - Compare **Champion (`v1.0`) vs. Challenger (`v2.0`)** on Holdout ROC-AUC and `0.70` Precision/Recall business metrics before promoting `v2.0`.
     - Ship `v2.0` via Git & Docker while preserving immutable historical `JSONB` SHAP audits in Neon PostgreSQL.
