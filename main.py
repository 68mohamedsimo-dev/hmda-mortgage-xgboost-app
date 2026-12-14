import __main__
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import joblib
import shap
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from transform import CastCategories,ConvertValues
from database import save_prediction, get_borrower_history
import os
import secrets 
 # for shap_values got from fastapi to enter the database as json and
# realdictcursor to return clean labeled dictionaries

#LOADING THE NESSCARY CUSTOM TRANSFORMER WE NEEDED BECAUSE JOBLIB ONLY HAVE THE note NOT THE FUNCTIONS IT SELF
__main__.ConvertValues = ConvertValues
__main__.CastCategories = CastCategories

# LOADING FASTAPI WITH TITLE FOR SWAGGER UI
app = FastAPI(title = "HMDA Mortgage Approval API")
# Load the officer API key from runtime environment variables (Docker -e / HF Space Secrets)
# Never hardcode secrets in source code; returns None if not configured (fail-closed)
API_KEY = os.getenv("API_KEY")
# LOADING OUR PICKLE FILE 
pipeline = joblib.load("mortgage_pipeline.pkl")

# LOADING THE SHAP EXPLAINER TREE
explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])



# WRITING THE PAYDANTIC SCHEMA 
class LoanApplication(BaseModel):
        #SPECIFYING EACH DATATYPE FOR THE API TO CARRY WHICH DATATYPE AND REFUSE WHAT DATATYPE
        full_name:str
        national_id:str
        debt_to_income_ratio: str | float | None = None
        loan_to_value_ratio: str | float | None = None
        property_value: str | float | None = None
        total_units: str | float | None = None
        loan_term: str | float | None = None
        loan_type: int
        loan_purpose: int
        lien_status: int
        occupancy_type: int
        construction_method: int
        loan_amount: float
        income: float | None = None
        tract_to_msa_income_percentage: float | None = None

 # this codes tells high fastapi (@app) when someone have post (json format streamlit sends) go to predict door (/predict) 
 #and execute the function below check datatypes (LoanApplication) and then application have each one which is application.loan_terms
@app.post("/predict")        
def predict(application: LoanApplication):
        #EXCLUDE BOTH THE NAME AND NATIONAL_ID
        features_dict = application.model_dump(exclude={"full_name","national_id"})
        #Changing the data object from (fastapi) > dictionary > dictionary in a list > list as single row 
        df = pd.DataFrame([features_dict])
        # graping both 0 for row number zero and 1 for the approval probability which is 1 eg.0.85
        prob = float(pipeline.predict_proba(df)[0,1])
        # setting the threshold to 70%
        decision = "Approved" if prob >= 0.70 else "Denied"
        # transforming data for shap
        df_transformed = pipeline.named_steps['preprocessor'].transform(df)
        # shap values
        shap_values = explainer(df_transformed)
        # GETTING THE COLUMNS NAME AND SHAP_VALUES TO BE PUT INTO AS SINGLE DICTIONARY TO PASS IT TO psycopg2
        shap_dict = dict(zip(df_transformed.columns,shap_values.values[0].tolist()))
        # WRITING THE BASE_VALUE FOR THE SHAP
        base_val = float(shap_values.base_values[0])
        # CONNECTING TO DATABASE FUNCTION AND THE PSYCOPG2 QUERIES
        history = save_prediction(application, prob, decision, base_val, shap_dict)

        # return the values needed for the app 
        return{
        "approval_probability": prob,
        "decision": decision,
        "base_value":base_val,
        "shap_values": shap_values.values[0].tolist(),
        "feature_names": df_transformed.columns.tolist(),
        "feature_values": list(features_dict.values()),
        }

@app.get("/history/{national_id}")
def get_history(national_id:str,x_api_key:str | None = Header(default=None)):
         # Fail-closed check: reject if server API_KEY is unset, header is missing, or keys don't match
        # secrets.compare_digest prevents timing attacks that guess keys character by character
        if not API_KEY or not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
                raise HTTPException(status_code=401, detail="Invalid or missing API key")
        history = get_borrower_history(national_id)
        return {"history":history}        


        