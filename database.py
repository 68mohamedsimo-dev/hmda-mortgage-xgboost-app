import os
import psycopg2
from psycopg2.extras import Json, RealDictCursor


DATABASE_URL = os.getenv("DATABASE_URL")

def save_prediction(application, prob: float, decision: str, base_value: float, shap_dict: dict):
                    #CONNECTING TO DATABASE 
        with psycopg2.connect(DATABASE_URL) as conn:
                with conn.cursor(cursor_factory = RealDictCursor) as cur:
                        cur.execute(
                            """
                            INSERT INTO borrowers (national_id,full_name)
                            VALUES (%s,%s)
                            ON CONFLICT (national_id)
                            DO UPDATE SET full_name = EXCLUDED.full_name
                            RETURNING borrower_id;
                            """,
                            (application.national_id,application.full_name)
                        )
                        borrower_id = cur.fetchone()["borrower_id"]

                        cur.execute(
                            """
                            INSERT INTO loan_applications (
                                borrower_id, debt_to_income_ratio, loan_to_value_ratio,
                                property_value, total_units, loan_term, loan_type,
                                loan_purpose, lien_status, occupancy_type,
                                construction_method, loan_amount, income,
                                tract_to_msa_income_percentage
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            RETURNING application_id;
                            """,
                            (
                                borrower_id,
                                str(application.debt_to_income_ratio) if application.debt_to_income_ratio is not None else None,
                                str(application.loan_to_value_ratio) if application.loan_to_value_ratio is not None else None,
                                str(application.property_value) if application.property_value is not None else None,
                                str(application.total_units) if application.total_units is not None else None,
                                str(application.loan_term) if application.loan_term is not None else None,
                                application.loan_type,
                                application.loan_purpose,
                                application.lien_status,
                                application.occupancy_type,
                                application.construction_method,
                                application.loan_amount,
                                application.income,
                                application.tract_to_msa_income_percentage
                            )
                        )
                        application_id = cur.fetchone()["application_id"]

                        cur.execute(
                            """
                            INSERT INTO underwriting_predictions (
                                application_id, approval_probability, decision,
                                base_value, shap_values
                            )
                            VALUES (%s, %s, %s, %s, %s)
                            RETURNING prediction_id;
                            """,
                            (
                                application_id,
                                prob,
                                decision,
                                base_value,
                                Json(shap_dict)
                            )
                        )
                        prediction_id = cur.fetchone()["prediction_id"]
                        return prediction_id
def get_borrower_history(national_id:str):
    with psycopg2.connect(DATABASE_URL) as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                """
                SELECT 
                    b.full_name,
                    b.national_id,
                    la.application_id,
                    la.loan_amount,
                    la.income,
                    la.debt_to_income_ratio,
                    la.loan_to_value_ratio,
                    up.approval_probability,
                    up.decision,
                    up.base_value,
                    up.shap_values,
                    up.created_at
                FROM borrowers b
                INNER JOIN loan_applications la USING (borrower_id)
                INNER JOIN underwriting_predictions up USING (application_id)
                WHERE b.national_id = %s
                ORDER BY up.created_at DESC;
                """,
                (national_id,)
            )
            return cur.fetchall()                        