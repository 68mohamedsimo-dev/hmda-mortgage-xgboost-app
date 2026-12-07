CREATE TABLE if not exists borrowers(
borrower_id int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
national_id VARCHAR(30) NOT NULL UNIQUE,
full_name TEXT NOT NULL,
created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS loan_applications(
application_id int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
borrower_id INT NOT NULL REFERENCES borrowers(borrower_id) ,
debt_to_income_ratio VARCHAR(50),
loan_to_value_ratio VARCHAR(50),
property_value VARCHAR(50),
total_units VARCHAR(50),
loan_term VARCHAR(50),
loan_type SMALLINT NOT NULL,
loan_purpose SMALLINT NOT NULL,
lien_status SMALLINT NOT NULL,
occupancy_type SMALLINT NOT NULL,
construction_method SMALLINT NOT NULL,
loan_amount DOUBLE PRECISION NOT NULL ,
income DOUBLE PRECISION,
tract_to_msa_income_percentage DOUBLE PRECISION,
created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE TABLE IF NOT EXISTS underwriting_predictions(
prediction_id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
application_id INT NOT NULL UNIQUE REFERENCES loan_applications(application_id),
approval_probability DOUBLE PRECISION NOT NULL,
decision VARCHAR(20) NOT NULL,
base_value DOUBLE PRECISION NOT NULL,
shap_values JSONB NOT NULL,
created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


