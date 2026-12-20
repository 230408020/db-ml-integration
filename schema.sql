-- Breast Cancer Wisconsin (Diagnostic) - PostgreSQL schema
DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS model_runs;
DROP TABLE IF EXISTS patients;

CREATE TABLE patients (
    patient_id   SERIAL PRIMARY KEY,
    features     DOUBLE PRECISION[] NOT NULL,   -- 30 numeric cell-nucleus measurements
    mean_radius  DOUBLE PRECISION NOT NULL,
    mean_texture DOUBLE PRECISION NOT NULL,
    diagnosis    SMALLINT NOT NULL CHECK (diagnosis IN (0,1)),  -- 0 = malignant, 1 = benign
    created_at   TIMESTAMP DEFAULT now()
);

CREATE TABLE model_runs (
    run_id      SERIAL PRIMARY KEY,
    algorithm   VARCHAR(50) NOT NULL,
    accuracy    NUMERIC(5,4),
    precision_  NUMERIC(5,4),
    recall      NUMERIC(5,4),
    f1          NUMERIC(5,4),
    train_size  INT,
    test_size   INT,
    trained_at  TIMESTAMP DEFAULT now()
);

CREATE TABLE predictions (
    prediction_id SERIAL PRIMARY KEY,
    patient_id    INT NOT NULL REFERENCES patients(patient_id),
    run_id        INT NOT NULL REFERENCES model_runs(run_id),
    predicted     SMALLINT NOT NULL,
    probability   NUMERIC(5,4),
    is_correct    BOOLEAN,
    predicted_at  TIMESTAMP DEFAULT now()
);

CREATE INDEX idx_pred_run ON predictions(run_id);
CREATE INDEX idx_pred_patient ON predictions(patient_id);
