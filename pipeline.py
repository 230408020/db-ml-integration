"""Database + ML integration: PostgreSQL <-> scikit-learn (two-way data flow)."""
import os, time, json
import psycopg2
from psycopg2.extras import execute_values
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

DSN = os.getenv("DATABASE_URL", "host=localhost port=5432 dbname=mldb user=postgres")
conn = psycopg2.connect(DSN)
cur = conn.cursor()
out = {}

# 1) Create schema and load the dataset into PostgreSQL
cur.execute(open(os.path.join(os.path.dirname(__file__), "schema.sql")).read())
data = load_breast_cancer()  # same data as Kaggle "Breast Cancer Wisconsin (Diagnostic)"
rows = [(list(map(float, x)), float(x[0]), float(x[1]), int(y)) for x, y in zip(data.data, data.target)]
execute_values(cur, "INSERT INTO patients (features, mean_radius, mean_texture, diagnosis) VALUES %s", rows)
conn.commit()

# 2) Retrieve data for the model directly with SQL (no CSV)
t0 = time.perf_counter()
cur.execute("SELECT patient_id, features, diagnosis FROM patients ORDER BY patient_id;")
records = cur.fetchall()
out["query_ms"] = round((time.perf_counter() - t0) * 1000, 2)
ids = np.array([r[0] for r in records])
X = np.array([r[1] for r in records]); y = np.array([r[2] for r in records])
out["rows"] = len(records)

# 3) Preprocessing: drop rows with missing values, stratified split, z-score normalization
mask = ~np.isnan(X).any(axis=1); X, y, ids = X[mask], y[mask], ids[mask]
X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(X, y, ids, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

# 4-5) Train and test two algorithms
models = {"LogisticRegression": LogisticRegression(max_iter=1000),
          "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42)}
out["models"] = {}
for name, m in models.items():
    m.fit(X_tr_s, y_tr)
    p = m.predict(X_te_s); prob = m.predict_proba(X_te_s)[:, 1]
    met = dict(accuracy=accuracy_score(y_te, p), precision=precision_score(y_te, p),
               recall=recall_score(y_te, p), f1=f1_score(y_te, p))
    met["confusion"] = confusion_matrix(y_te, p).tolist()
    out["models"][name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items()}

    # 6) Write results back into PostgreSQL
    cur.execute("""INSERT INTO model_runs (algorithm, accuracy, precision_, recall, f1, train_size, test_size)
                   VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING run_id""",
                (name, met["accuracy"], met["precision"], met["recall"], met["f1"], len(y_tr), len(y_te)))
    run_id = cur.fetchone()[0]
    execute_values(cur, "INSERT INTO predictions (patient_id, run_id, predicted, probability, is_correct) VALUES %s",
                   [(int(i), run_id, int(a), float(b), bool(a == t)) for i, a, b, t in zip(id_te, p, prob, y_te)])
conn.commit()

# Data-structure comparison: array column vs JSONB document
cur.execute("ALTER TABLE patients ADD COLUMN IF NOT EXISTS doc JSONB;")
cur.execute("UPDATE patients SET doc = to_jsonb(features);"); conn.commit()
def timed(sql, n=20):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); cur.execute(sql); cur.fetchall(); ts.append(time.perf_counter() - t)
    return round(np.median(ts) * 1000, 2)
out["array_ms"] = timed("SELECT features FROM patients")
out["jsonb_ms"] = timed("SELECT doc FROM patients")

# Display outputs read back from the database
cur.execute("""SELECT r.algorithm, count(*) total, sum(p.is_correct::int) correct
               FROM predictions p JOIN model_runs r USING(run_id) GROUP BY r.algorithm ORDER BY 1""")
out["db_summary"] = cur.fetchall()
cur.execute("""SELECT p.patient_id, p.predicted, p.probability, pt.diagnosis FROM predictions p
               JOIN patients pt USING(patient_id) WHERE p.run_id = 2 ORDER BY p.patient_id LIMIT 5""")
out["sample"] = [(a, b, float(c), d) for a, b, c, d in cur.fetchall()]
print(json.dumps(out, indent=2, default=str))
json.dump(out, open("results.json", "w"), indent=2, default=str)
