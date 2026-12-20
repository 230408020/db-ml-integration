# Database + ML Integration (PostgreSQL + scikit-learn)

Yiğit Özdemir – 230408020 – Advanced Database Systems

Breast Cancer Wisconsin (Diagnostic) classification. The dataset is loaded into PostgreSQL, read back with SQL (no CSV), used to train Logistic Regression and Random Forest, and the predictions and metrics are written back to the `predictions` and `model_runs` tables.

## Files

- `schema.sql` – tables `patients`, `model_runs`, `predictions` with keys and indexes
- `pipeline.py` – load → SQL query → preprocess → train/test → write results back
- `docker-compose.yml` – PostgreSQL 16 container
- `results.json` – output of the last run

## How to run

```bash
docker compose up -d
pip install psycopg2-binary scikit-learn numpy
export DATABASE_URL="host=localhost dbname=mldb user=postgres password=postgres"
python pipeline.py
```

## Results (test set, 114 samples)

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 0.9825 | 0.9561 |
| Precision | 0.9861 | 0.9589 |
| Recall | 0.9861 | 0.9722 |
| F1 | 0.9861 | 0.9655 |

Show the stored results:

```sql
SELECT r.algorithm, count(*) AS total, sum(p.is_correct::int) AS correct
FROM predictions p JOIN model_runs r USING (run_id) GROUP BY r.algorithm;
```
