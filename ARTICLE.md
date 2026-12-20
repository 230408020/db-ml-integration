# Database and Machine Learning Integration: Breast Cancer Classification with PostgreSQL and scikit-learn

*Yiğit Özdemir · 230408020 · Advanced Database Systems project, Biruni University*

Databases are not only for storage. In this project I built a small decision-support application where a PostgreSQL database and a machine learning model work together with a two-way data flow: the model reads its training data directly from the database with SQL, and its predictions are written back into the database.

Code: https://github.com/230408020/db-ml-integration

## The problem

The task is to predict whether a breast tumour is malignant or benign from 30 cell-nucleus measurements, using the Breast Cancer Wisconsin (Diagnostic) dataset (569 records, also available on Kaggle). The technical question is: how can a model be integrated with a database so that data is pulled with queries and the outputs are stored back for later use, without any CSV files in between?

## Why PostgreSQL

PostgreSQL is an open-source, ACID-compliant relational database with strong typing, foreign keys, native arrays and JSONB. This lets one system hold both relational data and document-style data, which was useful for comparing the two structures in this project.

## System architecture

The system runs on a single machine. PostgreSQL 16 runs in a Docker container and a Python application connects to it with the psycopg2 driver over TCP port 5432. The flow is: load the dataset into the `patients` table → select the features with SQL → preprocess, train and test the models → insert the metrics into `model_runs` and every prediction into `predictions` → read the results back with JOIN queries.

## Database design

- **patients**: patient_id (SERIAL primary key), features (DOUBLE PRECISION array of 30 values), mean_radius, mean_texture, diagnosis (SMALLINT with a CHECK constraint for 0/1).
- **model_runs**: one row per training run with the algorithm name, accuracy, precision, recall, F1, and train/test sizes.
- **predictions**: patient_id and run_id as foreign keys, the predicted class, its probability, and whether it was correct.

B-tree indexes on run_id and patient_id speed up the result queries. The design is in third normal form, and a patient can be predicted by several model versions, which gives simple model versioning.

## Retrieving data and preprocessing

The model gets its data with a single query:

```sql
SELECT patient_id, features, diagnosis FROM patients ORDER BY patient_id;
```

Rows with missing values are removed (none were found), the data is split 80/20 with stratification (455 training, 114 test samples), and the features are normalized with StandardScaler fitted only on the training set to avoid data leakage.

## Models and results

I trained Logistic Regression and Random Forest (200 trees) with scikit-learn.

- **Logistic Regression**: accuracy 0.9825, precision 0.9861, recall 0.9861, F1 0.9861 (2 errors out of 114)
- **Random Forest**: accuracy 0.9561, precision 0.9589, recall 0.9722, F1 0.9655 (5 errors out of 114)

After normalization the data is almost linearly separable, which explains why the simpler linear model did better. All 228 predictions are stored in PostgreSQL and can be checked with:

```sql
SELECT r.algorithm, count(*), sum(p.is_correct::int)
FROM predictions p JOIN model_runs r USING (run_id) GROUP BY r.algorithm;
```

## Array column vs JSONB document

I also stored the same feature vectors as a JSONB document and compared read times. Reading the array column took about 2.8 ms and the JSONB column about 2.3 ms (median of 20 runs). At this size the difference does not matter and the model accuracy is the same, because the numbers are identical. The array column gives type safety, while JSONB is more flexible when records have different fields, as in a MongoDB-style design.

## Conclusion

The project shows a complete two-way integration between a database and a machine learning model. Its strengths are a reproducible Docker setup, model versioning and referential integrity. Its weaknesses are the small dataset, the single machine, and batch-only processing. Next steps would be a REST API with a web dashboard, cross-validation, and scheduled retraining. PostgreSQL can scale to millions of rows with partitioning and read replicas, but real medical use would also need clinical validation and data-privacy controls. It is a decision-support prototype, not a diagnosis tool.

## References

1. PostgreSQL Global Development Group, *PostgreSQL 16 Documentation*.
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.
3. W. N. Street, W. H. Wolberg, O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," Proc. SPIE 1905, 1993.
4. UCI Machine Learning, *Breast Cancer Wisconsin (Diagnostic) Data Set*, Kaggle.
5. L. Breiman, "Random Forests," Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
