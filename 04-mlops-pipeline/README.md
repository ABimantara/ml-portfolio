# SMSML — MLOps Pipeline for Model Training & Monitoring

MLOps submission (SMSML) covering experiment tracking with MLflow, a CI workflow for automated
training, and a monitoring/logging stack with Prometheus and Grafana. Built on the Titanic
dataset.

Features used: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked` — target: `Survived`.

> Note: This submission references two companion repositories with the full experiment-tracking
> and CI code:
> - Experiment tracking: https://github.com/ABimantara/Eksperimen_SML_BayuBimantara
> - CI workflow: https://github.com/ABimantara/Workflow_CI

## Contents

### `Membangun_model/` — Model building & experiment tracking
- `modelling.py` / `modelling_tuning.py` — training and hyperparameter tuning scripts (logged to
  MLflow)
- `titanic_preprocessing_train.csv` / `titanic_preprocessing_test.csv` — preprocessed Titanic
  data
- `mlruns/` — local MLflow tracking artifacts (runs, metrics, models)
- `confusion_matrix.png`, `feature_importance.png` — evaluation plots
- `screenshoot_artifak.jpg`, `screenshoot_dashboard.jpg` — proof-of-work screenshots for the
  submission
- `requirements.txt` — Python dependencies

### `Monitoring dan Logging/` — Serving, monitoring & alerting
- `7.inference.py` — model serving / inference script
- `3.prometheus_exporter.py` — custom Prometheus metrics exporter
- `2.prometheus.yml` — Prometheus scrape configuration
- `1.bukti_serving.png`, `4.bukti monitoring Prometheus/`, `5.bukti monitoring Grafana/`,
  `6.bukti alerting Grafana/` — proof-of-work screenshots for serving, monitoring, and alerting

## How to run
1. `pip install -r Membangun_model/requirements.txt`
2. Run `Membangun_model/modelling.py` (or `modelling_tuning.py`) to train and log a run to
   MLflow — view results with `mlflow ui`
3. Start the inference service with `Monitoring dan Logging/7.inference.py`, then point
   Prometheus at it using `2.prometheus.yml` and run `3.prometheus_exporter.py` to expose
   metrics for Grafana dashboards
