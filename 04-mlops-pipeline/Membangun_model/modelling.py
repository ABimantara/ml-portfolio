"""
modelling.py
Training model Titanic tanpa hyperparameter tuning menggunakan MLflow autolog.
Jalankan: python modelling.py
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. LOAD DATA
# ============================================================
print("="*50)
print("  MODELLING - TITANIC DATASET")
print("="*50)

train_df = pd.read_csv('titanic_preprocessing_train.csv')
test_df  = pd.read_csv('titanic_preprocessing_test.csv')

feature_cols = [c for c in train_df.columns if c != 'Survived']
X_train = train_df[feature_cols]
y_train = train_df['Survived']
X_test  = test_df[feature_cols]
y_test  = test_df['Survived']

print(f"[1/3] Data loaded. Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================================
# 2. SETUP MLFLOW
# ============================================================
mlflow.set_experiment("Titanic_Classification")

# ============================================================
# 3. TRAINING DENGAN AUTOLOG
# ============================================================
print("[2/3] Training model...")

mlflow.sklearn.autolog()

with mlflow.start_run(run_name="RandomForest_baseline"):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mlflow.log_param("dataset", "titanic")
    mlflow.log_param("test_size", 0.2)
    mlflow.log_metric("test_accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("test_f1_score", f1_score(y_test, y_pred, average='weighted'))

    print("[3/3] Training selesai!")
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1 Score : {f1_score(y_test, y_pred, average='weighted'):.4f}")

print("\n✅ Modelling selesai! Jalankan: mlflow ui --port 5001")
