"""
=================================================
MODELLING TUNING WITH DAGSHUB + MLFLOW
Customer Churn Prediction

Author : Muhamad Fadli Sirojudin
=================================================
"""

import pandas as pd
import mlflow
import mlflow.sklearn
import dagshub

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =================================================
# DagsHub Configuration
# =================================================

dagshub.init(
    repo_owner="mf-sirojudin",
    repo_name="telco-churn-mlflow",
    mlflow=True
)

# =================================================
# Load Dataset
# =================================================

BASE_DIR = Path(__file__).resolve().parent

dataset_path = (
    BASE_DIR
    / "dataset_preprocessing"
    / "telco_churn_processed.csv"
)

df = pd.read_csv(dataset_path)

print("Dataset Shape:", df.shape)

# =================================================
# Split Feature dan Target
# =================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =================================================
# MLflow Experiment
# =================================================

mlflow.set_experiment(
    "Telco_Customer_Churn_DagsHub"
)

# =================================================
# Hyperparameter Grid
# =================================================

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5]
}

# =================================================
# Training + Tuning
# =================================================

with mlflow.start_run(
    run_name="RandomForest_Tuning_DagsHub"
):

    rf = RandomForestClassifier(
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(
        X_train,
        y_train
    )

    best_model = grid_search.best_estimator_

    # =============================================
    # Prediction
    # =============================================

    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred
    )

    recall = recall_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred
    )

    # =============================================
    # Manual Logging Parameter
    # =============================================

    mlflow.log_param(
        "best_n_estimators",
        best_model.n_estimators
    )

    mlflow.log_param(
        "best_max_depth",
        best_model.max_depth
    )

    mlflow.log_param(
        "best_min_samples_split",
        best_model.min_samples_split
    )

    # =============================================
    # Manual Logging Metrics
    # =============================================

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision",
        precision
    )

    mlflow.log_metric(
        "recall",
        recall
    )

    mlflow.log_metric(
        "f1_score",
        f1
    )

    # =============================================
    # Save Model
    # =============================================

    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="best_model"
    )

    # =============================================
    # Confusion Matrix Artifact
    # =============================================

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d"
    )

    plt.title(
        "Confusion Matrix"
    )

    plt.xlabel(
        "Predicted"
    )

    plt.ylabel(
        "Actual"
    )

    plt.tight_layout()

    plt.savefig(
        "confusion_matrix.png"
    )

    plt.close()

    mlflow.log_artifact(
        "confusion_matrix.png"
    )

    # =============================================
    # Classification Report Artifact
    # =============================================

    report = classification_report(
        y_test,
        y_pred
    )

    with open(
        "classification_report.txt",
        "w"
    ) as f:

        f.write(report)

    mlflow.log_artifact(
        "classification_report.txt"
    )

    # =============================================
    # Feature Importance Artifact
    # =============================================

    feature_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    feature_importance.to_csv(
        "feature_importance.csv",
        index=False
    )

    mlflow.log_artifact(
        "feature_importance.csv"
    )

    # =============================================
    # Best Parameters Artifact
    # =============================================

    best_params = pd.DataFrame(
        [grid_search.best_params_]
    )

    best_params.to_csv(
        "best_parameters.csv",
        index=False
    )

    mlflow.log_artifact(
        "best_parameters.csv"
    )

    # =============================================
    # Output
    # =============================================

    print("\n===== BEST PARAMETERS =====")
    print(grid_search.best_params_)

    print("\n===== METRICS =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

print("\nTraining selesai dan berhasil dikirim ke DagsHub.")