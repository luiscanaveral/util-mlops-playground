#!/usr/bin/env python3
"""
Model Evaluation Module (with MLflow logging)
==============================================
Loads a trained model, runs inference on the test set, logs metrics & plots
to MLflow, and writes a human-readable report.

Usage:
    python src/models/evaluate.py \
        --model models/model.pkl \
        --test data/processed/test_iris.csv \
        --out reports/eval.txt
"""

import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import mlflow
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def save_figure(path: str) -> None:
    """Save current matplotlib figure to disk and close."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def main(model_path: str, test_path: str, report_path: str) -> None:
    """Evaluate the trained model and log results."""
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # 1. Load model & test data
    model_dict = joblib.load(model_path)
    model = model_dict["model"]

    df = pd.read_csv(test_path)
    X_test = df.iloc[:, :-1]
    y_test = df.iloc[:, -1]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    # 2. Compute metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    report_txt = classification_report(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # 3. Write text report
    with open(report_path, "w") as f:
        f.write(f"Model: {model_path}\n")
        f.write(f"Test set size: {len(y_test)}\n\n")
        f.write(f"Accuracy:  {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1-score:  {f1:.4f}\n\n")
        f.write(report_txt)

    # JSON report
    report_json = os.path.join(os.path.dirname(report_path), "classification_report.json")
    with open(report_json, "w") as jf:
        json.dump(report_dict, jf, indent=2)

    print(f"✓ Test Accuracy: {accuracy:.4f}")

    # 4. Generate & save plots
    # Confusion matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    cm_path = "reports/metrics/confusion_matrix.png"
    save_figure(cm_path)

    # Feature importance
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        sorted_idx = importances.argsort()
        plt.figure(figsize=(7, 5))
        plt.barh(range(len(importances)), importances[sorted_idx])
        plt.yticks(range(len(importances)),
                   [model_dict.get("feature_names", [])[i] for i in sorted_idx])
        plt.title("Feature Importance")
        fi_path = "reports/metrics/feature_importance.png"
        save_figure(fi_path)
    else:
        fi_path = None

    # 5. Log everything to MLflow
    with mlflow.start_run(run_id=model_dict.get("run_id"), nested=True):
        mlflow.log_metric("test_accuracy", float(accuracy))
        mlflow.log_metric("precision_weighted", float(precision))
        mlflow.log_metric("recall_weighted", float(recall))
        mlflow.log_metric("f1_weighted", float(f1))

        mlflow.log_artifact(report_path)
        mlflow.log_artifact(report_json)
        mlflow.log_artifact(cm_path)
        if fi_path:
            mlflow.log_artifact(fi_path)

    print("✔ Evaluation metrics & plots logged to MLflow")
    print(f"Report saved → {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--model", required=True, help="Path to model .pkl file")
    parser.add_argument("--test", required=True, help="Path to test CSV")
    parser.add_argument("--out", required=True, help="Path to output report")
    args = parser.parse_args()
    main(args.model, args.test, args.out)
