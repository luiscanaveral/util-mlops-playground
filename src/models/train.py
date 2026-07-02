#!/usr/bin/env python3
"""
Model Training Module (with MLflow tracking)
=============================================
Trains a Random Forest classifier, logs metrics & artifacts to MLflow,
optionally performs hyper-parameter search, and persists the model.

Usage:
    python src/models/train.py \
        --train data/processed/processed_iris.csv \
        --model models/model.pkl \
        --params configs/params.yaml \
        --test-out data/processed/test_iris.csv
"""

import argparse
import os

import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.metrics import accuracy_score, f1_score


def main(train_path: str, model_path: str, params_path: str, test_out: str) -> None:
    """Train a Random Forest classifier with optional hyper-parameter search."""

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if test_out:
        os.makedirs(os.path.dirname(test_out), exist_ok=True)

    with open(params_path) as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get("train", {})
    hp_cfg = cfg.get("hyperparam_search", {})
    hp_enabled = hp_cfg.get("enabled", False)

    df = pd.read_csv(train_path)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Split: train / validation / test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.15,
        random_state=train_cfg.get("random_state", 42),
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=train_cfg.get("test_size", 0.2),
        random_state=train_cfg.get("random_state", 42),
        stratify=y_temp,
    )

    if test_out:
        test_df = X_test.copy()
        test_df["target"] = y_test
        test_df.to_csv(test_out, index=False)
        print(f"Test set saved -> {test_out}")

    # ------------------------------------------------------------------
    # MLflow experiment
    # ------------------------------------------------------------------
    mlflow.set_experiment("iris_classification")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"\n{'='*60}")
        print(f"MLflow Run ID: {run_id}")
        print(f"{'='*60}\n")

        best_val_acc = -1.0
        best_params = None
        final_model = None

        if hp_enabled:
            grid = hp_cfg.get("grid", {})
            param_grid = {k: [(None if vv is None else vv) for vv in v_list]
                          for k, v_list in grid.items()}

            if param_grid:
                print(f"Hyper-parameter search grid: {param_grid}")
                for candidate in ParameterGrid(param_grid):
                    rf = RandomForestClassifier(
                        random_state=train_cfg.get("random_state", 42),
                        **candidate,
                    )
                    rf.fit(X_train, y_train)
                    val_pred = rf.predict(X_val)
                    val_acc = accuracy_score(y_val, val_pred)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_params = candidate
                print(f"Best params: {best_params}  (val acc: {best_val_acc:.4f})")
                X_full = pd.concat([X_train, X_val])
                y_full = pd.concat([y_train, y_val])
                final_rf = RandomForestClassifier(
                    random_state=train_cfg.get("random_state", 42),
                    **(best_params or {}))
                final_rf.fit(X_full, y_full)
                final_model = final_rf
                if best_params:
                    mlflow.log_params({f"rf__{k}": v for k, v in best_params.items()})
                mlflow.log_metric("best_val_accuracy", float(best_val_acc))
        else:
            final_rf = RandomForestClassifier(
                n_estimators=train_cfg.get("n_estimators", 100),
                max_depth=train_cfg.get("max_depth", None),
                random_state=train_cfg.get("random_state", 42))
            final_rf.fit(X_train, y_train)
            final_model = final_rf
            val_pred = final_rf.predict(X_val)
            best_val_acc = accuracy_score(y_val, val_pred)
            mlflow.log_param("n_estimators", train_cfg.get("n_estimators", 100))
            mlflow.log_param("max_depth", str(train_cfg.get("max_depth", "None")))

        mlflow.log_metric("validation_accuracy", float(best_val_acc))
        val_f1 = f1_score(y_val, final_model.predict(X_val), average="weighted")
        mlflow.log_metric("validation_f1_weighted", float(val_f1))
        mlflow.log_param("n_train_samples", len(X_train))
        mlflow.log_param("n_val_samples", len(X_val))
        mlflow.log_param("n_test_samples", len(X_test))
        mlflow.log_param("n_features", X.shape[1])

        import joblib
        model_dict = {"model": final_model, "feature_names": list(X.columns), "run_id": run_id}
        joblib.dump(model_dict, model_path)
        mlflow.log_artifact(model_path)
        print(f"Model saved -> {model_path}")

        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="iris_model",
            registered_model_name="IrisRandomForest")
        print("Model registered in MLflow Model Registry as 'IrisRandomForest'")

    print(f"\\nTraining complete!  Validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Random Forest classifier")
    parser.add_argument("--train", required=True, help="Path to processed training CSV")
    parser.add_argument("--model", required=True, help="Path to save trained model (.pkl)")
    parser.add_argument("--params", required=True, help="YAML config with hyper-parameters")
    parser.add_argument("--test-out", default=None, help="Optional path to save test set CSV")
    args = parser.parse_args()
    main(args.train, args.model, args.params, args.test_out)
