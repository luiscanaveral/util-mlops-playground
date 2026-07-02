#!/usr/bin/env python3
"""
Data Preprocessing Module
=========================
Handles data ingestion, cleaning, encoding, and normalization.
Outputs a processed CSV and a JSON configuration file for inference.

Usage:
    python src/data/preprocess.py \
        --input data/raw/iris.csv \
        --output data/processed/processed_iris.csv \
        --config-output configs/preprocess_config.json
"""

import argparse
import json
import logging
import os

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main(input_path: str, output_path: str, config_output: str) -> None:
    """Run the full preprocessing pipeline."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load raw data
    # ------------------------------------------------------------------
    df = pd.read_csv(input_path)
    logging.info(f"Raw data loaded — shape: {df.shape}")
    logging.info(f"Columns: {list(df.columns)}")
    logging.info(f"Target distribution:\n{df.iloc[:, -1].value_counts()}")

    # ------------------------------------------------------------------
    # 2. Handle missing values
    # ------------------------------------------------------------------
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "MISSING")
        else:
            df[col] = df[col].fillna(df[col].median())

    logging.info(f"Missing values after cleaning: {df.isnull().sum().sum()}")

    # ------------------------------------------------------------------
    # 3. Separate features & target (target = last column)
    # ------------------------------------------------------------------
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()

    logging.info(f"Categorical columns: {categorical_cols}")
    logging.info(f"Numeric columns: {numeric_cols}")
    logging.info(f"Target column:  {target_col}")

    # ------------------------------------------------------------------
    # 4. Encode categorical features
    # ------------------------------------------------------------------
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le.classes_.tolist()

    # ------------------------------------------------------------------
    # 5. Encode target if categorical
    # ------------------------------------------------------------------
    target_encoder = None
    if y.dtype == "object":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        label_encoders[target_col] = target_encoder.classes_.tolist()

    # ------------------------------------------------------------------
    # 6. Normalize numeric features (optional)
    # ------------------------------------------------------------------
    scaler = None
    scaler_mean = None
    scaler_scale = None
    if numeric_cols:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        scaler_mean = scaler.mean_.tolist()
        scaler_scale = scaler.scale_.tolist()

    # ------------------------------------------------------------------
    # 7. Assemble processed dataset & save
    # ------------------------------------------------------------------
    processed_df = X.copy()
    processed_df[target_col] = y
    processed_df.to_csv(output_path, index=False)
    logging.info(f"Processed data saved → {output_path}  (shape: {processed_df.shape})")

    # ------------------------------------------------------------------
    # 8. Save preprocessing config (used at inference time)
    # ------------------------------------------------------------------
    config = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "target_col": target_col,
        "label_encoders": label_encoders,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
    }

    if config_output:
        os.makedirs(os.path.dirname(config_output), exist_ok=True)
        with open(config_output, "w") as f:
            json.dump(config, f, indent=2)
        logging.info(f"Preprocess config saved → {config_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess raw CSV data")
    parser.add_argument("--input", required=True, help="Path to raw CSV")
    parser.add_argument("--output", required=True, help="Path for processed CSV")
    parser.add_argument(
        "--config-output",
        default=None,
        help="Path for preprocessing JSON config",
    )
    args = parser.parse_args()
    main(args.input, args.output, args.config_output)
