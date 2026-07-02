#!/usr/bin/env python3
"""
Data Ingestion Script
======================
Generates the Iris dataset and saves it as raw CSV in `data/raw/`.

Usage:
    python scripts/ingest_data.py
"""

import os
import pandas as pd
from sklearn.datasets import load_iris


def main():
    os.makedirs("data/raw", exist_ok=True)

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target

    output_path = "data/raw/iris.csv"
    df.to_csv(output_path, index=False)
    print(f"Iris dataset saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Target distribution:\n{df['target'].value_counts()}")


if __name__ == "__main__":
    main()
