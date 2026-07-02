#!/usr/bin/env python3
"""
Evidently AI Model Monitoring
==============================
Generates monitoring reports for data quality, data drift, and target drift
using the Evidently AI library.

Usage:
    python monitoring/evidently_monitor.py \
        --reference data/processed/processed_iris.csv \
        --current data/processed/test_iris.csv \
        --output reports/metrics/drift_report.html
"""

import argparse
import os

import pandas as pd
from evidently.report import Report
from evidently.metric_preset import (
    DataDriftPreset,
    DataQualityPreset,
    TargetDriftPreset,
)


def generate_monitoring_report(
    reference_path: str,
    current_path: str,
    output_path: str,
) -> None:
    """
    Generate an Evidently AI monitoring report comparing reference and current data.

    This report includes:
    - Data Quality: Missing values, distribution, types
    - Data Drift: Feature drift detection (PSI, Jensen-Shannon, etc.)
    - Target Drift: Drift in the target variable

    Args:
        reference_path: Path to reference (training) data CSV
        current_path: Path to current (production) data CSV
        output_path: Path to save the HTML report
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load data
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    print(f"Reference data: {reference.shape}")
    print(f"Current data:   {current.shape}")

    # Build reports using Evidently presets
    report = Report(metrics=[
        DataQualityPreset(),
        DataDriftPreset(),
        TargetDriftPreset(),
    ])

    # Run the report
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=None,  # auto-detect column types
    )

    # Save as HTML
    report.save_html(output_path)
    print(f"Evidently monitoring report saved -> {output_path}")

    # Also save JSON version
    json_path = output_path.replace(".html", ".json")
    report_json = report.as_dict()
    import json as json_lib
    with open(json_path, "w") as jf:
        json_lib.dump(report_json, jf, indent=2)
    print(f"Evidently monitoring report (JSON) saved -> {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Evidently AI monitoring report"
    )
    parser.add_argument(
        "--reference",
        default="data/processed/processed_iris.csv",
        help="Path to reference (training) data CSV",
    )
    parser.add_argument(
        "--current",
        default="data/processed/test_iris.csv",
        help="Path to current (production) data CSV",
    )
    parser.add_argument(
        "--output",
        default="reports/metrics/drift_report.html",
        help="Path to save the HTML report",
    )
    args = parser.parse_args()

    generate_monitoring_report(args.reference, args.current, args.output)
