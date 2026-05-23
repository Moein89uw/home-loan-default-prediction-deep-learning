from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from home_loan_default_prediction.data import build_preprocessor, load_loan_data, prepare_model_data
from home_loan_default_prediction.evaluation import evaluate_probabilities, save_json, youden_threshold
from home_loan_default_prediction.plotting import plot_roc_curve, plot_target_distribution


def parse_args():
    parser = argparse.ArgumentParser(description="Train a lightweight baseline model.")
    parser.add_argument("--data", default="data/sample/loan_data_sample.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--missing-threshold", type=float, default=0.60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    (output_dir / "reports").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)

    df = load_loan_data(args.data)
    X, y, dropped_columns = prepare_model_data(df, missing_threshold=args.missing_threshold)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("classifier", SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, class_weight="balanced", random_state=42)),
    ])
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    default_metrics = evaluate_probabilities(y_test, y_prob, threshold=0.50)
    best_threshold = youden_threshold(y_test, y_prob)
    optimized_metrics = evaluate_probabilities(y_test, y_prob, threshold=best_threshold)

    metrics = {
        "model": "class-weighted SGD logistic baseline",
        "rows": int(len(df)),
        "dropped_high_missing_columns": dropped_columns,
        "default_threshold": default_metrics,
        "youden_threshold": optimized_metrics,
    }

    save_json(metrics, output_dir / "reports" / "lightweight_baseline_metrics.json")
    pd.DataFrame([default_metrics, optimized_metrics]).to_csv(
        output_dir / "tables" / "lightweight_baseline_metrics.csv", index=False
    )
    joblib.dump(model, output_dir / "models" / "lightweight_baseline.joblib")
    plot_roc_curve(y_test, y_prob, output_dir / "figures" / "lightweight_baseline_roc_curve.png")
    plot_target_distribution(y.value_counts(), output_dir / "figures" / "baseline_target_distribution.png")

    report = f"""# Lightweight Baseline Report

This report uses a class-weighted SGD logistic baseline. The main project model is the Keras neural network in `scripts/train_keras_model.py`; this lightweight baseline is included for smoke testing and reproducibility in environments where TensorFlow is unavailable.

- Rows used: {len(df):,}
- Columns after preprocessing setup: {X.shape[1]:,}
- High-missing columns dropped: {len(dropped_columns):,}
- ROC AUC at threshold 0.50 evaluation: {default_metrics['roc_auc']:.4f}
- Sensitivity at threshold 0.50: {default_metrics['sensitivity']:.4f}
- Specificity at threshold 0.50: {default_metrics['specificity']:.4f}
- Youden threshold: {best_threshold:.4f}
- Sensitivity at Youden threshold: {optimized_metrics['sensitivity']:.4f}
- Specificity at Youden threshold: {optimized_metrics['specificity']:.4f}

Do not treat this sample-data result as a production model result. For meaningful evaluation, run the Keras script on the full dataset.
"""
    (output_dir / "reports" / "lightweight_baseline_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
