from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from home_loan_default_prediction.data import build_preprocessor, load_loan_data, prepare_model_data
from home_loan_default_prediction.evaluation import evaluate_probabilities, save_json, youden_threshold
from home_loan_default_prediction.plotting import plot_roc_curve, plot_target_distribution, plot_training_history
from home_loan_default_prediction.tensorflow_model import build_keras_model, make_early_stopping


def parse_args():
    parser = argparse.ArgumentParser(description="Train the Keras home-loan default model.")
    parser.add_argument("--data", default="data/raw/loan_data.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--missing-threshold", type=float, default=0.60)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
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
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    classes = np.unique(y_train)
    class_weight_values = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, class_weight_values)}

    model = build_keras_model(
        input_dim=X_train_processed.shape[1],
        learning_rate=args.learning_rate,
    )
    history = model.fit(
        X_train_processed,
        y_train.values,
        validation_split=0.20,
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=[make_early_stopping(patience=10)],
        verbose=1,
    )

    y_prob = model.predict(X_test_processed).ravel()
    default_metrics = evaluate_probabilities(y_test, y_prob, threshold=0.50)
    best_threshold = youden_threshold(y_test, y_prob)
    optimized_metrics = evaluate_probabilities(y_test, y_prob, threshold=best_threshold)

    metrics = {
        "model": "keras feed-forward neural network",
        "rows": int(len(df)),
        "processed_train_shape": list(X_train_processed.shape),
        "processed_test_shape": list(X_test_processed.shape),
        "class_weights": class_weights,
        "dropped_high_missing_columns": dropped_columns,
        "default_threshold": default_metrics,
        "youden_threshold": optimized_metrics,
    }

    save_json(metrics, output_dir / "reports" / "keras_model_metrics.json")
    pd.DataFrame([default_metrics, optimized_metrics]).to_csv(
        output_dir / "tables" / "keras_model_metrics.csv", index=False
    )
    joblib.dump(preprocessor, output_dir / "models" / "preprocessor.joblib")
    model.save(output_dir / "models" / "keras_home_loan_default_model.keras")

    plot_roc_curve(y_test, y_prob, output_dir / "figures" / "keras_roc_curve.png")
    plot_target_distribution(y.value_counts(), output_dir / "figures" / "keras_target_distribution.png")
    plot_training_history(history, output_dir / "figures" / "keras_training")

    report = f"""# Keras Model Report

- Rows used: {len(df):,}
- Processed training shape: {X_train_processed.shape}
- Processed test shape: {X_test_processed.shape}
- High-missing columns dropped: {len(dropped_columns):,}
- ROC AUC: {default_metrics['roc_auc']:.4f}
- Sensitivity at threshold 0.50: {default_metrics['sensitivity']:.4f}
- Specificity at threshold 0.50: {default_metrics['specificity']:.4f}
- Youden threshold: {best_threshold:.4f}
- Sensitivity at Youden threshold: {optimized_metrics['sensitivity']:.4f}
- Specificity at Youden threshold: {optimized_metrics['specificity']:.4f}
"""
    (output_dir / "reports" / "keras_model_report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
