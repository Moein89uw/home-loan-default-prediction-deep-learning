from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from home_loan_default_prediction.data import build_preprocessor, load_loan_data, prepare_model_data
from home_loan_default_prediction.evaluation import evaluate_probabilities


def test_sample_data_loads():
    df = load_loan_data(Path("data/sample/loan_data_sample.csv"))
    assert "TARGET" in df.columns
    assert len(df) > 0


def test_preprocessing_pipeline_runs():
    df = load_loan_data(Path("data/sample/loan_data_sample.csv")).head(300)
    X, y, dropped = prepare_model_data(df, missing_threshold=0.60)
    preprocessor = build_preprocessor(X)
    Xt = preprocessor.fit_transform(X)
    assert Xt.shape[0] == len(df)
    assert Xt.shape[1] > 0
    assert set(y.unique()).issubset({0, 1})


def test_evaluation_metrics_shape():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.7, 0.9]
    metrics = evaluate_probabilities(y_true, y_prob, threshold=0.5)
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
