# Home Loan Default Prediction with Deep Learning

This repository contains a cleaned and reproducible version of a home-loan default prediction project. The objective is to build a model that predicts whether an applicant is likely to default or experience repayment difficulty using historical loan-application data.

The project focuses on the workflow required in the original assignment:

- Load and inspect the loan dataset.
- Check null values and missing-value patterns.
- Measure the default/non-default class imbalance for the `TARGET` column.
- Handle imbalance using class weighting.
- Encode categorical variables and scale numerical variables.
- Train a Keras neural network for binary classification.
- Evaluate the model using sensitivity/recall and ROC AUC.

## Important data note

The full `loan_data.csv` file is not included in this repository because it is approximately 159 MB, which is larger than GitHub's normal 100 MB per-file limit. It may also have redistribution restrictions depending on the original source.

To run the full project locally, place the full dataset here:

```text
home-loan-default-prediction-deep-learning/
  data/
    raw/
      loan_data.csv
```

A small stratified sample is included at:

```text
data/sample/loan_data_sample.csv
```

That sample is intended only for testing the pipeline structure. It is not large enough for meaningful model performance claims.

## Repository structure

```text
home-loan-default-prediction-deep-learning/
  data/
    raw/                 # place the full loan_data.csv here locally
    sample/              # small sample used for smoke tests
  docs/
    data_dictionary.csv
    archive/             # original notebook and project brief
  notebooks/
    home_loan_default_prediction.ipynb
  outputs/
    figures/
    reports/
    tables/
    models/
  scripts/
    run_data_audit.py
    train_keras_model.py
    train_lightweight_baseline.py
  src/home_loan_default_prediction/
  tests/
```

## Setup

Python 3.10 to 3.12 is recommended for TensorFlow compatibility.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The editable install step makes the `home_loan_default_prediction` package importable, which is required by the tests and the scripts.

## Run the dataset audit

Using the included sample:

```bash
python scripts/run_data_audit.py --data data/sample/loan_data_sample.csv
```

Using the full dataset after placing it in `data/raw/loan_data.csv`:

```bash
python scripts/run_data_audit.py --data data/raw/loan_data.csv
```

## Train the Keras model

Using the included sample for a quick pipeline check:

```bash
python scripts/train_keras_model.py --data data/sample/loan_data_sample.csv --epochs 3
```

Using the full dataset:

```bash
python scripts/train_keras_model.py --data data/raw/loan_data.csv --epochs 50
```

The script saves metrics, plots, the fitted preprocessor, and the trained Keras model under `outputs/`.

## Lightweight baseline

TensorFlow is required for the main model. A lightweight scikit-learn SGD logistic baseline is also included so the preprocessing and evaluation workflow can be smoke-tested quickly:

```bash
python scripts/train_lightweight_baseline.py --data data/sample/loan_data_sample.csv
```

This baseline is not the main project model. It is included to make the repository easier to validate in environments where TensorFlow is unavailable.

## Target interpretation

This repository treats:

- `TARGET = 0` as non-default/no repayment difficulty.
- `TARGET = 1` as default/payment difficulty.

The uploaded notebook follows this convention. The data dictionary wording should be reviewed before any formal use, because some versions of this dataset describe the target in ways that can be misread.

## Metrics

Because the dataset is highly imbalanced, accuracy can be misleading. The main metrics reported are:

- Sensitivity/recall for the default class (`TARGET=1`).
- Specificity.
- ROC AUC.
- Confusion matrix.

## Ethical and practical caution

This is a learning project, not a production lending system. A real credit-risk model would require careful fairness review, threshold calibration, explainability, data-governance checks, and validation on truly out-of-time data.

## License

This repository uses the MIT License for code. Dataset redistribution depends on the original data source and should be confirmed before making the full data public.
