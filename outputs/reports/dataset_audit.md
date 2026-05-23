# Dataset Audit Summary

This audit was generated from the uploaded `loan_data.csv` file before packaging the GitHub-ready repository.

## Dataset size

- Rows: 307,511
- Columns: 122
- Object/categorical columns: 16
- Numeric columns: 106
- Duplicate full rows: 0
- Duplicate `SK_ID_CURR` values: 0

## Target distribution

The project is a binary classification problem. In the notebook and standard Home Credit convention, `TARGET=1` is treated as default/payment difficulty and `TARGET=0` is treated as non-default.

| TARGET | Count | Percent |
|---:|---:|---:|
| 0 | 282,686 | 91.93% |
| 1 | 24,825 | 8.07% |

The data is highly imbalanced, with the default class representing only about 8.07% of applications. Accuracy alone is therefore not a sufficient metric. The repository reports sensitivity/recall for `TARGET=1` and ROC AUC.

## Missing-value pattern

Several housing-related columns have more than 60% missing values. The default preprocessing pipeline drops columns above a configurable missingness threshold and imputes the remaining numeric and categorical columns.

Top missing columns:

|                          |   missing_fraction |   missing_percent |
|:-------------------------|-------------------:|------------------:|
| COMMONAREA_AVG           |           0.698723 |             69.87 |
| COMMONAREA_MODE          |           0.698723 |             69.87 |
| COMMONAREA_MEDI          |           0.698723 |             69.87 |
| NONLIVINGAPARTMENTS_MEDI |           0.69433  |             69.43 |
| NONLIVINGAPARTMENTS_MODE |           0.69433  |             69.43 |
| NONLIVINGAPARTMENTS_AVG  |           0.69433  |             69.43 |
| FONDKAPREMONT_MODE       |           0.683862 |             68.39 |
| LIVINGAPARTMENTS_AVG     |           0.68355  |             68.35 |
| LIVINGAPARTMENTS_MEDI    |           0.68355  |             68.35 |
| LIVINGAPARTMENTS_MODE    |           0.68355  |             68.35 |
| FLOORSMIN_MODE           |           0.678486 |             67.85 |
| FLOORSMIN_AVG            |           0.678486 |             67.85 |
| FLOORSMIN_MEDI           |           0.678486 |             67.85 |
| YEARS_BUILD_AVG          |           0.664978 |             66.5  |
| YEARS_BUILD_MODE         |           0.664978 |             66.5  |

## GitHub packaging decision

The full `loan_data.csv` file is about 159 MB, which exceeds GitHub's standard 100 MB per-file limit. The repository therefore excludes the full raw dataset and includes only a small stratified sample for smoke testing and demonstration. To train the full model locally, place the full file at `data/raw/loan_data.csv`.
