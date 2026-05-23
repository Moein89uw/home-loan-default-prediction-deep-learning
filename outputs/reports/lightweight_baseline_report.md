# Lightweight Baseline Report

This report uses a class-weighted SGD logistic baseline. The main project model is the Keras neural network in `scripts/train_keras_model.py`; this lightweight baseline is included for smoke testing and reproducibility in environments where TensorFlow is unavailable.

- Rows used: 6,000
- Columns after preprocessing setup: 97
- High-missing columns dropped: 23
- ROC AUC at threshold 0.50 evaluation: 0.6681
- Sensitivity at threshold 0.50: 0.4124
- Specificity at threshold 0.50: 0.7806
- Youden threshold: 0.0486
- Sensitivity at Youden threshold: 0.6392
- Specificity at Youden threshold: 0.6383

Do not treat this sample-data result as a production model result. For meaningful evaluation, run the Keras script on the full dataset.
