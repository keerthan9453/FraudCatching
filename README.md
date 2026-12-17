# EECS 4486 Project: Machine Learning for Fraud Detection (PaySim)

One script, `fraud_pipeline.py`, runs every step of the project and writes all tables, plots and raw outputs.

## Run
```
pip install -r requirements.txt
python fraud_pipeline.py --data <paysim.csv> --nrows 1048575 --out outputs_v3
```
`--nrows 1048575` takes the course version (first 1,048,575 rows, 1,142 fraud) from the full Kaggle file. Omit it if your CSV is already the course version. Random seed is fixed (42), so results are reproducible.

## Outputs (`outputs_v3/`)
| File | What it is |
|---|---|
| `eda/` | EDA summary JSON, fraud by type, balance patterns, EDA plots |
| `split_sizes.csv` | Train/val/test sizes and class counts (report table 1) |
| `class_distribution.csv` | Training class counts per scenario after resampling |
| `tuning_log.csv` | Every hyperparameter setting tried, validation PR-AUC, fit time |
| `results_test.csv` | All test metrics, 2 models x 5 scenarios (original; SMOTE and undersampling at 1:1 and 7:3) x 3 thresholds (0.5, best validation F1, recall-first: highest validation precision with validation recall >= 0.851) |
| `results_table.csv` | TP, FP, FN, TN, recall, precision, F1, false alert rate per model, scenario and threshold (replaces the confusion-matrix plots) |
| `recall_target_sweep_test.csv` | Validation recall targets 0.851 / 0.90 / 0.95 and their test results |
| `raw_predictions/` | Per model/scenario: test labels, probabilities, predicted labels at 0.5 and at the tuned threshold (required raw output) |
| `models_info/` | Chosen hyperparameters, threshold, LR coefficients / RF importances |
| `plots/` | Results tables (one image per threshold rule), ROC curves, PR curves, metric comparison, feature importance |
