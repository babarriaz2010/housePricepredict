# House Price Prediction

A supervised machine learning project that predicts residential property sale prices from structured housing data. Multiple regression models are compared using five-fold cross-validation.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

## Setup and run

Use Python 3.10 or newer. Run these commands from this project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn matplotlib seaborn
.\.venv\Scripts\python.exe main.py
```

## ML workflow

1. Load housing training and test datasets.
2. Transform the target using the natural logarithm of `SalePrice`.
3. Impute missing numerical and categorical values.
4. Scale numerical features and one-hot encode categorical features.
5. Evaluate candidate models using shuffled five-fold cross-validation and log RMSE.
6. Retrain the lowest-error model on the full training dataset.
7. Convert predictions back to original price units and export a submission.

## Models evaluated

- Dummy baseline
- Linear regression
- Ridge regression
- Lasso regression
- Random forest regressor
- Gradient boosting regressor

## Data and output

| Path | Purpose |
| --- | --- |
| `main.py` | Preprocessing, model comparison and training |
| `csvs/train.csv` | Labeled training data |
| `csvs/test.csv` | Unlabeled inference data |
| `csvs/data_description.txt` | Dataset field descriptions |
| `csvs/sample_submission.csv` | Example submission format |
| `csvs/submission.csv` | Generated predictions (overwritten on each run) |

The script prints mean cross-validation errors and the selected model. The output CSV contains `Id` and `SalePrice`. Assertions verify that predictions have the expected number of rows and are positive, finite and non-null.

## Limitations

Cross-validation is not equivalent to an independent leaderboard or production benchmark. Hyperparameters are predefined rather than extensively tuned. No trained model artifact or inference API is currently exported. The existing exploratory plots are commented out.
