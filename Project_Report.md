# Predictive Analytics Using Historical Data

## Objective
Build a regression model using historical daily sales, evaluate prediction quality, and forecast the next 30 days.

## Dataset
The demonstration dataset has 1094 daily records from 2024-01-01 through <bound method Timestamp.date of Timestamp('2026-12-29 00:00:00')>. It contains Date and Sales columns. **All sales values are synthetic and generated for this learning project.**

## Data preparation
Missing/invalid values and duplicate dates are removed; dates are sorted. Calendar features, one-day and seven-day lag features, and a seven-day rolling mean are created. Rows without complete lag history are removed.

## Model
A Random Forest Regressor with 250 trees is trained using a chronological 80/20 train-test split. The observations are not shuffled, preserving time order.

## Evaluation
- MAE: 82.71
- RMSE: 105.76
- R-squared: 0.353

MAE and RMSE are in Sales units; lower values indicate smaller errors. R-squared measures explained test-set variation and may be negative.

## Forecast
The model forecasts the 30 days after 29 December 2026. Predictions are recursive: each predicted value is used to construct later lag features, so uncertainty may accumulate.

## Files
- `historical_sales.csv` — input dataset
- `create_dataset.py` — recreate the synthetic dataset
- `train_model.py` — clean, train, evaluate, plot, and forecast
- `test_predictions.csv` — actual and predicted test values
- `next_30_days_forecast.csv` — 30-day forecast
- `model_evaluation.csv` — model metrics
- `actual_vs_predicted.png` — test-period chart
- `next_30_days_forecast.png` — forecast chart

## Conclusion and limitations
The workflow covers data cleaning, feature engineering, regression, evaluation, forecasting, and visualization. Since the data is synthetic, metrics and forecasts are demonstrations only, not evidence of actual business performance. Replace the sample CSV with genuine historical data before making business decisions.
