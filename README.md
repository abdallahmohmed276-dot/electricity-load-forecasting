# Electricity Load Forecasting

Forecasting hourly electricity demand from historical load, using lag features and a `RandomForestRegressor`. The project is a single Jupyter notebook, [`electricity_load_forecasting.ipynb`](electricity_load_forecasting.ipynb), which holds the code, the outputs and the figures.

![Hourly electricity load (simulated)](images/load_series.png)

## What it does

The notebook builds an hourly load series, turns it into a supervised learning problem with lag features, trains a random forest, and forecasts the last 14 days of the series. It then compares that forecast against a naive baseline to see whether the model learned anything beyond "repeat yesterday".

## The data is simulated

There is no real grid data here. The series is generated with numpy and pandas from four parts:

- a daily sine cycle, with demand peaking in the evening,
- a weekend uplift,
- a slow upward trend,
- Gaussian noise.

The seed is fixed (`42`), so every number in the notebook reproduces on any machine. The accuracy below reflects synthetic data, not what the same model would score on real meter or grid data.

## Pipeline

1. Features: `lag_1` (previous hour), `lag_24` (same hour yesterday), `hour` and `dayofweek`.
2. Split: the last 14 days (336 hours) are held out as the test set. The model never sees them during training.
3. Model: `RandomForestRegressor(n_estimators=100, random_state=42)`.

Every feature for a given hour is taken from before that hour, so the model gets no information from the future.

## Results

| Metric | Value |
| --- | --- |
| Model MAE | 2.54 MW |
| Model RMSE | 3.27 MW |
| Naive baseline MAE (repeat yesterday) | 4.24 MW |

The model beats the naive baseline by roughly 40% on MAE.

![Actual vs predicted load, last 14 days](images/forecast.png)

`lag_24` carries about 0.93 of the feature importance: the same hour yesterday is the strongest single predictor of load. That is also the model's weakness, since it cannot anticipate a sudden change such as a holiday or a heatwave.

![Feature importance](images/feature_importance_forecast.png)

## Running it

The notebook is the deliverable and renders on GitHub with all its outputs, figures included.

It needs Python 3 with numpy, pandas, scikit-learn, matplotlib and Jupyter:

```
pip install numpy pandas scikit-learn matplotlib jupyter
jupyter notebook electricity_load_forecasting.ipynb
```

Running it again regenerates the three figures in the working directory.
