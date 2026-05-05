# Apple Stock Log Return Prediction using RNN & LSTM

This project implements a **Recurrent Neural Network (RNN)** using **Long Short-Term Memory (LSTM)** layers to predict daily log returns of Apple Inc. ($AAPL$). Rather than predicting raw prices, the model targets **log returns**, a stationary and scale-invariant signal that is more honest about what this model can and cannot learn from such data.

## Project Overview

Stock market forecasting is a classic time-series challenge. This project uses a deep LSTM network with a 60-day lookback window to capture temporal patterns in daily return data. The project includes honest evaluation against naive baselines, which is the minimum standard for any return-prediction model.

Beyond prediction, the project features some financial data visualizations, like **Volume Profiles** and **Equivolume Charts**.

## Why Log Returns, Not Prices?

Predicting raw prices with an LSTM is deceptive. A 60-day window of prices is strongly autocorrelated ~ tomorrow's price is almost always close to today's. A model that learns this trivially achieves low MSE while doing nothing useful. It has effectively learned a moving average.

Log returns (`log(Close_t / Close_{t-1})`) are approximately stationary, mean zero, and much harder to predict. A model that performs well on log returns has actually learned something.

## Dataset

Historical Apple stock data from `apple_stock.csv` (~11,000 rows, 1980 to present). Columns: `Date`, `Adj Close`, `Close`, `High`, `Low`, `Open`, `Volume`.

After computing log returns and dropping the first NaN row, the dataset is split chronologically:

| Split | Rows | Period |
| :--- | :--- | :--- |
| Train | 8,884 | 1980 – ~2017 |
| Test | 2,222 | ~2017 – present |

## Preprocessing

1. Compute `log_return = log(Close_t / Close_{t-1})` and drop the first row
2. Split 80/20 chronologically (no shuffling — avoids lookahead bias)
3. Fit `MinMaxScaler` on training returns only, then transform test set separately
4. Build sliding windows of 60 days: each sample is 60 consecutive daily returns, target is the next day's return

Shape walkthrough:

| Stage | Shape |
| :--- | :--- |
| Raw training returns | `(8884, 1)` |
| After scaling | `(8884, 1)` |
| `x_train` | `(8824, 60, 1)` |
| `y_train` | `(8824,)` |
| `x_test` | `(2222, 60, 1)` |

## Model Architecture

3-layer stacked LSTM with dropout regularization:

| Layer | Type | Units | Notes |
| :--- | :--- | :--- | :--- |
| 1 | LSTM | 60 | `return_sequences=True` |
| 2 | Dropout | — | 20% |
| 3 | LSTM | 60 | `return_sequences=True` |
| 4 | Dropout | — | 20% |
| 5 | LSTM | 60 | `return_sequences=False` |
| 6 | Dropout | — | 20% |
| 7 | Dense | 1 | Log return output |

**Training:** Adam optimizer, MSE loss, 20 epochs, batch size 32.

## Evaluation

Predictions are evaluated against two naive baselines:

**MSE baseline** : always predict return = 0 (random walk hypothesis). If the model's MSE exceeds this, it has learned nothing.

**Directional accuracy baseline** : always predict "up." Since AAPL closes higher more days than not, this is a real benchmark to beat.

| Metric | Model | Naive Baseline |
| :--- | :--- | :--- |
| MSE | 0.000351 | 0.000324 |
| Directional Accuracy | 53.69% | 53.69% |

The model currently does not beat either baseline, as it collapses to predicting a near-constant small positive return every day (from 0.0060 to 0.0065). This is a known failure mode when MSE loss is used on noisy targets: the model minimizes expected squared error by predicting the mean of the training distribution.

This is an active area of improvement. My next step is switching to a directional loss that penalizes wrong-sign predictions, which requires scaling returns to `(-1, 1)` to preserve sign information during training.

## Visualizations

- **Price-Volume Phase Space** ~ relationship between trade volume and price level
- **Equivolume Chart** ~ candlestick-style chart where bar width represents volume, highlighting high-conviction moves
- **Actual vs Predicted Log Returns** ~ final evaluation chart showing model predictions against true daily returns on the test set

## Dependencies

```
tensorflow / keras
numpy
pandas
scikit-learn
matplotlib
```
