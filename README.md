# Apple Stock Price Prediction using RNN & LSTM

This project implements a **Recurrent Neural Network (RNN)** using **Long Short-Term Memory (LSTM)** layers to predict the stock prices of Apple Inc. ($AAPL$). By analyzing 100-day sliding windows of historical data, the model learns to forecast future trends with high sensitivity to market momentum.



## Project Overview
Stock market forecasting is a classic time-series challenge. This project uses a deep neural network to capture non-linear patterns in financial data. Beyond prediction, the project features advanced financial data visualizations like **Volume Profiles** and **Equivolume Charts** to provide a holistic view of market conviction.

## Dataset Structure
The project utilizes historical Apple stock data (`apple_stock.csv`). The dataset is split into:
* **Train Set**: 80% of historical data used to train the LSTM layers.
* **Test Set**: 20% of the data used for final evaluation and prediction benchmarking.

Key features used include Date, Open, Close, High, Low, and Volume.

## Model Architecture
The model is built with a deep-stacked LSTM architecture to handle complex time-dependencies:

| Layer | Type | Configuration | Purpose |
| :--- | :--- | :--- | :--- |
| 1 | **LSTM** | 100 Units, `return_sequences=True` | Initial sequence processing |
| 2 | **Dropout** | 20% | Prevent overfitting |
| 3 | **LSTM** | 100 Units, `return_sequences=True` | Deep temporal feature extraction |
| 4 | **Dropout** | 20% | Regularization |
| 5 | **LSTM** | 100 Units, `return_sequences=True` | Deep temporal feature extraction |
| 6 | **Dropout** | 20% | Regularization |
| 7 | **LSTM** | 100 Units, `return_sequences=False` | Sequence summarization |
| 8 | **Dropout** | 20% | Regularization |
| 9 | **Dense** | 1 Unit | Final Price Output |

## Workflow & Training
1. **Data Preprocessing**: Data is sorted by date and scaled using `MinMaxScaler` to a (0, 1) range.
2. **Sliding Window**: A 100-day "look-back" window is created. For every prediction, the model analyzes the previous 100 days of trading.
3. **Training**:
   - **Epochs**: 100
   - **Batch Size**: 32
   - **Optimizer**: Adam
   - **Loss**: Mean Squared Error (MSE)

## Visualizing Market Conviction
The project includes custom-coded financial charts using `Matplotlib`:
* **Price-Volume Phase Space**: Maps the relationship between trade intensity and price levels.
* **Equivolume Chart**: Replaces standard candlesticks with rectangles where the **width** represents the volume, highlighting "power moves" in the stock.



## Implementation Highlights
The core logic for the multi-layered LSTM setup is as follows:

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

RNN_MODEL = Sequential()

# Adding the first LSTM layer and Dropout regularization
RNN_MODEL.add(LSTM(units=100, return_sequences=True, input_shape=(x_train.shape[1], 1)))
RNN_MODEL.add(Dropout(0.2))

# Adding three additional LSTM layers for depth
RNN_MODEL.add(LSTM(units=100, return_sequences=True))
RNN_MODEL.add(Dropout(0.2))
RNN_MODEL.add(LSTM(units=100, return_sequences=True))
RNN_MODEL.add(Dropout(0.2))
RNN_MODEL.add(LSTM(units=100))
RNN_MODEL.add(Dropout(0.2))

# Output Layer
RNN_MODEL.add(Dense(units=1))

# Compile and Fit
RNN_MODEL.compile(optimizer='adam', loss='mean_squared_error')
RNN_MODEL.fit(x_train, y_train, epochs=100, batch_size=32)