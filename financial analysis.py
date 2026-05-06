import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from pykalman import KalmanFilter

# ----------------------------
# FETCH FINANCIAL DATA
# ----------------------------
stock = "AAPL"   # Change to "RELIANCE.NS", "TCS.NS" for Indian stocks
data = yf.download(stock, start="2020-01-01", end="2024-01-01")

# Check if data is loaded
if data.empty:
    raise ValueError("No data fetched. Check stock symbol or internet connection.")

print("Dataset Loaded Successfully\n")
print(data.head())

# ----------------------------
# PREPROCESS DATA
# ----------------------------
data = data.dropna()

# Use closing price
prices = data['Close'].values

# ----------------------------
# APPLY KALMAN FILTER
# ----------------------------
kf = KalmanFilter(
    transition_matrices=[1],
    observation_matrices=[1],
    initial_state_mean=prices[0],
    initial_state_covariance=1,
    observation_covariance=1,
    transition_covariance=0.01
)

state_means, _ = kf.filter(prices)

# Add Kalman Filter results
data['Kalman_Filter'] = state_means.flatten()

# ----------------------------
# GENERATE BUY/SELL SIGNALS
# ----------------------------
data['Signal'] = 0

data.loc[data.index[1:], 'Signal'] = np.where(
    data['Kalman_Filter'].iloc[1:].values > data['Kalman_Filter'].iloc[:-1].values,
    1,
    -1
)

# ----------------------------
# PLOT PRICE vs KALMAN FILTER
# ----------------------------
plt.figure(figsize=(12, 6))
plt.plot(data['Close'], label="Actual Price", alpha=0.6)
plt.plot(data['Kalman_Filter'], label="Kalman Filter")

plt.title(f"{stock} Price vs Kalman Filter")
plt.legend()
plt.grid()
plt.show()

# ----------------------------
# SIGNAL VISUALIZATION
# ----------------------------
plt.figure(figsize=(12, 6))
plt.plot(data['Close'], label='Price')

buy = data[data['Signal'] == 1]
sell = data[data['Signal'] == -1]

plt.scatter(buy.index, buy['Close'], marker='^', label='Buy')
plt.scatter(sell.index, sell['Close'], marker='v', label='Sell')

plt.title("Buy/Sell Signals")
plt.legend()
plt.grid()
plt.show()

# ----------------------------
# PERFORMANCE METRICS
# ----------------------------
data['Returns'] = data['Close'].pct_change()
data['Strategy_Returns'] = data['Returns'] * data['Signal'].shift(1)

data = data.dropna()

cumulative_return = (1 + data['Strategy_Returns']).cumprod()

plt.figure(figsize=(12, 6))
plt.plot(cumulative_return, label='Strategy Return')
plt.title("Strategy Performance")
plt.legend()
plt.grid()
plt.show()

print("\nFinal Strategy Return:", round(cumulative_return.iloc[-1], 4))