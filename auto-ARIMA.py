import warnings
warnings.filterwarnings("ignore")

import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from pmdarima.arima import auto_arima

try:
    import yfinance as yf
except ImportError:
    raise SystemExit("pip install yfinance pmdarima")

def load_data():
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start="2019-01-01", end=end, progress=False)
    if df.empty:
        raise RuntimeError("No data from yfinance.")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df['Mean'] = (df['Low'] + df['High'])/2
    # Log returns for stationarity
    df['LogMean'] = np.log(df['Mean'])
    df['Return'] = df['LogMean'].diff()
    # lag features (use fewer to reduce collinearity)
    for lag in range(1, 8):
        df[f'Return_lag{lag}'] = df['Return'].shift(lag)
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D')
    return df

df = load_data()

feature_cols = ['Low','High','Open','Close','Volume'] + [f'Return_lag{i}' for i in range(1,8)]
X_raw = df[feature_cols]
y_ret = df['Return']  # target = next-day log return; we’ll predict returns

# Scale only features
scX = MinMaxScaler()
X = pd.DataFrame(scX.fit_transform(X_raw), index=df.index, columns=feature_cols)

train_size = int(len(df)*0.9)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y_ret.iloc[:train_size], y_ret.iloc[train_size:]

model = auto_arima(
    y_train,
    exogenous=X_train,
    start_p=0, start_q=0,
    max_p=4, max_q=4,
    d=None,            # let it pick differencing on returns (often d=0)
    seasonal=False,    # returns usually non-seasonal; set True+m=7 if needed
    stepwise=True,
    trace=False,
    error_action='ignore',
    suppress_warnings=True,
    maxiter=50
)

print("Selected order:", model.order)
print(model.summary())

# Forecast returns
fc_ret = pd.Series(model.predict(n_periods=len(X_test), exogenous=X_test), index=X_test.index)

# Reconstruct next-day Mean prices from returns:
# P_{t} = P_{t-1} * exp(ret_{t})
start_price = df['Mean'].iloc[train_size-1]
pred_prices = []
cur = start_price
for r in fc_ret.values:
    cur = cur * np.exp(r)
    pred_prices.append(cur)
pred_prices = pd.Series(pred_prices, index=fc_ret.index)

actual_prices = df['Mean'].iloc[train_size:]

rmse = np.sqrt(np.mean((pred_prices.values - actual_prices.values)**2))
mae = np.mean(np.abs(pred_prices.values - actual_prices.values))
print(f"RMSE: {rmse:.2f}  MAE: {mae:.2f}")

plt.figure(figsize=(12,5))
plt.plot(actual_prices.index, actual_prices.values, label='Actual')
plt.plot(pred_prices.index, pred_prices.values, label='Predicted')
plt.title("Auto-ARIMA on Log Returns → Price Reconstruction")
plt.legend(); plt.tight_layout(); plt.show()