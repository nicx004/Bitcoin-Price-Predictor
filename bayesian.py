import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import requests

# yfinance source
try:
    import yfinance as yf
    HAVE_YF = True
except ImportError:
    HAVE_YF = False

def load_yfinance(start="2013-04-28"):
    if not HAVE_YF:
        raise RuntimeError("yfinance not installed (pip install yfinance).")
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("yfinance returned empty DataFrame.")
    return df[['Open','High','Low','Close','Volume']].dropna()

def load_coinbase(start="2013-04-28"):
    end_dt = pd.Timestamp.today().normalize()
    granularity = 86400
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    rows = []
    chunk_start = pd.Timestamp(start)
    while chunk_start < end_dt:
        chunk_end = min(chunk_start + pd.Timedelta(days=290), end_dt)
        params = {"granularity": granularity, "start": chunk_start.isoformat(), "end": chunk_end.isoformat()}
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        for t, low, high, open_, close, vol in data:
            rows.append({
                "Date": pd.to_datetime(t, unit='s'),
                "Low": low, "High": high, "Open": open_,
                "Close": close, "Volume": vol
            })
        chunk_start = chunk_end + pd.Timedelta(days=1)
    if not rows:
        raise RuntimeError("Coinbase returned no data.")
    df = pd.DataFrame(rows).drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df

def load_data():
    try:
        df = load_yfinance()
    except Exception as e:
        print(f"yfinance failed ({e}); falling back to Coinbase.")
        df = load_coinbase()
    df['Mean'] = (df['Low'] + df['High'])/2
    df['Target'] = df['Mean'].shift(-1)  # next-day prediction
    # simple lag features for better signal
    for lag in range(1, 8):
        df[f'Mean_lag{lag}'] = df['Mean'].shift(lag)
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D')
    return df

df = load_data()

feature_cols = ['Open','High','Low','Close','Volume','Mean'] + [f'Mean_lag{i}' for i in range(1,8)]
X_raw = df[feature_cols]
y = df['Target']

# Scale features only
scX = MinMaxScaler()
X = pd.DataFrame(scX.fit_transform(X_raw), index=df.index, columns=feature_cols)

# Train/test split
train_size = int(len(df)*0.9)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Fit Bayesian Ridge
model = BayesianRidge()
model.fit(X_train, y_train)

pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
mae = np.mean(np.abs(pred - y_test))
print(f"RMSE: {rmse:.2f}  MAE: {mae:.2f}")

# Plot
plt.figure(figsize=(12,5))
plt.plot(y_test.index, y_test, label='Actual', color='blue')
plt.plot(y_test.index, pred, label='Predicted', color='red')
plt.title("Bayesian Ridge Next-Day Mean Price")
plt.legend()
plt.tight_layout()
plt.show()