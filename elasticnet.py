import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import requests

# Try yfinance first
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
        params = {
            "granularity": granularity,
            "start": chunk_start.isoformat(),
            "end": chunk_end.isoformat()
        }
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
        raise RuntimeError("Coinbase returned no candle data.")
    df = pd.DataFrame(rows).drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df

def load_data():
    try:
        df = load_yfinance()
    except Exception as e:
        print(f"yfinance failed ({e}); falling back to Coinbase.")
        df = load_coinbase()
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    # Next-day target
    df['Target'] = df['Mean'].shift(-1)
    # Add simple lag features for better signal
    for lag in range(1, 8):
        df[f'Mean_lag{lag}'] = df['Mean'].shift(lag)
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D')
    return df

df = load_data()

# Features and target
feature_cols = ['Open','High','Low','Close','Volume','Mean'] + [f'Mean_lag{i}' for i in range(1,8)]
X_raw = df[feature_cols]
y = df['Target'].astype(float)

# Scale features only (target unscaled)
scX = MinMaxScaler()
X = pd.DataFrame(scX.fit_transform(X_raw), index=df.index, columns=feature_cols)

# Time-ordered split
train_size = int(len(df) * 0.9)
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

# Grid over l1_ratio
for l1 in [0.1, 0.5, 0.9]:
    reg = ElasticNet(l1_ratio=l1, random_state=42)
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    # RMSE for older scikit-learn versions
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    print(f"ElasticNet l1_ratio={l1} RMSE: {rmse:.2f}")

    plt.figure(figsize=(12,5))
    plt.plot(y_test.index, y_test.values, label='Actual', color='blue')
    plt.plot(y_test.index, y_pred, label='Predicted', color='red')
    plt.title(f"ElasticNet Next-Day Mean Price (l1_ratio={l1})")
    plt.legend()
    plt.tight_layout()
    plt.show()
