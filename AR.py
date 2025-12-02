import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

# Data sources
try:
    import yfinance as yf
    HAVE_YF = True
except ImportError:
    HAVE_YF = False

from statsmodels.tsa.ar_model import AutoReg

def load_yfinance(start="2013-04-28"):
    if not HAVE_YF:
        raise RuntimeError("yfinance not installed. Run: pip install yfinance")
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("yfinance returned empty data.")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    return df

def load_coinbase(start="2013-04-28"):
    # Coinbase API returns up to ~300 daily candles per call; paginate
    end_dt = pd.Timestamp.today().normalize()
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    granularity = 86400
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
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D').dropna()
    return df

def main():
    df = load_data()
    # Use log returns for stationarity
    df['LogMean'] = np.log(df['Mean'])
    df['Return'] = df['LogMean'].diff()
    df = df.dropna()

    returns = df['Return'].astype(float)
    last_price = df['Mean'].iloc[-1]  # for optional future forecast

    # Train-test split (time-ordered)
    train_size = int(len(returns) * 0.9)
    r_train, r_test = returns.iloc[:train_size], returns.iloc[train_size:]
    # Keep aligned dates
    idx_test = r_test.index

    # AutoReg on returns
    model = AutoReg(r_train, lags=7, old_names=False)
    res = model.fit()

    # Forecast next len(r_test) returns
    r_pred = res.predict(start=len(r_train), end=len(returns)-1, dynamic=False)
    r_pred.index = idx_test

    # Reconstruct next-day Mean price from predicted returns:
    # price_t+1 ≈ price_t * exp(pred_return_t)
    # Build a rolling reconstruction over test window
    prices_test = df['Mean'].iloc[train_size-1]  # last train price as starting point
    pred_prices = []
    current_price = prices_test
    for ret in r_pred.values:
        current_price = current_price * np.exp(ret)
        pred_prices.append(current_price)
    pred_prices = np.array(pred_prices)

    actual_prices = df['Mean'].iloc[train_size:].values

    rmse = float(np.sqrt(np.mean((pred_prices - actual_prices) ** 2)))
    print(f"AR(7) on returns RMSE: {rmse:.2f}")

    plt.figure(figsize=(14,6))
    plt.plot(idx_test, actual_prices, label='Actual', color='blue')
    plt.plot(idx_test, pred_prices, label='Predicted', color='red')
    plt.title("AutoReg (AR) on Log Returns → Price Reconstruction")
    plt.legend()
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main()