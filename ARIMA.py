import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import requests
import datetime

warnings.simplefilter("ignore", ConvergenceWarning)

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
    df = df[['Open','High','Low','Close','Volume']].dropna()
    return df

def load_coinbase(start="2013-04-28"):
    # Paginate daily candles until today
    end_dt = pd.Timestamp.today().normalize()
    granularity = 86400
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    all_rows = []
    # Coinbase returns up to ~300 candles; loop chunks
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
            all_rows.append({
                "Date": pd.to_datetime(t, unit='s'),
                "Low": low,
                "High": high,
                "Open": open_,
                "Close": close,
                "Volume": vol
            })
        # Coinbase returns reverse chronological; advance
        chunk_start = chunk_end + pd.Timedelta(days=1)

    if not all_rows:
        raise RuntimeError("Coinbase returned no candle data.")
    df = pd.DataFrame(all_rows).drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df

def load_data(start="2013-04-28"):
    try:
        df = load_yfinance(start=start)
    except Exception as e:
        print(f"yfinance failed ({e}); falling back to Coinbase.")
        df = load_coinbase(start=start)
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    df['Target'] = df['Mean'].shift(-1)
    df = df.dropna()
    return df


def prepare(df):
    features = df[['Low','High','Open','Close','Volume','Mean']]
    target = df[['Target']]
    if features.isna().any().any() or target.isna().any().any():
        raise RuntimeError("NaNs detected after preparation.")

    sx = MinMaxScaler()
    sy = MinMaxScaler()

    X_scaled = pd.DataFrame(sx.fit_transform(features), index=df.index, columns=features.columns)
    y_scaled = pd.Series(sy.fit_transform(target).ravel(), index=df.index, name='TargetScaled')

    train_size = int(len(df)*0.9)
    X_train, X_test = X_scaled.iloc[:train_size], X_scaled.iloc[train_size:]
    y_train, y_test = y_scaled.iloc[:train_size], y_scaled.iloc[train_size:]
    return X_train, X_test, y_train, y_test, sy

def fit_arima(y_train, X_train):
    # Try preferred order; fallback if failure.
    for order in [(1,0,1), (0,1,1), (1,1,1), (2,1,2)]:
        try:
            model = ARIMA(endog=y_train.astype(float), exog=X_train.astype(float), order=order)
            res = model.fit()
            print(f"Fitted ARIMA order={order}")
            return res, order
        except Exception as e:
            print(f"Order {order} failed: {e}")
    raise RuntimeError("All ARIMA orders failed.")

def forecast(model, order, X_test, y_test, scaler_y):
    fc_scaled = model.forecast(steps=len(X_test), exog=X_test.astype(float))
    pred = scaler_y.inverse_transform(fc_scaled.reshape(-1,1)).ravel()
    actual = scaler_y.inverse_transform(y_test.values.reshape(-1,1)).ravel()
    rmse = np.sqrt(np.mean((pred - actual)**2))
    mae = np.mean(np.abs(pred - actual))
    mape = np.mean(np.abs((pred - actual) / actual)) * 100
    print(f"Order {order} RMSE={rmse:.4f} MAE={mae:.4f} MAPE={mape:.2f}%")
    return pred, actual

def plot(idx, actual, pred):
    plt.figure(figsize=(14,6))
    plt.plot(idx, actual, label="Actual")
    plt.plot(idx, pred, label="Predicted")
    plt.title("ARIMA Forecast (Next-Day Mean Price)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    df = load_data()
    X_train, X_test, y_train, y_test, sy = prepare(df)
    results, order = fit_arima(y_train, X_train)
    pred, actual = forecast(results, order, X_test, y_test, sy)
    plot(y_test.index, actual, pred)


def forecast(model, order, X_test, y_test, scaler_y):
    fc_scaled = model.forecast(steps=len(X_test), exog=X_test.astype(float))
    # Ensure 2D numpy arrays for inverse_transform
    pred = scaler_y.inverse_transform(fc_scaled.to_numpy().reshape(-1, 1)).ravel()
    actual = scaler_y.inverse_transform(y_test.to_numpy().reshape(-1, 1)).ravel()
    rmse = np.sqrt(np.mean((pred - actual)**2))
    mae = np.mean(np.abs(pred - actual))
    mape = np.mean(np.abs((pred - actual) / actual)) * 100
    print(f"Order {order} RMSE={rmse:.4f} MAE={mae:.4f} MAPE={mape:.2f}%")
    return pred, actual


if __name__ == "__main__":
    main()