import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Primary source: yfinance (no key). Fallback: Coinbase daily candles.
try:
    import yfinance as yf
    HAVE_YF = True
except ImportError:
    HAVE_YF = False
import requests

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
        raise RuntimeError("Coinbase returned no data.")
    df = pd.DataFrame(rows).drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df

def load_data():
    try:
        df = load_yfinance()
    except Exception as e:
        print(f"yfinance failed ({e}); falling back to Coinbase.")
        df = load_coinbase()
    # Feature engineering
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    # Next-day target (correct alignment)
    df['Actual'] = df['Mean'].shift(-1)
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    # Ensure daily frequency
    df = df.asfreq('D')
    return df

def main():
    df = load_data()

    # Scale exogenous features
    sc_in = MinMaxScaler(feature_range=(0, 1))
    X = pd.DataFrame(
        sc_in.fit_transform(df[['Low','High','Open','Close','Volume','Mean']]),
        index=df.index,
        columns=['Low','High','Open','Close','Volume','Mean']
    )

    # Scale target for stability, we'll invert later
    sc_out = MinMaxScaler(feature_range=(0, 1))
    y_scaled = pd.Series(
        sc_out.fit_transform(df[['Actual']]).ravel(),
        index=df.index,
        name='TargetScaled'
    )

    # Time-ordered split
    train_size = int(len(df) * 0.9)
    train_X, test_X = X.iloc[:train_size], X.iloc[train_size:]
    train_y, test_y = y_scaled.iloc[:train_size], y_scaled.iloc[train_size:]

    # Fit SARIMAX (non-seasonal). You can try seasonal_order=(0,0,1,7) for weekly effects.
    model = SARIMAX(
        endog=train_y.astype(float),
        exog=train_X.astype(float),
        order=(0, 1, 1),
        seasonal_order=(0, 0, 0, 0),
        enforce_invertibility=False,
        enforce_stationarity=False
    )
    results = model.fit(disp=False)

    # Forecast out-of-sample using only test exog
    fore = results.get_forecast(steps=len(test_y), exog=test_X.astype(float))
    pred_scaled = pd.Series(fore.predicted_mean, index=test_y.index)

    # Invert scaling
    pred = sc_out.inverse_transform(pred_scaled.to_numpy().reshape(-1,1)).ravel()
    actual = sc_out.inverse_transform(test_y.to_numpy().reshape(-1,1)).ravel()

    # Metrics
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
    print(f"RMSE: {rmse:.2f}")

    # Plot
    plt.figure(figsize=(14,6))
    plt.plot(test_y.index, actual, label='Actual', color='blue')
    plt.plot(test_y.index, pred, label='Predicted', color='red')
    plt.title("SARIMAX Next-Day Mean Price")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()