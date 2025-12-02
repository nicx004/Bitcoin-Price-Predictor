import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import requests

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
    all_rows = []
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
                "Low": low, "High": high, "Open": open_,
                "Close": close, "Volume": vol
            })
        chunk_start = chunk_end + pd.Timedelta(days=1)
    if not all_rows:
        raise RuntimeError("Coinbase returned no candle data.")
    df = pd.DataFrame(all_rows).drop_duplicates("Date").sort_values("Date").set_index("Date")
    return df

def load_data():
    try:
        df = load_yfinance("2013-04-28")
    except Exception as e:
        print(f"yfinance failed ({e}); falling back to Coinbase.")
        df = load_coinbase("2013-04-28")
    df['Mean'] = (df['Low'] + df['High'])/2
    return df.dropna()

df = load_data()

dataset_for_prediction = df.copy()
dataset_for_prediction['Actual'] = dataset_for_prediction['Mean'].shift(-1)
dataset_for_prediction = dataset_for_prediction.dropna()
dataset_for_prediction.index = pd.to_datetime(dataset_for_prediction.index)
# set daily frequency to avoid warnings
dataset_for_prediction = dataset_for_prediction.asfreq('D')

sc_in = MinMaxScaler()
X = pd.DataFrame(
    sc_in.fit_transform(dataset_for_prediction[['Low','High','Open','Close','Volume','Mean']]),
    index=dataset_for_prediction.index,
    columns=['Low','High','Open','Close','Volume','Mean']
)

sc_out = MinMaxScaler()
y = pd.Series(
    sc_out.fit_transform(dataset_for_prediction[['Actual']]).ravel(),
    index=dataset_for_prediction.index,
    name='NextDayMean'
)

train_size = int(len(dataset_for_prediction) * 0.9)
train_X, test_X = X.iloc[:train_size], X.iloc[train_size:]
train_y, test_y = y.iloc[:train_size], y.iloc[train_size:]

model = SARIMAX(
    endog=train_y.astype(float),
    exog=train_X.astype(float),
    order=(0, 1, 1),
    enforce_stationarity=False,
    enforce_invertibility=False
)
results = model.fit(disp=False)

# Correct forecast: only pass out-of-sample exog for steps
fore = results.get_forecast(steps=len(test_y), exog=test_X.astype(float))
pred_scaled = pd.Series(fore.predicted_mean, index=test_y.index)

testPredict = sc_out.inverse_transform(pred_scaled.to_numpy().reshape(-1,1))
testActual = sc_out.inverse_transform(test_y.to_numpy().reshape(-1,1))

plt.figure(figsize=(20,10))
plt.plot(test_y.index, testActual, label='Actual', color='blue')
plt.plot(test_y.index, testPredict, label='Pred', color='red')
plt.legend()
plt.tight_layout()
plt.show()

# ...existing code above...
rmse = np.sqrt(np.mean((testActual - testPredict)**2))
print("RMSE:", float(rmse))

# ========= 6-MONTH AHEAD FORECAST =========
# Refit on full data for longer horizon
model_full = SARIMAX(
    endog=y.astype(float),
    exog=X.astype(float),
    order=(0, 1, 1),
    enforce_stationarity=False,
    enforce_invertibility=False
)
results_full = model_full.fit(disp=False)

# Determine horizon (~6 months daily)
last_date = y.index[-1]
future_end = (last_date + pd.DateOffset(months=6)).normalize()
horizon_days = (future_end - last_date).days
if horizon_days <= 0:
    horizon_days = 180  # fallback

future_idx = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")

# Naive future exog: repeat last observed row
last_exog = X.iloc[-1].to_numpy().reshape(1, -1)
future_exog = pd.DataFrame(
    np.repeat(last_exog, horizon_days, axis=0),
    index=future_idx,
    columns=X.columns
)

future_fore = results_full.get_forecast(steps=horizon_days, exog=future_exog.astype(float))
future_scaled = future_fore.predicted_mean
future_pred = sc_out.inverse_transform(future_scaled.to_numpy().reshape(-1, 1)).ravel()

# Plot recent history + forecast
hist_mean = df['Mean'].iloc[-120:]  # last ~4 months
plt.figure(figsize=(20,10))
plt.plot(hist_mean.index, hist_mean.values, label="Historical Mean", color="blue")
plt.plot(future_idx, future_pred, label="Forecast Next 6 Months", color="orange")
plt.title("BTC Mean Price 6-Month Ahead Forecast (Naive Exogenous)")
plt.legend()
plt.tight_layout()
plt.show()
# ========= END 6-MONTH AHEAD FORECAST =========