import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

try:
    import yfinance as yf
except ImportError:
    raise SystemExit("Install yfinance: pip install yfinance")

def load_data(start="2013-04-28"):
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("No data downloaded from yfinance.")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D').dropna()
    return df

df = load_data()

# Use time index as regressor
X = np.arange(len(df)).reshape(-1, 1)
y = df['Mean'].to_numpy()

# Test = last 272 days (fallback to 10% if shorter)
test_len = min(272, max(60, int(len(df) * 0.1)))
X_train, X_test = X[:-test_len], X[-test_len:]
y_train, y_test = y[:-test_len], y[-test_len:]
idx_test = df.index[-test_len:]

plt.figure(figsize=(12,5))
plt.plot(idx_test, y_test, label='Actual', color='blue')

for deg in (2, 3, 5):
    poly = PolynomialFeatures(degree=deg)
    X_train_poly = poly.fit_transform(X_train)
    reg = LinearRegression()
    reg.fit(X_train_poly, y_train)
    y_pred = reg.predict(poly.transform(X_test))

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"POLYNOMIAL REGRESSION degree={deg}  RMSE: {rmse:.2f}")

    plt.plot(idx_test, y_pred, label=f'Predicted (deg={deg})')

plt.title("Polynomial Regression on BTC Mean Price vs Time")
plt.legend()
plt.tight_layout()
plt.show()