import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR

try:
    import yfinance as yf
except ImportError:
    raise SystemExit("pip install yfinance statsmodels")

def load_data(start="2013-04-28"):
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("No data from yfinance.")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df['Mean'] = (df['Low'] + df['High'])/2
    df.index = pd.to_datetime(df.index).tz_localize(None)
    # Ensure daily frequency and drop gaps
    df = df.asfreq('D').dropna()
    return df

# Load and prepare endogenous series
df = load_data()
endog = df[['Mean', 'Close']]

# Train / test split (time-ordered)
train_size = int(len(endog) * 0.9)
train, test = endog.iloc[:train_size], endog.iloc[train_size:]

# Select lag via AIC (cap maxlags to keep it fast)
selector = VAR(train).select_order(maxlags=15)
best_lag = selector.aic or 1
best_lag = int(best_lag)

# Fit VAR
model = VAR(train)
results = model.fit(best_lag)

# Forecast next len(test) steps
fc = results.forecast(train.values[-best_lag:], steps=len(test))
fc_df = pd.DataFrame(fc, index=test.index, columns=endog.columns)

# Evaluate on Mean
rmse = float(np.sqrt(np.mean((fc_df['Mean'] - test['Mean'])**2)))
print(f"VAR(lag={best_lag}) RMSE (Mean): {rmse:.2f}")

# Plot
plt.figure(figsize=(14,6))
plt.plot(test.index, test['Mean'], label='Actual Mean', color='blue')
plt.plot(test.index, fc_df['Mean'], label='Predicted Mean', color='red')
plt.title("VAR Forecast on BTC Mean Price (yfinance data)")
plt.legend()
plt.tight_layout()
plt.show()