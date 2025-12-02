import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import yfinance as yf
except ImportError:
    raise SystemExit("Install yfinance: pip install yfinance")

try:
    from arch import arch_model
    HAVE_ARCH = True
except ImportError:
    HAVE_ARCH = False

def load_data(start="2013-04-28"):
    end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")
    df = yf.download("BTC-USD", start=start, end=end, progress=False)
    if df.empty:
        raise RuntimeError("No data downloaded from yfinance.")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    df['Mean'] = (df['Low'] + df['High']) / 2.0
    df['Target'] = df['Mean'].shift(-1)  # next-day mean
    df = df.dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.asfreq('D')
    return df

def prepare(df):
    feat_cols = ['Low','High','Open','Close','Volume','Mean']
    scX = MinMaxScaler()
    X = pd.DataFrame(scX.fit_transform(df[feat_cols]), index=df.index, columns=feat_cols)
    y = df['Target'].astype(float)  # unscaled target
    n = int(len(df) * 0.90)
    return X.iloc[:n], X.iloc[n:], y.iloc[:n], y.iloc[n:], scX

def fit_sarimax(y_train, X_train, order=(0,1,1)):
    model = SARIMAX(
        endog=y_train,
        exog=X_train,
        order=order,
        seasonal_order=(0,0,0,0),
        enforce_invertibility=False,
        enforce_stationarity=False
    )
    return model.fit(disp=False)

def fit_garch(residuals):
    if not HAVE_ARCH:
        return None
    am = arch_model(residuals.dropna(), p=1, o=0, q=1, mean='Zero', vol='GARCH')
    return am.fit(disp="off")

def main():
    df = load_data()
    X_train, X_test, y_train, y_test, _ = prepare(df)

    sarimax_res = fit_sarimax(y_train, X_train, order=(0,1,1))
    print(sarimax_res.summary())

    # Out-of-sample forecast
    fore = sarimax_res.get_forecast(steps=len(y_test), exog=X_test)
    pred_mean = pd.Series(fore.predicted_mean, index=y_test.index)

    # GARCH on residuals -> volatility bands
    lower_ci = upper_ci = None
    if HAVE_ARCH:
        garch_res = fit_garch(sarimax_res.resid)
        h = len(y_test)
        gf = garch_res.forecast(horizon=h, reindex=True)
        variances = gf.variance.iloc[-1].values  # h.1 ... h.h
        sigma = np.sqrt(variances)
        lower_ci = pred_mean.values - 1.96 * sigma
        upper_ci = pred_mean.values + 1.96 * sigma

    rmse = np.sqrt(np.mean((pred_mean.values - y_test.values) ** 2))
    print(f"RMSE: {rmse:.2f}")

    plt.figure(figsize=(14,6))
    plt.plot(y_test.index, y_test.values, label="Actual", color="blue")
    plt.plot(y_test.index, pred_mean.values, label="Predicted (SARIMAX)", color="orange")
    if lower_ci is not None:
        plt.fill_between(y_test.index, lower_ci, upper_ci, color="orange", alpha=0.2, label="GARCH 95% CI")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()