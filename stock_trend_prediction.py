"""
Financial Trend Analysis and Stock Market Trend Prediction using Python
-----------------------------------------------------------------------
INPUTS  : ticker symbol, start date, end date  (command-line arguments)
OUTPUTS : charts/*.png, results.json, price_data.csv

Pipeline
  1. Collect OHLCV data (yfinance; falls back to synthetic data if offline)
  2. Clean and preprocess the data
  3. Build technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands)
  4. Build features (lags, returns, volatility) and two targets
       - next-day closing price      (regression)
       - next-day UP / DOWN movement (classification)
  5. Train models with a time-ordered split (no shuffling)
  6. FINANCIAL TREND ANALYSIS: returns, volatility, risk-return, drawdown,
     trend regimes (golden/death cross), monthly returns, multi-stock comparison
  7. Evaluate and save charts + results

Run:
    python stock_trend_prediction.py --ticker RELIANCE.NS --start 2019-01-01 --end 2025-12-31
    python stock_trend_prediction.py --offline        # synthetic demo data
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.preprocessing import StandardScaler

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CHART_DIR = os.path.join(OUT_DIR, "charts")


# ----------------------------------------------------------------- 1. DATA
def load_data(ticker, start, end, offline=False):
    """Download OHLCV data with yfinance, or build synthetic data."""
    seed = sum(ord(ch) for ch in ticker) % 1000
    if not offline:
        try:
            import yfinance as yf
            df = yf.download(ticker, start=start, end=end,
                             auto_adjust=True, progress=False)
            if df is None or len(df) < 250:           # second attempt
                df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if len(df) >= 250 and all(c in df.columns for c in OHLCV):
                df = df[OHLCV].copy()
                if getattr(df.index, "tz", None) is not None:
                    df.index = df.index.tz_localize(None)
                return df, "yfinance"
            print(f"WARNING: only {len(df)} rows returned for {ticker}. "
                  "Check the ticker (NSE needs .NS) and your internet. "
                  "Using SYNTHETIC demo data instead.")
        except Exception as exc:  # no internet / library missing
            print(f"WARNING: could not download data ({exc}). "
                  "Using SYNTHETIC demo data instead.")
    return synthetic_data(start, end, seed), "synthetic"


def synthetic_data(start, end, seed=42):
    """Random-walk price series with drift, for demo / offline testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    returns = rng.normal(0.0004, 0.012, n)
    close = 1000 * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    volume = rng.integers(1_000_000, 5_000_000, n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume}, index=dates)


# --------------------------------------------------------- 2. PREPROCESSING
def preprocess(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.ffill().dropna()
    return df


# ---------------------------------------------------------- 3. INDICATORS
def add_indicators(df):
    df = df.copy()
    close = df["Close"]
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI_14"] = 100 - 100 / (1 + gain / loss)

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands (20, 2 std)
    std20 = close.rolling(20).std()
    df["BB_upper"] = df["SMA_20"] + 2 * std20
    df["BB_lower"] = df["SMA_20"] - 2 * std20
    return df


# ------------------------------------------------------------ 4. FEATURES
def build_features(df):
    df = df.copy()
    df["Return_1d"] = df["Close"].pct_change()
    for k in (1, 2, 3, 5):
        df[f"Close_lag{k}"] = df["Close"].shift(k)
    df["Volatility_10"] = df["Return_1d"].rolling(10).std()
    df["Volume_change"] = df["Volume"].pct_change()
    df["Price_vs_SMA20"] = df["Close"] / df["SMA_20"] - 1
    df["BB_position"] = (df["Close"] - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    # targets (what we want to predict)
    df["Target_price"] = df["Close"].shift(-1)
    df["Target_up"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    feature_cols = ["Close", "Close_lag1", "Close_lag2", "Close_lag3", "Close_lag5",
                    "SMA_20", "SMA_50", "EMA_20", "RSI_14", "MACD", "MACD_signal",
                    "Return_1d", "Volatility_10", "Volume_change",
                    "Price_vs_SMA20", "BB_position"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df, feature_cols


# -------------------------------------------------------------- 5. MODELS
def train_and_evaluate(data, feature_cols, test_ratio=0.2):
    split = int(len(data) * (1 - test_ratio))          # time-ordered split
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, X_test = train[feature_cols], test[feature_cols]

    scaler = StandardScaler().fit(X_train)             # fit on train only
    Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)

    results = {"train_rows": len(train), "test_rows": len(test),
               "train_start": str(train.index[0].date()),
               "test_start": str(test.index[0].date()),
               "test_end": str(test.index[-1].date())}

    # --- regression: next-day closing price
    lin = LinearRegression().fit(Xs_train, train["Target_price"])
    price_pred = lin.predict(Xs_test)
    naive = test["Close"].values                       # "tomorrow = today"
    results["regression"] = {
        "MAE": round(mean_absolute_error(test["Target_price"], price_pred), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(test["Target_price"], price_pred))), 3),
        "R2": round(r2_score(test["Target_price"], price_pred), 4),
        "naive_baseline_MAE": round(mean_absolute_error(test["Target_price"], naive), 3),
    }

    # --- classification: next-day UP / DOWN
    y_train, y_test = train["Target_up"], test["Target_up"]
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=5,
            random_state=42, n_jobs=-1),
    }
    results["classification"] = {}
    preds = {}
    for name, model in models.items():
        model.fit(Xs_train, y_train)
        p = model.predict(Xs_test)
        preds[name] = p
        results["classification"][name] = {
            "accuracy": round(accuracy_score(y_test, p), 4),
            "precision": round(precision_score(y_test, p, zero_division=0), 4),
            "recall": round(recall_score(y_test, p, zero_division=0), 4),
            "f1": round(f1_score(y_test, p, zero_division=0), 4),
            "confusion_matrix": confusion_matrix(y_test, p).tolist(),
        }
    majority = max(y_test.mean(), 1 - y_test.mean())
    results["classification_baseline_accuracy"] = round(float(majority), 4)

    # feature importance from the Random Forest
    rf = models["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    results["feature_importance"] = {k: round(float(v), 4) for k, v in imp.items()}

    # latest signal (uses the final row of the data)
    last = scaler.transform(data[feature_cols].iloc[[-1]])
    prob_up = float(rf.predict_proba(last)[0][1])
    results["latest_signal"] = {
        "date": str(data.index[-1].date()),
        "last_close": round(float(data["Close"].iloc[-1]), 2),
        "predicted_next_close": round(float(lin.predict(last)[0]), 2),
        "probability_up": round(prob_up, 3),
        "trend": "UP" if prob_up >= 0.5 else "DOWN",
    }
    return results, test, price_pred, preds, imp


# --------------------------------------------------------------- 6. CHARTS
def make_charts(df, test, price_pred, preds, imp, results, ticker):
    os.makedirs(CHART_DIR, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})

    # 1. price with moving averages and Bollinger Bands
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df.index, df["Close"], label="Close", lw=1.2)
    ax.plot(df.index, df["SMA_20"], label="SMA 20", lw=1)
    ax.plot(df.index, df["SMA_50"], label="SMA 50", lw=1)
    ax.fill_between(df.index, df["BB_lower"], df["BB_upper"], alpha=0.12, label="Bollinger")
    ax.set_title(f"{ticker} - Price, Moving Averages and Bollinger Bands")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{CHART_DIR}/1_price_indicators.png"); plt.close(fig)

    # 2. RSI and MACD
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    a1.plot(df.index, df["RSI_14"], color="purple", lw=1)
    a1.axhline(70, color="red", ls="--", lw=0.8); a1.axhline(30, color="green", ls="--", lw=0.8)
    a1.set_title("RSI (14)")
    a2.plot(df.index, df["MACD"], label="MACD", lw=1)
    a2.plot(df.index, df["MACD_signal"], label="Signal", lw=1)
    a2.set_title("MACD"); a2.legend()
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/2_rsi_macd.png"); plt.close(fig)

    # 3. actual vs predicted next-day price
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(test.index, test["Target_price"], label="Actual", lw=1.3)
    ax.plot(test.index, price_pred, label="Predicted (Linear Regression)", lw=1.1)
    ax.set_title("Actual vs Predicted Next-Day Closing Price (test period)")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{CHART_DIR}/3_actual_vs_predicted.png"); plt.close(fig)

    # 4. confusion matrix of the Random Forest
    cm = np.array(results["classification"]["Random Forest"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Down", "Up"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Down", "Up"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Random Forest - Confusion Matrix")
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/4_confusion_matrix.png"); plt.close(fig)

    # 5. feature importance
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(top.index, top.values, color="#2a6fdb")
    ax.set_title("Top 10 Feature Importances (Random Forest)")
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/5_feature_importance.png"); plt.close(fig)



# ------------------------------------------ 6. FINANCIAL TREND ANALYSIS
TRADING_DAYS = 252
_PV = tuple(int(x) for x in pd.__version__.split(".")[:2])
YEAR_END = "YE" if _PV >= (2, 2) else "A"      # older pandas uses "A" / "M"
MONTH_END = "ME" if _PV >= (2, 2) else "M"


def financial_trend_analysis(df, risk_free=0.0):
    """Descriptive analysis of how the stock has behaved (no prediction)."""
    close = df["Close"]
    ret = close.pct_change().dropna()
    years = (close.index[-1] - close.index[0]).days / 365.25
    cum = close / close.iloc[0] - 1
    peak = close.cummax()
    drawdown = close / peak - 1
    ann_ret = (close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1
    ann_vol = ret.std() * np.sqrt(TRADING_DAYS)

    # trend regime from moving averages (50 vs 200 day)
    ma = df.dropna(subset=["SMA_50", "SMA_200"])
    regime = np.where(ma["SMA_50"] > ma["SMA_200"] * 1.005, "Uptrend",
              np.where(ma["SMA_50"] < ma["SMA_200"] * 0.995, "Downtrend", "Sideways"))
    regime = pd.Series(regime, index=ma.index)
    share = (regime.value_counts(normalize=True) * 100).round(1).to_dict()
    cross = (ma["SMA_50"] > ma["SMA_200"]).astype(int).diff().dropna()
    golden = [str(d.date()) for d in cross[cross == 1].index]
    death = [str(d.date()) for d in cross[cross == -1].index]

    yearly = close.resample(YEAR_END).last().pct_change()
    yearly.iloc[0] = close.resample(YEAR_END).last().iloc[0] / close.iloc[0] - 1
    monthly = close.resample(MONTH_END).last().pct_change().dropna()

    summary = {
        "period_years": round(years, 2),
        "total_return_pct": round(float(cum.iloc[-1]) * 100, 2),
        "cagr_pct": round(float(ann_ret) * 100, 2),
        "annualized_volatility_pct": round(float(ann_vol) * 100, 2),
        "sharpe_ratio": round(float((ann_ret - risk_free) / ann_vol), 2),
        "max_drawdown_pct": round(float(drawdown.min()) * 100, 2),
        "max_drawdown_date": str(drawdown.idxmin().date()),
        "best_day_pct": round(float(ret.max()) * 100, 2),
        "worst_day_pct": round(float(ret.min()) * 100, 2),
        "positive_days_pct": round(float((ret > 0).mean()) * 100, 1),
        "current_trend": str(regime.iloc[-1]),
        "time_in_regime_pct": share,
        "golden_crosses": golden[-5:],
        "death_crosses": death[-5:],
        "yearly_returns_pct": {str(d.year): round(float(v) * 100, 2) for d, v in yearly.items()},
        "risk_free_rate_used": risk_free,
    }
    series = {"ret": ret, "cum": cum, "drawdown": drawdown, "monthly": monthly}
    return summary, series


def compare_stocks(tickers, start, end, offline):
    """Optional multi-stock comparison: correlation and risk vs return."""
    closes = {}
    for t in tickers:
        try:
            raw, src = load_data(t, start, end, offline)
            closes[t] = preprocess(raw)["Close"]
        except Exception as exc:
            print(f"Skipping {t}: {exc}")
    if len(closes) < 2:
        raise SystemExit("Need at least 2 valid tickers for --compare.")
    prices = pd.DataFrame(closes).dropna()
    if len(prices) < 50:
        raise SystemExit("Compared stocks share too few common dates.")
    rets = prices.pct_change().dropna()
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    table = {}
    for t in prices.columns:
        ann_ret = (prices[t].iloc[-1] / prices[t].iloc[0]) ** (1 / years) - 1
        table[t] = {"cagr_pct": round(float(ann_ret) * 100, 2),
                    "volatility_pct": round(float(rets[t].std() * np.sqrt(TRADING_DAYS)) * 100, 2)}
    corr = rets.corr().round(2)
    eq = rets.mean(axis=1)                                   # equal-weight portfolio
    port_vol = float(eq.std() * np.sqrt(TRADING_DAYS)) * 100
    avg_vol = float(np.mean([v["volatility_pct"] for v in table.values()]))
    return {"stocks": table, "correlation": corr.to_dict(),
            "equal_weight_portfolio_volatility_pct": round(port_vol, 2),
            "average_single_stock_volatility_pct": round(avg_vol, 2)}, corr, table


def trend_charts(df, series, ta, ticker, corr=None, table=None):
    os.makedirs(CHART_DIR, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})

    # 6. cumulative return and drawdown
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
    a1.plot(series["cum"].index, series["cum"] * 100, lw=1.2)
    a1.set_title(f"{ticker} - Cumulative Return (%)")
    a2.fill_between(series["drawdown"].index, series["drawdown"] * 100, 0, color="#c62828", alpha=0.45)
    a2.set_title("Drawdown from previous peak (%)")
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/6_cumulative_drawdown.png"); plt.close(fig)

    # 7. return distribution and trend regimes
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.hist(series["ret"] * 100, bins=50, color="#2a6fdb", alpha=0.85)
    a1.axvline(0, color="k", lw=0.8); a1.set_title("Distribution of daily returns (%)")
    sh = ta["time_in_regime_pct"]
    cols = {"Uptrend": "#1a8f3c", "Sideways": "#999999", "Downtrend": "#c62828"}
    a2.bar(list(sh.keys()), list(sh.values()), color=[cols[k] for k in sh])
    a2.set_title("Time spent in each trend (50 vs 200-day average, %)")
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/7_returns_regimes.png"); plt.close(fig)

    # 8. monthly returns heatmap
    m = series["monthly"] * 100
    pt = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values}).pivot(index="y", columns="m", values="r")
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(pt) + 1.6))
    lim = max(abs(np.nanmin(pt.values)), abs(np.nanmax(pt.values)))
    im = ax.imshow(pt.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(12)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_yticks(range(len(pt))); ax.set_yticklabels(pt.index)
    for (i, j), v in np.ndenumerate(pt.values):
        if not np.isnan(v): ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8)
    ax.set_title("Monthly returns (%)"); fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout(); fig.savefig(f"{CHART_DIR}/8_monthly_returns.png"); plt.close(fig)

    # 9. multi-stock comparison
    if corr is not None:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
        a1.imshow(corr.values, cmap="Blues", vmin=0, vmax=1); a1.grid(False)
        a1.set_xticks(range(len(corr))); a1.set_xticklabels(corr.columns, rotation=30, ha="right")
        a1.set_yticks(range(len(corr))); a1.set_yticklabels(corr.index)
        for (i, j), v in np.ndenumerate(corr.values): a1.text(j, i, f"{v:.2f}", ha="center", va="center")
        a1.set_title("Correlation of daily returns")
        for t, v in table.items():
            a2.scatter(v["volatility_pct"], v["cagr_pct"], s=70); a2.annotate(t, (v["volatility_pct"], v["cagr_pct"]), xytext=(5, 5), textcoords="offset points")
        a2.set_xlabel("Risk: annualized volatility (%)"); a2.set_ylabel("Return: CAGR (%)"); a2.set_title("Risk vs return")
        fig.tight_layout(); fig.savefig(f"{CHART_DIR}/9_stock_comparison.png"); plt.close(fig)

# -------------------------------------------------------------------- MAIN
def main():
    ap = argparse.ArgumentParser(description="Stock market trend prediction")
    ap.add_argument("--ticker", default="RELIANCE.NS")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--offline", action="store_true",
                    help="use synthetic data instead of downloading")
    ap.add_argument("--compare", nargs="*", default=None,
                    help="extra tickers for comparison, e.g. TCS.NS INFY.NS HDFCBANK.NS")
    ap.add_argument("--risk_free", type=float, default=0.0,
                    help="annual risk-free rate for Sharpe ratio (0.06 = 6%%)")
    args = ap.parse_args()

    raw, source = load_data(args.ticker, args.start, args.end, args.offline)
    df = preprocess(raw)
    if len(df) < 300:
        raise SystemExit(f"Need at least 300 trading days of data, got {len(df)}. Use an earlier --start date.")
    df.to_csv(os.path.join(OUT_DIR, "price_data.csv"))
    df = add_indicators(df)
    data, feature_cols = build_features(df)

    results, test, price_pred, preds, imp = train_and_evaluate(data, feature_cols)
    results["inputs"] = {"ticker": args.ticker, "start": args.start, "end": args.end,
                         "data_source": source, "rows_downloaded": int(len(raw)),
                         "features_used": feature_cols}
    make_charts(df.dropna(), test, price_pred, preds, imp, results, args.ticker)

    # ---- financial trend analysis (descriptive)
    ta, series = financial_trend_analysis(df, args.risk_free)
    corr = table = None
    if args.compare:
        cmp_res, corr, table = compare_stocks([args.ticker] + args.compare, args.start, args.end, args.offline)
        ta["comparison"] = cmp_res
    results["financial_trend_analysis"] = ta
    trend_charts(df, series, ta, args.ticker, corr, table)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Data source : {source}  ({len(raw)} rows)")
    print("Regression  :", results["regression"])
    for name, m in results["classification"].items():
        print(f"{name:20s} accuracy={m['accuracy']}  f1={m['f1']}")
    print("Baseline accuracy (always predict majority):",
          results["classification_baseline_accuracy"])
    print("Latest signal:", results["latest_signal"])
    print("Trend analysis:", {k: v for k, v in ta.items() if k in ("total_return_pct","cagr_pct","annualized_volatility_pct","sharpe_ratio","max_drawdown_pct","current_trend")})
    print("Charts saved in:", CHART_DIR)


if __name__ == "__main__":
    main()
