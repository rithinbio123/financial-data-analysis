# Financial Trend Analysis and Stock Market Trend Prediction using Python

## Inputs
| Input | Example | Meaning |
|---|---|---|
| `--ticker` | `RELIANCE.NS` | Stock symbol (NSE stocks end with `.NS`, e.g. `TCS.NS`, `INFY.NS`) |
| `--start`  | `2019-01-01`  | Start date of historical data |
| `--end`    | `2025-12-31`  | End date of historical data |
| `--compare`| `TCS.NS INFY.NS` | (optional) more stocks for the comparison part |
| `--risk_free` | `0.06` | (optional) annual risk-free rate for the Sharpe ratio |
| `--offline`| (flag)        | Use synthetic demo data when there is no internet |

## Outputs
- `charts/` : price + indicators, RSI/MACD, actual vs predicted, confusion matrix, feature importance
- `results.json` : all metrics, feature importances and the latest UP/DOWN signal
- `price_data.csv` : cleaned OHLCV data used

## Run
    pip install -r requirements.txt
    python stock_trend_prediction.py --ticker RELIANCE.NS --start 2019-01-01 --end 2025-12-31
    python make_showcase.py          # builds showcase.html from the latest results

## Financial trend analysis (what supports the title)
Total return and CAGR, daily returns, annualized volatility, Sharpe ratio, maximum drawdown,
best/worst day, trend regimes from the 50 and 200-day averages (golden/death cross),
monthly and yearly returns, and (with `--compare`) correlation, risk vs return and
portfolio diversification. Charts 6 to 9.

## Method (matches the internship diary)
Data collection (yfinance) -> cleaning -> indicators (SMA, EMA, RSI, MACD, Bollinger)
-> lag/return/volatility features -> time-ordered 80/20 split -> Linear Regression
(next-day price), Logistic Regression and Random Forest (UP/DOWN) -> MAE, RMSE, R2,
accuracy, precision, recall, F1, confusion matrix.

## Note
Stock direction is very hard to predict. Always compare accuracy with the baseline
(always guessing the majority class) and do not use this for real trading decisions.
