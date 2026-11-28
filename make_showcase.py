"""Builds showcase.html (inputs + outputs) from results.json and charts/."""
import base64, json, os
D = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(D, "results.json")))
def img(n):
    b = base64.b64encode(open(os.path.join(D, "charts", n), "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{n}">'
i, reg, cl, sig = r["inputs"], r["regression"], r["classification"], r["latest_signal"]
ta = r["financial_trend_analysis"]
yr = "".join(f"<tr><td>{y}</td><td>{v}%</td></tr>" for y, v in ta["yearly_returns_pct"].items())
reg_share = ", ".join(f"{k} {v}%" for k, v in ta["time_in_regime_pct"].items())
cmp_html = ""
if "comparison" in ta:
    c = ta["comparison"]
    cr = "".join(f"<tr><td>{t}</td><td>{v['cagr_pct']}%</td><td>{v['volatility_pct']}%</td></tr>" for t, v in c["stocks"].items())
    cmp_html = (f"<h3>Multi-stock comparison</h3><div style='overflow-x:auto'><table><tr><th>Stock</th><th>CAGR</th><th>Volatility</th></tr>{cr}</table></div>"
                f"<p>Equal-weight portfolio volatility: <b>{c['equal_weight_portfolio_volatility_pct']}%</b> vs average single-stock volatility <b>{c['average_single_stock_volatility_pct']}%</b> (diversification effect).</p>"
                + img("9_stock_comparison.png"))
def card(l, v): return f'<div class="card">{l}<b>{v}</b></div>'
ta_cards = "".join([card("Total return", f"{ta['total_return_pct']}%"), card("CAGR", f"{ta['cagr_pct']}%"),
    card("Annual volatility", f"{ta['annualized_volatility_pct']}%"), card("Sharpe ratio", ta['sharpe_ratio']),
    card("Max drawdown", f"{ta['max_drawdown_pct']}%"), card("Positive days", f"{ta['positive_days_pct']}%"),
    card("Best day", f"{ta['best_day_pct']}%"), card("Worst day", f"{ta['worst_day_pct']}%"),
    card("Current trend", ta['current_trend'])])
ta_html = f'''<h2>Financial Trend Analysis</h2>
<p>This part describes how the stock has actually behaved over {ta['period_years']} years. It supports the prediction part by showing the trend, risk and return the models work with.</p>
<div class="grid">{ta_cards}</div>
<p>Time spent in each trend (50-day vs 200-day average): {reg_share}.<br>
Latest golden crosses: {", ".join(ta['golden_crosses']) or "none"} | Latest death crosses: {", ".join(ta['death_crosses']) or "none"}</p>
{img("6_cumulative_drawdown.png")}{img("7_returns_regimes.png")}{img("8_monthly_returns.png")}
<h3>Yearly returns</h3><table><tr><th>Year</th><th>Return</th></tr>{yr}</table>{cmp_html}'''
rows = "".join(f"<tr><td>{k}</td><td>{v['accuracy']}</td><td>{v['precision']}</td><td>{v['recall']}</td><td>{v['f1']}</td></tr>" for k, v in cl.items())
note = ("<p class='warn'>This page was generated from SYNTHETIC demo data. Run the script with a real ticker, then run make_showcase.py again.</p>" if i["data_source"] == "synthetic" else "")
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Financial Trend Analysis and Stock Market Trend Prediction</title><style>
:root{{--bg:#fff;--fg:#1c2330;--card:#f3f6fb;--ac:#2a6fdb;--bd:#d9e0ec}}
@media(prefers-color-scheme:dark){{:root{{--bg:#12161d;--fg:#e8edf5;--card:#1b222d;--ac:#6ea2ff;--bd:#2d3748}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,Segoe UI,Arial,sans-serif;line-height:1.5}}
main{{max-width:980px;margin:auto;padding:24px 16px}}h1{{margin:0 0 4px}}h2{{margin-top:32px;color:var(--ac)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px}}
.card b{{display:block;font-size:1.4rem}}img{{max-width:100%;border-radius:8px;border:1px solid var(--bd);background:#fff}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid var(--bd);padding:8px;text-align:left}}
.warn{{background:#fff3cd;color:#5c4400;padding:10px;border-radius:8px}}.up{{color:#1a8f3c}}.down{{color:#c62828}}
</style></head><body><main>
<h1>Financial Trend Analysis and Stock Market Trend Prediction</h1><p>Python | pandas | scikit-learn | matplotlib</p>{note}
<h2>Project Inputs</h2><div class="grid">
<div class="card">Ticker<b>{i['ticker']}</b></div><div class="card">From<b>{i['start']}</b></div>
<div class="card">To<b>{i['end']}</b></div><div class="card">Data source<b>{i['data_source']}</b></div>
<div class="card">Rows used<b>{i['rows_downloaded']}</b></div><div class="card">Features<b>{len(i['features_used'])}</b></div></div>
<p>Features: {", ".join(i['features_used'])}</p>
<h2>Project Outputs</h2><p>Part A: Financial Trend Analysis (below, first) and Part B: Stock Market Trend Prediction.</p>{ta_html}<h2>Stock Market Trend Prediction</h2><div class="grid">
<div class="card">Latest close ({sig['date']})<b>{sig['last_close']}</b></div>
<div class="card">Predicted next close<b>{sig['predicted_next_close']}</b></div>
<div class="card">Trend signal<b class="{sig['trend'].lower()}">{sig['trend']} ({sig['probability_up']:.0%} up)</b></div></div>
<h2>Price prediction (Linear Regression)</h2><div class="grid">
<div class="card">MAE<b>{reg['MAE']}</b></div><div class="card">RMSE<b>{reg['RMSE']}</b></div>
<div class="card">R&sup2;<b>{reg['R2']}</b></div><div class="card">Naive baseline MAE<b>{reg['naive_baseline_MAE']}</b></div></div>
<h2>Trend prediction (UP / DOWN)</h2><div style="overflow-x:auto"><table><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>{rows}</table></div>
<p>Baseline accuracy (always guess the majority class): <b>{r['classification_baseline_accuracy']}</b></p>
<h2>Charts</h2>{img("1_price_indicators.png")}{img("2_rsi_macd.png")}{img("3_actual_vs_predicted.png")}
<div class="grid">{img("4_confusion_matrix.png")}{img("5_feature_importance.png")}</div>
<p><small>Educational project. Not financial advice.</small></p></main></body></html>"""
open(os.path.join(D, "showcase.html"), "w", encoding="utf-8").write(html)
print("showcase.html created")
