# src/trend_analysis.py
# Save this file inside your  src/  folder
# Run with:  python src/trend_analysis.py

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


def run_trend_analysis(df):
    """Compute long-term trend and seasonal decomposition, save charts."""

    # ── Monthly time series ───────────────────────────────────────────────
    # 'ME' = Month End frequency (works on all recent pandas versions)
    monthly = df.resample("ME", on="date")["temperature"].mean().reset_index()
    monthly.columns = ["date", "avg_temp"]
    monthly["rolling_12m"] = monthly["avg_temp"].rolling(12, center=True).mean()

    # ── Linear regression on yearly averages ──────────────────────────────
    yearly = df.groupby("year")["temperature"].mean().reset_index()
    X = yearly["year"].values.reshape(-1, 1)
    y = yearly["temperature"].values

    model = LinearRegression()
    model.fit(X, y)

    slope = model.coef_[0]
    r_sq  = model.score(X, y)
    yearly["trend_line"] = model.predict(X)

    print("=== TREND ANALYSIS RESULTS ===")
    print(f"Warming rate    : +{slope:.4f} °C per year")
    print(f"Over 30 years   : +{slope * 30:.2f} °C total")
    print(f"R² (fit quality): {r_sq:.4f}")

    # ── Chart 1: rolling average + trend line ─────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["date"], y=monthly["avg_temp"],
        mode="lines", name="Monthly Avg",
        line=dict(color="#aaa", width=1), opacity=0.5
    ))
    fig.add_trace(go.Scatter(
        x=monthly["date"], y=monthly["rolling_12m"],
        mode="lines", name="12-Month Rolling Avg",
        line=dict(color="#E8593C", width=2.5)
    ))
    fig.add_trace(go.Scatter(
        x=yearly["year"], y=yearly["trend_line"],
        mode="lines", name=f"Linear Trend (+{slope:.3f}°C/yr)",
        line=dict(color="#3B8BD4", width=2, dash="dash")
    ))
    fig.update_layout(
        title=f"Long-Term Temperature Trend  |  Slope: {slope:.4f}°C/yr  |  R²={r_sq:.3f}",
        xaxis_title="Date / Year",
        yaxis_title="Temperature (°C)",
        height=450
    )
    fig.write_html("outputs/trend_analysis.html")
    print("Saved → outputs/trend_analysis.html")

    # ── Chart 2: seasonal decomposition ──────────────────────────────────
    ts = monthly.set_index("date")["avg_temp"].dropna()
    decomp = seasonal_decompose(ts, model="additive", period=12)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=ts.index, y=decomp.trend,
        mode="lines", name="Trend component",
        line=dict(color="#E8593C")
    ))
    fig2.add_trace(go.Scatter(
        x=ts.index, y=decomp.seasonal,
        mode="lines", name="Seasonal component",
        line=dict(color="#3B8BD4")
    ))
    fig2.add_trace(go.Scatter(
        x=ts.index, y=decomp.resid,
        mode="lines", name="Residual",
        line=dict(color="#888", width=1), opacity=0.6
    ))
    fig2.update_layout(
        title="Seasonal Decomposition of Temperature",
        height=450
    )
    fig2.write_html("outputs/seasonal_decomposition.html")
    print("Saved → outputs/seasonal_decomposition.html")

    return yearly, slope, r_sq


if __name__ == "__main__":
    df = pd.read_csv("data/climate_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    run_trend_analysis(df)
