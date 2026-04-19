# src/forecasting.py
# Save this file inside your  src/  folder
# Run with:  python src/forecasting.py

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
import os

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


def run_forecasting(df):
    """Forecast temperature 2024-2028 using Linear Regression + ARIMA."""

    # ── Yearly averages for Linear Regression ────────────────────────────
    yearly  = df.groupby("year")["temperature"].mean().reset_index()
    X_train = yearly["year"].values.reshape(-1, 1)
    y_train = yearly["temperature"].values

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    future_years = np.arange(2024, 2029).reshape(-1, 1)
    lr_forecast  = lr_model.predict(future_years)

    mae  = mean_absolute_error(y_train, lr_model.predict(X_train))
    rmse = np.sqrt(mean_squared_error(y_train, lr_model.predict(X_train)))

    print("=== FORECASTING RESULTS ===")
    print(f"Linear Regression MAE : {mae:.4f}°C")
    print(f"Linear Regression RMSE: {rmse:.4f}°C")
    print("\nLinear Regression Forecast:")
    for yr, fc in zip(range(2024, 2029), lr_forecast):
        print(f"  {yr}: {fc:.2f}°C")

    # ── ARIMA on monthly data ─────────────────────────────────────────────
    monthly = df.resample("ME", on="date")["temperature"].mean()

    arima_model = ARIMA(monthly, order=(2, 1, 2))
    arima_fit   = arima_model.fit()
    arima_fcast = arima_fit.forecast(steps=60)    # 60 months = 5 years

    # Convert 60 monthly forecasts → 5 yearly averages for the chart
    arima_yearly = arima_fcast.values.reshape(5, 12).mean(axis=1)

    print("\nARIMA Yearly Forecast:")
    for yr, fc in zip(range(2024, 2029), arima_yearly):
        print(f"  {yr}: {fc:.2f}°C")

    # ── Chart ─────────────────────────────────────────────────────────────
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=yearly["year"], y=yearly["temperature"],
        mode="lines+markers", name="Historical Annual Avg",
        line=dict(color="#3B8BD4", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=list(range(2024, 2029)), y=lr_forecast,
        mode="lines+markers", name="Linear Regression Forecast",
        line=dict(color="#E8593C", width=2, dash="dash"),
        marker=dict(size=8, symbol="diamond")
    ))
    fig.add_trace(go.Scatter(
        x=list(range(2024, 2029)), y=arima_yearly,
        mode="lines+markers", name="ARIMA Forecast",
        line=dict(color="#BA7517", width=2, dash="dot"),
        marker=dict(size=8, symbol="circle")
    ))
    fig.add_vrect(
        x0=2023.5, x1=2028.5,
        fillcolor="lightyellow", opacity=0.3,
        annotation_text="Forecast window"
    )
    fig.update_layout(
        title="Temperature Forecast: 2024–2028",
        xaxis_title="Year",
        yaxis_title="Average Temperature (°C)",
        height=450
    )
    fig.write_html("outputs/temperature_forecast.html")
    print("Saved → outputs/temperature_forecast.html")

    return lr_forecast, arima_fcast


if __name__ == "__main__":
    df = pd.read_csv("data/climate_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    run_forecasting(df)
