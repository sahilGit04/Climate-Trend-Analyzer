# src/eda.py
# Save this file inside your  src/  folder
# Run with:  python src/eda.py

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

os.makedirs("outputs", exist_ok=True)


def run_eda(df):
    """Generate and save all EDA charts to outputs/ folder."""

    # ── 1. Monthly average temperature ───────────────────────────────────
    monthly_avg = df.groupby("month")["temperature"].mean().reset_index()
    monthly_avg["month_name"] = pd.to_datetime(
        monthly_avg["month"], format="%m").dt.strftime("%b")

    fig1 = px.bar(
        monthly_avg, x="month_name", y="temperature",
        title="Average Temperature by Month (All Years)",
        labels={"temperature": "Avg Temp (°C)", "month_name": "Month"},
        color="temperature",
        color_continuous_scale="RdYlBu_r"
    )
    fig1.write_html("outputs/monthly_avg_temp.html")
    print("Saved → outputs/monthly_avg_temp.html")

    # ── 2. Yearly temperature + rainfall overview ─────────────────────────
    yearly_avg = df.groupby("year").agg(
        avg_temp   = ("temperature", "mean"),
        total_rain = ("rainfall",    "sum"),
        avg_humid  = ("humidity",    "mean")
    ).reset_index()

    fig2 = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Yearly Average Temperature", "Yearly Total Rainfall"),
        shared_xaxes=True
    )
    fig2.add_trace(go.Scatter(
        x=yearly_avg["year"], y=yearly_avg["avg_temp"],
        mode="lines+markers", name="Avg Temp",
        line=dict(color="#E8593C", width=2)), row=1, col=1)
    fig2.add_trace(go.Bar(
        x=yearly_avg["year"], y=yearly_avg["total_rain"],
        name="Total Rain", marker_color="#3B8BD4"), row=2, col=1)
    fig2.update_layout(title="30-Year Climate Overview", height=600)
    fig2.write_html("outputs/yearly_climate_overview.html")
    print("Saved → outputs/yearly_climate_overview.html")

    # ── 3. Seasonal box plots ─────────────────────────────────────────────
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    df["season"] = pd.Categorical(df["season"], categories=season_order, ordered=True)

    fig3 = px.box(
        df, x="season", y="temperature",
        title="Temperature Distribution by Season",
        color="season",
        color_discrete_map={
            "Winter": "#3B8BD4", "Spring": "#63991A",
            "Summer": "#E8593C", "Autumn": "#BA7517"
        }
    )
    fig3.write_html("outputs/seasonal_boxplot.html")
    print("Saved → outputs/seasonal_boxplot.html")

    # ── 4. Correlation heatmap ────────────────────────────────────────────
    corr = df[["temperature", "rainfall", "humidity", "wind_speed"]].corr()
    fig4 = px.imshow(
        corr, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap"
    )
    fig4.write_html("outputs/correlation_heatmap.html")
    print("Saved → outputs/correlation_heatmap.html")

    return yearly_avg


if __name__ == "__main__":
    df = pd.read_csv("data/climate_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    run_eda(df)
    print("EDA complete.")
