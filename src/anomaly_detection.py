# src/anomaly_detection.py
# Save this file inside your  src/  folder
# Run with:  python src/anomaly_detection.py

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy import stats
import os

os.makedirs("outputs", exist_ok=True)


def detect_anomalies(df):
    """Detect temperature anomalies using Z-Score + IQR, save chart and CSV."""

    # Monthly averages (less noisy than daily)
    monthly = df.resample("ME", on="date")["temperature"].mean().reset_index()
    monthly.columns = ["date", "avg_temp"]

    # ── Method 1: Z-Score ─────────────────────────────────────────────────
    monthly["z_score"]       = stats.zscore(monthly["avg_temp"])
    monthly["anomaly_zscore"] = monthly["z_score"].abs() > 2.5

    # ── Method 2: IQR ─────────────────────────────────────────────────────
    Q1    = monthly["avg_temp"].quantile(0.25)
    Q3    = monthly["avg_temp"].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    monthly["anomaly_iqr"] = (monthly["avg_temp"] < lower) | \
                              (monthly["avg_temp"] > upper)

    # Flag if EITHER method agrees
    monthly["anomaly"] = monthly["anomaly_zscore"] | monthly["anomaly_iqr"]

    normal    = monthly[~monthly["anomaly"]]
    anomalies = monthly[monthly["anomaly"]]

    print("=== ANOMALY DETECTION RESULTS ===")
    print(f"Total months    : {len(monthly)}")
    print(f"Anomalies found : {len(anomalies)}")
    print(f"IQR bounds      : lower={lower:.2f}°C  upper={upper:.2f}°C")

    if len(anomalies) > 0:
        print("\nTop anomaly months:")
        print(anomalies[["date", "avg_temp", "z_score"]]
              .sort_values("z_score", key=abs, ascending=False)
              .head(10).to_string(index=False))

    # ── Chart ─────────────────────────────────────────────────────────────
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=normal["date"], y=normal["avg_temp"],
        mode="lines+markers", name="Normal",
        line=dict(color="#aaaaaa", width=1.2),
        marker=dict(size=3, color="#888")
    ))

    if len(anomalies) > 0:
        fig.add_trace(go.Scatter(
            x=anomalies["date"], y=anomalies["avg_temp"],
            mode="markers", name="Anomaly",
            marker=dict(size=10, color="#E24B4A", symbol="x-open",
                        line=dict(width=2, color="#E24B4A"))
        ))

    fig.add_hline(y=upper, line_dash="dot", line_color="#E8593C",
                  annotation_text=f"Upper IQR: {upper:.1f}°C")
    fig.add_hline(y=lower, line_dash="dot", line_color="#3B8BD4",
                  annotation_text=f"Lower IQR: {lower:.1f}°C")

    fig.update_layout(
        title="Climate Anomaly Detection (Z-Score + IQR)",
        xaxis_title="Date",
        yaxis_title="Monthly Avg Temperature (°C)",
        height=450
    )
    fig.write_html("outputs/anomaly_detection.html")
    print("Saved → outputs/anomaly_detection.html")

    # Save anomaly table
    anomalies[["date", "avg_temp", "z_score"]].to_csv(
        "outputs/anomaly_summary.csv", index=False)
    print("Saved → outputs/anomaly_summary.csv")

    return monthly, anomalies


if __name__ == "__main__":
    df = pd.read_csv("data/climate_clean.csv")
    df["date"] = pd.to_datetime(df["date"])
    detect_anomalies(df)
