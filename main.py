# main.py
# Save this in your ROOT project folder  (Climate-Trend-Analyzer/)
# Run with:  python main.py

import os
import sys

# Make sure src/ is importable
sys.path.insert(0, os.path.abspath("."))

os.makedirs("data",    exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("\n" + "=" * 55)
print("   CLIMATE TREND ANALYZER  —  STARTING PIPELINE")
print("=" * 55)

# ── Step 1: Generate dataset ──────────────────────────────────────────────
print("\n[1/6] Generating synthetic climate dataset...")
import pandas as pd
import numpy as np

np.random.seed(42)
dates  = pd.date_range(start="1994-01-01", end="2023-12-31", freq="D")
n      = len(dates)
months = np.array(dates.month,     dtype=int)
years  = np.array(dates.year,      dtype=int)
days   = np.array(dates.dayofyear, dtype=int)

seasonal_temp = 15 + 12 * np.sin(2 * np.pi * (days - 80) / 365)
temperature   = np.empty(n, dtype=float)
np.copyto(temperature, seasonal_temp + 0.03*(years-1994) + np.random.normal(0, 3, n))
temperature[np.random.choice(n, 30, replace=False)] += np.random.uniform(8, 15, 30)

seasonal_rain = np.where((months >= 6) & (months <= 9), 8.0, 2.0)
rainfall      = np.clip(np.random.exponential(seasonal_rain, n), 0, 200)
humidity      = np.clip(40 + 30*np.sin(2*np.pi*(days-60)/365) + np.random.normal(0,8,n), 10, 99)
wind_speed    = np.clip(np.abs(np.random.normal(15, 7, n)), 0, 80)

sm = {12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
      6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"}

raw_df = pd.DataFrame({
    "date": dates, "year": years, "month": months, "day": days,
    "temperature": np.round(temperature, 2),
    "rainfall"   : np.round(rainfall,    2),
    "humidity"   : np.round(humidity,    1),
    "wind_speed" : np.round(wind_speed,  1),
    "season"     : [sm[m] for m in months]
})
raw_df.to_csv("data/climate_data.csv", index=False)
print(f"   Dataset created: {len(raw_df)} rows  →  data/climate_data.csv")

# ── Step 2: Clean data ────────────────────────────────────────────────────
print("\n[2/6] Cleaning data...")
from src.data_cleaning import load_and_clean
df = load_and_clean()
print(f"   Clean dataset  : {len(df)} rows  →  data/climate_clean.csv")

# ── Step 3: EDA ───────────────────────────────────────────────────────────
print("\n[3/6] Running Exploratory Data Analysis...")
from src.eda import run_eda
run_eda(df)

# ── Step 4: Trend analysis ────────────────────────────────────────────────
print("\n[4/6] Running Trend Analysis...")
from src.trend_analysis import run_trend_analysis
run_trend_analysis(df)

# ── Step 5: Anomaly detection ─────────────────────────────────────────────
print("\n[5/6] Running Anomaly Detection...")
from src.anomaly_detection import detect_anomalies
detect_anomalies(df)

# ── Step 6: Forecasting ───────────────────────────────────────────────────
print("\n[6/6] Running Forecasting...")
from src.forecasting import run_forecasting
run_forecasting(df)

print("\n" + "=" * 55)
print("   ALL OUTPUTS SAVED TO  outputs/  FOLDER")
print("   Launching dashboard...")
print("   Open browser at:  http://127.0.0.1:8050")
print("=" * 55 + "\n")

# ── Launch dashboard ──────────────────────────────────────────────────────
os.system("python app/dashboard.py")
