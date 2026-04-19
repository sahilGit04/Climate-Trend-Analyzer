# src/data_cleaning.py
# Save this file inside your  src/  folder
# Run with:  python src/data_cleaning.py

import pandas as pd
import numpy as np
import os

os.makedirs("data",    exist_ok=True)
os.makedirs("outputs", exist_ok=True)


def load_and_clean(filepath="data/climate_data.csv"):
    """Load raw CSV, clean it, save climate_clean.csv, return DataFrame."""

    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])   # parse separately — safer than parse_dates arg

    print("=== RAW DATA OVERVIEW ===")
    print(f"Shape : {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    print(f"\nData types:\n{df.dtypes}")

    # ── Fill missing values ───────────────────────────────────────────────
    for col in ["temperature", "humidity"]:
        median_by_month = df.groupby("month")[col].transform("median")
        df[col] = df[col].fillna(median_by_month)

    df["rainfall"]   = df["rainfall"].fillna(0)
    df["wind_speed"] = df["wind_speed"].fillna(df["wind_speed"].median())

    # ── Remove physically impossible values ───────────────────────────────
    df = df[df["temperature"].between(-50, 60)]
    df = df[df["humidity"].between(0, 100)]
    df = df[df["rainfall"]   >= 0]
    df = df[df["wind_speed"] >= 0]

    # ── Add helper columns ────────────────────────────────────────────────
    df["month_name"] = df["date"].dt.strftime("%B")
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)

    df = df.sort_values("date").reset_index(drop=True)

    print("\n=== AFTER CLEANING ===")
    print(f"Shape          : {df.shape}")
    print(f"Total nulls    : {df.isnull().sum().sum()}")

    df.to_csv("data/climate_clean.csv", index=False)
    print("Saved → data/climate_clean.csv")
    return df


if __name__ == "__main__":
    df = load_and_clean()
    print(df.describe().round(2))
