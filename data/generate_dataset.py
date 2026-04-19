import pandas as pd
import numpy as np
import os

np.random.seed(42)

dates = pd.date_range(start="1994-01-01", end="2023-12-31", freq="D")
n = len(dates)

# np.array(..., dtype=int) guarantees plain writable numpy arrays
months = np.array(dates.month,     dtype=int)
years  = np.array(dates.year,      dtype=int)
days   = np.array(dates.dayofyear, dtype=int)

# Temperature — np.empty + np.copyto guarantees writeable memory
seasonal_temp = 15 + 12 * np.sin(2 * np.pi * (days - 80) / 365)
year_offset   = years - 1994
trend_temp    = 0.03 * year_offset
noise_temp    = np.random.normal(0, 3, n)

temperature = np.empty(n, dtype=float)
np.copyto(temperature, seasonal_temp + trend_temp + noise_temp)

# Inject anomaly spikes — works because np.empty always gives writeable array
anomaly_idx  = np.random.choice(n, 30, replace=False)
anomaly_vals = np.random.uniform(8, 15, 30)
temperature[anomaly_idx] += anomaly_vals

# Rainfall
seasonal_rain = np.where((months >= 6) & (months <= 9), 8.0, 2.0)
rainfall      = np.clip(np.random.exponential(seasonal_rain, n), 0, 200)

# Humidity
humidity = np.clip(
    40 + 30 * np.sin(2 * np.pi * (days - 60) / 365) + np.random.normal(0, 8, n),
    10, 99
)

# Wind speed
wind_speed = np.clip(np.abs(np.random.normal(15, 7, n)), 0, 80)

# Season labels using a dictionary — no pd.cut, no loops issues
season_map = {
    12: "Winter", 1: "Winter",  2: "Winter",
    3:  "Spring", 4: "Spring",  5: "Spring",
    6:  "Summer", 7: "Summer",  8: "Summer",
    9:  "Autumn", 10: "Autumn", 11: "Autumn"
}
seasons = [season_map[m] for m in months]

# Build DataFrame
df = pd.DataFrame({
    "date"       : dates,
    "year"       : years,
    "month"      : months,
    "day"        : days,
    "temperature": np.round(temperature, 2),
    "rainfall"   : np.round(rainfall,    2),
    "humidity"   : np.round(humidity,    1),
    "wind_speed" : np.round(wind_speed,  1),
    "season"     : seasons
})

# Make sure data/ folder exists before saving
os.makedirs("data", exist_ok=True)
df.to_csv("data/climate_data.csv", index=False)

print(f"Dataset created: {len(df)} rows")
print(df.head())