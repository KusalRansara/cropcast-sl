"""
generate_synthetic_climate.py
------------------------------
Creates a realistic synthetic climate dataset for Sri Lanka districts
based on known climatological patterns.

Run fetch_climate.py on a machine with internet to get real NASA POWER data.
This script is a fallback for offline/testing use.

Sri Lanka climate zones:
  Wet zone    (West/South)     : high rainfall, humid
  Dry zone    (North/East)     : seasonal, lower rainfall
  Intermediate (Centre/hills)  : moderate
  Highland    (Nuwara Eliya)   : cool, high rainfall
"""

import os
import numpy as np
import pandas as pd

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

np.random.seed(42)

# ── District climate profiles ─────────────────────────────────────────────────
# (zone, maha_rain_mm, yala_rain_mm, maha_temp, yala_temp, humidity)
PROFILES = {
    # Wet zone
    "COLOMBO":       ("wet",   900,  700, 27.5, 28.5, 79),
    "GAMPAHA":       ("wet",   850,  680, 27.8, 28.8, 77),
    "KALUTARA":      ("wet",  1100,  750, 27.2, 28.2, 82),
    "GALLE":         ("wet",  1050,  700, 27.0, 27.8, 83),
    "MATARA":        ("wet",   950,  650, 27.1, 27.9, 82),
    "RATNAPURA":     ("wet",  1400,  900, 26.5, 27.5, 85),
    "KEGALLE":       ("wet",  1100,  800, 26.8, 27.8, 83),
    # Dry zone
    "JAFFNA":        ("dry",   680,  200, 28.5, 31.5, 68),
    "MANNAR":        ("dry",   750,  250, 29.0, 32.0, 67),
    "VAVUNIYA":      ("dry",   850,  350, 28.0, 31.0, 70),
    "KILLINOCHCHI":  ("dry",   800,  300, 28.2, 31.2, 69),
    "MULLATIVU":     ("dry",   900,  500, 27.8, 30.0, 74),
    "ANURADHAPURA":  ("dry",   900,  450, 28.2, 30.5, 72),
    "POLONNARUWA":   ("dry",   950,  500, 28.5, 30.8, 71),
    "BATTICALOA":    ("dry",  1050,  450, 27.8, 30.2, 76),
    "AMPARA":        ("dry",  1100,  550, 27.5, 29.8, 77),
    "TRINCOMALEE":   ("dry",   950,  400, 28.8, 31.5, 73),
    "HAMBANTOTA":    ("dry",   700,  400, 28.0, 29.5, 73),
    "PUTTALAM":      ("dry",   850,  350, 28.5, 31.0, 72),
    # Intermediate zone
    "KURUNEGALA":    ("int",   950,  600, 27.5, 29.5, 76),
    "MATALE":        ("int",  1000,  650, 26.8, 28.5, 78),
    "KANDY":         ("int",  1150,  700, 25.5, 27.0, 80),
    "BADULLA":       ("int",  1050,  700, 22.5, 24.0, 78),
    "MONARAGALA":    ("int",  1000,  650, 26.5, 28.0, 76),
    # Highland
    "NUWARA ELIYA":  ("high", 1800, 1200, 15.5, 17.0, 86),
}

SEASON_MONTHS = {"Maha": [10,11,12,1,2,3], "Yala": [4,5,6,7,8,9]}

def make_climate_row(district, year, season, profile):
    zone, maha_rain, yala_rain, maha_temp, yala_temp, hum = profile

    base_rain = maha_rain if season == "Maha" else yala_rain
    base_temp = maha_temp if season == "Maha" else yala_temp

    # Long-term trend: slight warming (+0.02°C/yr), slight rainfall variability
    yr_offset = year - 1981
    temp_trend = yr_offset * 0.018

    # Inter-annual variability (ENSO-like)
    rain_noise = np.random.normal(0, base_rain * 0.12)
    temp_noise = np.random.normal(0, 0.4)
    hum_noise  = np.random.normal(0, 2.5)

    # Occasional drought years
    if np.random.rand() < 0.08:
        rain_noise -= base_rain * 0.25

    rainfall_mm  = max(50, round(base_rain + rain_noise, 1))
    temp_avg     = round(base_temp + temp_trend + temp_noise, 2)
    temp_max     = round(temp_avg + np.random.uniform(3.5, 5.5), 2)
    temp_min     = round(temp_avg - np.random.uniform(3.0, 5.0), 2)
    humidity_pct = round(min(98, max(45, hum + hum_noise)), 1)

    return {
        "district":     district,
        "year":         year,
        "season":       season,
        "rainfall_mm":  rainfall_mm,
        "temp_avg_c":   temp_avg,
        "temp_max_c":   temp_max,
        "temp_min_c":   temp_min,
        "humidity_pct": humidity_pct,
    }

def main():
    rows = []
    for district, profile in PROFILES.items():
        for year in range(1979, 2025):
            for season in ["Maha", "Yala"]:
                rows.append(make_climate_row(district, year, season, profile))

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "climate_data.csv")
    df.to_csv(out_path, index=False)
    print(f"✓ Synthetic climate data: {len(df)} rows → {out_path}")
    print(df.groupby("season")[["rainfall_mm","temp_avg_c","humidity_pct"]].mean().round(1))
    return df

if __name__ == "__main__":
    main()
