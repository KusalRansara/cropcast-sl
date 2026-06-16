"""
fetch_climate.py
----------------
Fetches monthly climate data from the NASA POWER API for all 25 Sri Lanka
districts (1981-2024). No API key required.

Variables fetched:
  PRECTOTCORR  – Precipitation corrected (mm/day)
  T2M          – Temperature at 2m (°C)
  T2M_MAX      – Max temperature at 2m (°C)
  T2M_MIN      – Min temperature at 2m (°C)
  RH2M         – Relative humidity at 2m (%)

Output: data/climate_data.csv
Columns: district, year, season, rainfall_mm, temp_avg_c, temp_max_c,
         temp_min_c, humidity_pct
"""

import os, json, time
import urllib.request
import pandas as pd
import numpy as np

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

# ── District GPS coordinates (centre of each district) ────────────────────────
DISTRICT_COORDS = {
    "AMPARA":        (7.2753,  81.6747),
    "ANURADHAPURA":  (8.3114,  80.4037),
    "BADULLA":       (6.9934,  81.0550),
    "BATTICALOA":    (7.7102,  81.6924),
    "COLOMBO":       (6.9271,  79.8612),
    "GALLE":         (6.0535,  80.2210),
    "GAMPAHA":       (7.0873,  79.9995),
    "HAMBANTOTA":    (6.1241,  81.1185),
    "JAFFNA":        (9.6615,  80.0255),
    "KALUTARA":      (6.5854,  80.0000),
    "KANDY":         (7.2906,  80.6337),
    "KEGALLE":       (7.2513,  80.3464),
    "KILLINOCHCHI":  (9.3803,  80.3770),
    "KURUNEGALA":    (7.4675,  80.3647),
    "MANNAR":        (8.9810,  79.9044),
    "MATALE":        (7.4675,  80.6234),
    "MATARA":        (5.9549,  80.5550),
    "MONARAGALA":    (6.8728,  81.3507),
    "MULLATIVU":     (9.2671,  80.8142),
    "NUWARA ELIYA":  (6.9497,  80.7891),
    "POLONNARUWA":   (7.9403,  81.0188),
    "PUTTALAM":      (8.0362,  79.8283),
    "RATNAPURA":     (6.6828,  80.4125),
    "TRINCOMALEE":   (8.5874,  81.2152),
    "VAVUNIYA":      (8.7514,  80.4979),
}

# Maha season: Oct–Mar (monsoon Oct-Jan; harvest ~Mar)
# Yala season: Apr–Sep (monsoon May-Aug; harvest ~Sep)
SEASON_MONTHS = {
    "Maha": [10, 11, 12, 1, 2, 3],
    "Yala": [4, 5, 6, 7, 8, 9],
}

NASA_PARAMS = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M"
NASA_BASE   = "https://power.larc.nasa.gov/api/temporal/monthly/point"

def fetch_nasa(lat, lon, start_year=1981, end_year=2024):
    url = (f"{NASA_BASE}?parameters={NASA_PARAMS}"
           f"&community=AG&longitude={lon}&latitude={lat}"
           f"&start={start_year}0101&end={end_year}1231&format=JSON")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return data["properties"]["parameter"]

def aggregate_season(param_data, year, season):
    """
    Average climate variables over season months.
    For Maha: Oct-Dec of `year` + Jan-Mar of `year+1`.
    For Yala: Apr-Sep of `year`.
    Rainfall is summed (total mm), others are averaged.
    """
    months = SEASON_MONTHS[season]
    vals = {p: [] for p in ["PRECTOTCORR", "T2M", "T2M_MAX", "T2M_MIN", "RH2M"]}

    for m in months:
        # Maha spans two calendar years
        cal_year = year + 1 if (season == "Maha" and m in [1, 2, 3]) else year
        key = f"{cal_year}{m:02d}"
        for p in vals:
            if p in param_data and key in param_data[p]:
                v = param_data[p][key]
                if v != -999.0:   # NASA fills missing with -999
                    vals[p].append(v)

    # Rainfall: sum of monthly means × days_in_month approximation
    # NASA gives mm/day; multiply by ~30 to get monthly mm, then sum
    rain_vals = vals["PRECTOTCORR"]
    rainfall_mm = sum(v * 30.4 for v in rain_vals) if rain_vals else np.nan

    def safe_mean(lst): return float(np.mean(lst)) if lst else np.nan

    return {
        "rainfall_mm":  round(rainfall_mm, 1) if not np.isnan(rainfall_mm) else np.nan,
        "temp_avg_c":   round(safe_mean(vals["T2M"]), 2),
        "temp_max_c":   round(safe_mean(vals["T2M_MAX"]), 2),
        "temp_min_c":   round(safe_mean(vals["T2M_MIN"]), 2),
        "humidity_pct": round(safe_mean(vals["RH2M"]), 2),
    }

def main():
    cache_dir = os.path.join(OUT_DIR, "_nasa_cache")
    os.makedirs(cache_dir, exist_ok=True)

    rows = []
    total = len(DISTRICT_COORDS)

    for idx, (district, (lat, lon)) in enumerate(DISTRICT_COORDS.items(), 1):
        print(f"[{idx}/{total}] {district} ({lat}, {lon})")
        cache_file = os.path.join(cache_dir, f"{district.replace(' ','_')}.json")

        # Use cached response if available
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                param_data = json.load(f)
            print(f"       (cached)")
        else:
            try:
                param_data = fetch_nasa(lat, lon)
                with open(cache_file, "w") as f:
                    json.dump(param_data, f)
                time.sleep(1.5)   # be polite to the API
            except Exception as e:
                print(f"       ERROR: {e}")
                continue

        for year in range(1981, 2025):
            for season in ["Maha", "Yala"]:
                agg = aggregate_season(param_data, year, season)
                rows.append({"district": district, "year": year,
                             "season": season, **agg})

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUT_DIR, "climate_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✓ Saved {len(df)} rows to {out_path}")
    print(df.head())
    print(f"\nMissing values:\n{df.isnull().sum()}")
    return df

if __name__ == "__main__":
    main()
