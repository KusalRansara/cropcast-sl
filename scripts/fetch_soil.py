"""
fetch_soil.py
-------------
Fetches soil properties from SoilGrids (ISRIC) REST API.
Run on a machine with internet access.

Properties fetched per district:
  phh2o  – Soil pH in H2O (0-5cm depth)
  clay   – Clay content % (0-5cm)
  soc    – Soil organic carbon (g/kg)
  sand   – Sand content %

Output: data/soil_data.csv
"""

import os, json, time
import urllib.request
import pandas as pd
import numpy as np

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data")

DISTRICT_COORDS = {
    "AMPARA":(7.2753,81.6747),"ANURADHAPURA":(8.3114,80.4037),
    "BADULLA":(6.9934,81.0550),"BATTICALOA":(7.7102,81.6924),
    "COLOMBO":(6.9271,79.8612),"GALLE":(6.0535,80.2210),
    "GAMPAHA":(7.0873,79.9995),"HAMBANTOTA":(6.1241,81.1185),
    "JAFFNA":(9.6615,80.0255),"KALUTARA":(6.5854,80.0000),
    "KANDY":(7.2906,80.6337),"KEGALLE":(7.2513,80.3464),
    "KILLINOCHCHI":(9.3803,80.3770),"KURUNEGALA":(7.4675,80.3647),
    "MANNAR":(8.9810,79.9044),"MATALE":(7.4675,80.6234),
    "MATARA":(5.9549,80.5550),"MONARAGALA":(6.8728,81.3507),
    "MULLATIVU":(9.2671,80.8142),"NUWARA ELIYA":(6.9497,80.7891),
    "POLONNARUWA":(7.9403,81.0188),"PUTTALAM":(8.0362,79.8283),
    "RATNAPURA":(6.6828,80.4125),"TRINCOMALEE":(8.5874,81.2152),
    "VAVUNIYA":(8.7514,80.4979),
}

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
PROPERTIES    = ["phh2o", "clay", "soc", "sand"]
DEPTH         = "0-5cm"

def fetch_soil(lat, lon):
    props = ",".join(PROPERTIES)
    url   = f"{SOILGRIDS_URL}?lon={lon}&lat={lat}&property={props}&depth={DEPTH}&value=mean"
    req   = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())

    result = {}
    for layer in data.get("properties", {}).get("layers", []):
        prop = layer["name"]
        val  = layer["depths"][0]["values"].get("mean")
        # SoilGrids returns phh2o * 10, clay/sand in g/kg (*0.1 → %)
        if val is not None:
            if prop == "phh2o":
                result[f"soil_ph"] = round(val / 10, 2)
            elif prop in ("clay", "sand"):
                result[f"soil_{prop}_pct"] = round(val / 10, 1)
            elif prop == "soc":
                result[f"soil_organic_carbon"] = round(val / 10, 2)
    return result

def generate_fallback_soil():
    """Realistic fallback soil values for Sri Lanka districts."""
    SOIL = {
        "COLOMBO":       (5.4, 22, 4.2, 55), "GAMPAHA":   (5.6, 20, 3.8, 58),
        "KALUTARA":      (4.9, 28, 5.1, 48), "GALLE":     (5.1, 25, 4.8, 50),
        "MATARA":        (5.2, 24, 4.5, 52), "RATNAPURA": (4.8, 32, 6.2, 42),
        "KEGALLE":       (5.0, 30, 5.8, 44), "KANDY":     (5.3, 26, 5.0, 47),
        "BADULLA":       (5.5, 24, 4.6, 49), "NUWARA ELIYA":(4.7,28,7.2,40),
        "MATALE":        (5.8, 22, 3.5, 55), "KURUNEGALA":(6.1, 18, 2.8, 62),
        "ANURADHAPURA":  (6.3, 15, 2.2, 68), "POLONNARUWA":(6.4,14,2.0,70),
        "PUTTALAM":      (6.5, 12, 1.8, 74), "MANNAR":    (6.8, 10, 1.5, 78),
        "JAFFNA":        (7.0,  8, 1.2, 82), "KILLINOCHCHI":(6.6,12,1.8,75),
        "VAVUNIYA":      (6.2, 16, 2.4, 66), "MULLATIVU": (6.0, 18, 2.6, 64),
        "BATTICALOA":    (6.1, 17, 2.5, 65), "AMPARA":    (5.9, 20, 3.0, 62),
        "TRINCOMALEE":   (6.4, 13, 1.9, 72), "HAMBANTOTA":(6.7, 11, 1.6, 76),
        "MONARAGALA":    (5.7, 22, 3.2, 58),
    }
    rows = []
    for dist, (ph, clay, soc, sand) in SOIL.items():
        rows.append({"district": dist, "soil_ph": ph,
                     "soil_clay_pct": clay, "soil_organic_carbon": soc,
                     "soil_sand_pct": sand})
    return pd.DataFrame(rows)

def main():
    cache_dir = os.path.join(OUT_DIR, "_soil_cache")
    os.makedirs(cache_dir, exist_ok=True)
    rows, failed = [], []

    for district, (lat, lon) in DISTRICT_COORDS.items():
        cache_file = os.path.join(cache_dir, f"{district.replace(' ','_')}.json")
        if os.path.exists(cache_file):
            with open(cache_file) as f: result = json.load(f)
            print(f"  {district}: cached")
        else:
            try:
                result = fetch_soil(lat, lon)
                with open(cache_file, "w") as f: json.dump(result, f)
                print(f"  {district}: {result}")
                time.sleep(1)
            except Exception as e:
                print(f"  {district}: FAILED ({e}) — will use fallback")
                failed.append(district)
                continue
        rows.append({"district": district, **result})

    if failed:
        print(f"\n{len(failed)} districts failed, using fallback values for: {failed}")
        fb = generate_fallback_soil()
        fb_filtered = fb[fb["district"].isin(failed)]
        rows_df = pd.DataFrame(rows)
        df = pd.concat([rows_df, fb_filtered], ignore_index=True)
    else:
        df = pd.DataFrame(rows)

    out_path = os.path.join(OUT_DIR, "soil_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✓ Soil data: {len(df)} districts → {out_path}")
    print(df)
    return df

if __name__ == "__main__":
    main()
