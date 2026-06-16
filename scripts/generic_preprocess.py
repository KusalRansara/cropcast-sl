"""
generic_preprocess.py
---------------------
Processes uploaded data files for Tea, Rubber, and Coconut crops.

Expected file format for each crop (Excel or CSV):
  Option A - Long format:   district | year | value | (season)
  Option B - Wide format:   district as rows, years as columns

Place files in: data/raw/<crop>/
Output: data/processed_<crop>.csv

Run:  python scripts/generic_preprocess.py --crop tea
"""

import os, sys, argparse
import pandas as pd
import numpy as np

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "data")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_district, to_numeric, merge_climate_soil

KNOWN_DISTRICTS = {
    "AMPARA","ANURADHAPURA","BADULLA","BATTICALOA","COLOMBO","GALLE","GAMPAHA",
    "HAMBANTOTA","JAFFNA","KALUTARA","KANDY","KEGALLE","KILLINOCHCHI","KURUNEGALA",
    "MANNAR","MATALE","MATARA","MONARAGALA","MULLATIVU","NUWARA ELIYA","POLONNARUWA",
    "PUTTALAM","RATNAPURA","TRINCOMALEE","VAVUNIYA"
}

def detect_format(df_raw):
    """Detect if file is long or wide format."""
    cols = [str(c).strip().upper() for c in df_raw.columns]
    if any(c in ("DISTRICT","YEAR","VALUE","PRODUCTION","YIELD","EXTENT") for c in cols):
        return "long"
    # Check if column names look like years
    year_cols = sum(1 for c in df_raw.columns if str(c).strip().isdigit()
                    and 1970 <= int(str(c).strip()) <= 2030)
    return "wide" if year_cols >= 5 else "long"

def load_long(path, metric_name, season="Annual"):
    """Load a long-format file."""
    df = pd.read_excel(path) if str(path).endswith('.xlsx') else pd.read_csv(path)
    df.columns = [c.strip().upper() for c in df.columns]

    # Find district and year columns
    dist_col = next((c for c in df.columns if "DISTRICT" in c), None)
    year_col = next((c for c in df.columns if "YEAR" in c), None)
    val_col  = next((c for c in df.columns
                     if any(k in c for k in ["VALUE","PRODUCTION","YIELD","EXTENT","QUANTITY"])), None)
    if not val_col:
        val_col = [c for c in df.columns if c not in (dist_col, year_col)][0]

    df = df.rename(columns={dist_col:"district", year_col:"year", val_col:"value"})
    df["district"] = df["district"].apply(clean_district)
    df = df.dropna(subset=["district"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["value"] = df["value"].apply(to_numeric)
    df["season"] = season
    df = df[df["year"].between(1970, 2030)]
    return df[["district","year","season","value"]].rename(columns={"value": metric_name})

def load_wide(path, metric_name, season="Annual"):
    """Load a wide-format file (districts as rows, years as columns)."""
    df = pd.read_excel(path, header=None) if str(path).endswith('.xlsx') else pd.read_csv(path, header=None)
    raw = df.values

    # Find header row
    hdr_row = 0
    for i, row in enumerate(raw):
        if sum(1 for v in row if str(v).strip().isdigit()
               and 1970 <= int(str(v).strip()) <= 2030) >= 3:
            hdr_row = i; break

    years = []
    for v in raw[hdr_row]:
        try:
            yr = int(str(v).strip())
            if 1970 <= yr <= 2030: years.append((list(raw[hdr_row]).index(v), yr))
        except: pass

    rows_out = []
    for row in raw[hdr_row+1:]:
        dist = clean_district(str(row[0]).strip() if len(row)>0 else None)
        if not dist: continue
        for col_idx, yr in years:
            val = to_numeric(row[col_idx] if col_idx < len(row) else None)
            rows_out.append({"district":dist,"year":yr,"season":season, metric_name:val})

    return pd.DataFrame(rows_out)

def process_crop(crop_name):
    from crop_config import CROPS
    if crop_name not in CROPS:
        print(f"Unknown crop: {crop_name}. Available: {list(CROPS.keys())}")
        return

    cfg      = CROPS[crop_name]
    raw_dir  = os.path.join(BASE, "data", "raw", crop_name)
    files    = cfg.get("files", {})
    season   = cfg["seasons"][0]

    if not files:
        print(f"No files configured for {crop_name} in crop_config.py")
        print(f"Upload your Excel files to:  data/raw/{crop_name}/")
        print("Then update the 'files' dict in scripts/crop_config.py")
        return

    dfs = []
    for key, rel_path in files.items():
        abs_path = os.path.join(BASE, rel_path)
        if not os.path.exists(abs_path):
            print(f"  ⚠ File not found: {rel_path}")
            continue
        print(f"  Loading {key}: {rel_path}")
        raw = pd.read_excel(abs_path, header=None) if abs_path.endswith('.xlsx') else pd.read_csv(abs_path)
        fmt = detect_format(raw)
        metric = ("yield_kg_ha" if "yield" in key
                  else "production_mt" if "prod" in key
                  else "harvested_extent_ha")
        if fmt == "long":
            df_part = load_long(abs_path, metric, season)
        else:
            df_part = load_wide(abs_path, metric, season)
        dfs.append(df_part)

    if not dfs:
        print(f"No data loaded for {crop_name}")
        return

    # Merge all metric dataframes
    from functools import reduce
    merged = reduce(lambda a, b: pd.merge(a, b, on=["district","year","season"], how="outer"), dfs)

    # Add climate + soil
    print("Merging climate + soil...")
    merged = merge_climate_soil(merged)
    merged = merged[merged["year"].between(1979, 2024)]
    merged = merged.sort_values(["season","district","year"]).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, f"processed_{crop_name}.csv")
    merged.to_csv(out_path, index=False)
    print(f"✓ {crop_name.title()} data saved: {merged.shape} → {out_path}")
    print(f"  Columns: {list(merged.columns)}")
    print(f"  Missing:\n{merged.isnull().sum()[merged.isnull().sum()>0]}")
    return merged

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", required=True,
                        choices=["tea","rubber","coconut"],
                        help="Crop to process")
    args = parser.parse_args()
    process_crop(args.crop)
