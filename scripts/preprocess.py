"""
preprocess.py
-------------
Reads the 6 raw Excel files, cleans and merges them into a single
unified CSV: data/processed_data.csv

Columns in output:
    district, year, season, yield_kg_ha, harvested_extent_ha, production_000mt
"""

import pandas as pd
import numpy as np
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE, "data", "raw", "paddy")
OUT_DIR = os.path.join(BASE, "data")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────────────

DISTRICT_NORMALISE = {
    "KILINOCHCHI":    "KILLINOCHCHI",
    "MAHAWELI 'H'":   None,   # aggregate - skip
    "MAHAWELI  'H'":  None,
    "MAHAWELI'H'":    None,
    "UDAWALAWE":      None,
    "SRI LANKA":      None,
    "HIGHLAND PADDY": None,
}

def clean_district(d):
    if not isinstance(d, str):
        return None
    d = d.strip().upper()
    if d in DISTRICT_NORMALISE:
        return DISTRICT_NORMALISE[d]   # None = skip
    return d

def to_numeric(v):
    if v is None or (isinstance(v, str) and v.strip() in ("-", "", "N/A", "n/a")):
        return np.nan
    try:
        return float(v)
    except (ValueError, TypeError):
        return np.nan

# ── 1. Average Yield files  (long format: District | Year | Yield | Season) ─

def load_yield(path, season):
    wb_data = pd.read_excel(path, sheet_name=0, header=0)
    wb_data.columns = ["district", "year", "yield_kg_ha", "season"]
    wb_data["district"] = wb_data["district"].apply(clean_district)
    wb_data = wb_data.dropna(subset=["district"])
    wb_data["year"] = pd.to_numeric(wb_data["year"], errors="coerce").astype("Int64")
    wb_data["yield_kg_ha"] = wb_data["yield_kg_ha"].apply(to_numeric)
    wb_data["season"] = season
    return wb_data[["district", "year", "season", "yield_kg_ha"]]

# ── 2. Production files (wide format: rows=districts, cols=years) ────────────

def parse_maha_year(label):
    """'1978/1979' -> 1979  (second year = Maha harvest year)"""
    if isinstance(label, str) and "/" in label:
        return int(label.split("/")[1])
    try:
        return int(label)
    except (ValueError, TypeError):
        return None

def load_production_maha(path):
    raw = pd.read_excel(path, sheet_name=0, header=None)
    # Find header row (contains 'DISTRICT')
    hdr_row = None
    for i, row in raw.iterrows():
        if any(str(v).strip().upper() == "DISTRICT" for v in row if v is not None):
            hdr_row = i
            break
    data = raw.iloc[hdr_row:].reset_index(drop=True)
    data.columns = [str(c).strip() if c is not None else f"col_{i}"
                    for i, c in enumerate(data.iloc[0])]
    data = data.iloc[1:].reset_index(drop=True)
    # Rename first meaningful col to district
    district_col = [c for c in data.columns if "DISTRICT" in c.upper() or "district" in c.lower()]
    if not district_col:
        district_col = [data.columns[1]]
    data = data.rename(columns={district_col[0]: "district"})
    data["district"] = data["district"].apply(clean_district)
    data = data.dropna(subset=["district"])

    year_cols = [c for c in data.columns if c != "district" and c != "None" and "col_" not in c]
    rows = []
    for _, row in data.iterrows():
        for col in year_cols:
            yr = parse_maha_year(col)
            if yr is None:
                continue
            val = to_numeric(row[col])
            rows.append({"district": row["district"], "year": yr,
                         "season": "Maha", "production_000mt": val})
    return pd.DataFrame(rows)

def load_production_yala(path):
    raw = pd.read_excel(path, sheet_name=0, header=None)
    hdr_row = None
    for i, row in raw.iterrows():
        for v in row:
            if v is not None and str(v).strip().upper() == "DISTRICT":
                hdr_row = i
                break
        if hdr_row is not None:
            break

    data = raw.iloc[hdr_row:].reset_index(drop=True)
    data.columns = [str(c).strip() if c is not None else f"col_{i}"
                    for i, c in enumerate(data.iloc[0])]
    data = data.iloc[1:].reset_index(drop=True)
    district_col = [c for c in data.columns if "DISTRICT" in c.upper() or "district" in c.lower()]
    if not district_col:
        district_col = [data.columns[0]]
    data = data.rename(columns={district_col[0]: "district"})
    data["district"] = data["district"].apply(clean_district)
    data = data.dropna(subset=["district"])

    year_cols = [c for c in data.columns if c != "district" and c not in ("None", "nan")]
    rows = []
    for _, row in data.iterrows():
        for col in year_cols:
            try:
                yr = int(float(col))
            except (ValueError, TypeError):
                continue
            val = to_numeric(row[col])
            rows.append({"district": row["district"], "year": yr,
                         "season": "Yala", "production_000mt": val})
    return pd.DataFrame(rows)

# ── 3. Harvested Extent files (wide format, 4 sub-cols per year: Total only) ─
#
# Structure (0-based col indices):
#   Row 2: col 1 = "District", col 2 = year_label, col 6 = year_label, ... (+4 each)
#   Row 3: col 2 = Major, col 3 = Minor, col 4 = Rainfed, col 5 = Total  (repeats)
#   Row 4+: col 1 = district name, Total values at cols 5, 9, 13, ...

def _parse_harvested(path, season, maha=True):
    raw = pd.read_excel(path, sheet_name=0, header=None)
    all_rows = raw.values  # numpy array for speed

    year_row_idx = 2   # 0-based
    data_start   = 4   # rows 0-3 are header, data starts at row 4

    year_labels = all_rows[year_row_idx]   # row 2

    # Build list of (col_index_of_Total, year)
    total_col_year = []
    for col_idx, val in enumerate(year_labels):
        if val is None or val == "":
            continue
        # Year label found at this col; Total is at col_idx + 3
        if maha:
            yr = parse_maha_year(val)
        else:
            try:
                yr = int(float(val))
            except (ValueError, TypeError):
                continue
        if yr is not None:
            total_col_year.append((col_idx + 3, yr))  # Total = offset +3

    rows_out = []
    for row in all_rows[data_start:]:
        dist = clean_district(row[1] if len(row) > 1 else None)
        if not dist:
            continue
        for total_col, yr in total_col_year:
            val = to_numeric(row[total_col] if total_col < len(row) else None)
            rows_out.append({"district": dist, "year": yr,
                             "season": season, "harvested_extent_ha": val})

    return pd.DataFrame(rows_out)

def load_harvested_maha(path):
    return _parse_harvested(path, "Maha", maha=True)

def load_harvested_yala(path):
    return _parse_harvested(path, "Yala", maha=False)

# ═══════════════════════════════════════════════════════════════════════════════
#  CLIMATE + SOIL MERGE  (called from main after base merge)
# ═══════════════════════════════════════════════════════════════════════════════

def merge_climate_soil(df: pd.DataFrame) -> pd.DataFrame:
    """Merge climate and soil features into the main dataframe."""
    climate_path = os.path.join(OUT_DIR, "climate_data.csv")
    soil_path    = os.path.join(OUT_DIR, "soil_data.csv")

    if os.path.exists(climate_path):
        climate = pd.read_csv(climate_path)
        climate["year"] = pd.to_numeric(climate["year"], errors="coerce").astype("Int64")

        # If the dataframe uses "Annual" season (tea/rubber/coconut),
        # average Maha+Yala climate and merge on district+year only
        has_annual = "Annual" in df["season"].values if "season" in df.columns else False
        if has_annual:
            clim_cols = [c for c in climate.columns if c not in ["season"]]
            climate_ann = (climate.groupby(["district","year"])
                           [["rainfall_mm","temp_avg_c","temp_max_c",
                             "temp_min_c","humidity_pct"]]
                           .mean().reset_index())
            df = df.merge(climate_ann, on=["district","year"], how="left")
            print(f"  ✓ Climate features merged (annual avg, {len(climate_ann)} rows)")
        else:
            df = df.merge(climate, on=["district","year","season"], how="left")
            print(f"  ✓ Climate features merged ({len(climate)} rows)")
    else:
        print("  ⚠ climate_data.csv not found — skipping climate features")

    if os.path.exists(soil_path):
        soil = pd.read_csv(soil_path)
        df = df.merge(soil, on="district", how="left")
        print(f"  ✓ Soil features merged ({len(soil)} districts)")
    else:
        print("  ⚠ soil_data.csv not found — skipping soil features")

    return df

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading yield data...")
    yield_maha = load_yield(os.path.join(RAW_DIR, "Average_Yeild-Maha_Season-1979-2024.xlsx"), "Maha")
    yield_yala = load_yield(os.path.join(RAW_DIR, "Average_Yeild-Yala_Season-1979-2024.xlsx"), "Yala")
    yield_df = pd.concat([yield_maha, yield_yala], ignore_index=True)
    print(f"  Yield rows: {len(yield_df)}")

    print("Loading production data...")
    prod_maha = load_production_maha(os.path.join(RAW_DIR, "Production-Maha_Season-1979-2024.xlsx"))
    prod_yala = load_production_yala(os.path.join(RAW_DIR, "Production-Yala_Season-1979-2024.xlsx"))
    prod_df = pd.concat([prod_maha, prod_yala], ignore_index=True)
    print(f"  Production rows: {len(prod_df)}")

    print("Loading harvested extent data...")
    hext_maha = load_harvested_maha(os.path.join(RAW_DIR, "Harvested_Extent-Maha_Seasons-1979-2024.xlsx"))
    hext_yala = load_harvested_yala(os.path.join(RAW_DIR, "Harvested_Extent-Yala_Seasons-1979-2024.xlsx"))
    hext_df = pd.concat([hext_maha, hext_yala], ignore_index=True)
    print(f"  Harvested extent rows: {len(hext_df)}")

    print("Merging...")
    df = yield_df.merge(prod_df, on=["district", "year", "season"], how="outer")
    df = df.merge(hext_df, on=["district", "year", "season"], how="outer")

    # Tidy up
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    # Drop obviously bad years (truncated / out of range)
    df = df[df["year"].between(1979, 2024)]
    df = df.dropna(subset=["district", "year"])
    print("Merging climate + soil features...")
    df = merge_climate_soil(df)
    df = df.sort_values(["season", "district", "year"]).reset_index(drop=True)

    # Convert production from 000 MT to MT for consistency, keep original col too
    df["production_mt"] = df["production_000mt"] * 1000

    out_path = os.path.join(OUT_DIR, "processed_data.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✓ Saved to {out_path}")
    print(f"  Shape: {df.shape}")
    print(f"  Districts: {sorted(df['district'].unique())}")
    print(f"  Year range: {df['year'].min()} – {df['year'].max()}")
    print(f"  Seasons: {df['season'].unique()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    return df

if __name__ == "__main__":
    main()
