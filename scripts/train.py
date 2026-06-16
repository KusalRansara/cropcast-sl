"""
train.py
--------
Loads processed_data.csv, engineers features, trains models for each
target variable (yield, production, harvested extent), saves models.

Models trained:
  - Random Forest Regressor
  - XGBoost Regressor

For each target × season combination, the best model is saved.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, "data", "processed_data.csv")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TARGETS = {
    "yield_kg_ha":         "Average Yield (kg/ha)",
    "production_mt":       "Production (MT)",
    "harvested_extent_ha": "Harvested Extent (ha)",
}

# Climate + soil feature columns (added when available)
CLIMATE_FEATURES = ["rainfall_mm", "temp_avg_c", "temp_max_c", "temp_min_c", "humidity_pct"]
SOIL_FEATURES    = ["soil_ph", "soil_clay_pct", "soil_organic_carbon", "soil_sand_pct"]

# ── Feature Engineering ───────────────────────────────────────────────────────

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["year"].astype(int)
    df["season_enc"] = (df["season"] == "Maha").astype(int)

    # Encode district
    le = LabelEncoder()
    df["district_enc"] = le.fit_transform(df["district"])

    # Polynomial year feature
    df["year_sq"] = df["year"] ** 2
    df["year_norm"] = (df["year"] - 1979) / (2024 - 1979)

    # Lag features per district+season
    df = df.sort_values(["district", "season", "year"])
    for target in TARGETS:
        if target in df.columns:
            grp = df.groupby(["district", "season"])[target]
            df[f"{target}_lag1"] = grp.shift(1)
            df[f"{target}_lag2"] = grp.shift(2)
            # Rolling mean on shifted series: compute per group then assign back
            df[f"{target}_roll3"] = (
                grp.shift(1)
                   .groupby([df["district"], df["season"]])
                   .transform(lambda x: x.rolling(3, min_periods=1).mean())
            )

    return df, le

def get_feature_cols(target, available_cols=None):
    base = ["year", "year_sq", "year_norm", "season_enc", "district_enc"]
    lag_cols = ([f"{t}_lag1" for t in TARGETS] +
                [f"{t}_lag2" for t in TARGETS] +
                [f"{t}_roll3" for t in TARGETS])
    climate_soil = CLIMATE_FEATURES + SOIL_FEATURES
    all_cols = base + lag_cols + climate_soil
    if available_cols is not None:
        all_cols = [c for c in all_cols if c in available_cols]
    return all_cols

# ── Train & Evaluate ──────────────────────────────────────────────────────────

def train_models(df_feat: pd.DataFrame, le: LabelEncoder):
    results = {}

    for target, label in TARGETS.items():
        if target not in df_feat.columns:
            print(f"  Skipping {target} — not in data")
            continue

        feat_cols = get_feature_cols(target, available_cols=set(df_feat.columns))

        sub = df_feat[feat_cols + [target]].dropna()
        if len(sub) < 20:
            print(f"  Skipping {target} — too few rows ({len(sub)})")
            continue

        X = sub[feat_cols].values
        y = sub[target].values

        print(f"\n── {label} (n={len(sub)}) ──")

        candidates = {
            "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=8,
                                                   random_state=42, n_jobs=2),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100,
                                                           max_depth=4,
                                                           learning_rate=0.1,
                                                           random_state=42),
            "LinearRegression": LinearRegression(),
        }

        # Try XGBoost if available
        try:
            from xgboost import XGBRegressor
            candidates["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=6,
                                                   learning_rate=0.05, subsample=0.8,
                                                   random_state=42, verbosity=0)
        except ImportError:
            pass

        best_name, best_model, best_r2 = None, None, -np.inf
        model_metrics = {}

        for name, model in candidates.items():
            cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
            r2_mean = cv_scores.mean()
            print(f"  {name}: CV R² = {r2_mean:.3f} ± {cv_scores.std():.3f}")
            model_metrics[name] = {"cv_r2_mean": round(float(r2_mean), 4),
                                    "cv_r2_std": round(float(cv_scores.std()), 4)}
            if r2_mean > best_r2:
                best_r2, best_name, best_model = r2_mean, name, model

        # Refit best on full data
        best_model.fit(X, y)
        y_pred = best_model.predict(X)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        print(f"  ✓ Best: {best_name}  |  Train R²={r2:.3f}  MAE={mae:.1f}  RMSE={rmse:.1f}")

        # Save model + feature column list
        model_path = os.path.join(MODEL_DIR, f"{target}_model.pkl")
        joblib.dump({"model": best_model, "features": feat_cols,
                     "label_encoder": le, "target": target}, model_path)

        results[target] = {
            "best_model": best_name,
            "features": feat_cols,
            "cv_metrics": model_metrics,
            "train_metrics": {"r2": round(r2, 4), "mae": round(mae, 2), "rmse": round(rmse, 2)},
        }

    # Save metadata
    meta_path = os.path.join(MODEL_DIR, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Metadata saved to {meta_path}")

    return results

# ── Prediction helper (used by app) ──────────────────────────────────────────

def _build_lag_series(hist_df: pd.DataFrame, target: str,
                      prev_preds: dict, up_to_year: int) -> list:
    """
    Build a chronological value series for `target` combining:
      - historical rows (from hist_df)
      - previously predicted years (from prev_preds dict)
    Only includes years < up_to_year so we can compute lags for up_to_year.
    prev_preds: {year: {target: value, ...}, ...}
    """
    series = {}

    # Historical values
    if target in hist_df.columns:
        for _, row in hist_df.iterrows():
            y = int(row["year"])
            v = row[target]
            if y < up_to_year and pd.notna(v):
                series[y] = float(v)

    # Overlay predicted values for years beyond last historical year
    last_hist_year = max(series.keys()) if series else 0
    for y, preds in prev_preds.items():
        if y < up_to_year and y > last_hist_year and target in preds and preds[target] is not None:
            series[y] = float(preds[target])

    return [series[y] for y in sorted(series.keys())]


def predict_future(district: str, season: str, year: int,
                   df_hist: pd.DataFrame,
                   model_dir: str = None,
                   prev_preds: dict = None) -> dict:
    """
    Predict yield, production, harvested_extent for a given district/season/year.

    prev_preds: dict of already-predicted years → {year: {target: value}}
                Used for recursive lag computation when year > max historical year.
                Pass results from predict_sequence() for multi-year forecasts.
    """
    if model_dir is None:
        model_dir = MODEL_DIR
    if prev_preds is None:
        prev_preds = {}

    predictions = {}

    # Filter to this district+season
    hist = df_hist[
        (df_hist["district"] == district.upper()) &
        (df_hist["season"] == season)
    ].sort_values("year")

    # Climate/soil: use most recent historical values (static for future years)
    climate_cols = CLIMATE_FEATURES + SOIL_FEATURES
    climate_row = {}
    for col in climate_cols:
        if col in hist.columns and not hist[col].dropna().empty:
            climate_row[col] = float(hist[col].dropna().iloc[-1])
        elif col in df_hist.columns:
            nat = df_hist[df_hist["season"] == season][col].dropna()
            climate_row[col] = float(nat.mean()) if not nat.empty else 0.0
        else:
            climate_row[col] = 0.0

    for target in TARGETS:
        model_path = os.path.join(model_dir, f"{target}_model.pkl")
        if not os.path.exists(model_path):
            predictions[target] = None
            continue

        bundle    = joblib.load(model_path)
        model     = bundle["model"]
        feat_cols = bundle["features"]
        le: LabelEncoder = bundle["label_encoder"]

        # ── Time features ──────────────────────────────────────
        row = {
            "year":      year,
            "year_sq":   year ** 2,
            "year_norm": (year - 1979) / 45.0,   # > 1 for future years, correct for extrapolation
            "season_enc": int(season == "Maha"),
        }

        # ── District encoding ──────────────────────────────────
        try:
            row["district_enc"] = int(le.transform([district.upper()])[0])
        except ValueError:
            row["district_enc"] = -1

        # ── Lag features (recursive) ───────────────────────────
        # Build extended series: historical + previously predicted years
        for t in TARGETS:
            vals = _build_lag_series(hist, t, prev_preds, up_to_year=year)
            row[f"{t}_lag1"]  = vals[-1] if len(vals) >= 1 else np.nan
            row[f"{t}_lag2"]  = vals[-2] if len(vals) >= 2 else np.nan
            row[f"{t}_roll3"] = float(np.nanmean(vals[-3:])) if len(vals) >= 1 else np.nan

        # ── Climate / soil ─────────────────────────────────────
        row.update(climate_row)

        # ── Predict ────────────────────────────────────────────
        X = np.array([[row.get(c, np.nan) for c in feat_cols]])
        X = np.where(np.isnan(X), 0, X)

        pred = float(model.predict(X)[0])
        predictions[target] = max(0.0, pred)

    return predictions


def predict_sequence(district: str, season: str,
                     years: list,
                     df_hist: pd.DataFrame,
                     model_dir: str = None) -> dict:
    """
    Recursively predict multiple future years so each year's lag
    features are fed from the previous year's predictions.

    Returns: {year: {target: value, ...}, ...}
    """
    if model_dir is None:
        model_dir = MODEL_DIR

    prev_preds = {}  # accumulates as we step through years
    results    = {}

    for year in sorted(years):
        preds = predict_future(
            district=district,
            season=season,
            year=year,
            df_hist=df_hist,
            model_dir=model_dir,
            prev_preds=prev_preds,
        )
        prev_preds[year] = preds
        results[year]    = preds

    return results


def main():
    print(f"Loading {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  Shape: {df.shape}")
    df_feat, le = make_features(df)
    results = train_models(df_feat, le)
    print("\nTraining complete.")
    return results

if __name__ == "__main__":
    main()
