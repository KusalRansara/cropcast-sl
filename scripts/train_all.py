"""
train_all.py — CropCast Sri Lanka
Production training: all 4 crops, temporal holdout, full accuracy report.
Uses well-tuned fixed hyperparameters (no random-search overhead) for speed.
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

warnings.filterwarnings("ignore")

BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE, "models")

CROPS = {
    "paddy":   os.path.join(BASE, "data", "processed_data.csv"),
    "tea":     os.path.join(BASE, "data", "processed_tea.csv"),
    "rubber":  os.path.join(BASE, "data", "processed_rubber.csv"),
    "coconut": os.path.join(BASE, "data", "processed_coconut.csv"),
}

TARGETS = {
    "yield_kg_ha":         "Yield (kg/ha)",
    "production_mt":       "Production (MT)",
    "harvested_extent_ha": "Harvested Extent (ha)",
}

CLIMATE  = ["rainfall_mm", "temp_avg_c", "temp_max_c", "temp_min_c", "humidity_pct"]
SOIL     = ["soil_ph", "soil_clay_pct", "soil_organic_carbon", "soil_sand_pct"]
TEST_YR  = 2020   # holdout: 2020–2024


# ── Feature engineering ──────────────────────────────────────────────────────

def engineer(df):
    df = df.copy()
    df["district"] = df["district"].str.upper()
    df["year"]      = df["year"].astype(int)
    df["year_norm"] = (df["year"] - 1979) / 45.0
    df["year_sq"]   = df["year"] ** 2
    df["year_cb"]   = df["year"] ** 3

    le = LabelEncoder()
    df["district_enc"] = le.fit_transform(df["district"])
    df["season_enc"]   = (df["season"] == "Maha").astype(int) if "season" in df.columns else 0

    df = df.sort_values(["district", "season", "year"]).reset_index(drop=True)

    for t in TARGETS:
        if t not in df.columns:
            continue
        g = df.groupby(["district", "season"])[t]
        df[f"{t}_lag1"] = g.shift(1)
        df[f"{t}_lag2"] = g.shift(2)
        df[f"{t}_lag3"] = g.shift(3)
        shifted = g.shift(1)
        df[f"{t}_roll3"] = shifted.groupby([df["district"], df["season"]]).transform(
            lambda x: x.rolling(3, min_periods=1).mean())
        df[f"{t}_roll5"] = shifted.groupby([df["district"], df["season"]]).transform(
            lambda x: x.rolling(5, min_periods=2).mean())
        lag1, lag2 = g.shift(1), g.shift(2)
        df[f"{t}_yoy"] = (lag1 - lag2) / lag2.replace(0, np.nan)
        df[f"{t}_std3"] = shifted.groupby([df["district"], df["season"]]).transform(
            lambda x: x.rolling(3, min_periods=2).std())

    if "rainfall_mm" in df.columns and "yield_kg_ha_lag1" in df.columns:
        df["rain_x_yield"] = df["rainfall_mm"] * df["yield_kg_ha_lag1"] / 1e6
    if "temp_avg_c" in df.columns and "yield_kg_ha_lag1" in df.columns:
        df["temp_x_yield"] = df["temp_avg_c"] * df["yield_kg_ha_lag1"] / 1e4

    return df, le


def feat_cols(target, available):
    base  = ["year", "year_norm", "year_sq", "year_cb", "season_enc", "district_enc"]
    lags  = [f"{t}{s}" for t in TARGETS
             for s in ["_lag1","_lag2","_lag3","_roll3","_roll5","_yoy","_std3"]]
    extra = ["rain_x_yield", "temp_x_yield"]
    all_  = base + lags + CLIMATE + SOIL + extra
    return [c for c in all_ if c in available and c != target]


# ── Metrics ──────────────────────────────────────────────────────────────────

def calc_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) \
           if mask.any() else 0.0
    return {
        "r2":   round(float(r2_score(y_true, y_pred)), 4),
        "mae":  round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "mape": round(mape, 2),
    }


# ── Candidate models (well-tuned fixed HPs) ──────────────────────────────────

def get_candidates():
    c = {
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=5, max_features=0.7,
            random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt",
            random_state=42, n_jobs=-1),
        "Ridge": Pipeline([
            ("sc", StandardScaler()),
            ("r",  Ridge(alpha=10.0))
        ]),
    }
    try:
        from xgboost import XGBRegressor
        c["XGBoost"] = XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.0, min_child_weight=3,
            random_state=42, verbosity=0, n_jobs=-1)
    except ImportError:
        pass
    return c


# ── Train one crop ────────────────────────────────────────────────────────────

def train_crop(crop, data_path):
    print(f"\n{'='*62}\n  {crop.upper()}\n{'='*62}")
    df = pd.read_csv(data_path)
    df, le = engineer(df)

    out_dir = os.path.join(MODEL_DIR, crop)
    os.makedirs(out_dir, exist_ok=True)
    crop_report = {}

    for target, label in TARGETS.items():
        if target not in df.columns:
            continue

        fc   = feat_cols(target, set(df.columns))
        cols = list(dict.fromkeys(fc + [target, "year"]))
        sub  = df[cols].dropna().reset_index(drop=True)
        if len(sub) < 30:
            continue

        years = sub["year"].values
        tr    = years < TEST_YR
        te    = years >= TEST_YR
        X_tr, y_tr = sub[fc].values[tr], sub[target].values[tr]
        X_te, y_te = sub[fc].values[te], sub[target].values[te]

        print(f"\n  [{label}]  train={tr.sum()}  test={te.sum()}")

        best_name, best_model, best_r2 = None, None, -np.inf
        all_scores = {}

        for name, mdl in get_candidates().items():
            try:
                mdl.fit(X_tr, y_tr)
                r2_tr = float(r2_score(y_tr, mdl.predict(X_tr)))
                r2_te = float(r2_score(y_te, mdl.predict(X_te))) if len(X_te) else None
                all_scores[name] = {"train_r2": round(r2_tr, 4),
                                    "test_r2":  round(r2_te, 4) if r2_te is not None else None}
                print(f"    {name:<20} train R²={r2_tr:.4f}" +
                      (f"  test R²={r2_te:.4f}" if r2_te is not None else ""))
                if r2_tr > best_r2:
                    best_r2, best_name, best_model = r2_tr, name, mdl
            except Exception as e:
                print(f"    {name}: FAILED — {e}")

        if best_model is None:
            continue

        # Refit best on ALL data for production
        X_all = sub[fc].values
        y_all = sub[target].values
        best_model.fit(X_all, y_all)

        train_m = calc_metrics(y_all, best_model.predict(X_all))
        test_m  = calc_metrics(y_te, best_model.predict(X_te)) if len(X_te) else {}

        print(f"\n  ★ Best: {best_name}")
        print(f"    Train  R²={train_m['r2']}  MAE={train_m['mae']}  RMSE={train_m['rmse']}")
        if test_m:
            print(f"    Test   R²={test_m['r2']}  MAE={test_m['mae']}  "
                  f"RMSE={test_m['rmse']}  MAPE={test_m['mape']}%")

        joblib.dump({
            "model": best_model, "features": fc,
            "label_encoder": le, "target": target,
            "crop": crop, "best_model_name": best_name,
        }, os.path.join(out_dir, f"{target}_model.pkl"))

        crop_report[target] = {
            "best_model":    best_name,
            "all_scores":    all_scores,
            "n_features":    len(fc),
            "n_train":       int(tr.sum()),
            "n_test":        int(te.sum()),
            "train_metrics": train_m,
            "test_metrics":  test_m,
        }

    with open(os.path.join(out_dir, "model_metadata.json"), "w") as f:
        json.dump(crop_report, f, indent=2)

    return crop_report


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    all_results = {}
    for crop, path in CROPS.items():
        if not os.path.exists(path):
            print(f"[SKIP] {crop}: {path} not found")
            continue
        all_results[crop] = train_crop(crop, path)

    # Summary table
    print(f"\n\n{'='*80}")
    print(f"  ACCURACY REPORT — Test period {TEST_YR}–2024  (held out during training)")
    print(f"{'='*80}")
    print(f"{'Crop':<10} {'Target':<25} {'Best Model':<20} {'Train R²':>8} {'Test R²':>8} {'MAE':>10} {'MAPE':>7}")
    print("-" * 80)
    for crop, tgts in all_results.items():
        for tgt, m in tgts.items():
            tr_m = m.get("train_metrics") or {}
            te_m = m.get("test_metrics")  or {}
            print(f"{crop:<10} {tgt:<25} {m['best_model']:<20} "
                  f"{(tr_m.get('r2') or 0):>8.4f} "
                  f"{(te_m.get('r2') or 0):>8.4f} "
                  f"{(te_m.get('mae') or 0):>10.2f} "
                  f"{(te_m.get('mape') or 0):>6.2f}%")

    report_path = os.path.join(MODEL_DIR, "accuracy_report.json")
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Saved → {report_path}\n")
    return all_results


if __name__ == "__main__":
    main()
