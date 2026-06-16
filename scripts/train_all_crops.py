"""
train_all_crops.py
------------------
Trains models for ALL crops (paddy, tea, rubber, coconut).
Each crop gets its own models/ subfolder.
Run:  python scripts/train_all_crops.py
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from train import make_features, TARGETS, CLIMATE_FEATURES, SOIL_FEATURES, get_feature_cols

CROP_DATA = {
    "paddy":   os.path.join(BASE, "data", "processed_data.csv"),
    "tea":     os.path.join(BASE, "data", "processed_tea.csv"),
    "rubber":  os.path.join(BASE, "data", "processed_rubber.csv"),
    "coconut": os.path.join(BASE, "data", "processed_coconut.csv"),
}

def train_for_crop(crop, data_path):
    model_dir = os.path.join(BASE, "models", crop)
    os.makedirs(model_dir, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"  CROP: {crop.upper()}")
    print(f"{'='*50}")

    if not os.path.exists(data_path):
        print(f"  ⚠ Data not found: {data_path}")
        return

    df = pd.read_csv(data_path)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    print(f"  Data: {df.shape}  |  Districts: {df['district'].nunique()}")

    df_feat, le = make_features(df)
    results = {}

    for target, label in TARGETS.items():
        if target not in df_feat.columns:
            continue

        feat_cols = get_feature_cols(target, available_cols=set(df_feat.columns))
        sub = df_feat[feat_cols + [target]].dropna()
        if len(sub) < 20:
            print(f"  Skipping {target} — too few rows")
            continue

        X, y = sub[feat_cols].values, sub[target].values
        print(f"\n  ── {label} (n={len(sub)}) ──")

        candidates = {
            "RandomForest":    RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=2),
            "GradBoosting":    GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42),
            "LinearRegression":LinearRegression(),
        }
        best_name, best_model, best_r2 = None, None, -np.inf
        cv_metrics = {}
        for name, model in candidates.items():
            cv = cross_val_score(model, X, y, cv=5, scoring="r2")
            print(f"    {name}: CV R²={cv.mean():.3f} ± {cv.std():.3f}")
            cv_metrics[name] = {"cv_r2_mean": round(float(cv.mean()),4), "cv_r2_std": round(float(cv.std()),4)}
            if cv.mean() > best_r2:
                best_r2, best_name, best_model = cv.mean(), name, model

        best_model.fit(X, y)
        y_pred = best_model.predict(X)
        r2   = r2_score(y, y_pred)
        mae  = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        print(f"    ✓ Best: {best_name}  R²={r2:.3f}  MAE={mae:.1f}  RMSE={rmse:.1f}")

        model_path = os.path.join(model_dir, f"{target}_model.pkl")
        joblib.dump({"model": best_model, "features": feat_cols,
                     "label_encoder": le, "target": target}, model_path)

        results[target] = {
            "best_model": best_name, "features": feat_cols,
            "cv_metrics": cv_metrics,
            "train_metrics": {"r2": round(r2,4), "mae": round(mae,2), "rmse": round(rmse,2)},
        }

    meta_path = os.path.join(model_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  ✓ Models saved to {model_dir}")
    return results

if __name__ == "__main__":
    all_results = {}
    for crop, path in CROP_DATA.items():
        all_results[crop] = train_for_crop(crop, path)

    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    for crop, res in all_results.items():
        if not res: continue
        print(f"\n{crop.upper()}:")
        for target, m in res.items():
            tm = m["train_metrics"]
            print(f"  {target:<25} best={m['best_model']:<20} R²={tm['r2']:.3f}  MAE={tm['mae']:.1f}")
