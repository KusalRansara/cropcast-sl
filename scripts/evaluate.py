"""
evaluate.py
-----------
Generates full model evaluation report:
  - Actual vs Predicted plots
  - Residual plots
  - Error distribution
  - Per-district accuracy breakdown
  - Saves plots to outputs/evaluation/
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import cross_val_predict
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE, "data", "processed_data.csv")
MODEL_DIR = os.path.join(BASE, "models")
OUT_DIR   = os.path.join(BASE, "outputs", "evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_INFO = {
    "yield_kg_ha":         ("Average Yield",   "kg/ha"),
    "production_mt":       ("Production",       "MT"),
    "harvested_extent_ha": ("Harvested Extent", "ha"),
}

GREEN  = "#2e7d32"
ORANGE = "#e65100"
BLUE   = "#1565c0"
COLORS = [GREEN, BLUE, "#6a1b9a"]

# ── Load data + make features (same as train.py) ──────────────────────────────
from train import make_features, get_feature_cols, TARGETS

print("Loading data...")
df = pd.read_csv(DATA_PATH)
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df_feat, le = make_features(df)

results_summary = {}

for tidx, (target, (label, unit)) in enumerate(TARGET_INFO.items()):
    model_path = os.path.join(MODEL_DIR, f"{target}_model.pkl")
    if not os.path.exists(model_path):
        print(f"  Skipping {target} — model not found")
        continue

    bundle    = joblib.load(model_path)
    model     = bundle["model"]
    feat_cols = bundle["features"]
    # use exactly what model was trained on

    extra = [c for c in [target,"district","year","season"] if c not in feat_cols]
    sub = df_feat[feat_cols + extra].dropna(subset=feat_cols+[target])
    X   = sub[feat_cols].values
    y   = sub[target].values

    y_pred = model.predict(X)
    residuals = y - y_pred

    r2   = r2_score(y, y_pred)
    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mape = np.mean(np.abs(residuals[y > 10] / y[y > 10])) * 100  # exclude near-zero actuals

    results_summary[target] = {
        "label": label, "unit": unit,
        "r2": round(r2, 4), "mae": round(mae, 2),
        "rmse": round(rmse, 2), "mape": round(mape, 2),
        "n": len(y)
    }

    print(f"\n── {label} (n={len(y)}) ──")
    print(f"   R²={r2:.4f}  MAE={mae:.1f}  RMSE={rmse:.1f}  MAPE={mape:.1f}%")

    color = COLORS[tidx]

    # ── Figure 1: 4-panel evaluation ──────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f"Model Evaluation — {label}\n"
                 f"R²={r2:.3f}  |  MAE={mae:.1f} {unit}  |  RMSE={rmse:.1f} {unit}  |  MAPE={mape:.1f}%",
                 fontsize=14, fontweight="bold", y=1.01)

    # Panel 1: Actual vs Predicted scatter
    ax = axes[0, 0]
    ax.scatter(y, y_pred, alpha=0.4, s=18, color=color, edgecolors="none")
    mn, mx = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel(f"Actual {label} ({unit})", fontsize=11)
    ax.set_ylabel(f"Predicted {label} ({unit})", fontsize=11)
    ax.set_title("Actual vs Predicted", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 2: Residuals vs Predicted
    ax = axes[0, 1]
    ax.scatter(y_pred, residuals, alpha=0.4, s=18, color=color, edgecolors="none")
    ax.axhline(0, color="red", lw=1.5, ls="--")
    ax.set_xlabel(f"Predicted {label} ({unit})", fontsize=11)
    ax.set_ylabel(f"Residual ({unit})", fontsize=11)
    ax.set_title("Residual Plot", fontweight="bold")
    ax.grid(alpha=0.3)

    # Panel 3: Error distribution histogram
    ax = axes[1, 0]
    ax.hist(residuals, bins=40, color=color, alpha=0.75, edgecolor="white")
    ax.axvline(0, color="red", lw=1.5, ls="--", label="Zero error")
    ax.axvline(residuals.mean(), color="orange", lw=1.5, ls="-", label=f"Mean={residuals.mean():.1f}")
    ax.set_xlabel(f"Prediction Error ({unit})", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Error Distribution", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    # Panel 4: Actual vs Predicted over time (national average)
    ax = axes[1, 1]
    sub2 = sub.copy()
    sub2["predicted"] = y_pred
    sub2["year"] = sub2["year"].astype(int)
    time_df = sub2.groupby("year")[[target, "predicted"]].mean().reset_index()
    ax.plot(time_df["year"], time_df[target],    color=GREEN,  lw=2,   label="Actual (avg)")
    ax.plot(time_df["year"], time_df["predicted"], color=ORANGE, lw=2, ls="--", label="Predicted (avg)")
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel(f"{label} ({unit})", fontsize=11)
    ax.set_title("Actual vs Predicted Over Time\n(national average)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path1 = os.path.join(OUT_DIR, f"{target}_evaluation.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path1}")

    # ── Figure 2: Per-district R² bar chart ───────────────────────────────────
    sub2 = sub.copy()
    sub2["predicted"] = y_pred
    district_r2 = []
    for dist in sub2["district"].unique():
        d = sub2[sub2["district"] == dist]
        if len(d) < 5:
            continue
        try:
            r = r2_score(d[target], d["predicted"])
        except Exception:
            r = np.nan
        district_r2.append({"District": dist, "R²": round(r, 3)})
    dr2_df = pd.DataFrame(district_r2).dropna().sort_values("R²")

    fig2, ax2 = plt.subplots(figsize=(10, max(6, len(dr2_df)*0.32)))
    bars = ax2.barh(dr2_df["District"], dr2_df["R²"],
                    color=[GREEN if v >= 0.6 else ORANGE if v >= 0.3 else "red"
                           for v in dr2_df["R²"]], edgecolor="white", linewidth=0.5)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.axvline(dr2_df["R²"].mean(), color="navy", lw=1.5, ls="--",
                label=f"Mean R²={dr2_df['R²'].mean():.3f}")
    ax2.set_xlabel("R² Score", fontsize=12)
    ax2.set_title(f"Per-District R² — {label}", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3, axis="x")
    ax2.set_xlim(-0.1, 1.05)
    for bar, val in zip(bars, dr2_df["R²"]):
        ax2.text(max(val + 0.01, 0.01), bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}", va="center", fontsize=7.5)
    plt.tight_layout()
    path2 = os.path.join(OUT_DIR, f"{target}_district_r2.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved: {path2}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("EVALUATION SUMMARY")
print("="*60)
print(f"{'Target':<25} {'R²':>6} {'MAE':>10} {'RMSE':>12} {'MAPE':>8}")
print("-"*60)
for t, m in results_summary.items():
    print(f"{m['label']:<25} {m['r2']:>6.3f} {m['mae']:>10.1f} {m['rmse']:>12.1f} {m['mape']:>7.1f}%")
print("="*60)

# Save summary JSON
with open(os.path.join(OUT_DIR, "evaluation_summary.json"), "w") as f:
    json.dump(results_summary, f, indent=2)
print(f"\nAll outputs saved to: {OUT_DIR}")
