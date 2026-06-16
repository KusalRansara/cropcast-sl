"""
app.py  –  Sri Lanka Paddy Harvest Prediction Dashboard
Run with:  streamlit run app.py
"""

import os, sys, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
from crop_config import get_all_crops, get_available_crops

BASE      = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "processed_data.csv")
MODEL_DIR = os.path.join(BASE, "models")
META_PATH = os.path.join(MODEL_DIR, "model_metadata.json")  # paddy default

def get_model_dir(crop="paddy"):
    return os.path.join(BASE, "models", crop)

def get_meta_path(crop="paddy"):
    return os.path.join(get_model_dir(crop), "model_metadata.json")

IMG_HERO    = "https://images.unsplash.com/photo-1500382017468-9049fed747ef?w=1400&q=80"
IMG_FIELD2  = "https://images.unsplash.com/photo-1464226184884-fa280b87c399?w=800&q=80"
IMG_FARMER  = "https://images.unsplash.com/photo-1592982537447-7440770cbfc9?w=800&q=80"
IMG_HARVEST = "https://images.unsplash.com/photo-1574323347407-f5e1ad6d020b?w=800&q=80"
IMG_SL_MAP  = "https://images.unsplash.com/photo-1586016413664-864c0dd76f53?w=800&q=80"

st.set_page_config(page_title="Sri Lanka Paddy Harvest Predictor",
                   page_icon="🌾", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.hero { position:relative; width:100%; height:300px; border-radius:16px; overflow:hidden; margin-bottom:1.5rem; }
.hero img { width:100%; height:100%; object-fit:cover; filter:brightness(0.52); }
.hero-text { position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); text-align:center; color:white; width:90%; }
.hero-text h1 { font-size:2.4rem; font-weight:800; margin:0; text-shadow:0 2px 12px rgba(0,0,0,0.6); }
.hero-text p  { font-size:1.05rem; margin:0.4rem 0 0; opacity:0.92; text-shadow:0 1px 6px rgba(0,0,0,0.5); }
.metric-card { background:linear-gradient(135deg,#f0faf0,#e8f5e9); border-left:5px solid #43a047;
               border-radius:12px; padding:1.1rem 1.3rem; margin:0.4rem 0;
               box-shadow:0 2px 8px rgba(0,0,0,0.07); }
.metric-label { font-size:0.82rem; color:#555; font-weight:600; text-transform:uppercase; letter-spacing:0.5px; }
.metric-value { font-size:2rem; font-weight:800; color:#1b5e20; line-height:1.1; }
.metric-unit  { font-size:0.82rem; color:#777; margin-top:2px; }
.section-head { font-size:1.15rem; font-weight:700; color:#1b5e20;
                margin:1.4rem 0 0.6rem; padding-left:10px; border-left:4px solid #66bb6a; }
.info-box { background:#e3f2fd; border-left:4px solid #1976d2; border-radius:8px;
            padding:0.8rem 1rem; font-size:0.9rem; color:#0d47a1; margin:0.6rem 0; }
.img-card { border-radius:12px; overflow:hidden; box-shadow:0 4px 16px rgba(0,0,0,0.12); }
.img-card img { width:100%; height:180px; object-fit:cover; }
.img-caption { background:#1b5e20; color:white; padding:8px 12px; font-size:0.82rem; font-weight:600; text-align:center; }
.pred-banner { background:linear-gradient(135deg,#1b5e20,#2e7d32); color:white; border-radius:12px;
               padding:1rem 1.4rem; margin-bottom:1rem; text-align:center;
               box-shadow:0 4px 16px rgba(0,0,0,0.18); }
.pred-banner h3 { margin:0; font-size:1.1rem; font-weight:700; opacity:0.9; }
.pred-banner h2 { margin:4px 0 0; font-size:1.5rem; font-weight:800; }
.stat-strip { display:flex; gap:10px; flex-wrap:wrap; margin:1rem 0; }
.stat-pill { background:#e8f5e9; border-radius:20px; padding:6px 14px;
             font-size:0.83rem; font-weight:600; color:#2e7d32; border:1px solid #a5d6a7; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#1b5e20 0%,#2e7d32 50%,#388e3c 100%) !important; }
[data-testid="stSidebar"] * { color:white !important; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,0.2) !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(crop="paddy"):
    path = DATA_PATH if crop == "paddy" else os.path.join(BASE,"data",f"processed_{crop}.csv")
    if not os.path.exists(path): return None
    df = pd.read_csv(path)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df

@st.cache_data
def load_metadata(crop="paddy"):
    p = get_meta_path(crop)
    if not os.path.exists(p): return {}
    with open(p) as f: return json.load(f)

ALL_CROPS = get_all_crops()
AVAIL_CROPS = get_available_crops()

# Crop selector lives in session state so sidebar can set it
if "selected_crop" not in st.session_state:
    st.session_state.selected_crop = "paddy"

df   = load_data(st.session_state.selected_crop)
meta = load_metadata(st.session_state.selected_crop)
DISTRICTS = sorted(df["district"].dropna().unique().tolist()) if df is not None else []
crop_cfg  = ALL_CROPS.get(st.session_state.selected_crop, ALL_CROPS["paddy"])
SEASONS   = crop_cfg.get("seasons", ["Maha","Yala"])
TARGET_INFO = {
    "yield_kg_ha":         ("Average Yield",   "kg/ha", "#2e7d32", "🌾"),
    "production_mt":       ("Production",       "MT",    "#1565c0", "📦"),
    "harvested_extent_ha": ("Harvested Extent", "ha",    "#6a1b9a", "🗺️"),
}

def mini_banner(img, title, subtitle):
    st.markdown(f"""
    <div style="position:relative;height:150px;border-radius:14px;overflow:hidden;margin-bottom:1.4rem;">
        <img src="{img}" style="width:100%;height:100%;object-fit:cover;filter:brightness(0.45);">
        <div style="position:absolute;top:50%;left:3%;transform:translateY(-50%);color:white;">
            <h2 style="margin:0;font-size:1.8rem;font-weight:800;text-shadow:0 2px 8px rgba(0,0,0,0.6);">{title}</h2>
            <p style="margin:4px 0 0;opacity:0.9;font-size:0.9rem;">{subtitle}</p>
        </div>
    </div>""", unsafe_allow_html=True)

def predict(district, season, year):
    try:
        from train import predict_future
        return predict_future(district, season, year, df,
                              model_dir=get_model_dir(st.session_state.selected_crop))
    except Exception as e:
        return {"error": str(e)}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 0.5rem;'>
        <img src='https://upload.wikimedia.org/wikipedia/commons/1/11/Flag_of_Sri_Lanka.svg'
             style='width:70px;border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,0.3);'>
        <h2 style='margin:10px 0 4px;font-size:1.1rem;font-weight:800;'>Paddy Harvest Predictor</h2>
        <p style='font-size:0.78rem;opacity:0.8;margin:0;'>Sri Lanka · ML Powered</p>
    </div>""", unsafe_allow_html=True)
    st.divider()
    # Crop selector
    crop_options = {k: f"{v['emoji']} {v['label']}" for k,v in ALL_CROPS.items()}
    crop_keys    = list(crop_options.keys())
    crop_labels  = list(crop_options.values())
    current_idx  = crop_keys.index(st.session_state.selected_crop) if st.session_state.selected_crop in crop_keys else 0
    chosen_label = st.radio("🌿 Select Crop", crop_labels, index=current_idx,
                             label_visibility="visible")
    new_crop = crop_keys[crop_labels.index(chosen_label)]
    if new_crop != st.session_state.selected_crop:
        st.session_state.selected_crop = new_crop
        st.rerun()
    # Show badge for crops without data yet
    if ALL_CROPS[st.session_state.selected_crop].get("status") == "awaiting_data":
        st.markdown("<div style='background:rgba(255,165,0,0.25);border-radius:6px;padding:5px 10px;font-size:0.78rem;'>📂 Upload data to enable</div>", unsafe_allow_html=True)
    st.divider()
    page = st.radio("", ["🏠 Home","🔮 Predict","📊 Explore Data","📈 Trends","🤖 Model Info"],
                    label_visibility="collapsed")
    st.divider()
    if df is not None:
        seasons_str = " & ".join(SEASONS)
        st.markdown(f"""
        <div style='font-size:0.82rem;opacity:0.85;line-height:2.2;'>
        {crop_cfg["emoji"]} <b>{crop_cfg["label"]}</b><br>
        📁 <b>{len(df):,}</b> records &nbsp;|&nbsp; 📍 <b>{len(DISTRICTS)}</b> districts<br>
        📅 <b>1979 – 2024</b> &nbsp;|&nbsp; 🌦️ {seasons_str}
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    if os.path.exists(get_meta_path(st.session_state.selected_crop)):
        st.markdown("<div style='background:rgba(255,255,255,0.15);border-radius:8px;padding:8px 12px;font-size:0.82rem;'>✅ Models ready</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='background:rgba(255,80,0,0.25);border-radius:8px;padding:8px 12px;font-size:0.82rem;'>⚠️ Run train_all_crops.py</div>", unsafe_allow_html=True)

# ═══ HOME ════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown(f"""
    <div class="hero">
        <img src="{IMG_HERO}">
        <div class="hero-text">
            <h1>🌾 Sri Lanka Paddy Harvest Predictor</h1>
            <p>Machine Learning · District-wise Forecasting · 1979 – 2030+</p>
        </div>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        total_prod = df["production_mt"].sum() / 1e6
        avg_yield  = df["yield_kg_ha"].mean()
        years_span = int(df["year"].max()) - int(df["year"].min()) + 1
        st.markdown(f"""
        <div class="stat-strip">
            <div class="stat-pill">📍 {len(DISTRICTS)} Districts</div>
            <div class="stat-pill">📅 {years_span} Years of Data</div>
            <div class="stat-pill">📦 {total_prod:.0f}M MT Total Production</div>
            <div class="stat-pill">🌾 {avg_yield:.0f} kg/ha Avg Yield</div>
            <div class="stat-pill">🤖 3 ML Models Trained</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    cards = [
        (IMG_FIELD2,  "🌱 District-wise Analysis",
         "Browse <b>45 years</b> of paddy data across all 25 districts for both Maha and Yala seasons."),
        (IMG_FARMER,  "👨‍🌾 Yield Prediction",
         "<b>Predict future harvests</b> for any district up to 2035 using trained ML models."),
        (IMG_HARVEST, "📊 Data-Driven Insights",
         "<b>Analyse trends</b> in production, harvested extent and yield with interactive charts."),
    ]
    for col_obj, (img, cap, desc) in zip([c1, c2, c3], cards):
        with col_obj:
            st.markdown(f"""
            <div class="img-card">
                <img src="{img}">
                <div class="img-caption">{cap}</div>
            </div>
            <p style="margin-top:0.7rem;font-size:0.92rem;">{desc}</p>""",
            unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="section-head">About This Project</div>', unsafe_allow_html=True)
        st.markdown("""
This dashboard is part of a **Final Year Research Project** predicting paddy harvest in Sri Lanka
using machine learning. Data spans **1979–2024** from the Department of Agriculture, Sri Lanka.

Three metrics are predicted per district: **Average Yield** (kg/ha), **Production** (MT), and
**Harvested Extent** (ha). Models are selected via 5-fold cross-validation from Random Forest,
Gradient Boosting, and Linear Regression algorithms.
        """)
    with col2:
        st.markdown('<div class="section-head">Quick Start</div>', unsafe_allow_html=True)
        st.markdown("""
1. Click **🔮 Predict** in the sidebar
2. Select a district & season
3. Enter a target year (e.g. 2030)
4. Click **Predict Harvest**
        """)

# ═══ PREDICT ═════════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    mini_banner(IMG_FIELD2, "🔮 Harvest Prediction",
                "Select a district, season and target year for ML-powered forecasts")
    if crop_cfg.get("status") == "awaiting_data":
        st.warning(f"### {crop_cfg['emoji']} {crop_cfg['label']} data not loaded yet")
        st.info(f"**To add {crop_cfg['label']} data:**\n\n"
                f"1. Place your Excel files in `data/raw/{st.session_state.selected_crop}/`\n"
                f"2. Update file paths in `scripts/crop_config.py`\n"
                f"3. Run: `python scripts/generic_preprocess.py --crop {st.session_state.selected_crop}`\n"
                f"4. Run: `python scripts/train.py` (after updating DATA_PATH for the crop)")
        st.stop()
    if df is None:
        st.error("Run scripts/preprocess.py first."); st.stop()
    if not os.path.exists(get_meta_path(st.session_state.selected_crop)):
        st.error("Run scripts/train_all_crops.py first."); st.stop()

    col1, col2, col3 = st.columns(3)
    with col1: district = st.selectbox("📍 District", DISTRICTS)
    with col2: season = st.selectbox("🌦️ Season", SEASONS,
                                      help="Maha=Oct–Mar | Yala=Apr–Sep")
    with col3: target_year = st.number_input("📅 Target Year", 2025, 2060, 2030, 1)

    if st.button("🚀  Predict Harvest", type="primary", use_container_width=True):
        with st.spinner("Running ML models..."):
            preds = predict(district, season, int(target_year))

        if "error" in preds:
            st.error(f"Error: {preds['error']}")
        else:
            st.markdown(f"""
            <div class="pred-banner">
                <h3>Predictions for</h3>
                <h2>📍 {district} &nbsp;·&nbsp; {season} Season &nbsp;·&nbsp; {target_year}</h2>
            </div>""", unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)
            for col_obj, (key, (label, unit, color, icon)) in zip([c1,c2,c3], TARGET_INFO.items()):
                val = preds.get(key)
                disp = f"{val:,.0f}" if val is not None else "N/A"
                with col_obj:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{icon} {label}</div>
                        <div class="metric-value">{disp}</div>
                        <div class="metric-unit">{unit}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown('<div class="section-head">Historical Data + Prediction Point</div>',
                        unsafe_allow_html=True)
            hist = df[(df["district"]==district)&(df["season"]==season)].sort_values("year")
            fig  = make_subplots(rows=1, cols=3,
                                  subplot_titles=["Yield (kg/ha)","Production (MT)","Harvested Extent (ha)"])
            clrs = ["#2e7d32","#1565c0","#6a1b9a"]
            for i, (key, (label, unit, color, _)) in enumerate(TARGET_INFO.items(), 1):
                h = hist[["year",key]].dropna()
                fig.add_trace(go.Scatter(x=h["year"], y=h[key], mode="lines+markers",
                    line=dict(color=clrs[i-1],width=2), marker=dict(size=5),
                    name=label), row=1, col=i)
                pv = preds.get(key)
                if pv:
                    fig.add_trace(go.Scatter(x=[target_year], y=[pv], mode="markers",
                        marker=dict(color="red",size=14,symbol="star",
                                    line=dict(color="white",width=2)),
                        name=f"Pred {target_year}", showlegend=(i==1)), row=1, col=i)
            fig.update_layout(height=320, template="plotly_white",
                               margin=dict(t=40,b=10),
                               legend=dict(orientation="h",yanchor="bottom",y=1.02))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown('<div class="section-head">Multi-Year Forecast 2025–2035</div>',
                        unsafe_allow_html=True)
            frows = []
            for yr in range(2025, 2036):
                p = predict(district, season, yr)
                if "error" not in p:
                    row = {"Year": yr}
                    row["Yield (kg/ha)"] = round(p.get("yield_kg_ha", 0))
                    row["Production (MT)"] = round(p.get("production_mt", 0))
                    row["Harvested Extent (ha)"] = round(p.get("harvested_extent_ha", 0))
                    frows.append(row)
            fdf = pd.DataFrame(frows)
            fig2 = px.line(fdf, x="Year",
                           y=["Yield (kg/ha)","Production (MT)","Harvested Extent (ha)"],
                           markers=True, template="plotly_white",
                           color_discrete_sequence=["#2e7d32","#1565c0","#6a1b9a"])
            fig2.update_traces(line_width=2.5)
            fig2.update_layout(height=320, legend_title="",
                                legend=dict(orientation="h",yanchor="bottom",y=1.02),
                                margin=dict(t=10,b=10))
            st.plotly_chart(fig2, use_container_width=True)
            st.dataframe(fdf.set_index("Year"), use_container_width=True)
            st.markdown('<div class="info-box">ℹ️ Predictions based on historical trends 1979–2024. '
                        'Actual values may vary due to climate, policy, and other factors.</div>',
                        unsafe_allow_html=True)

# ═══ EXPLORE DATA ════════════════════════════════════════════════════════════
elif page == "📊 Explore Data":
    mini_banner(IMG_SL_MAP, "📊 Explore Historical Data",
                "Browse 45 years of district-wise paddy statistics")
    if df is None:
        st.error("No data found."); st.stop()

    c1, c2, c3 = st.columns(3)
    with c1: sel_districts = st.multiselect("Districts", DISTRICTS, default=DISTRICTS[:4])
    with c2: sel_season = st.selectbox("Season", ["Both"]+SEASONS)
    with c3: sel_target = st.selectbox("Metric", list(TARGET_INFO.keys()),
                                        format_func=lambda k: TARGET_INFO[k][0])

    filtered = df[df["district"].isin(sel_districts)].copy()
    if sel_season != "Both":
        filtered = filtered[filtered["season"]==sel_season]
    filtered = filtered.sort_values("year")
    label, unit, color, icon = TARGET_INFO[sel_target]

    fig = px.line(filtered, x="year", y=sel_target, color="district",
                  line_dash="season" if sel_season=="Both" else None,
                  markers=True, template="plotly_white",
                  labels={"year":"Year", sel_target:f"{label} ({unit})",
                           "district":"District","season":"Season"},
                  color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_traces(line_width=2)
    fig.update_layout(height=420, hovermode="x unified",
                       legend=dict(orientation="h",yanchor="bottom",y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-head">Summary Statistics</div>', unsafe_allow_html=True)
    if len(filtered) > 0:
        summary = (filtered.groupby(["district","season"])[sel_target]
                   .agg(["mean","min","max","std"]).round(1).reset_index())
        summary.columns = ["District","Season",f"Mean {unit}",f"Min {unit}",
                            f"Max {unit}",f"Std Dev {unit}"]
        st.dataframe(summary, use_container_width=True)

    with st.expander("📄 View raw data"):
        st.dataframe(filtered[["district","year","season",
                                "yield_kg_ha","production_mt","harvested_extent_ha"]]
                     .sort_values(["district","season","year"]), use_container_width=True)

# ═══ TRENDS ══════════════════════════════════════════════════════════════════
elif page == "📈 Trends":
    mini_banner(IMG_HERO, "📈 National & District Trends",
                "Analyse paddy production trends across Sri Lanka")
    if df is None:
        st.error("No data found."); st.stop()

    tab1, tab2, tab3 = st.tabs(["🌍 National Overview","🏆 Top Districts","📍 District Deep-Dive"])

    with tab1:
        nat = df.groupby(["year","season"])[list(TARGET_INFO.keys())].mean().reset_index()
        for key, (label, unit, color, icon) in TARGET_INFO.items():
            fig = px.area(nat, x="year", y=key, color="season",
                          title=f"{icon} National Average {label}",
                          labels={"year":"Year", key:f"{label} ({unit})", "season":"Season"},
                          color_discrete_sequence=["#2e7d32","#ff8f00"],
                          template="plotly_white")
            fig.update_layout(height=270,
                               legend=dict(orientation="h",yanchor="bottom",y=1.02),
                               margin=dict(t=40,b=10))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        sel_metric = st.selectbox("Metric", list(TARGET_INFO.keys()),
                                   format_func=lambda k: TARGET_INFO[k][0])
        top_n = st.slider("Top N districts", 5, len(DISTRICTS), 10)
        recent = (df[df["year"]>=2015].groupby("district")[sel_metric]
                  .mean().nlargest(top_n).reset_index())
        label, unit, color, icon = TARGET_INFO[sel_metric]
        fig = px.bar(recent.sort_values(sel_metric),
                     x=sel_metric, y="district", orientation="h",
                     title=f"Top {top_n} Districts by {label} (2015–2024 avg)",
                     labels={sel_metric:f"{label} ({unit})","district":"District"},
                     color=sel_metric, color_continuous_scale="Greens",
                     template="plotly_white")
        fig.update_layout(height=420, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        left, right = st.columns([1, 3])
        with left:
            dist_sel = st.selectbox("District", DISTRICTS)
            st.markdown(f"<img src='{IMG_FARMER}' style='width:100%;border-radius:10px;margin-top:1rem;'>",
                        unsafe_allow_html=True)
        with right:
            d_data = df[df["district"]==dist_sel].sort_values("year")
            for key, (label, unit, color, icon) in TARGET_INFO.items():
                fig = px.line(d_data, x="year", y=key, color="season",
                              title=f"{icon} {label} — {dist_sel}",
                              labels={"year":"Year", key:f"{label} ({unit})", "season":"Season"},
                              color_discrete_sequence=["#2e7d32","#ff8f00"],
                              template="plotly_white")
                fig.update_traces(line_width=2.5)
                fig.update_layout(height=240, margin=dict(t=40,b=10),
                                   legend=dict(orientation="h",yanchor="bottom",y=1.02))
                st.plotly_chart(fig, use_container_width=True)

# ═══ MODEL INFO ══════════════════════════════════════════════════════════════
elif page == "🤖 Model Info":
    mini_banner(IMG_HARVEST, "🤖 ML Model Information",
                "Model architecture, performance metrics and feature engineering")
    if not meta:
        st.warning("No model metadata. Run scripts/train.py first."); st.stop()

    st.markdown('<div class="info-box">Models are selected per target via 5-fold cross-validation '
                'from Random Forest, Gradient Boosting, and Linear Regression. '
                'Best model is retrained on the full dataset.</div>', unsafe_allow_html=True)

    for target, (label, unit, color, icon) in TARGET_INFO.items():
        if target not in meta: continue
        m  = meta[target]
        tm = m.get("train_metrics", {})
        with st.expander(f"{icon}  {label}", expanded=True):
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Best Model", m.get("best_model","N/A"))
            c2.metric("Train R²",   tm.get("r2","N/A"))
            c3.metric("MAE",        f"{tm.get('mae','N/A')} {unit}")
            c4.metric("RMSE",       f"{tm.get('rmse','N/A')} {unit}")
            cv = m.get("cv_metrics", {})
            if cv:
                cv_df = pd.DataFrame([
                    {"Model": k, "CV R² Mean": v["cv_r2_mean"], "CV R² Std ±": v["cv_r2_std"]}
                    for k, v in cv.items()])
                st.dataframe(cv_df.set_index("Model"), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-head">Feature Engineering</div>', unsafe_allow_html=True)
        st.markdown("""
- `year`, `year²`, `year_norm` — trend features
- `season_enc` — Maha=1, Yala=0
- `district_enc` — label-encoded district
- Lag-1 & Lag-2 values for each of 3 targets
- 3-year rolling mean for each of 3 targets
        """)
    with col2:
        st.markdown('<div class="section-head">Training Strategy</div>', unsafe_allow_html=True)
        st.markdown("""
- 5-fold cross-validation for model selection
- Candidates: Random Forest, Gradient Boosting, Linear Regression
- Best model retrained on full 1979–2024 dataset
- Predictions clipped at zero (no negatives)
- Lag features from real historical data at inference
        """)

    st.markdown('<div class="section-head">Data Sources</div>', unsafe_allow_html=True)
    st.markdown("""
| File | Season | Coverage |
|------|--------|----------|
| Average Yield – Maha | Maha | 1979–2024 |
| Average Yield – Yala | Yala | 1979–2024 |
| Harvested Extent – Maha | Maha | 1979–2024 |
| Harvested Extent – Yala | Yala | 1979–2024 |
| Production – Maha | Maha | 1979–2024 |
| Production – Yala | Yala | 1979–2024 |

*Source: Department of Agriculture, Sri Lanka*
    """)
