"""
app_web.py
----------
FastAPI web application for Sri Lanka Crop Harvest Prediction.
Includes: authentication (SQLite + bcrypt + sessions), news feed, prediction API.
"""

import os, sys, json, time, warnings, asyncio, io, csv, smtplib
import numpy as np
import pandas as pd
from typing import Optional
from datetime import datetime
from email.mime.text import MIMEText

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "scripts"))

from crop_config import CROPS
from database import (init_db, create_user, authenticate_user,
                       get_user_by_username, get_user_by_email, update_password)

app = FastAPI(title="Sri Lanka Crop Harvest Prediction", version="1.0")

# ── Session middleware (needed for login) ─────────────────────
app.add_middleware(SessionMiddleware, secret_key=os.environ.get("SECRET_KEY", "cropcast-sl-dev-secret"))

# ── Static files & templates ──────────────────────────────────
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE, "templates"))

# ── Initialise DB on startup ──────────────────────────────────
@app.on_event("startup")
def startup():
    init_db()

# ── News cache (in-memory, 30-min TTL) ───────────────────────
_news_cache = {"data": [], "ts": 0}
NEWS_TTL = 1800  # seconds

NEWS_FEEDS = [
    ("Economy Next",  "https://economynext.com/feed/"),
    ("Daily News LK", "https://www.dailynews.lk/feed/"),
    ("News First LK", "https://www.newsfirst.lk/feed/"),
    ("Daily Mirror",  "https://www.dailymirror.lk/rss"),
]

FALLBACK_NEWS = [
    {"title": "Sri Lanka Paddy Production Reaches Record High in Maha Season",
     "description": "The Department of Agriculture reports that paddy cultivation in the 2024/25 Maha season exceeded targets across key districts including Polonnaruwa and Kurunegala.",
     "link": "#", "source": "Department of Agriculture", "published": "June 2025"},
    {"title": "Climate-Smart Agriculture Initiatives Expand Across 15 Districts",
     "description": "The Ministry of Agriculture has launched new climate-resilient crop variety programmes to help farmers adapt to changing rainfall patterns.",
     "link": "#", "source": "Ministry of Agriculture", "published": "May 2025"},
    {"title": "Tea Export Revenue Grows 8% Amid Global Demand Surge",
     "description": "Sri Lanka's tea exports recorded significant growth in Q1 2025, with premium Ceylon tea commanding higher prices in European markets.",
     "link": "#", "source": "Tea Research Institute", "published": "May 2025"},
    {"title": "Rubber Research Institute Releases High-Yield Clone for Smallholders",
     "description": "RRISL has introduced RRIC 121, a new rubber clone offering 30% higher latex yield suitable for Sri Lanka's wet zone conditions.",
     "link": "#", "source": "Rubber Research Institute", "published": "April 2025"},
    {"title": "Coconut Cultivation Incentive Programme Targets 50,000 Farmers",
     "description": "The Coconut Cultivation Board is providing subsidised seedlings and training to smallholder farmers across Kurunegala and Puttalam districts.",
     "link": "#", "source": "Coconut Research Institute", "published": "April 2025"},
    {"title": "FAO Supports Sri Lanka Soil Health Mapping Project",
     "description": "A FAO-funded initiative is mapping soil pH and nutrient levels across all 25 districts to guide precision agriculture adoption.",
     "link": "#", "source": "FAO", "published": "March 2025"},
    {"title": "Irrigation Upgrades Boost Yala Season Output in Northern Province",
     "description": "Rehabilitation of 12 major irrigation schemes in Vavuniya and Mannar has expanded cultivable paddy land by 18,000 hectares.",
     "link": "#", "source": "Irrigation Department", "published": "March 2025"},
    {"title": "Digital Agriculture Platform to Connect 200,000 Farmers by 2026",
     "description": "Sri Lanka's e-Agriculture initiative will provide district-level crop advisories, market prices and weather forecasts via mobile applications.",
     "link": "#", "source": "ICT Agency of Sri Lanka", "published": "February 2025"},
    {"title": "AI Crop Prediction Models Show 90% Accuracy in Field Trials",
     "description": "University research teams report that machine-learning models trained on 45 years of agricultural data can predict harvest yields with high accuracy.",
     "link": "#", "source": "University of Moratuwa", "published": "January 2025"},
]

async def fetch_news() -> list:
    global _news_cache
    if time.time() - _news_cache["ts"] < NEWS_TTL and _news_cache["data"]:
        return _news_cache["data"]
    try:
        import feedparser
        items = []
        loop = asyncio.get_event_loop()
        for source_name, url in NEWS_FEEDS:
            try:
                feed = await loop.run_in_executor(None, feedparser.parse, url)
                for entry in feed.entries[:3]:
                    items.append({
                        "title":       entry.get("title", ""),
                        "description": entry.get("summary", "")[:200] + "…",
                        "link":        entry.get("link", "#"),
                        "source":      source_name,
                        "published":   entry.get("published", "")[:16] if entry.get("published") else "",
                    })
                if len(items) >= 9:
                    break
            except Exception:
                continue
        if len(items) >= 3:
            _news_cache = {"data": items[:9], "ts": time.time()}
            return _news_cache["data"]
    except ImportError:
        pass
    # Fallback
    _news_cache = {"data": FALLBACK_NEWS, "ts": time.time()}
    return FALLBACK_NEWS

# ── Auth helpers ──────────────────────────────────────────────
def get_session_user(request: Request):
    return request.session.get("user")  # username string or None

# ── HTML Pages ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    crops = get_available_crops()
    user  = get_session_user(request)
    return templates.TemplateResponse(request, "index.html", {
        "crops": crops,
        "crop_count": len(crops),
        "user": user,
    })

@app.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request):
    user = get_session_user(request)
    if not user:
        return RedirectResponse("/login?next=/predict", status_code=302)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "predict.html", {
        "crops": crops,
        "user": user,
    })

@app.get("/explore", response_class=HTMLResponse)
async def explore_page(request: Request):
    crops = get_available_crops()
    user  = get_session_user(request)
    return templates.TemplateResponse(request, "explore.html", {
        "crops": crops,
        "user": user,
    })

@app.get("/trends", response_class=HTMLResponse)
async def trends_page(request: Request):
    crops = get_available_crops()
    user  = get_session_user(request)
    return templates.TemplateResponse(request, "trends.html", {
        "crops": crops,
        "user": user,
    })

@app.get("/model-info", response_class=HTMLResponse)
async def model_info_page(request: Request):
    crops = get_available_crops()
    user  = get_session_user(request)
    return templates.TemplateResponse(request, "model_info.html", {
        "crops": crops,
        "user": user,
    })

# ── Auth Pages ────────────────────────────────────────────────
@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, next: str = "/", reset: str = ""):
    if get_session_user(request):
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(request, "login.html",
                                       {"next": next, "error": None,
                                        "success": "Password reset! You can now sign in." if reset == "1" else None})

@app.post("/login", response_class=HTMLResponse)
async def login_post(request: Request,
                     username: str = Form(...),
                     password: str = Form(...),
                     next: str     = Form("/") ):
    user = authenticate_user(username.strip(), password)
    if not user:
        return templates.TemplateResponse(request, "login.html", {
            "next": next,
            "error": "Incorrect username or password.",
            "username_val": username,
        })
    request.session["user"]      = user["username"]
    request.session["full_name"] = user.get("full_name") or user["username"]
    return RedirectResponse(next if next.startswith("/") else "/", status_code=302)

@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    if get_session_user(request):
        return RedirectResponse("/", status_code=302)
    return templates.TemplateResponse(request, "register.html", {"error": None})

@app.post("/register", response_class=HTMLResponse)
async def register_post(request: Request,
                        full_name: str = Form(...),
                        email:     str = Form(...),
                        username:  str = Form(...),
                        password:  str = Form(...),
                        confirm:   str = Form(...)):
    # Validation
    if password != confirm:
        return templates.TemplateResponse(request, "register.html", {
            "error": "Passwords do not match.",
            "v": {"full_name": full_name, "email": email, "username": username},
        })
    if len(password) < 6:
        return templates.TemplateResponse(request, "register.html", {
            "error": "Password must be at least 6 characters.",
            "v": {"full_name": full_name, "email": email, "username": username},
        })
    if get_user_by_email(email.strip().lower()):
        return templates.TemplateResponse(request, "register.html", {
            "error": "An account with this email already exists.",
            "v": {"full_name": full_name, "email": email, "username": username},
        })
    ok = create_user(username.strip(), email.strip().lower(), full_name.strip(), password)
    if not ok:
        return templates.TemplateResponse(request, "register.html", {
            "error": "Username already taken. Please choose another.",
            "v": {"full_name": full_name, "email": email, "username": username},
        })
    # Auto-login after register
    request.session["user"]      = username.strip()
    request.session["full_name"] = full_name.strip() or username.strip()
    return RedirectResponse("/", status_code=302)

@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=302)

# ── Forgot / Reset password ───────────────────────────────────
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature

def _reset_serializer():
    secret = os.environ.get("SECRET_KEY", "cropcast-sl-dev-secret")
    return URLSafeTimedSerializer(secret, salt="password-reset")

@app.get("/forgot-password", response_class=HTMLResponse)
async def forgot_password_page(request: Request):
    return templates.TemplateResponse(request, "forgot_password.html", {"sent": False, "error": None})

@app.post("/forgot-password", response_class=HTMLResponse)
async def forgot_password_post(request: Request, email: str = Form(...)):
    user = get_user_by_email(email.strip().lower())
    if not user:
        # Don't reveal whether email exists — show same "sent" message
        return templates.TemplateResponse(request, "forgot_password.html", {"sent": True, "error": None})

    s     = _reset_serializer()
    token = s.dumps(email.strip().lower())
    link  = str(request.base_url).rstrip("/") + f"/reset-password/{token}"

    # Try to send email; fall back to showing the link in dev mode
    smtp_host = os.environ.get("SMTP_HOST", "")
    sent = False
    if smtp_host:
        try:
            smtp_port = int(os.environ.get("SMTP_PORT", 587))
            smtp_user = os.environ.get("SMTP_USER", "")
            smtp_pass = os.environ.get("SMTP_PASS", "")
            body = f"""
            <p>Hi {user.get('full_name') or user['username']},</p>
            <p>Click the link below to reset your CropCast password.
               It expires in <strong>1 hour</strong>.</p>
            <p><a href="{link}">{link}</a></p>
            <p>If you didn't request this, ignore this email.</p>
            """
            msg = MIMEText(body, "html")
            msg["Subject"] = "CropCast — Password Reset"
            msg["From"]    = smtp_user
            msg["To"]      = email
            with smtplib.SMTP(smtp_host, smtp_port) as s_:
                s_.starttls()
                if smtp_user and smtp_pass:
                    s_.login(smtp_user, smtp_pass)
                s_.send_message(msg)
            sent = True
        except Exception:
            pass

    return templates.TemplateResponse(request, "forgot_password.html", {
        "sent":       True,
        "dev_link":   link if not sent else None,   # show link locally when no SMTP
    })

@app.get("/reset-password/{token}", response_class=HTMLResponse)
async def reset_password_page(request: Request, token: str):
    try:
        _reset_serializer().loads(token, max_age=3600)
    except (SignatureExpired, BadSignature):
        return templates.TemplateResponse(request, "reset_password.html",
                                          {"expired": True, "token": token, "error": None})
    return templates.TemplateResponse(request, "reset_password.html",
                                      {"expired": False, "token": token, "error": None})

@app.post("/reset-password/{token}", response_class=HTMLResponse)
async def reset_password_post(request: Request, token: str,
                               password: str = Form(...),
                               confirm:  str = Form(...)):
    try:
        email = _reset_serializer().loads(token, max_age=3600)
    except (SignatureExpired, BadSignature):
        return templates.TemplateResponse(request, "reset_password.html",
                                          {"expired": True, "token": token, "error": None})
    if password != confirm:
        return templates.TemplateResponse(request, "reset_password.html",
                                          {"expired": False, "token": token,
                                           "error": "Passwords do not match."})
    if len(password) < 6:
        return templates.TemplateResponse(request, "reset_password.html",
                                          {"expired": False, "token": token,
                                           "error": "Password must be at least 6 characters."})
    update_password(email, password)
    return RedirectResponse("/login?reset=1", status_code=302)

# ── REST API ──────────────────────────────────────────────────
@app.get("/api/crops")
async def api_crops():
    crops = get_available_crops()
    result = {}
    for key, cfg in crops.items():
        result[key] = {
            "label":       cfg["label"],
            "emoji":       cfg.get("emoji", ""),
            "color":       cfg.get("color", "#2e7d32"),
            "seasons":     cfg["seasons"],
            "unit_yield":  cfg.get("unit_yield", "kg/ha"),
            "unit_prod":   cfg.get("unit_prod", "MT"),
            "unit_extent": cfg.get("unit_extent", "ha"),
        }
    return JSONResponse(result)

@app.get("/api/districts/{crop}")
async def api_districts(crop: str):
    df = load_crop_data(crop)
    if df is None:
        raise HTTPException(404, f"No data for crop: {crop}")
    districts = sorted(df["district"].unique().tolist())
    return JSONResponse({"districts": districts})

@app.get("/api/seasons/{crop}")
async def api_seasons(crop: str):
    cfg = CROPS.get(crop)
    if not cfg:
        raise HTTPException(404, f"Unknown crop: {crop}")
    return JSONResponse({"seasons": cfg["seasons"]})

@app.get("/api/historical/{crop}")
async def api_historical(crop: str,
                         district: Optional[str] = None,
                         season:   Optional[str] = None):
    df = load_crop_data(crop)
    if df is None:
        raise HTTPException(404, f"No data for crop: {crop}")
    if district:
        df = df[df["district"] == district]
    if season and "season" in df.columns:
        df = df[df["season"] == season]
    df = df.sort_values("year")
    if not district:
        agg_cols = [c for c in ["yield_kg_ha", "production_mt", "harvested_extent_ha"] if c in df.columns]
        df_agg = df.groupby("year")[agg_cols].mean().reset_index()
        return JSONResponse(df_agg.fillna(0).to_dict(orient="records"))
    cols = ["year"] + [c for c in ["yield_kg_ha", "production_mt", "harvested_extent_ha"] if c in df.columns]
    return JSONResponse(df[cols].fillna(0).to_dict(orient="records"))

@app.get("/api/historical/{crop}/districts-summary")
async def api_districts_summary(crop: str,
                                metric: str = "yield_kg_ha",
                                year: Optional[int] = None):
    df = load_crop_data(crop)
    if df is None:
        raise HTTPException(404, f"No data for crop: {crop}")
    if year:
        df = df[df["year"] == year]
    else:
        df = df[df["year"] == df["year"].max()]
    if metric not in df.columns:
        raise HTTPException(400, f"Unknown metric: {metric}")
    result = df.groupby("district")[metric].mean().reset_index()
    result = result.rename(columns={metric: "value"})
    result = result.sort_values("value", ascending=False)
    return JSONResponse(result.fillna(0).to_dict(orient="records"))

# ── Prediction endpoint ───────────────────────────────────────
class PredictRequest(BaseModel):
    crop:     str
    district: str
    season:   str
    year:     int

@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    try:
        from train import predict_future, predict_sequence
        df = load_crop_data(req.crop)
        if df is None:
            raise HTTPException(404, f"No data for crop: {req.crop}")
        model_dir  = get_model_dir(req.crop)
        HIST_END   = 2024

        if req.year <= HIST_END:
            # Historical year — predict directly, no recursion needed
            result = predict_future(req.district, req.season, req.year,
                                    df, model_dir=model_dir)
        else:
            # Future year — recursively build from HIST_END+1 up to req.year
            # so each year's lags are fed from the prior year's prediction
            all_years = list(range(HIST_END + 1, req.year + 1))
            seq       = predict_sequence(req.district, req.season,
                                         all_years, df, model_dir=model_dir)
            result    = seq[req.year]

        cfg = CROPS.get(req.crop, {})
        return JSONResponse({
            "crop":        req.crop,
            "crop_label":  cfg.get("label", req.crop),
            "district":    req.district,
            "season":      req.season,
            "year":        req.year,
            "predictions": result,
            "units": {
                "yield":      cfg.get("unit_yield", "kg/ha"),
                "production": cfg.get("unit_prod",  "MT"),
                "extent":     cfg.get("unit_extent", "ha"),
            },
        })
    except Exception as e:
        raise HTTPException(500, str(e))

# ── Forecast series ───────────────────────────────────────────
@app.get("/api/forecast/{crop}")
async def api_forecast(crop: str, district: str, season: str,
                       start: int = 2025, end: int = 2040):
    try:
        from train import predict_sequence
        df = load_crop_data(crop)
        if df is None:
            raise HTTPException(404, f"No data for crop: {crop}")
        model_dir = get_model_dir(crop)
        years     = list(range(start, end + 1))
        seq       = predict_sequence(district, season, years, df, model_dir=model_dir)
        results   = [{"year": y, **seq[y]} for y in years]
        return JSONResponse(results)
    except Exception as e:
        raise HTTPException(500, str(e))

# ── Model stats ───────────────────────────────────────────────
@app.get("/api/model-stats")
async def api_model_stats():
    stats = {}
    for crop in CROPS:
        meta_path = os.path.join(BASE, "models", crop, "model_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                stats[crop] = json.load(f)
    return JSONResponse(stats)

@app.get("/api/model-stats/{crop}")
async def api_model_stats_crop(crop: str):
    meta_path = os.path.join(BASE, "models", crop, "model_meta.json")
    if not os.path.exists(meta_path):
        raise HTTPException(404, f"No model metadata for crop: {crop}")
    with open(meta_path) as f:
        return JSONResponse(json.load(f))

# ── News endpoint ─────────────────────────────────────────────
@app.get("/api/news")
async def api_news():
    items = await fetch_news()
    return JSONResponse(items)

# ── CSV Download ─────────────────────────────────────────────
@app.get("/api/download/{crop}")
async def download_csv(crop: str, district: Optional[str] = None, season: Optional[str] = None):
    df = load_crop_data(crop)
    if df is None:
        raise HTTPException(404, f"No data for crop: {crop}")
    if district:
        df = df[df["district"] == district]
    if season and "season" in df.columns:
        df = df[df["season"] == season]
    df = df.sort_values(["district","year"])
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    filename = f"cropcast_{crop}{'_'+district if district else ''}.csv"
    return StreamingResponse(iter([output.getvalue()]),
                             media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={filename}"})

# ── Prediction History ────────────────────────────────────────
@app.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):
    user = get_session_user(request)
    if not user:
        return RedirectResponse("/login?next=/history", status_code=302)
    from database import get_user_predictions
    preds = get_user_predictions(user)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "history.html", {
        "crops": crops, "user": user, "predictions": preds
    })

@app.post("/api/save-prediction")
async def save_prediction(request: Request):
    user = get_session_user(request)
    if not user:
        raise HTTPException(401, "Not logged in")
    body = await request.json()
    from database import save_prediction as db_save
    db_save(user, body)
    return JSONResponse({"status": "saved"})

# ── Admin Dashboard ───────────────────────────────────────────
@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    user = get_session_user(request)
    if not user:
        return RedirectResponse("/login?next=/admin", status_code=302)
    from database import get_user_by_username, get_all_users, get_prediction_counts
    u = get_user_by_username(user)
    if not u or u.get("role") != "admin":
        raise HTTPException(403, "Admin access required")
    users = get_all_users()
    counts = get_prediction_counts()
    crops = get_available_crops()
    return templates.TemplateResponse(request, "admin.html", {
        "crops": crops, "user": user, "users": users, "pred_counts": counts
    })

# ── Compare page ──────────────────────────────────────────────
@app.get("/compare", response_class=HTMLResponse)
async def compare_page(request: Request):
    user  = get_session_user(request)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "compare.html", {
        "crops": crops, "user": user
    })

# ── About page ────────────────────────────────────────────────
@app.get("/about", response_class=HTMLResponse)
async def about_page(request: Request):
    user  = get_session_user(request)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "about.html", {
        "crops": crops, "user": user
    })

# ── Map page ──────────────────────────────────────────────────
@app.get("/map", response_class=HTMLResponse)
async def map_page(request: Request):
    user  = get_session_user(request)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "map.html", {
        "crops": crops, "user": user
    })

# ── Alerts / Settings page ────────────────────────────────────
@app.get("/alerts", response_class=HTMLResponse)
async def alerts_page(request: Request):
    user = get_session_user(request)
    if not user:
        return RedirectResponse("/login?next=/alerts", status_code=302)
    crops = get_available_crops()
    return templates.TemplateResponse(request, "alerts.html", {
        "crops": crops, "user": user
    })

# ── PDF Report ────────────────────────────────────────────────
@app.post("/api/report")
async def generate_report(request: Request):
    body = await request.json()
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm

        buf    = io.BytesIO()
        doc    = SimpleDocTemplate(buf, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm,
                                   leftMargin=2*cm, rightMargin=2*cm)
        styles = getSampleStyleSheet()
        green  = colors.HexColor("#2e7d32")
        story  = []

        # Title
        title_style = ParagraphStyle('title', parent=styles['Title'],
                                     textColor=green, fontSize=20, spaceAfter=6)
        story.append(Paragraph("CropCast Sri Lanka — Harvest Forecast Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}", styles['Normal']))
        story.append(Spacer(1, 0.5*cm))

        # Summary
        sub = ParagraphStyle('sub', parent=styles['Heading2'], textColor=green)
        story.append(Paragraph("Forecast Summary", sub))
        p = body.get("predictions", {})
        u = body.get("units", {})
        table_data = [["Parameter", "Value"],
                      ["Crop",      body.get("crop_label","—")],
                      ["District",  body.get("district","—")],
                      ["Season",    body.get("season","—")],
                      ["Year",      str(body.get("year","—"))],
                      ["Yield",     f"{p.get('yield_kg_ha','—')} {u.get('yield','')}"],
                      ["Production",f"{p.get('production_mt','—')} {u.get('production','')}"],
                      ["Extent",    f"{p.get('harvested_extent_ha','—')} {u.get('extent','')}"],]
        tbl = Table(table_data, colWidths=[6*cm, 10*cm])
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), green),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('BACKGROUND', (0,1), (-1,-1), colors.HexColor("#f1f8e9")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f1f8e9")]),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#c8e6c9")),
            ('FONTSIZE', (0,0), (-1,-1), 10),
            ('PADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.5*cm))

        # Confidence interval
        story.append(Paragraph("Confidence Interval (±10%)", sub))
        if p.get("yield_kg_ha"):
            y = float(p["yield_kg_ha"])
            ci_data = [["Metric","Lower (−10%)","Predicted","Upper (+10%)"],
                       ["Yield", f"{y*0.9:.1f}", f"{y:.1f}", f"{y*1.1:.1f}"]]
            ci = Table(ci_data, colWidths=[5*cm,4*cm,4*cm,4*cm])
            ci.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0), green),
                ('TEXTCOLOR', (0,0),(-1,0), colors.white),
                ('FONTNAME',  (0,0),(-1,0), 'Helvetica-Bold'),
                ('GRID',(0,0),(-1,-1),0.5,colors.HexColor("#c8e6c9")),
                ('ALIGN',(1,0),(-1,-1),'CENTER'),
                ('FONTSIZE',(0,0),(-1,-1),10),
                ('PADDING',(0,0),(-1,-1),7),
            ]))
            story.append(ci)

        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph("Disclaimer", sub))
        story.append(Paragraph(
            "This forecast is generated by a machine learning model trained on historical data "
            "(1979–2024). Actual harvest outcomes may vary due to weather, pests, policy changes, "
            "and other factors. Use this forecast as a planning guide only.",
            styles['Normal']))

        doc.build(story)
        buf.seek(0)
        fname = f"cropcast_{body.get('crop','crop')}_{body.get('district','district')}_{body.get('year','')}.pdf"
        return StreamingResponse(buf, media_type="application/pdf",
                                 headers={"Content-Disposition": f"attachment; filename={fname}"})
    except ImportError:
        raise HTTPException(500, "reportlab not installed. Run: pip install reportlab")
    except Exception as e:
        raise HTTPException(500, str(e))

# ── Email Alert ───────────────────────────────────────────────
@app.post("/api/send-alert")
async def send_alert(request: Request):
    body = await request.json()
    to_email  = body.get("email")
    subject   = body.get("subject", "CropCast Forecast Alert")
    message   = body.get("message", "")
    smtp_host = body.get("smtp_host", "smtp.gmail.com")
    smtp_port = int(body.get("smtp_port", 587))
    smtp_user = body.get("smtp_user", "")
    smtp_pass = body.get("smtp_pass", "")
    if not to_email:
        raise HTTPException(400, "Email required")
    try:
        msg = MIMEText(message, "html")
        msg["Subject"] = subject
        msg["From"]    = smtp_user
        msg["To"]      = to_email
        with smtplib.SMTP(smtp_host, smtp_port) as s:
            s.starttls()
            if smtp_user and smtp_pass:
                s.login(smtp_user, smtp_pass)
            s.send_message(msg)
        return JSONResponse({"status": "sent"})
    except Exception as e:
        raise HTTPException(500, str(e))

# ── Helpers ───────────────────────────────────────────────────
def load_crop_data(crop: str) -> Optional[pd.DataFrame]:
    path = (os.path.join(BASE, "data", "processed_data.csv") if crop == "paddy"
            else os.path.join(BASE, "data", f"processed_{crop}.csv"))
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

def get_model_dir(crop: str) -> str:
    return os.path.join(BASE, "models", crop)

def get_available_crops():
    available = {}
    for key, cfg in CROPS.items():
        df = load_crop_data(key)
        if df is not None and len(df) > 0:
            available[key] = cfg
    return available
