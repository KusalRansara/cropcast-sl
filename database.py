"""
database.py
-----------
Dual-mode database layer for CropCast.
  - Production (Vercel): PostgreSQL via DATABASE_URL env var (Supabase)
  - Local dev:           SQLite fallback (no env var needed)
"""

import os
import hashlib
import secrets
from contextlib import contextmanager

DATABASE_URL = os.environ.get("DATABASE_URL", "")  # set on Vercel/Supabase

# ── Detect which backend to use ───────────────────────────────
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    import psycopg2.extras
    from psycopg2 import errors as pg_errors
else:
    import sqlite3
    BASE    = os.path.dirname(os.path.abspath(__file__))
    DB_PATH = os.path.join(BASE, "data", "cropcast.db")

# ── Connection helpers ────────────────────────────────────────
@contextmanager
def _get_conn():
    if USE_POSTGRES:
        conn = psycopg2.connect(DATABASE_URL, sslmode="require")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        import sqlite3
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

def _fetchone(cursor):
    row = cursor.fetchone()
    if row is None:
        return None
    if USE_POSTGRES:
        return dict(row)
    return dict(row)   # sqlite3.Row also supports dict()

def _fetchall(cursor):
    rows = cursor.fetchall()
    if USE_POSTGRES:
        return [dict(r) for r in rows]
    return [dict(r) for r in rows]

def _ph():
    """Return the right placeholder token for the active backend."""
    return "%s" if USE_POSTGRES else "?"

# ── Schema initialisation ─────────────────────────────────────
def init_db():
    ph = _ph()
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            SERIAL PRIMARY KEY,
                    username      TEXT UNIQUE NOT NULL,
                    email         TEXT UNIQUE NOT NULL,
                    full_name     TEXT DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role          TEXT DEFAULT 'user',
                    created_at    TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id         SERIAL PRIMARY KEY,
                    username   TEXT NOT NULL,
                    crop       TEXT NOT NULL,
                    district   TEXT NOT NULL,
                    season     TEXT DEFAULT '',
                    year       INTEGER NOT NULL,
                    yield_val  REAL,
                    production REAL,
                    extent     REAL,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
        else:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT UNIQUE NOT NULL,
                    email         TEXT UNIQUE NOT NULL,
                    full_name     TEXT DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role          TEXT DEFAULT 'user',
                    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    username   TEXT NOT NULL,
                    crop       TEXT NOT NULL,
                    district   TEXT NOT NULL,
                    season     TEXT DEFAULT '',
                    year       INTEGER NOT NULL,
                    yield_val  REAL,
                    production REAL,
                    extent     REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Upgrade: add role column if missing
            try:
                cur.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'")
            except Exception:
                pass

# ── Password helpers ──────────────────────────────────────────
def _hash_password(password: str) -> str:
    salt   = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{hashed}"

def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, hashed = stored.split(":", 1)
        return hashlib.sha256((salt + password).encode()).hexdigest() == hashed
    except Exception:
        return False

def update_password(email: str, new_password: str) -> bool:
    ph = _ph()
    hashed = _hash_password(new_password)
    try:
        with _get_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"UPDATE users SET password_hash = {ph} WHERE email = {ph}",
                (hashed, email.strip().lower())
            )
            return cur.rowcount > 0
    except Exception:
        return False

# ── User CRUD ─────────────────────────────────────────────────
def get_user_by_username(username: str):
    ph = _ph()
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur = psycopg2.extras.RealDictCursor(conn)
        cur.execute(f"SELECT * FROM users WHERE username = {ph}", (username,))
        row = cur.fetchone()
        return dict(row) if row else None

def get_user_by_email(email: str):
    ph = _ph()
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur = psycopg2.extras.RealDictCursor(conn)
        cur.execute(f"SELECT * FROM users WHERE email = {ph}", (email,))
        row = cur.fetchone()
        return dict(row) if row else None

def create_user(username: str, email: str, full_name: str, password: str) -> bool:
    ph = _ph()
    try:
        hashed = _hash_password(password)
        with _get_conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"INSERT INTO users (username, email, full_name, password_hash) VALUES ({ph},{ph},{ph},{ph})",
                (username.strip(), email.strip().lower(), full_name.strip(), hashed)
            )
        return True
    except Exception as e:
        err = str(e).lower()
        if "unique" in err or "duplicate" in err:
            return False
        raise

def authenticate_user(username: str, password: str):
    user = get_user_by_username(username)
    if not user:
        return None
    return user if _verify_password(password, user["password_hash"]) else None

def get_all_users():
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur = psycopg2.extras.RealDictCursor(conn)
        cur.execute(
            "SELECT id, username, email, full_name, role, created_at FROM users ORDER BY created_at DESC"
        )
        return [dict(r) for r in cur.fetchall()]

# ── Prediction history ────────────────────────────────────────
def save_prediction(username: str, data: dict):
    ph = _ph()
    with _get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            f"""INSERT INTO predictions (username, crop, district, season, year, yield_val, production, extent)
                VALUES ({ph},{ph},{ph},{ph},{ph},{ph},{ph},{ph})""",
            (
                username,
                data.get("crop", ""),
                data.get("district", ""),
                data.get("season", ""),
                int(data.get("year", 0)),
                float(data.get("yield_val", 0) or 0),
                float(data.get("production", 0) or 0),
                float(data.get("extent", 0) or 0),
            )
        )

def get_user_predictions(username: str):
    ph = _ph()
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur = psycopg2.extras.RealDictCursor(conn)
        cur.execute(
            f"SELECT * FROM predictions WHERE username={ph} ORDER BY created_at DESC LIMIT 100",
            (username,)
        )
        return [dict(r) for r in cur.fetchall()]

def get_prediction_counts():
    with _get_conn() as conn:
        cur = conn.cursor()
        if USE_POSTGRES:
            cur = psycopg2.extras.RealDictCursor(conn)
        cur.execute("SELECT crop, COUNT(*) as count FROM predictions GROUP BY crop")
        by_crop = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT COUNT(*) as n FROM predictions")
        row = cur.fetchone()
        total = row["n"] if row else 0
        return {"by_crop": by_crop, "total": total}
