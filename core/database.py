"""
SQLite Persistence Layer for Quantum Cancer Therapeutics Discovery.
Stores authenticated user profiles and per-user compound screening history
in data/screening_history.db using Python's built-in sqlite3 module.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

IST_TZ = ZoneInfo("Asia/Kolkata") if ZoneInfo is not None else timezone(timedelta(hours=5, minutes=30))
IST_FORMAT = "%Y-%m-%d %I:%M:%S %p IST"


def format_ist_timestamp(client_iso: Optional[str] = None) -> str:
    """Returns timezone-aware Asia/Kolkata timestamp formatted as 'YYYY-MM-DD HH:MM:SS AM/PM IST'."""
    try:
        return datetime.now(IST_TZ).strftime(IST_FORMAT)
    except Exception:
        if client_iso:
            try:
                parsed = datetime.fromisoformat(str(client_iso).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone(timedelta(hours=5, minutes=30))).strftime(IST_FORMAT)
            except Exception:
                pass
        return datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime(IST_FORMAT)


def _parse_screened_at(ts_str: str) -> Optional[datetime]:
    """Parses IST 12-hour timestamps or legacy 24-hour UTC timestamps into timezone-aware datetimes."""
    raw = str(ts_str or "").strip()
    if not raw:
        return None
    for fmt, tz in ((IST_FORMAT, IST_TZ), ("%Y-%m-%d %I:%M:%S %p", IST_TZ)):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=tz)
        except ValueError:
            pass
    try:
        return datetime.strptime(raw[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "screening_history.db")

_TIMEFRAME_DAYS = {
    "week": 7,
    "month": 30,
    "year": 365,
}


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    path = db_path or DEFAULT_DB_PATH
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = _resolve_db_path(db_path)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initializes the SQLite schema for users and screening_logs tables."""
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    email TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    picture_url TEXT,
                    last_login TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS screening_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_email TEXT NOT NULL,
                    compound_name TEXT NOT NULL,
                    canonical_smiles TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    consensus_confidence REAL NOT NULL,
                    svm_conf REAL,
                    rf_conf REAL,
                    qsvm_conf REAL,
                    mw REAL,
                    logp REAL,
                    tpsa REAL,
                    lipinski_compliant INTEGER NOT NULL,
                    model_breakdown_json TEXT,
                    screened_at TEXT NOT NULL,
                    FOREIGN KEY (user_email) REFERENCES users (email)
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(screening_logs)").fetchall()}
            if "model_breakdown_json" not in cols:
                conn.execute("ALTER TABLE screening_logs ADD COLUMN model_breakdown_json TEXT")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_screening_logs_user_time
                ON screening_logs (user_email, screened_at)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_cache (
                    canonical_smiles TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (canonical_smiles, architecture)
                )
                """
            )


def upsert_user(
    email: str,
    name: str,
    picture_url: Optional[str] = None,
    last_login: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Inserts or updates a user record and refreshes last_login timestamp."""
    init_db(db_path)
    clean_email = (email or "").strip().lower()
    if not clean_email:
        raise ValueError("User email cannot be empty.")
    clean_name = (name or clean_email.split("@")[0]).strip()
    ts = last_login or format_ist_timestamp()

    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO users (email, name, picture_url, last_login)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    name = excluded.name,
                    picture_url = COALESCE(excluded.picture_url, users.picture_url),
                    last_login = excluded.last_login
                """,
                (clean_email, clean_name, picture_url, ts),
            )


def log_screening_result(
    user_email: str,
    compound_name: str,
    canonical_smiles: str,
    verdict: str,
    consensus_confidence: float,
    svm_conf: Optional[float] = None,
    rf_conf: Optional[float] = None,
    qsvm_conf: Optional[float] = None,
    mw: Optional[float] = None,
    logp: Optional[float] = None,
    tpsa: Optional[float] = None,
    lipinski_compliant: bool = True,
    screened_at: Optional[str] = None,
    model_breakdown_json: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    """Persists a completed compound screening result for the authenticated user."""
    init_db(db_path)
    clean_email = (user_email or "").strip().lower()
    if not clean_email:
        raise ValueError("user_email is required to log a screening result.")

    ts = screened_at or format_ist_timestamp()
    clean_verdict = str(verdict or "Inactive").strip().upper()
    if clean_verdict not in ("ACTIVE", "INACTIVE"):
        clean_verdict = "ACTIVE" if "active" in clean_verdict.lower() and "in" not in clean_verdict.lower() else "INACTIVE"

    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO users (email, name, last_login)
                VALUES (?, ?, ?)
                """,
                (clean_email, clean_email.split("@")[0], ts),
            )
            cur = conn.execute(
                """
                INSERT INTO screening_logs (
                    user_email, compound_name, canonical_smiles, verdict,
                    consensus_confidence, svm_conf, rf_conf, qsvm_conf,
                    mw, logp, tpsa, lipinski_compliant, model_breakdown_json, screened_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_email,
                    compound_name or "Custom Candidate",
                    canonical_smiles,
                    clean_verdict,
                    float(consensus_confidence),
                    float(svm_conf) if svm_conf is not None else None,
                    float(rf_conf) if rf_conf is not None else None,
                    float(qsvm_conf) if qsvm_conf is not None else None,
                    float(mw) if mw is not None else None,
                    float(logp) if logp is not None else None,
                    float(tpsa) if tpsa is not None else None,
                    1 if lipinski_compliant else 0,
                    model_breakdown_json,
                    ts,
                ),
            )
            return int(cur.lastrowid)


def get_user_analytics(
    user_email: str,
    timeframe: str = "all",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieves a user's personal screening history and aggregated KPIs
    filtered by timeframe ('week', 'month', 'year', or 'all').
    """
    init_db(db_path)
    clean_email = (user_email or "").strip().lower()
    tf = (timeframe or "all").strip().lower()
    if tf not in ("week", "month", "year", "all"):
        tf = "all"

    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, user_email, compound_name, canonical_smiles, verdict,
                   consensus_confidence, svm_conf, rf_conf, qsvm_conf,
                   mw, logp, tpsa, lipinski_compliant, model_breakdown_json, screened_at
            FROM screening_logs
            WHERE user_email = ?
            ORDER BY id DESC
            """,
            (clean_email,),
        ).fetchall()

    records = [dict(r) for r in rows]
    if tf in _TIMEFRAME_DAYS:
        cutoff = datetime.now(IST_TZ) - timedelta(days=_TIMEFRAME_DAYS[tf])
        filtered_records = []
        for rec in records:
            parsed_dt = _parse_screened_at(rec.get("screened_at", ""))
            if parsed_dt is not None and parsed_dt >= cutoff:
                filtered_records.append(rec)
        records = filtered_records
    total_screened = len(records)
    active_hits = sum(1 for r in records if str(r.get("verdict", "")).upper() == "ACTIVE")
    inactive_hits = total_screened - active_hits
    lipinski_compliant_count = sum(1 for r in records if int(r.get("lipinski_compliant", 0)) == 1)
    lipinski_compliance_pct = round((lipinski_compliant_count / total_screened) * 100.0, 1) if total_screened > 0 else 0.0
    mean_confidence = (
        round(sum(float(r.get("consensus_confidence", 0.0)) for r in records) / total_screened, 1)
        if total_screened > 0 else 0.0
    )

    daily_buckets: Dict[str, Dict[str, Any]] = {}
    for r in records:
        day_key = str(r.get("screened_at", ""))[:10]
        if day_key not in daily_buckets:
            daily_buckets[day_key] = {"date": day_key, "active": 0, "inactive": 0, "total": 0}
        if str(r.get("verdict", "")).upper() == "ACTIVE":
            daily_buckets[day_key]["active"] += 1
        else:
            daily_buckets[day_key]["inactive"] += 1
        daily_buckets[day_key]["total"] += 1

    time_series = [daily_buckets[k] for k in sorted(daily_buckets.keys())]

    return {
        "user_email": clean_email,
        "timeframe": tf,
        "total_screened": total_screened,
        "active_hits": active_hits,
        "inactive_hits": inactive_hits,
        "lipinski_compliant_count": lipinski_compliant_count,
        "lipinski_compliance_pct": lipinski_compliance_pct,
        "mean_confidence": mean_confidence,
        "records": records,
        "time_series": time_series,
    }


def get_cached_prediction(
    canonical_smiles: str,
    architecture: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieves a persistently cached prediction payload keyed by (canonical_smiles, architecture)."""
    clean_smi = str(canonical_smiles or "").strip()
    clean_arch = str(architecture or "all").strip().lower()
    if not clean_smi:
        return None
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT result_json FROM prediction_cache
            WHERE canonical_smiles = ? AND architecture = ?
            """,
            (clean_smi, clean_arch),
        ).fetchone()
    if not row:
        return None
    try:
        parsed = json.loads(row["result_json"])
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def set_cached_prediction(
    canonical_smiles: str,
    architecture: str,
    result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> None:
    """Stores or refreshes a serialized JSON screening result in SQLite prediction_cache."""
    clean_smi = str(canonical_smiles or "").strip()
    clean_arch = str(architecture or "all").strip().lower()
    if not clean_smi or not isinstance(result, dict):
        return
    init_db(db_path)
    ts = format_ist_timestamp()
    payload_json = json.dumps(result)
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO prediction_cache (canonical_smiles, architecture, result_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(canonical_smiles, architecture) DO UPDATE SET
                    result_json = excluded.result_json,
                    updated_at = excluded.updated_at
                """,
                (clean_smi, clean_arch, payload_json, ts),
            )
