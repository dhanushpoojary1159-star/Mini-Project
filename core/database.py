"""
Database Persistence Layer for Quantum Cancer Therapeutics Discovery.
Supports PostgreSQL via DATABASE_URL (using psycopg2-binary) on Render/cloud deployments
with seamless automatic fallback to local SQLite at data/workstation.db.
Stores:
- Authenticated researcher accounts keyed by lowercase Google email
- Append-only per-user screening history with full result payloads and Asia/Kolkata IST timestamps
- Persistent prediction_cache keyed by (canonical_smiles, architecture)
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

try:
    import psycopg2
    import psycopg2.extras
    PSYCOPG2_AVAILABLE = True
except ImportError:
    psycopg2 = None
    PSYCOPG2_AVAILABLE = False

IST_TZ = ZoneInfo("Asia/Kolkata") if ZoneInfo is not None else timezone(timedelta(hours=5, minutes=30))
IST_FORMAT = "%Y-%m-%d %I:%M:%S %p IST"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "workstation.db")

_TIMEFRAME_DAYS = {
    "week": 7,
    "month": 30,
    "year": 365,
}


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


def _get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


def _use_postgres(db_path: Optional[str] = None) -> bool:
    return (db_path is None) and bool(_get_database_url()) and PSYCOPG2_AVAILABLE


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    path = db_path or DEFAULT_DB_PATH
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


@contextmanager
def _db_connection(db_path: Optional[str] = None):
    """Context manager yielding (conn, is_postgres, placeholder)."""
    if _use_postgres(db_path):
        conn = psycopg2.connect(_get_database_url())
        try:
            yield conn, True, "%s"
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        path = _resolve_db_path(db_path)
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn, False, "?"
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _fetchall_dicts(conn, is_pg: bool, sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    if is_pg:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def _fetchone_dict(conn, is_pg: bool, sql: str, params: tuple = ()) -> Optional[Dict[str, Any]]:
    rows = _fetchall_dicts(conn, is_pg, sql, params)
    return rows[0] if rows else None


def init_db(db_path: Optional[str] = None) -> None:
    """Initializes users, append-only screening_logs, and prediction_cache tables."""
    with _db_connection(db_path) as (conn, is_pg, _):
        id_col = "id SERIAL PRIMARY KEY" if is_pg else "id INTEGER PRIMARY KEY AUTOINCREMENT"
        statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                picture_url TEXT,
                last_login TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS screening_logs (
                {id_col},
                user_email TEXT NOT NULL,
                compound_name TEXT NOT NULL,
                canonical_smiles TEXT NOT NULL,
                architecture TEXT NOT NULL DEFAULT 'all',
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
                result_payload_json TEXT,
                screened_at TEXT NOT NULL,
                FOREIGN KEY (user_email) REFERENCES users (email)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_screening_logs_user_time
            ON screening_logs (user_email, screened_at)
            """,
            """
            CREATE TABLE IF NOT EXISTS prediction_cache (
                canonical_smiles TEXT NOT NULL,
                architecture TEXT NOT NULL,
                result_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (canonical_smiles, architecture)
            )
            """,
        ]

        if is_pg:
            with conn.cursor() as cur:
                for stmt in statements:
                    cur.execute(stmt)
                cur.execute("ALTER TABLE screening_logs ADD COLUMN IF NOT EXISTS architecture TEXT NOT NULL DEFAULT 'all'")
                cur.execute("ALTER TABLE screening_logs ADD COLUMN IF NOT EXISTS model_breakdown_json TEXT")
                cur.execute("ALTER TABLE screening_logs ADD COLUMN IF NOT EXISTS result_payload_json TEXT")
        else:
            for stmt in statements:
                conn.execute(stmt)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(screening_logs)").fetchall()}
            if "architecture" not in cols:
                conn.execute("ALTER TABLE screening_logs ADD COLUMN architecture TEXT NOT NULL DEFAULT 'all'")
            if "model_breakdown_json" not in cols:
                conn.execute("ALTER TABLE screening_logs ADD COLUMN model_breakdown_json TEXT")
            if "result_payload_json" not in cols:
                conn.execute("ALTER TABLE screening_logs ADD COLUMN result_payload_json TEXT")


def upsert_user(
    email: str,
    name: str,
    picture_url: Optional[str] = None,
    last_login: Optional[str] = None,
    db_path: Optional[str] = None,
) -> None:
    """Inserts or updates a user profile keyed by lowercase email without touching existing screening history."""
    init_db(db_path)
    clean_email = (email or "").strip().lower()
    if not clean_email:
        raise ValueError("User email cannot be empty.")
    clean_name = (name or clean_email.split("@")[0]).strip()
    ts = last_login or format_ist_timestamp()

    with _db_connection(db_path) as (conn, is_pg, ph):
        sql = f"""
            INSERT INTO users (email, name, picture_url, last_login)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT(email) DO UPDATE SET
                name = excluded.name,
                picture_url = COALESCE(excluded.picture_url, users.picture_url),
                last_login = excluded.last_login
        """
        if is_pg:
            with conn.cursor() as cur:
                cur.execute(sql, (clean_email, clean_name, picture_url, ts))
        else:
            conn.execute(sql, (clean_email, clean_name, picture_url, ts))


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
    architecture: str = "all",
    result_payload_json: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    """Appends a completed compound screening record for the authenticated user (never overwrites history)."""
    init_db(db_path)
    clean_email = (user_email or "").strip().lower()
    if not clean_email:
        raise ValueError("user_email is required to log a screening result.")

    ts = screened_at or format_ist_timestamp()
    clean_arch = str(architecture or "all").strip().lower()
    clean_verdict = str(verdict or "Inactive").strip().upper()
    if clean_verdict not in ("ACTIVE", "INACTIVE"):
        clean_verdict = "ACTIVE" if "active" in clean_verdict.lower() and "in" not in clean_verdict.lower() else "INACTIVE"

    with _db_connection(db_path) as (conn, is_pg, ph):
        ensure_user_sql = (
            f"INSERT INTO users (email, name, last_login) VALUES ({ph}, {ph}, {ph}) ON CONFLICT (email) DO NOTHING"
            if is_pg
            else f"INSERT OR IGNORE INTO users (email, name, last_login) VALUES ({ph}, {ph}, {ph})"
        )
        insert_sql = f"""
            INSERT INTO screening_logs (
                user_email, compound_name, canonical_smiles, architecture, verdict,
                consensus_confidence, svm_conf, rf_conf, qsvm_conf,
                mw, logp, tpsa, lipinski_compliant, model_breakdown_json, result_payload_json, screened_at
            )
            VALUES ({', '.join([ph] * 16)})
        """
        params = (
            clean_email,
            compound_name or "Custom Candidate",
            canonical_smiles,
            clean_arch,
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
            result_payload_json,
            ts,
        )
        if is_pg:
            with conn.cursor() as cur:
                cur.execute(ensure_user_sql, (clean_email, clean_email.split("@")[0], ts))
                cur.execute(insert_sql + " RETURNING id", params)
                return int(cur.fetchone()[0])
        else:
            conn.execute(ensure_user_sql, (clean_email, clean_email.split("@")[0], ts))
            cur = conn.execute(insert_sql, params)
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

    with _db_connection(db_path) as (conn, is_pg, ph):
        records = _fetchall_dicts(
            conn,
            is_pg,
            f"""
            SELECT id, user_email, compound_name, canonical_smiles, architecture, verdict,
                   consensus_confidence, svm_conf, rf_conf, qsvm_conf,
                   mw, logp, tpsa, lipinski_compliant, model_breakdown_json, result_payload_json, screened_at
            FROM screening_logs
            WHERE user_email = {ph}
            ORDER BY id DESC
            """,
            (clean_email,),
        )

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
    with _db_connection(db_path) as (conn, is_pg, ph):
        row = _fetchone_dict(
            conn,
            is_pg,
            f"""
            SELECT result_json FROM prediction_cache
            WHERE canonical_smiles = {ph} AND architecture = {ph}
            """,
            (clean_smi, clean_arch),
        )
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
    """Stores or refreshes a serialized JSON screening result in prediction_cache."""
    clean_smi = str(canonical_smiles or "").strip()
    clean_arch = str(architecture or "all").strip().lower()
    if not clean_smi or not isinstance(result, dict):
        return
    init_db(db_path)
    ts = format_ist_timestamp()
    payload_json = json.dumps(result)
    with _db_connection(db_path) as (conn, is_pg, ph):
        sql = f"""
            INSERT INTO prediction_cache (canonical_smiles, architecture, result_json, updated_at)
            VALUES ({ph}, {ph}, {ph}, {ph})
            ON CONFLICT(canonical_smiles, architecture) DO UPDATE SET
                result_json = excluded.result_json,
                updated_at = excluded.updated_at
        """
        if is_pg:
            with conn.cursor() as cur:
                cur.execute(sql, (clean_smi, clean_arch, payload_json, ts))
        else:
            conn.execute(sql, (clean_smi, clean_arch, payload_json, ts))
