from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from anaram.config import DEFAULT_DATA_DIR

# Plan entitlements
PLAN_LIMITS: Dict[str, Dict[str, Any]] = {
    "free": {
        "label": "Free Community",
        "daily_ask_limit": 3,
        "max_export_rows": 500,
        "allow_jsonl_export": False,
        "allow_nlp_endpoints": False,
        "allow_custom_analysis": False,
        "allow_alerts": False,
        "allow_reports": False,
        "max_api_keys": 1,
    },
    "pro": {
        "label": "Researcher & Newsroom Pro",
        "daily_ask_limit": None,  # unlimited
        "max_export_rows": 25000,
        "allow_jsonl_export": True,
        "allow_nlp_endpoints": True,
        "allow_custom_analysis": True,
        "allow_alerts": True,
        "allow_reports": True,
        "max_api_keys": 10,
    },
}


@dataclass(frozen=True)
class Principal:
    user_id: Optional[int]
    email: str
    display_name: str
    plan: str  # "free" | "pro"
    auth_method: str  # "anonymous" | "bearer" | "api_key"
    subject_key: str  # used for daily quota tracking ("user:<id>" or "ip:<addr>")

    @property
    def is_pro(self) -> bool:
        return self.plan == "pro"

    @property
    def limits(self) -> Dict[str, Any]:
        return PLAN_LIMITS.get(self.plan, PLAN_LIMITS["free"])

    def to_dict(self, asks_used_today: int = 0) -> Dict[str, Any]:
        lim = self.limits
        daily_cap = lim["daily_ask_limit"]
        remaining = None if daily_cap is None else max(0, int(daily_cap) - asks_used_today)
        return {
            "authenticated": self.user_id is not None and self.auth_method != "invite",
            "user_id": self.user_id,
            "email": self.email,
            "display_name": self.display_name,
            "plan": self.plan,
            "plan_label": lim["label"],
            "is_pro": self.is_pro,
            "auth_method": self.auth_method,
            "asks_used_today": asks_used_today,
            "daily_ask_limit": daily_cap,
            "asks_remaining_today": remaining,
            "limits": lim,
        }


def accounts_db_path(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "anaram_accounts.db"


def _connect(data_dir: Path = DEFAULT_DATA_DIR) -> sqlite3.Connection:
    con = sqlite3.connect(str(accounts_db_path(data_dir)))
    con.row_factory = sqlite3.Row
    return con


def init_accounts_db(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Create SQLite tables for users, sessions, API keys, daily quotas, custom analysis, and alerts."""
    con = _connect(data_dir)
    try:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'free',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                revoked INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS usage_daily (
                subject_key TEXT NOT NULL,
                day_utc TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(subject_key, day_utc, endpoint)
            );

            CREATE TABLE IF NOT EXISTS saved_queries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS custom_dictionaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                terms_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alert_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                keyword TEXT NOT NULL,
                outlet TEXT,
                province TEXT,
                threshold_multiplier REAL NOT NULL DEFAULT 1.8,
                cadence TEXT NOT NULL DEFAULT 'weekly',
                webhook_url TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_checked_at TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alert_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                triggered_at TEXT NOT NULL,
                period_label TEXT NOT NULL,
                observed_count INTEGER NOT NULL,
                baseline_avg REAL NOT NULL,
                spike_ratio REAL NOT NULL,
                summary_text TEXT NOT NULL,
                FOREIGN KEY(rule_id) REFERENCES alert_rules(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS shared_analyses (
                share_id TEXT PRIMARY KEY,
                user_id INTEGER,
                title TEXT NOT NULL,
                question TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        con.commit()
    finally:
        con.close()


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    parts = stored.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    _, salt, hex_digest = parts
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), hex_digest)


def _sha256(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _utc_today() -> str:
    return dt.datetime.utcnow().strftime("%Y-%m-%d")


def register_user(
    email: str,
    password: str,
    display_name: str = "",
    plan: str = "free",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    clean_email = email.strip().lower()
    if "@" not in clean_email or len(clean_email) < 5 or clean_email.endswith("@anaram.invalid"):
        raise ValueError("Please provide a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    clean_plan = "pro" if plan == "pro" else "free"
    name = display_name.strip() or clean_email.split("@")[0]

    con = _connect(data_dir)
    try:
        cur = con.execute(
            "INSERT INTO users(email, display_name, password_hash, plan, created_at) VALUES (?, ?, ?, ?, ?)",
            (clean_email, name, _hash_password(password), clean_plan, _utc_now()),
        )
        user_id = int(cur.lastrowid)
        token = _create_session_token(con, user_id)
        con.commit()
    except sqlite3.IntegrityError:
        raise ValueError("An account with this email already exists.")
    finally:
        con.close()

    return {
        "user_id": user_id,
        "email": clean_email,
        "display_name": name,
        "plan": clean_plan,
        "token": token,
    }


def invited_member(invite_id: int, name: str, data_dir: Path = DEFAULT_DATA_DIR) -> int:
    """The private place where an invited person's word lists, searches and alerts are kept. Nobody can sign in to it."""
    init_accounts_db(data_dir)
    email = f"invite-{int(invite_id)}@anaram.invalid"
    con = _connect(data_dir)
    try:
        con.execute("INSERT OR IGNORE INTO users(email, display_name, password_hash, plan, created_at) VALUES (?, ?, ?, 'pro', ?)",
                    (email, name or "", _hash_password(secrets.token_urlsafe(32)), _utc_now()))
        con.commit()
        return int(con.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()["id"])
    finally:
        con.close()


def login_user(
    email: str,
    password: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    clean_email = email.strip().lower()
    con = _connect(data_dir)
    try:
        row = con.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            raise ValueError("Invalid email or password.")
        token = _create_session_token(con, int(row["id"]))
        con.commit()
        return {
            "user_id": int(row["id"]),
            "email": row["email"],
            "display_name": row["display_name"],
            "plan": row["plan"],
            "token": token,
        }
    finally:
        con.close()


def _create_session_token(con: sqlite3.Connection, user_id: int, ttl_days: int = 30) -> str:
    raw = "anaram_ses_" + secrets.token_urlsafe(32)
    expires = (dt.datetime.utcnow() + dt.timedelta(days=ttl_days)).isoformat(timespec="seconds") + "Z"
    con.execute(
        "INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (_sha256(raw), user_id, _utc_now(), expires),
    )
    return raw


def set_user_plan(user_id: int, plan: str, data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    clean_plan = "pro" if plan == "pro" else "free"
    con = _connect(data_dir)
    try:
        con.execute("UPDATE users SET plan = ? WHERE id = ?", (clean_plan, int(user_id)))
        con.commit()
        row = con.execute("SELECT id, email, display_name, plan FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if not row:
            raise ValueError("User not found.")
        return dict(row)
    finally:
        con.close()


def create_api_key(
    user_id: int,
    name: str = "Default API Key",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        user = con.execute("SELECT id, plan FROM users WHERE id = ?", (int(user_id),)).fetchone()
        if not user:
            raise ValueError("User not found.")
        active_count = int(
            con.execute(
                "SELECT COUNT(*) FROM api_keys WHERE user_id = ? AND revoked = 0", (int(user_id),)
            ).fetchone()[0]
        )
        max_keys = PLAN_LIMITS.get(user["plan"], PLAN_LIMITS["free"])["max_api_keys"]
        if active_count >= max_keys:
            raise ValueError(f"API key limit ({max_keys}) reached for your plan.")

        raw_key = "anaram_pk_" + secrets.token_urlsafe(28)
        prefix = raw_key[:16]
        cur = con.execute(
            "INSERT INTO api_keys(user_id, name, key_prefix, key_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (int(user_id), name.strip() or "API Key", prefix, _sha256(raw_key), _utc_now()),
        )
        con.commit()
        return {
            "id": int(cur.lastrowid),
            "name": name.strip() or "API Key",
            "key_prefix": prefix,
            "api_key": raw_key,  # shown only once upon creation
            "created_at": _utc_now(),
        }
    finally:
        con.close()


def list_api_keys(user_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            """
            SELECT id, name, key_prefix, created_at, last_used_at, revoked
            FROM api_keys
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (int(user_id),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def revoke_api_key(user_id: int, key_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        cur = con.execute(
            "UPDATE api_keys SET revoked = 1 WHERE id = ? AND user_id = ?",
            (int(key_id), int(user_id)),
        )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def resolve_principal(
    authorization: Optional[str] = None,
    x_api_key: Optional[str] = None,
    client_ip: str = "127.0.0.1",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Principal:
    """Resolve the caller's Principal from X-API-Key or Bearer token (or anonymous Free)."""
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        # 1. API Key auth (X-API-Key header or Authorization: Bearer anaram_pk_...)
        api_key_raw = (x_api_key or "").strip()
        if not api_key_raw and authorization and authorization.lower().startswith("bearer anaram_pk_"):
            api_key_raw = authorization.split(" ", 1)[1].strip()

        if api_key_raw:
            row = con.execute(
                """
                SELECT u.id, u.email, u.display_name, u.plan, k.id AS key_id
                FROM api_keys k
                JOIN users u ON u.id = k.user_id
                WHERE k.key_hash = ? AND k.revoked = 0
                """,
                (_sha256(api_key_raw),),
            ).fetchone()
            if row:
                con.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (_utc_now(), int(row["key_id"])))
                con.commit()
                return Principal(
                    user_id=int(row["id"]),
                    email=row["email"],
                    display_name=row["display_name"],
                    plan=row["plan"],
                    auth_method="api_key",
                    subject_key=f"user:{row['id']}",
                )

        # 2. Session Bearer token
        if authorization and authorization.lower().startswith("bearer "):
            token_raw = authorization.split(" ", 1)[1].strip()
            row = con.execute(
                """
                SELECT u.id, u.email, u.display_name, u.plan, s.expires_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (_sha256(token_raw),),
            ).fetchone()
            if row and str(row["expires_at"]) > _utc_now():
                return Principal(
                    user_id=int(row["id"]),
                    email=row["email"],
                    display_name=row["display_name"],
                    plan=row["plan"],
                    auth_method="bearer",
                    subject_key=f"user:{row['id']}",
                )
    finally:
        con.close()

    return Principal(
        user_id=None,
        email="guest@anaram.local",
        display_name="Free Visitor",
        plan="free",
        auth_method="anonymous",
        subject_key=f"ip:{client_ip or 'unknown'}",
    )


def get_daily_usage(
    subject_key: str,
    endpoint: str = "ask",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> int:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        row = con.execute(
            "SELECT count FROM usage_daily WHERE subject_key = ? AND day_utc = ? AND endpoint = ?",
            (subject_key, _utc_today(), endpoint),
        ).fetchone()
        return int(row["count"]) if row else 0
    finally:
        con.close()


def check_and_consume_ask_quota(
    principal: Principal,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[bool, int, Optional[int]]:
    """Atomically check and increment daily /api/ask usage. Returns (allowed, used_after, limit)."""
    daily_limit = principal.limits["daily_ask_limit"]
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    today = _utc_today()
    try:
        row = con.execute(
            "SELECT count FROM usage_daily WHERE subject_key = ? AND day_utc = ? AND endpoint = 'ask'",
            (principal.subject_key, today),
        ).fetchone()
        used = int(row["count"]) if row else 0
        if daily_limit is not None and used >= int(daily_limit):
            return False, used, int(daily_limit)
        con.execute(
            """
            INSERT INTO usage_daily(subject_key, day_utc, endpoint, count)
            VALUES (?, ?, 'ask', 1)
            ON CONFLICT(subject_key, day_utc, endpoint)
            DO UPDATE SET count = count + 1
            """,
            (principal.subject_key, today),
        )
        con.commit()
        return True, used + 1, daily_limit
    finally:
        con.close()


def is_plan_enforcement_enabled() -> bool:
    """Plan gating is enabled by default; can be disabled explicitly via ANARAM_ENFORCE_PLANS=false."""
    return os.getenv("ANARAM_ENFORCE_PLANS", "true").strip().lower() != "false"


def is_demo_upgrade_allowed() -> bool:
    """Allows instant Pro plan toggling in local/demo environments until Stripe billing is wired."""
    return os.getenv("ANARAM_ALLOW_DEMO_UPGRADE", "true").strip().lower() == "true"


def save_shared_analysis(
    title: str,
    question: str,
    payload: Dict[str, Any],
    user_id: Optional[int] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    share_id = secrets.token_urlsafe(8)
    now = _utc_now()
    con = _connect(data_dir)
    try:
        con.execute(
            "INSERT INTO shared_analyses(share_id, user_id, title, question, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (share_id, user_id, title.strip() or question[:80], question, json.dumps(payload, ensure_ascii=False), now),
        )
        con.commit()
        return {"share_id": share_id, "title": title.strip() or question[:80], "created_at": now}
    finally:
        con.close()


def get_shared_analysis(share_id: str, data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        row = con.execute("SELECT * FROM shared_analyses WHERE share_id = ?", (share_id.strip(),)).fetchone()
        if not row:
            return None
        return {
            "share_id": row["share_id"],
            "title": row["title"],
            "question": row["question"],
            "created_at": row["created_at"],
            "payload": json.loads(row["payload_json"]),
        }
    finally:
        con.close()


def list_shared_analyses(user_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            "SELECT share_id, title, question, created_at FROM shared_analyses WHERE user_id = ? ORDER BY created_at DESC LIMIT 30",
            (int(user_id),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()
