"""Usage records, kept only for testers who agreed, and the owner's private dashboard.

Saved with consent: which section was opened and for how long, searches, articles and source links opened, downloads,
the language, and whether it was a phone, tablet or computer. Never saved: IP address, location, full browser details, other websites.
Records are deleted after KEEP_DAYS, and at once when the person says no.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Callable, Dict, List

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from anaram.capture import BETTER, ERROR_TYPES, KINDS, OTHER_AI, VERDICTS, _now, agreement, db, list_invites

KEEP_DAYS = 180
CONSENT_VERSION = 1  # raise it when more is saved than the text on the site says: everyone is asked again
EVENT_KINDS = {"visit", "section", "search", "article", "source", "download"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_consent(invite_id INTEGER PRIMARY KEY, agreed INTEGER NOT NULL, version INTEGER NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS usage_events(id INTEGER PRIMARY KEY, invite_id INTEGER NOT NULL, at TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT, seconds INTEGER, device TEXT, lang TEXT);
CREATE INDEX IF NOT EXISTS usage_by_person ON usage_events(invite_id, at);
"""


class ConsentIn(BaseModel):
    agreed: bool


class Event(BaseModel):
    kind: str = Field(max_length=20)
    detail: str = Field("", max_length=200)
    seconds: int = Field(0, ge=0, le=7200)


class EventsIn(BaseModel):
    events: List[Event] = Field(max_length=40)
    lang: str = Field("", max_length=5)


def device(user_agent: str) -> str:
    ua = user_agent.lower()
    if "ipad" in ua or "tablet" in ua or "android" in ua and "mobile" not in ua:
        return "tablet"
    return "phone" if "mobile" in ua or "iphone" in ua else "computer"


def consent(con: Any, invite_id: int) -> Any:
    """True, False, or None when the person has not been asked about the present text."""
    r = con.execute("SELECT agreed, version FROM usage_consent WHERE invite_id=?", (invite_id,)).fetchone()
    return bool(r["agreed"]) if r and (r["version"] == CONSENT_VERSION or not r["agreed"]) else None


def delete_old(con: Any) -> None:
    limit = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=KEEP_DAYS)).isoformat(timespec="seconds")
    con.execute("DELETE FROM usage_events WHERE at < ?", (limit,))


def usage_router(data_dir: Path, static_dir: Path, me: Callable, admin: Callable) -> APIRouter:
    r = APIRouter()
    with db(data_dir) as con:
        con.executescript(_SCHEMA)
        delete_old(con)

    @r.get("/api/usage/consent")
    def api_consent(request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            return {"agreed": consent(con, u["id"]), "ask": u["role"] != "admin", "keep_days": KEEP_DAYS}

    @r.post("/api/usage/consent")
    def api_set_consent(x: ConsentIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            con.execute("INSERT INTO usage_consent VALUES (?,?,?,?) ON CONFLICT(invite_id) DO UPDATE SET agreed=excluded.agreed, version=excluded.version, at=excluded.at", (u["id"], int(x.agreed), CONSENT_VERSION, _now()))
            if not x.agreed:
                con.execute("DELETE FROM usage_events WHERE invite_id=?", (u["id"],))
        return {"agreed": x.agreed}

    @r.post("/api/usage")
    def api_usage(x: EventsIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            if u["role"] == "admin" or not consent(con, u["id"]):
                return {"saved": 0}
            rows = [(u["id"], _now(), e.kind, e.detail.strip(), e.seconds, device(request.headers.get("user-agent", "")), x.lang if x.lang in ("fa", "en") else "") for e in x.events if e.kind in EVENT_KINDS]
            con.executemany("INSERT INTO usage_events(invite_id, at, kind, detail, seconds, device, lang) VALUES (?,?,?,?,?,?,?)", rows)
            delete_old(con)
        return {"saved": len(rows)}

    # ---------------------------------------------------------------- the owner's dashboard
    @r.get("/dashboard", include_in_schema=False)
    def page(request: Request) -> Response:
        admin(request)
        return FileResponse(static_dir / "dashboard.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    @r.get("/api/dashboard")
    def api_dashboard(request: Request, response: Response) -> Dict[str, Any]:
        admin(request)
        response.headers["Cache-Control"] = "no-store"
        with db(data_dir) as con:
            rows = lambda sql: [dict(x) for x in con.execute(sql)]
            agreed = {p["id"]: consent(con, p["id"]) for p in rows("SELECT id FROM invites")}
            answers = rows("SELECT id, invite_id, created_at, question, answer, abstained, citations, latency_ms FROM answers ORDER BY created_at DESC LIMIT 1000")
            by: Dict[str, Dict[str, list]] = {}
            for x in rows("SELECT answer_id, invite_id, created_at, verdict, error_type, corrected_answer, note FROM reviews ORDER BY id"):
                by.setdefault(x["answer_id"], {}).setdefault("reviews", []).append(x)
            for x in rows("SELECT answer_id, invite_id, other_name, better FROM comparisons WHERE better IS NOT NULL ORDER BY id"):
                by.setdefault(x["answer_id"], {}).setdefault("comparisons", []).append(x)
            for a in answers:
                a["sources"] = [{"title": c.get("title") or "", "url": c.get("wayback_url") or "", "date": c.get("date_gregorian") or "", "outlet": c.get("outlet") or ""}
                                for c in json.loads(a.pop("citations") or "[]")]
                a["reviews"], a["comparisons"] = by.get(a["id"], {}).get("reviews", []), by.get(a["id"], {}).get("comparisons", [])
            out = {
                "people": [{**{k: p[k] for k in ("id", "name", "role", "last_seen", "revoked")}, "this_computer": bool(p["this_computer"]), "agreed": agreed.get(p["id"])} for p in list_invites(data_dir)],
                "answers": answers,
                "comments": rows("SELECT invite_id, created_at, liked, improve FROM site_comments ORDER BY id DESC LIMIT 500"),
                "hard": rows("SELECT invite_id, created_at, question, expected_answer FROM question_bank ORDER BY id DESC LIMIT 500"),
                "tasks": rows("SELECT l.invite_id, t.kind, COUNT(*) n, MAX(l.created_at) last FROM labels l JOIN label_tasks t ON t.id=l.task_id WHERE l.skipped=0 GROUP BY 1,2"),
                "sections": rows("SELECT invite_id, detail, COUNT(*) n, SUM(seconds) seconds FROM usage_events WHERE kind='section' GROUP BY 1,2"),
                "visits": rows("SELECT invite_id, COUNT(*) n, MAX(at) last, GROUP_CONCAT(DISTINCT device) devices, GROUP_CONCAT(DISTINCT lang) langs FROM usage_events WHERE kind='visit' GROUP BY 1"),
                "actions": rows("SELECT invite_id, at, kind, detail FROM usage_events WHERE kind NOT IN ('section','visit') ORDER BY id DESC LIMIT 300"),
            }
        return {**out, "agreement": agreement(data_dir), "keep_days": KEEP_DAYS,
                "labels": {"verdicts": VERDICTS, "errors": ERROR_TYPES, "better": BETTER, "other": OTHER_AI, "kinds": {k: v["title"] for k, v in KINDS.items()}}}

    return r
