"""Expert testing: personal invite links, answer log, reviews, question bank and double-labelled tasks.

Everything lives in data/anaram_capture.db. Invite tokens are stored only as hashes. Each label task is shown to two
different people so agreement can be measured (anaram.stats_validation).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from anaram.config import DEFAULT_DATA_DIR

COOKIE = "anaram_invite"
LABELERS_PER_TASK = 2
TESTER_DAILY_CAP = 400
MAX_BODY = 2_000_000
VERDICTS = {"accurate": "درست است", "partly": "ناقص است", "wrong": "غلط است"}
ERROR_TYPES = {
    "invented": "مطلبی را از خود ساخته است", "missing": "خبر آن در آرشیف هست، ولی پیدا نکرد", "irrelevant_source": "خبرهای منبع به پرسش ربط ندارند", "wrong_detail": "نام، عدد یا تاریخ غلط است",
    "not_important": "خبرهای مهم‌تر را نیاورده است", "language": "زبان آن روان یا به فارسی افغانستان نیست", "unsafe": "برای کسی خطر جانی یا امنیتی دارد", "other": "دلیل دیگر",
}
SITE_PARTS = ("ask", "tasks", "atlas", "charts", "network", "archive", "workspace")
OTHER_AI = {"plain": "چت‌بات عادی (بدون آرشیف)", "chatgpt": "ChatGPT", "gemini": "Gemini", "claude": "Claude", "other": "ابزار دیگر"}
BETTER = {"anaram": "آنارام", "other": "پاسخ دیگر", "same": "هر دو یکسان‌اند", "neither": "هیچ‌کدام خوب نبود"}
KINDS = {
    "support": {"title": "آیا این خبر، جمله بالا را تایید می‌کند؟", "why": "آنارام نباید چیزی بیرون از خبر بنویسد. داوری شما کمک می‌کند خطاها پیش از نشر گرفته شود.",
                "how": "نخست جمله آنارام و سپس متن خبر را بخوانید. اگر همه جمله در خبر آمده، «بلی» را بزنید. اگر بخشی درست و بخشی کم یا مبهم است، «تنها بخشی از آن در خبر هست» را بزنید. اگر حتی یک نام، عدد، تاریخ یا علت فرق دارد، «نخیر» را بزنید. اگر مطمئن نیستید، «نمی‌دانم، کار بعدی» را بزنید. برخی جمله‌ها عمداً دست‌کاری شده‌اند تا دقت داوری سنجیده شود.",
                "example": "جمله: «۸ تن در تخار کشته شدند.» خبر: «۸ تن کشته و ۳۰ تن زخمی شدند.» داوری درست: «بلی، همه جمله در خبر هست». اگر جمله بگوید «۱۵ تن کشته شدند»، داوری درست: «نخیر».",
                "options": [("yes", "بلی، همه جمله در خبر هست"), ("partly", "تنها بخشی از آن در خبر هست"), ("no", "نخیر، در خبر نیست یا فرق دارد")]},
    "relevant": {"title": "آیا این خبر به پرسش بالا پاسخ می‌دهد؟", "why": "داوری شما کمک می‌کند آنارام در آینده خبرهای مرتبط‌تر را در صدر فهرست بیاورد.",
                 "how": "پرسش را بخوانید و سپس خبر را ببینید. اگر پاسخ مستقیم در همین خبر هست، «بلی» را بزنید. اگر موضوع خبر یکی است ولی پاسخ دقیق را ندارد، «مرتبط است، ولی پاسخ ندارد» را بزنید. اگر بی‌ربط است، «نخیر، ربطی ندارد» را بزنید. اگر مطمئن نیستید، «نمی‌دانم، کار بعدی» را بزنید.",
                 "example": "پرسش: «در زلزله هرات چند نفر کشته شدند؟» خبری درباره کمک به آسیب‌دیدگان زلزله بدون آمار کشته‌ها: داوری درست «مرتبط است، ولی پاسخ ندارد».",
                 "options": [("answers", "بلی، پاسخ در این خبر هست"), ("related", "مرتبط است، ولی پاسخ ندارد"), ("no", "نخیر، ربطی ندارد")]},
    "event_pair": {"title": "آیا هر دو خبر درباره یک رویداد واحد است؟", "why": "این داوری کمک می‌کند یک رویداد واحد دو بار شمرده نشود.",
                   "how": "مکان، تاریخ و جزئیات دو خبر را مقایسه کنید. اگر هر دو به یک اتفاق واحد اشاره دارند (حتی اگر آمار کشته‌ها در خبر دوم به‌روز شده باشد)، «بلی» را بزنید. دو حمله جدا در یک روز، دو رویداد است. اگر مطمئن نیستید، «نمی‌دانم، کار بعدی» را بزنید.",
                   "example": "«انفجار در مسجدی در کندز» و «شمار قربانیان انفجار مسجد کندز افزایش یافت»: داوری درست «بلی، یک رویداد است».",
                   "options": [("yes", "بلی، یک رویداد است"), ("no", "نخیر، دو رویداد جداست")]},
    "quote_speaker": {"title": "آیا این سخن از همین شخص است؟", "why": "نسبت دادن سخن به شخص نادرست، خطای بزرگی در خبرنگاری است.",
                      "how": "سخن برجسته‌شده و متن خبر را بخوانید و ببینید گوینده واقعی کیست. اگر نام پیشنهادی آنارام دقیقاً همان گوینده است، «بلی» را بزنید. اگر سخن از شخص یا نهاد دیگری است (مثلاً سخنگو به جای والی)، «نخیر» را بزنید. اگر متن برای تشخیص کافی نیست، «نمی‌دانم، کار بعدی» را بزنید.",
                      "example": "متن: «سخنگوی والی گفت که راه بسته است.» گوینده پیشنهادی: «والی». داوری درست: «نخیر، شخص دیگری گفته است» (چون سخنگو گفته، نه والی).",
                      "options": [("yes", "بلی، درست است"), ("no", "نخیر، شخص دیگری گفته است")]},
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS invites(id INTEGER PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL, token_hash TEXT UNIQUE NOT NULL, created_at TEXT, last_seen TEXT, revoked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS answers(id TEXT PRIMARY KEY, invite_id INTEGER, created_at TEXT, question TEXT, answer TEXT, intent TEXT, abstained INTEGER, abstain_reason TEXT,
  citations TEXT, retrieved TEXT, trace TEXT, model_version TEXT, index_version TEXT, prompt_version TEXT, latency_ms INTEGER);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, answer_id TEXT NOT NULL, invite_id INTEGER NOT NULL, created_at TEXT, verdict TEXT NOT NULL, error_type TEXT, severity INTEGER,
  right_article_ids TEXT, corrected_answer TEXT, note TEXT, UNIQUE(answer_id, invite_id));
CREATE TABLE IF NOT EXISTS question_bank(id INTEGER PRIMARY KEY, invite_id INTEGER, created_at TEXT, question TEXT NOT NULL, expected_answer TEXT, source_article_ids TEXT, category TEXT, difficulty INTEGER);
CREATE TABLE IF NOT EXISTS comparisons(id INTEGER PRIMARY KEY, answer_id TEXT NOT NULL, invite_id INTEGER NOT NULL, created_at TEXT, other_name TEXT NOT NULL, other_answer TEXT, better TEXT, note TEXT, UNIQUE(answer_id, invite_id, other_name));
CREATE TABLE IF NOT EXISTS site_comments(id INTEGER PRIMARY KEY, invite_id INTEGER NOT NULL, created_at TEXT, liked TEXT, improve TEXT);
CREATE TABLE IF NOT EXISTS label_tasks(id INTEGER PRIMARY KEY, kind TEXT NOT NULL, ref TEXT UNIQUE NOT NULL, payload TEXT NOT NULL, machine_label TEXT);
CREATE TABLE IF NOT EXISTS labels(id INTEGER PRIMARY KEY, task_id INTEGER NOT NULL, invite_id INTEGER NOT NULL, created_at TEXT, label TEXT, confidence INTEGER, skipped INTEGER DEFAULT 0, UNIQUE(task_id, invite_id));
"""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db(data_dir: Path = DEFAULT_DATA_DIR) -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(data_dir / "anaram_capture.db", timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(_SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ------------------------------------------------------------------ invites
def create_invite(name: str, role: str = "expert", data_dir: Path = DEFAULT_DATA_DIR) -> str:
    """Returns the secret token once; only its hash is kept."""
    if role not in ("expert", "admin"):
        raise ValueError("role must be expert or admin")
    token = secrets.token_urlsafe(24)
    with db(data_dir) as con:
        con.execute("INSERT INTO invites(name, role, token_hash, created_at) VALUES (?,?,?,?)", (name.strip()[:80], role, _hash(token), _now()))
    return token


def revoke_invite(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> int:
    with db(data_dir) as con:
        return con.execute("UPDATE invites SET revoked=1 WHERE name=? AND revoked=0", (name,)).rowcount


def list_invites(data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    with db(data_dir) as con:
        return [dict(r) for r in con.execute(
            "SELECT i.id, i.name, i.role, i.created_at, i.last_seen, i.revoked, i.token_hash='local-owner' this_computer, (SELECT COUNT(*) FROM answers a WHERE a.invite_id=i.id) asked, (SELECT COUNT(*) FROM reviews r WHERE r.invite_id=i.id) reviews,"
            " (SELECT COUNT(*) FROM labels l WHERE l.invite_id=i.id AND skipped=0) labels, (SELECT COUNT(*) FROM question_bank q WHERE q.invite_id=i.id) questions FROM invites i ORDER BY i.id")]


def renew_invite(invite_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    """A new link for the same person. The old link stops working; their reviews stay."""
    token = secrets.token_urlsafe(24)
    with db(data_dir) as con:
        con.execute("UPDATE invites SET token_hash=?, revoked=0, last_seen=NULL WHERE id=? AND token_hash<>'local-owner'", (_hash(token), invite_id))
    return token


def public_address(data_dir: Path) -> Dict[str, Any]:
    """Where invited people open Anaram, as written by scripts/online.sh, and whether the connection is running."""
    run = data_dir / "run"
    try:
        host = (run / "public_host").read_text().strip()
    except OSError:
        return {"url": None, "online": False}
    try:
        os.kill(int((run / "online.pid").read_text()), 0)
        online = (run / "online.host").exists()
    except PermissionError:  # it exists, but the sandbox does not let the app signal it
        online = (run / "online.host").exists()
    except (OSError, ValueError):
        online = False
    return {"url": f"https://{host}", "online": online}


def who(token: Optional[str], data_dir: Path = DEFAULT_DATA_DIR, visit: bool = True) -> Optional[Dict[str, Any]]:
    if not token or len(token) > 200:
        return None
    with db(data_dir) as con:
        r = con.execute("SELECT id, name, role, last_seen FROM invites WHERE token_hash=? AND revoked=0", (_hash(token),)).fetchone()
        if r is None:
            return None
        if visit and (r["last_seen"] or "")[:16] != _now()[:16]:
            con.execute("UPDATE invites SET last_seen=? WHERE id=?", (_now(), r["id"]))
        return dict(r)


def is_this_computer(request: Request) -> bool:
    """A browser on this Mac talking to the app directly. Anything that came through a proxy or tunnel carries forwarding headers."""
    h = request.headers
    host = h.get("host", "").rsplit(":", 1)[0].strip("[]")
    proxied = any(x in h for x in ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded", "via"))
    return host in ("127.0.0.1", "localhost", "::1") and not proxied and bool(request.client) and request.client.host in ("127.0.0.1", "::1")


def identify(request: Request, data_dir: Path) -> Optional[Dict[str, Any]]:
    """The invited person, or the owner when the request comes from this Mac."""
    u = who(request.cookies.get(COOKIE), data_dir)
    if u is None and is_this_computer(request):
        with db(data_dir) as con:
            con.execute("INSERT OR IGNORE INTO invites(name, role, token_hash, created_at) VALUES ('این کامپیوتر', 'admin', 'local-owner', ?)", (_now(),))
            u = dict(con.execute("SELECT id, name, role, last_seen FROM invites WHERE token_hash='local-owner'").fetchone())
    return u


# ------------------------------------------------------------------ answer log
def prompt_version() -> str:
    from anaram import answering

    return hashlib.sha1((answering.PROMPT_ANSWER + answering.PROMPT_DIGEST + answering.PROMPT_NEUTRAL).encode()).hexdigest()[:8]


def log_answer(resp: Dict[str, Any], retrieved: List[Dict[str, Any]], invite_id: Optional[int], data_dir: Path = DEFAULT_DATA_DIR) -> str:
    aid = secrets.token_hex(8)
    with db(data_dir) as con:
        con.execute(
            "INSERT INTO answers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (aid, invite_id, _now(), resp["question"], resp["answer"], resp.get("intent"), int(bool(resp.get("abstained"))), resp.get("abstain_reason") or "",
             json.dumps(resp.get("citations") or [], ensure_ascii=False), json.dumps(retrieved, ensure_ascii=False), json.dumps(resp.get("trace") or [], ensure_ascii=False),
             resp.get("llm_model") or "", resp.get("index_version") or "", prompt_version(), int(resp.get("latency_ms") or 0)),
        )
    return aid


def answers_today(invite_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> int:
    with db(data_dir) as con:
        return int(con.execute("SELECT COUNT(*) FROM answers WHERE invite_id=? AND created_at >= ?", (invite_id, _now()[:10])).fetchone()[0])


# ------------------------------------------------------------------ label tasks (held-out articles only)
def build_label_tasks(data_dir: Path = DEFAULT_DATA_DIR, per_kind: int = 100, seed: int = 11, ask_model: bool = True) -> Dict[str, int]:
    """Concrete yes/no tasks about held-out articles. `support` and `relevant` use real questions answered by the live system."""
    import duckdb
    import pandas as pd

    from anaram.analytics import _dedup_articles_sql
    from anaram.corpus_splits import load_heldout_ids

    held = load_heldout_ids(data_dir)
    if not held:
        raise RuntimeError("run `python -m anaram.corpus_splits` first: label tasks come only from held-out articles")
    rng = random.Random(seed)
    art = duckdb.connect().execute(f"SELECT article_id, outlet, published_date_gregorian AS date, title_norm AS title, body_norm AS body, word_count FROM ({_dedup_articles_sql(data_dir)})").df()
    art = art[art.article_id.isin(held)].drop_duplicates("article_id").set_index("article_id")
    ids = sorted(art.index)
    rng.shuffle(ids)

    def card(aid: str, n: int = 700) -> Dict[str, Any]:
        x = art.loc[aid]
        return {"article_id": aid, "outlet": x.outlet, "date": x.date, "title": x.title, "text": x.body[:n]}

    rows: List[tuple] = []
    if ask_model:
        rows += _question_tasks(data_dir, [a for a in ids if 90 <= art.loc[a].word_count <= 900 and not re.search(r"[؟?]|طنز|شعر|کتاب", art.loc[a].title)], art, per_kind)
    qp = data_dir / "analysis" / "quotes" / "quotes.parquet"
    if qp.exists():
        q = pd.read_parquet(qp)
        q = q[q.article_id.isin(held) & (q.speaker != "منبع یا باشنده بی‌نام") & (q.quote_text.str.len() > 45) & ~q.speaker.str.match(r"^(جمهور|کشور|دفتر ریاست)")].drop_duplicates("article_id")
        for x in q.sample(min(per_kind, len(q)), random_state=seed).itertuples():
            text = art.loc[x.article_id].body if x.article_id in art.index else ""
            start = max(0, x.span_start - 260)
            start = text.rfind(".", 0, start) + 1 if start else 0  # begin at a sentence
            rows.append(("quote_speaker", f"quote:{x.article_id}:{x.span_start}", json.dumps({**card(x.article_id, 0), "speaker": x.speaker, "quote": x.quote_text, "text": text[start: x.span_end + 60].strip()}, ensure_ascii=False), "yes"))
    ep = data_dir / "analysis" / "events_casualties" / "event_articles.parquet"
    if ep.exists():
        ev = pd.read_parquet(ep, columns=["event_id", "article_id"])
        owner = ev.set_index("article_id")["event_id"].to_dict()
        near = sorted(ids, key=lambda a: (art.loc[a].date, a))
        groups = ev[ev.article_id.isin(held)].groupby("event_id")["article_id"].apply(list)
        pairs = [(g[0], g[1], "yes") for g in groups if len(g) >= 2]
        yes = pairs[: per_kind // 2]
        pairs = []
        from anaram.nlp_common import compute_article_embeddings

        _, vec = compute_article_embeddings(data_dir, near)  # look-alikes: same days and similar story, yet a different event
        for i, a in enumerate(near):
            for j in range(i + 1, min(i + 25, len(near))):
                s = float(vec[i] @ vec[j])
                if 0.70 <= s < 0.84 and owner.get(a) != owner.get(near[j]):
                    pairs.append((s, a, near[j]))
        pairs.sort(reverse=True)
        pairs = yes + [(a, b, "no") for _, a, b in pairs[: per_kind - len(yes)]]
        rng.shuffle(pairs)
        for a, b, lab in pairs[:per_kind]:
            rows.append(("event_pair", f"pair:{a}:{b}", json.dumps({"a": card(a, 420), "b": card(b, 420)}, ensure_ascii=False), lab))
    with db(data_dir) as con:
        keep = " AND kind NOT IN ('support','relevant')" if not ask_model else ""
        con.execute(f"DELETE FROM label_tasks WHERE id NOT IN (SELECT task_id FROM labels){keep}")  # never drop a task someone worked on
        con.executemany("INSERT OR IGNORE INTO label_tasks(kind, ref, payload, machine_label) VALUES (?,?,?,?)", rows)
        return {x[0]: x[1] for x in con.execute("SELECT kind, COUNT(*) FROM label_tasks GROUP BY kind")}


_Q_PROMPT = (
    "از روی خبر یک پرسش کوتاه و ساده بنویسید، همان‌طور که یک خبرنگار در گفتگو می‌پرسد: چه کسی، چند نفر، کجا، چه وقت، چرا، چه گفت. "
    "پاسخ پرسش باید در خبر باشد. حداکثر ۱۲ واژه. واژه‌های «اسناد»، «خبر»، «گزارش»، «متن» و «آیا» را به کار نبرید.\n"
    "نمونه‌ها:\nدر حمله بر مرکز آموزشی کوثر دانش چند نفر کشته شد؟\nچرا باشندگان دایکندی از کوچی‌ها شکایت دارند؟\nوالی تازه تخار کیست؟\nمتقی درباره سفارت افغانستان در ترکیه چه گفت؟\n"
    "فقط پرسش را بنویسید."
)


def _falsify(claim: str, rng: random.Random) -> Optional[str]:
    """A sentence made wrong on purpose (a number or a place is changed): shows whether a reviewer really reads."""
    nums = [m for m in re.finditer(r"(?<![\d۰-۹,،.])[\d۰-۹]{1,3}(?![\d۰-۹,،.])", claim)]
    if nums:
        m = rng.choice(nums)
        n = int(m.group(0))  # int() reads Persian digits
        new = str(n + rng.choice([3, 5, 7, 12]))
        if not m.group(0).isascii():
            new = new.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
        return claim[: m.start()] + new + claim[m.end():]
    places = ["کابل", "هرات", "قندهار", "بلخ", "بدخشان", "غزنی", "هلمند", "ننگرهار", "تخار", "بامیان", "پنجشیر", "فاریاب", "کندز"]
    for pl in places:
        if re.search(rf"(?:ولایت|در) {pl}(?![\u0621-\u06d3])", claim):
            return re.sub(rf"((?:ولایت|در) ){pl}(?![\u0621-\u06d3])", lambda m: m.group(1) + rng.choice([x for x in places if x != pl]), claim, count=1)
    return None


def _question_tasks(data_dir: Path, ids: List[str], art: Any, per_kind: int) -> List[tuple]:
    from anaram.analytics import OUTLET_LABELS
    from anaram.graph import _call_openai_compatible_llm, build_anaram_graph
    from anaram.rag import HybridDariRetriever

    graph = build_anaram_graph(data_dir=data_dir, retriever=HybridDariRetriever(data_dir=data_dir))
    rng = random.Random(7)
    support: List[tuple] = []
    relevant: List[tuple] = []
    for aid in ids:
        if len(support) >= per_kind and len(relevant) >= per_kind:
            break
        x = art.loc[aid]
        q = (_call_openai_compatible_llm(_Q_PROMPT, f"{x.title}\n{x.body[:900]}") or "").strip().split("\n")[0].strip("«»\" ")
        if not 12 <= len(q) <= 110 or not q.endswith("؟") or re.search(r"این خبر|متن|گزارش|اسناد|سند|محاضر|دقیقا", q):
            continue
        out = graph.invoke({"question": q, "mode": "research", "top_k": 5, "retrieval_attempts": 0, "trace": []})
        chunks = out.get("retrieved_chunks") or []
        cites = out.get("citations") or []
        if out.get("intent") != "hybrid_rag" or not chunks:
            continue
        full = {c["wayback_url"]: c for c in chunks}
        if not out.get("abstained") and len(support) < per_kind:
            for i, s in enumerate(re.split(r"(?<=[.!؟])\s+|\n", out["answer"])):
                m = re.findall(r"\[(\d+)\]", s)
                if len(m) == 1 and int(m[0]) <= len(cites) and 45 < len(s) < 260 and "اسناد" not in s:
                    c = full.get(cites[int(m[0]) - 1]["wayback_url"])
                    if c:
                        payload = {"question": q, "claim": re.sub(r"\s*\[\d+\]", "", s).strip("* "), "article_id": c["article_id"], "outlet": c["outlet"], "date": c["published_date_gregorian"], "title": c["title_norm"], "text": c["chunk_text"][:1300]}
                        wrong = _falsify(payload["claim"], rng) if len(support) % 4 == 3 else None
                        if wrong:
                            payload["claim"] = wrong
                        support.append(("support", f"support:{aid}:{i}" + (":planted" if wrong else ""), json.dumps(payload, ensure_ascii=False), "no" if wrong else "yes"))
                        break
        for k in (0, 2, 4):  # one strong, one middling, one weak candidate
            if k < len(chunks) and len(relevant) < per_kind:
                c = chunks[k]
                payload = {"question": q, "article_id": c["article_id"], "outlet": c["outlet"], "date": c["published_date_gregorian"], "title": c["title_norm"], "text": c["chunk_text"][:800]}
                relevant.append(("relevant", f"relevant:{aid}:{c['article_id']}", json.dumps(payload, ensure_ascii=False), "answers" if c["article_id"] == aid else None))
    random.Random(3).shuffle(relevant)
    return support + relevant


def label_options(kind: str) -> List[Dict[str, str]]:
    return [{"value": v, "label": l} for v, l in KINDS[kind]["options"]]


def agreement(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Per kind: labels so far, Krippendorff's alpha between people, and how often the machine matches agreed human labels."""
    from anaram.stats_validation import krippendorff_alpha_nominal, wilson_interval

    out: Dict[str, Any] = {}
    with db(data_dir) as con:
        for kind in KINDS:
            rows = con.execute("SELECT t.id, t.machine_label, l.label FROM label_tasks t JOIN labels l ON l.task_id=t.id WHERE t.kind=? AND l.skipped=0 ORDER BY t.id, l.id", (kind,)).fetchall()
            by: Dict[int, Dict[str, Any]] = {}
            for r in rows:
                by.setdefault(r["id"], {"machine": r["machine_label"], "labels": []})["labels"].append(r["label"])
            double = [b["labels"] for b in by.values() if len(b["labels"]) >= 2]
            agreed = [(b["machine"], b["labels"][0]) for b in by.values() if len(b["labels"]) >= 2 and len(set(b["labels"])) == 1 and b["machine"]]
            hit = sum(m == h for m, h in agreed)
            out[kind] = {"labels": len(rows), "tasks_double_labelled": len(double), "alpha": round(krippendorff_alpha_nominal(double), 3) if double else None,
                         "machine_accuracy": wilson_interval(hit, len(agreed)) if agreed else None}
    return out


# ------------------------------------------------------------------ API
class ReviewIn(BaseModel):
    answer_id: str
    verdict: str
    error_type: Optional[str] = None
    severity: int = Field(1, ge=1, le=3)
    right_article_ids: List[str] = []
    corrected_answer: str = Field("", max_length=6000)
    note: str = Field("", max_length=3000)


class QuestionIn(BaseModel):
    question: str = Field(min_length=4, max_length=600)
    expected_answer: str = Field("", max_length=6000)
    source_article_ids: List[str] = []
    category: str = Field("", max_length=60)
    difficulty: int = Field(2, ge=1, le=3)


class CompareAsk(BaseModel):
    answer_id: str


class CompareIn(BaseModel):
    answer_id: str
    other_name: str
    better: str
    other_answer: str = Field("", max_length=12000)
    note: str = Field("", max_length=2000)


class SiteCommentIn(BaseModel):
    liked: Optional[str] = None
    improve: str = Field("", max_length=3000)


class LabelIn(BaseModel):
    label: Optional[str] = None
    confidence: int = Field(2, ge=1, le=3)
    skip: bool = False


class PersonIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    role: str = Field("expert", pattern="^(expert|admin)$")


def capture_router(data_dir: Path, static_dir: Path) -> APIRouter:
    r = APIRouter()

    def me(request: Request) -> Dict[str, Any]:
        u = identify(request, data_dir)
        if u is None:
            raise HTTPException(status_code=401, detail="این بخش تنها با لینک دعوت باز می‌شود.")
        return u

    def admin(request: Request) -> Dict[str, Any]:
        u = me(request)
        if u["role"] != "admin":
            raise HTTPException(status_code=403, detail="Admins only.")
        return u

    from anaram.usage import usage_router  # it builds on this module

    r.include_router(usage_router(data_dir, static_dir, me, admin))

    @r.get("/invite/{token}", include_in_schema=False)
    def accept_invite(token: str, request: Request) -> Response:
        if who(token, data_dir, visit=False) is None:  # a chat app previewing the link is not a visit
            return JSONResponse({"detail": "این لینک معتبر نیست یا لغو شده است."}, status_code=404)
        res = RedirectResponse("/?welcome=1", status_code=303)
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        res.set_cookie(COOKIE, token, max_age=60 * 86400, httponly=True, secure=https, samesite="lax")
        res.headers["Referrer-Policy"] = "no-referrer"
        return res

    def person(request: Request, pid: int) -> Dict[str, Any]:
        """Someone this admin may change. Admin access is only given and taken on this Mac, so a leaked admin link cannot make more admins."""
        u = admin(request)
        p = next((x for x in list_invites(data_dir) if x["id"] == pid), None)
        if p is None or p["this_computer"]:
            raise HTTPException(status_code=404, detail={"fa": "این شخص پیدا نشد.", "en": "This person was not found."})
        if p["id"] == u["id"] or p["role"] == "admin" and not is_this_computer(request):
            raise HTTPException(status_code=403, detail={"fa": "دسترسی مدیران تنها در کامپیوتر آنارام تغییر می‌کند.", "en": "Admin access can only be changed on the computer that runs Anaram."})
        return p

    def link(request: Request, name: str, pid: int, token: str) -> Dict[str, Any]:
        return {"id": pid, "name": name, "link": f"{public_address(data_dir)['url'] or str(request.base_url).rstrip('/')}/invite/{token}"}

    @r.get("/people", include_in_schema=False)
    def people_page(request: Request) -> Response:
        admin(request)
        return FileResponse(static_dir / "people.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})

    @r.get("/api/people")
    def api_people(request: Request) -> Dict[str, Any]:
        u, here = admin(request), is_this_computer(request)
        rows = list_invites(data_dir)
        for p in rows:
            p["you"], p["this_computer"] = p["id"] == u["id"], bool(p["this_computer"])
            p["can_change"] = not p["you"] and not p["this_computer"] and (here or p["role"] != "admin")
        return {"people": rows[::-1], "can_manage_admins": here, **public_address(data_dir)}

    @r.post("/api/people")
    def api_person_add(x: PersonIn, request: Request) -> Dict[str, Any]:
        admin(request)
        name = " ".join(x.name.split())
        if not name:
            raise HTTPException(status_code=422, detail={"fa": "نام شخص را بنویسید.", "en": "Type the person’s name."})
        if x.role == "admin" and not is_this_computer(request):
            raise HTTPException(status_code=403, detail={"fa": "مدیر تازه تنها در کامپیوتر آنارام ساخته می‌شود.", "en": "New admins can only be added on the computer that runs Anaram."})
        if any(p["name"].casefold() == name.casefold() for p in list_invites(data_dir)):
            raise HTTPException(status_code=409, detail={"fa": "این نام در فهرست هست. برایش «لینک تازه» بسازید یا نام دیگری بنویسید.", "en": "This name is already in the list. Make a new link for them there, or use a different name."})
        token = create_invite(name, x.role, data_dir)
        return link(request, name, max(p["id"] for p in list_invites(data_dir) if p["name"] == name), token)

    @r.post("/api/people/{pid}/renew")
    def api_person_renew(pid: int, request: Request) -> Dict[str, Any]:
        p = person(request, pid)
        return link(request, p["name"], pid, renew_invite(pid, data_dir))

    @r.post("/api/people/{pid}/cancel")
    def api_person_cancel(pid: int, request: Request) -> Dict[str, Any]:
        person(request, pid)
        with db(data_dir) as con:
            con.execute("UPDATE invites SET revoked=1 WHERE id=?", (pid,))
        return {"ok": True}

    @r.get("/review", include_in_schema=False)
    def review_page(request: Request) -> Response:
        me(request)
        return FileResponse(static_dir / "review.html", media_type="text/html; charset=utf-8")

    @r.get("/api/capture/me")
    def api_me(request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            n = lambda t, extra="": con.execute(f"SELECT COUNT(*) FROM {t} WHERE invite_id=?{extra}", (u["id"],)).fetchone()[0]
            return {"name": u["name"], "role": u["role"], "reviews": n("reviews"), "labels": n("labels", " AND skipped=0"), "questions": n("question_bank"), "comparisons": n("comparisons"),
                    "verdicts": VERDICTS, "error_types": ERROR_TYPES, "other_ai": OTHER_AI, "better": BETTER, "kinds": {k: v["title"] for k, v in KINDS.items()}}

    @r.get("/api/answer/{answer_id}")
    def api_answer(answer_id: str, request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            a = con.execute("SELECT * FROM answers WHERE id=?", (answer_id,)).fetchone()
        if a is None or (a["invite_id"] != u["id"] and u["role"] != "admin"):
            raise HTTPException(status_code=404, detail="Answer not found.")
        d = dict(a)
        for k in ("citations", "retrieved", "trace"):
            d[k] = json.loads(d[k] or "[]")
        return d

    @r.post("/api/review")
    def api_review(x: ReviewIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        if x.verdict not in VERDICTS or (x.error_type and x.error_type not in ERROR_TYPES):
            raise HTTPException(status_code=422, detail="Unknown verdict or error type.")
        with db(data_dir) as con:
            a = con.execute("SELECT invite_id FROM answers WHERE id=?", (x.answer_id,)).fetchone()
            if a is None or (a["invite_id"] != u["id"] and u["role"] != "admin"):
                raise HTTPException(status_code=404, detail="Answer not found.")
            con.execute(
                "INSERT INTO reviews(answer_id, invite_id, created_at, verdict, error_type, severity, right_article_ids, corrected_answer, note) VALUES (?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(answer_id, invite_id) DO UPDATE SET created_at=excluded.created_at, verdict=excluded.verdict, error_type=excluded.error_type, severity=excluded.severity,"
                " right_article_ids=excluded.right_article_ids, corrected_answer=excluded.corrected_answer, note=excluded.note",
                (x.answer_id, u["id"], _now(), x.verdict, x.error_type, x.severity, json.dumps(x.right_article_ids[:10]), x.corrected_answer, x.note))
        return {"saved": True}

    @r.post("/api/compare/plain")
    def api_compare_plain(x: CompareAsk, request: Request) -> Dict[str, Any]:
        """The same question to the same language model WITHOUT the archive: what an ordinary chatbot does."""
        from anaram.graph import _call_openai_compatible_llm

        u = me(request)
        with db(data_dir) as con:
            a = con.execute("SELECT question, invite_id FROM answers WHERE id=?", (x.answer_id,)).fetchone()
            if a is None or (a["invite_id"] != u["id"] and u["role"] != "admin"):
                raise HTTPException(status_code=404, detail="Answer not found.")
            old = con.execute("SELECT other_answer FROM comparisons WHERE answer_id=? AND invite_id=? AND other_name='plain'", (x.answer_id, u["id"])).fetchone()
        if old and old["other_answer"]:
            return {"answer": old["other_answer"]}
        ans = _call_openai_compatible_llm("You are a helpful assistant. Answer in Persian, in two to five sentences.", a["question"])
        if not ans:
            raise HTTPException(status_code=503, detail="اکنون پاسخ نداد. یک بار دیگر کوشش کنید.")
        with db(data_dir) as con:
            con.execute("INSERT OR IGNORE INTO comparisons(answer_id, invite_id, created_at, other_name, other_answer) VALUES (?,?,?,'plain',?)", (x.answer_id, u["id"], _now(), ans))
        return {"answer": ans}

    @r.post("/api/compare")
    def api_compare(x: CompareIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        if x.other_name not in OTHER_AI or x.better not in BETTER:
            raise HTTPException(status_code=422, detail="Unknown value.")
        with db(data_dir) as con:
            a = con.execute("SELECT invite_id FROM answers WHERE id=?", (x.answer_id,)).fetchone()
            if a is None or (a["invite_id"] != u["id"] and u["role"] != "admin"):
                raise HTTPException(status_code=404, detail="Answer not found.")
            con.execute("INSERT INTO comparisons(answer_id, invite_id, created_at, other_name, other_answer, better, note) VALUES (?,?,?,?,?,?,?) ON CONFLICT(answer_id, invite_id, other_name) DO UPDATE SET"
                        " better=excluded.better, note=excluded.note, created_at=excluded.created_at, other_answer=CASE WHEN excluded.other_answer<>'' THEN excluded.other_answer ELSE other_answer END",
                        (x.answer_id, u["id"], _now(), x.other_name, x.other_answer, x.better, x.note))
        return {"saved": True}

    @r.post("/api/question-bank")
    def api_question(x: QuestionIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            con.execute("INSERT INTO question_bank(invite_id, created_at, question, expected_answer, source_article_ids, category, difficulty) VALUES (?,?,?,?,?,?,?)",
                        (u["id"], _now(), x.question.strip(), x.expected_answer, json.dumps(x.source_article_ids[:10]), x.category, x.difficulty))
        return {"saved": True}

    @r.post("/api/site-comment")
    def api_site_comment(x: SiteCommentIn, request: Request) -> Dict[str, Any]:
        """Which section a tester liked most and what should get better ("Support us" on the home page)."""
        u = me(request)
        if x.liked is not None and x.liked not in SITE_PARTS or not (x.liked or x.improve.strip()):
            raise HTTPException(status_code=422, detail="یک بخش را انتخاب کنید یا چند واژه بنویسید.")
        with db(data_dir) as con:
            con.execute("INSERT INTO site_comments(invite_id, created_at, liked, improve) VALUES (?,?,?,?)", (u["id"], _now(), x.liked, x.improve.strip()))
        return {"saved": True}

    @r.get("/api/label-tasks")
    def api_tasks(request: Request, kind: str = Query(...), limit: int = Query(5, ge=1, le=20)) -> Dict[str, Any]:
        u = me(request)
        if kind not in KINDS:
            raise HTTPException(status_code=422, detail="Unknown kind.")
        with db(data_dir) as con:
            rows = con.execute(
                "SELECT t.id, t.payload, (SELECT COUNT(*) FROM labels l WHERE l.task_id=t.id AND l.skipped=0) n FROM label_tasks t WHERE t.kind=?"
                " AND NOT EXISTS (SELECT 1 FROM labels l WHERE l.task_id=t.id AND l.invite_id=?) AND n < ? ORDER BY n DESC, t.id LIMIT ?",
                (kind, u["id"], LABELERS_PER_TASK, limit)).fetchall()
            done = con.execute("SELECT COUNT(*) FROM labels l JOIN label_tasks t ON t.id=l.task_id WHERE t.kind=? AND l.invite_id=? AND l.skipped=0", (kind, u["id"])).fetchone()[0]
        left = sum(1 for _ in rows)
        info = {k: KINDS[kind][k] for k in ("title", "why", "how", "example")}
        return {"kind": kind, **info, "left": left, "options": label_options(kind), "done": done, "tasks": [{"id": x["id"], **json.loads(x["payload"])} for x in rows]}

    @r.post("/api/label-tasks/{task_id}")
    def api_label(task_id: int, x: LabelIn, request: Request) -> Dict[str, Any]:
        u = me(request)
        with db(data_dir) as con:
            t = con.execute("SELECT kind FROM label_tasks WHERE id=?", (task_id,)).fetchone()
            if t is None:
                raise HTTPException(status_code=404, detail="Task not found.")
            if not x.skip and x.label not in {o["value"] for o in label_options(t["kind"])}:
                raise HTTPException(status_code=422, detail="Unknown label.")
            con.execute("INSERT INTO labels(task_id, invite_id, created_at, label, confidence, skipped) VALUES (?,?,?,?,?,?) ON CONFLICT(task_id, invite_id) DO UPDATE SET"
                        " label=excluded.label, confidence=excluded.confidence, skipped=excluded.skipped, created_at=excluded.created_at",
                        (task_id, u["id"], _now(), None if x.skip else x.label, x.confidence, int(x.skip)))
        return {"saved": True}

    @r.get("/api/capture/progress")
    def api_progress(request: Request) -> Dict[str, Any]:
        admin(request)
        with db(data_dir) as con:
            verdicts = {x[0]: x[1] for x in con.execute("SELECT verdict, COUNT(*) FROM reviews GROUP BY verdict")}
            better: Dict[str, Dict[str, int]] = {}
            for x in con.execute("SELECT other_name, better, COUNT(*) n FROM comparisons WHERE better IS NOT NULL GROUP BY 1,2"):
                better.setdefault(x["other_name"], {})[x["better"]] = x["n"]
            recent = [dict(x) for x in con.execute("SELECT r.created_at, i.name, a.question, r.verdict, r.error_type, r.note, r.corrected_answer FROM reviews r JOIN answers a ON a.id=r.answer_id"
                                                   " JOIN invites i ON i.id=r.invite_id ORDER BY r.created_at DESC LIMIT 30")]
            asked = con.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
            comments = [dict(x) for x in con.execute("SELECT c.created_at, i.name, c.liked, c.improve FROM site_comments c JOIN invites i ON i.id=c.invite_id ORDER BY c.id DESC LIMIT 30")]
        return {"people": list_invites(data_dir), "asked": asked, "verdicts": verdicts, "verdict_labels": VERDICTS, "error_labels": ERROR_TYPES, "comparisons": better, "recent": recent, "comments": comments, "agreement": agreement(data_dir)}

    @r.get("/api/export/{what}.jsonl")
    def api_export(what: str, request: Request) -> Response:
        admin(request)
        sql = {
            "reviews": "SELECT r.*, i.name reviewer, a.question, a.answer, a.intent, a.abstained, a.abstain_reason, a.citations, a.retrieved, a.trace, a.model_version, a.index_version, a.prompt_version, a.latency_ms"
                       " FROM reviews r JOIN answers a ON a.id=r.answer_id JOIN invites i ON i.id=r.invite_id ORDER BY r.id",
            "comparisons": "SELECT c.*, i.name reviewer, a.question, a.answer, a.model_version FROM comparisons c JOIN answers a ON a.id=c.answer_id JOIN invites i ON i.id=c.invite_id ORDER BY c.id",
            "questions": "SELECT q.*, i.name author FROM question_bank q JOIN invites i ON i.id=q.invite_id ORDER BY q.id",
            "comments": "SELECT c.*, i.name author FROM site_comments c JOIN invites i ON i.id=c.invite_id ORDER BY c.id",
            "labels": "SELECT l.*, t.kind, t.ref, t.machine_label, i.name labeler FROM labels l JOIN label_tasks t ON t.id=l.task_id JOIN invites i ON i.id=l.invite_id ORDER BY l.id",
        }.get(what)
        if sql is None:
            raise HTTPException(status_code=404, detail="Unknown export.")
        with db(data_dir) as con:
            lines = []
            for x in con.execute(sql):
                d = dict(x)
                for k in ("citations", "retrieved", "trace", "right_article_ids", "source_article_ids"):
                    if k in d:
                        d[k] = json.loads(d[k] or "[]")
                lines.append(json.dumps(d, ensure_ascii=False))
        return Response("\n".join(lines) + ("\n" if lines else ""), media_type="application/x-ndjson", headers={"Content-Disposition": f"attachment; filename=anaram_{what}.jsonl"})

    return r


_LOCKED_PAGE = """<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta name="robots" content="noindex"><title>آنارام</title>
<body style="margin:0;min-height:100vh;display:grid;place-items:center;background:#faf4e9;color:#2d3a47;font:18px/2 Vazirmatn,Tahoma,sans-serif"><main style="max-width:30em;padding:24px">
<h1 style="font-size:26px;margin:0">آنارام در مرحله آزمایش است</h1><p>برای ورود، لینک دعوت شخصی خود را باز کنید. اگر لینک ندارید یا کار نمی‌کند، از شخصی که شما را دعوت کرده بخواهید لینک تازه‌ای برایتان بفرستد.</p>
<p dir="ltr" lang="en" style="color:#526170;font-size:16px">Anaram is in private testing. Please open your personal invite link.</p></main></body></html>"""


def install_private_mode(app: Any, data_dir: Path) -> None:
    """ANARAM_PRIVATE=true: nothing is served without an invite. Old review endpoints are for admins only."""
    recent: Dict[str, List[float]] = {}

    def too_fast(key: str, limit: int) -> bool:
        now = time.monotonic()
        hits = [x for x in recent.get(key, []) if now - x < 60]
        if len(recent) > 5000:
            recent.clear()
        recent[key] = hits + [now] if len(hits) < limit else hits
        return len(hits) >= limit

    @app.middleware("http")
    async def _gate(request: Request, call_next: Callable) -> Response:
        res = await _checked(request, call_next)
        for k, v in (("X-Robots-Tag", "noindex, nofollow"), ("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY")):
            res.headers.setdefault(k, v)
        return res

    async def _checked(request: Request, call_next: Callable) -> Response:
        from starlette.concurrency import run_in_threadpool

        path = request.url.path
        if request.headers.get("cf-connecting-ip") and request.headers.get("x-forwarded-proto", "").lower() == "http":  # through the tunnel, unencrypted
            return Response(status_code=308, headers={"Location": str(request.url.replace(scheme="https"))})
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and (request.headers.get("sec-fetch-site") in ("cross-site", "same-site") or origin and urlsplit(origin).netloc != request.headers.get("host")):
            return JSONResponse({"detail": "Blocked: the request came from another website."}, status_code=403)  # this Mac is admin without a login
        length = request.headers.get("content-length", "0")
        if request.method in ("POST", "PUT", "PATCH") and (not length.isdigit() or int(length) > MAX_BODY or "chunked" in request.headers.get("transfer-encoding", "").lower()):
            return JSONResponse({"detail": "Request too large."}, status_code=413)
        if path.startswith("/invite/") and too_fast("invite:" + request.headers.get("cf-connecting-ip", "local"), 20):
            return JSONResponse({"detail": "Too many attempts. Wait a minute."}, status_code=429)
        if path.startswith("/invite/") or path in ("/healthz", "/favicon.ico"):
            return await call_next(request)
        u = await run_in_threadpool(identify, request, data_dir)
        if u is None and "text/html" in request.headers.get("accept", ""):
            return Response(_LOCKED_PAGE, status_code=401, media_type="text/html; charset=utf-8")
        if u is None:
            return JSONResponse({"detail": "آنارام در مرحله آزمایش است و تنها با لینک دعوت باز می‌شود."}, status_code=401)
        if u["role"] != "admin" and (path.startswith("/api/reviews") and request.method == "GET" or path in ("/docs", "/redoc", "/openapi.json")):
            return JSONResponse({"detail": "Admins only."}, status_code=403)
        costly = path.startswith(("/api/ask", "/api/compare/plain", "/api/reports", "/api/summary", "/api/custom", "/api/alerts"))
        if u["role"] != "admin" and (costly and too_fast(f"ask:{u['id']}", 12) or too_fast(f"all:{u['id']}", 240)):
            return JSONResponse({"detail": "کمی آهسته‌تر، لطفاً. یک دقیقه بعد دوباره کوشش کنید."}, status_code=429)
        return await call_next(request)
