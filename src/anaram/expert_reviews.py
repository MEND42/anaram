from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from anaram.config import DEFAULT_DATA_DIR

VALID_VERDICTS = {
    "accurate": "Accurate & Grounded",
    "wrong_source": "Wrong Source Retrieved",
    "right_source_wrong_answer": "Right Source, Answer Wrong / Hallucinated",
    "should_refuse": "Should Have Refused / Missing from Archive",
}


def reviews_db_path(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "anaram_expert_reviews.db"


def _connect(data_dir: Path = DEFAULT_DATA_DIR) -> sqlite3.Connection:
    con = sqlite3.connect(str(reviews_db_path(data_dir)), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS expert_reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            reviewer_name TEXT NOT NULL DEFAULT 'Expert',
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            verdict TEXT NOT NULL,
            expert_note TEXT NOT NULL DEFAULT '',
            intent TEXT NOT NULL DEFAULT '',
            abstained INTEGER NOT NULL DEFAULT 0,
            abstain_reason TEXT NOT NULL DEFAULT '',
            llm_used INTEGER NOT NULL DEFAULT 0,
            llm_model TEXT NOT NULL DEFAULT '',
            index_version TEXT NOT NULL DEFAULT '',
            latency_ms INTEGER NOT NULL DEFAULT 0,
            retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
            citations_json TEXT NOT NULL DEFAULT '[]',
            grounding_report_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    con.commit()
    return con


def save_expert_review(
    *,
    question: str,
    answer: str,
    verdict: str,
    reviewer_name: str = "Expert",
    expert_note: str = "",
    intent: str = "",
    abstained: bool = False,
    abstain_reason: str = "",
    llm_used: bool = False,
    llm_model: str = "",
    index_version: str = "",
    latency_ms: int = 0,
    retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
    citations: Optional[List[Dict[str, Any]]] = None,
    grounding_report: Optional[Dict[str, Any]] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict '{verdict}'. Expected one of: {sorted(VALID_VERDICTS)}")
    now = dt.datetime.utcnow().isoformat() + "Z"
    con = _connect(data_dir)
    try:
        cur = con.execute(
            """
            INSERT INTO expert_reviews (
                created_at, reviewer_name, question, answer, verdict, expert_note,
                intent, abstained, abstain_reason, llm_used, llm_model, index_version,
                latency_ms, retrieved_chunks_json, citations_json, grounding_report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                (reviewer_name or "Expert").strip()[:80],
                question.strip(),
                answer,
                verdict,
                (expert_note or "").strip()[:2000],
                intent or "",
                1 if abstained else 0,
                abstain_reason or "",
                1 if llm_used else 0,
                llm_model or "",
                index_version or "",
                int(latency_ms or 0),
                json.dumps(retrieved_chunks or [], ensure_ascii=False),
                json.dumps(citations or [], ensure_ascii=False),
                json.dumps(grounding_report or {}, ensure_ascii=False),
            ),
        )
        con.commit()
        rid = int(cur.lastrowid)
        return {
            "id": rid,
            "created_at": now,
            "verdict": verdict,
            "verdict_label": VALID_VERDICTS[verdict],
            "reviewer_name": (reviewer_name or "Expert").strip()[:80],
        }
    finally:
        con.close()


def get_expert_reviews_summary(data_dir: Path = DEFAULT_DATA_DIR, limit: int = 40) -> Dict[str, Any]:
    con = _connect(data_dir)
    try:
        counts = {k: 0 for k in VALID_VERDICTS}
        for row in con.execute("SELECT verdict, COUNT(*) AS cnt FROM expert_reviews GROUP BY verdict").fetchall():
            if row["verdict"] in counts:
                counts[row["verdict"]] = int(row["cnt"])
        total = sum(counts.values())
        recent_rows = con.execute(
            "SELECT * FROM expert_reviews ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        items = []
        for r in recent_rows:
            items.append(
                {
                    "id": int(r["id"]),
                    "created_at": r["created_at"],
                    "reviewer_name": r["reviewer_name"],
                    "question": r["question"],
                    "answer_preview": (r["answer"] or "")[:240],
                    "verdict": r["verdict"],
                    "verdict_label": VALID_VERDICTS.get(r["verdict"], r["verdict"]),
                    "expert_note": r["expert_note"],
                    "intent": r["intent"],
                    "abstained": bool(r["abstained"]),
                    "abstain_reason": r["abstain_reason"],
                    "llm_used": bool(r["llm_used"]),
                    "llm_model": r["llm_model"],
                    "index_version": r["index_version"],
                    "latency_ms": int(r["latency_ms"]),
                    "citations": json.loads(r["citations_json"] or "[]"),
                    "retrieved_chunks": json.loads(r["retrieved_chunks_json"] or "[]"),
                    "grounding_report": json.loads(r["grounding_report_json"] or "{}"),
                }
            )
    finally:
        con.close()

    eval_history: List[Dict[str, Any]] = []
    hist_path = data_dir / "eval" / "eval_history.json"
    if hist_path.exists():
        try:
            eval_history = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            eval_history = []

    return {
        "total_reviews": total,
        "verdict_counts": counts,
        "verdict_labels": VALID_VERDICTS,
        "recent": items,
        "eval_history": eval_history,
    }


def export_expert_reviews_jsonl(data_dir: Path = DEFAULT_DATA_DIR) -> str:
    con = _connect(data_dir)
    try:
        rows = con.execute("SELECT * FROM expert_reviews ORDER BY id ASC").fetchall()
        lines: List[str] = []
        for r in rows:
            rec = {
                "id": int(r["id"]),
                "created_at": r["created_at"],
                "reviewer_name": r["reviewer_name"],
                "question": r["question"],
                "answer": r["answer"],
                "verdict": r["verdict"],
                "expert_note": r["expert_note"],
                "intent": r["intent"],
                "abstained": bool(r["abstained"]),
                "abstain_reason": r["abstain_reason"],
                "llm_used": bool(r["llm_used"]),
                "llm_model": r["llm_model"],
                "index_version": r["index_version"],
                "latency_ms": int(r["latency_ms"]),
                "retrieved_chunks": json.loads(r["retrieved_chunks_json"] or "[]"),
                "citations": json.loads(r["citations_json"] or "[]"),
                "grounding_report": json.loads(r["grounding_report_json"] or "{}"),
            }
            lines.append(json.dumps(rec, ensure_ascii=False))
        return "\n".join(lines) + ("\n" if lines else "")
    finally:
        con.close()
