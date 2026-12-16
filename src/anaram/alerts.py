from __future__ import annotations

import datetime as dt
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import httpx

from anaram.analytics import PROVINCE_LOOKUP, _dedup_articles_sql
from anaram.auth import _connect, _utc_now, init_accounts_db
from anaram.config import DEFAULT_DATA_DIR
from anaram.query_parser import term_forms
from anaram.normalize import normalize_dari, sql_term_match

logger = logging.getLogger(__name__)


def create_alert_rule(
    user_id: int,
    name: str,
    keyword: str,
    outlet: Optional[str] = None,
    province: Optional[str] = None,
    threshold_multiplier: float = 1.8,
    cadence: str = "weekly",
    webhook_url: Optional[str] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    kw = normalize_dari(keyword).strip()
    if not kw:
        raise ValueError("Alert keyword is required.")
    clean_name = name.strip() or f"Spike alert: {kw}"
    mult = max(1.2, min(10.0, float(threshold_multiplier)))
    clean_cadence = cadence if cadence in {"daily", "weekly", "monthly"} else "weekly"

    con = _connect(data_dir)
    try:
        now = _utc_now()
        cur = con.execute(
            """
            INSERT INTO alert_rules(
                user_id, name, keyword, outlet, province, threshold_multiplier,
                cadence, webhook_url, active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (int(user_id), clean_name, kw, outlet or None, province or None, mult, clean_cadence, webhook_url or None, now),
        )
        con.commit()
        return {
            "id": int(cur.lastrowid),
            "name": clean_name,
            "keyword": kw,
            "outlet": outlet or None,
            "province": province or None,
            "threshold_multiplier": mult,
            "cadence": clean_cadence,
            "webhook_url": webhook_url or None,
            "active": True,
            "created_at": now,
        }
    finally:
        con.close()


def list_alert_rules(user_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            "SELECT * FROM alert_rules WHERE user_id = ? ORDER BY id DESC",
            (int(user_id),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def delete_alert_rule(user_id: int, rule_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        cur = con.execute(
            "DELETE FROM alert_rules WHERE id = ? AND user_id = ?",
            (int(rule_id), int(user_id)),
        )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def list_alert_events(user_id: int, limit: int = 30, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            """
            SELECT e.*, r.name AS rule_name, r.keyword
            FROM alert_events e
            JOIN alert_rules r ON r.id = e.rule_id
            WHERE e.user_id = ?
            ORDER BY e.id DESC
            LIMIT ?
            """,
            (int(user_id), int(limit)),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def evaluate_alert_rule(
    rule: Dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
    record_event: bool = True,
) -> Dict[str, Any]:
    """Detect statistical coverage spikes for an alert rule against historical rolling baseline."""
    kw = normalize_dari(str(rule["keyword"])).strip()
    forms = term_forms(kw) if kw in {"دانشگاه", "پوهنتون"} else [kw]
    match = sql_term_match(forms, "title_norm", "body_norm")
    where_parts = ["published_date_gregorian < ?"]
    cutoff = dt.date.today().replace(day=1)
    params = [cutoff.isoformat()]
    if rule.get("outlet"):
        where_parts.append("outlet = ?")
        params.append(rule["outlet"])
    if rule.get("province"):
        pe = PROVINCE_LOOKUP.get(str(rule["province"]).strip().lower())
        if not pe:
            raise ValueError("Unknown province")
        where_parts.append("regexp_matches(title_norm || ' ' || body_norm, ?)")
        params.append(pe[2])

    with duckdb.connect() as con:
        rows = con.execute(f"""
            WITH dedup AS ({_dedup_articles_sql(data_dir)})
            SELECT substr(published_date_gregorian,1,7) AS ym,
                   count(*) FILTER (WHERE {match}), count(*)
            FROM dedup WHERE {' AND '.join(where_parts)}
            GROUP BY ym ORDER BY ym
        """, params).fetchall()
    # Missing coverage is not a zero. Only assess the last complete calendar month.
    periods = {}
    for ym, hits, n in rows:
        periods[ym] = (hits, n)
    recent = []
    for _ in range(13):
        cutoff = (cutoff - dt.timedelta(days=1)).replace(day=1)
        ym = cutoff.isoformat()[:7]
        hits, n = periods.get(ym, (None, 0))
        recent.append({"period": ym, "articles": hits, "eligible": n,
                       "share": hits / n if n else None})
    current = recent[0]
    prior = [p for p in recent[1:] if p["eligible"] >= 20]
    baseline = sum(p["articles"] for p in prior) / sum(p["eligible"] for p in prior) if prior else None
    peak_label, peak_count = current["period"], current["articles"]
    threshold = float(rule.get("threshold_multiplier") or 1.8)
    enough = current["eligible"] >= 20 and len(prior) >= 6 and bool(baseline)
    ratio = current["share"] / baseline if enough else None
    spiked = bool(enough and peak_count >= 2 and ratio >= threshold)
    summary = (f"{kw} · {peak_label} · {peak_count}/{current['eligible']} articles, "
               f"{ratio:.2f}× the prior share ({baseline:.2%})." if enough else
               f"{kw} · {peak_label} · Insufficient coverage or no positive baseline.")
    created = False
    if record_event and rule.get("id") and rule.get("user_id"):
        init_accounts_db(data_dir)
        scon = _connect(data_dir)
        try:
            now = _utc_now()
            scon.execute("UPDATE alert_rules SET last_checked_at = ? WHERE id = ?", (now, int(rule["id"])))
            if spiked and not scon.execute(
                "SELECT 1 FROM alert_events WHERE rule_id=? AND user_id=? AND period_label=?",
                (rule["id"], rule["user_id"], peak_label)
            ).fetchone():
                created = True
                scon.execute(
                    """
                    INSERT INTO alert_events(
                        rule_id, user_id, triggered_at, period_label,
                        observed_count, baseline_avg, spike_ratio, summary_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(rule["id"]),
                        int(rule["user_id"]),
                        now,
                        peak_label,
                        int(peak_count),
                        baseline,
                        ratio,
                        summary,
                    ),
                )
            scon.commit()
        finally:
            scon.close()

        # Optional outbound webhook delivery (best-effort)
        if created and rule.get("webhook_url") and os.getenv("ANARAM_ALLOW_WEBHOOKS", "false").strip().lower() == "true":  # off: a user could aim it at any address
            try:
                with httpx.Client(timeout=6.0) as client:
                    client.post(
                        str(rule["webhook_url"]),
                        json={
                            "event": "anaram_coverage_spike",
                            "rule_name": rule.get("name"),
                            "keyword": kw,
                            "period": peak_label,
                            "observed_count": peak_count,
                            "baseline_avg": baseline,
                            "spike_ratio": ratio,
                            "summary": summary,
                        },
                    )
            except Exception as exc:
                logger.warning("Webhook delivery failed for rule %s: %s", rule["id"], exc)

    return {
        "rule_id": rule.get("id"),
        "name": rule.get("name"),
        "keyword": kw,
        "spiked": spiked,
        "peak_period": peak_label,
        "observed_count": peak_count,
        "baseline_avg": baseline,
        "spike_ratio": ratio,
        "threshold_multiplier": threshold,
        "summary": summary,
        "recent_series": list(reversed(recent[:12])), "terms": forms, "baseline_unit": "share",
    }


def run_user_alerts(user_id: Optional[int] = None, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    """Evaluate active alert rules for a specific user or all users (suitable for cron/scheduler)."""
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        if user_id is not None:
            rows = con.execute(
                "SELECT * FROM alert_rules WHERE user_id = ? AND active = 1 ORDER BY id DESC",
                (int(user_id),),
            ).fetchall()
        else:
            rows = con.execute("SELECT * FROM alert_rules WHERE active = 1 ORDER BY id DESC").fetchall()
        rules = [dict(r) for r in rows]
    finally:
        con.close()

    return [evaluate_alert_rule(r, data_dir=data_dir, record_event=True) for r in rules]
