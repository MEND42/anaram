from __future__ import annotations

from collections import Counter
import datetime as dt
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from anaram.analytics import (
    AFGHAN_PROVINCES,
    ANARAM_PALETTE,
    CHART_COLORS,
    OUTLET_LABELS,
    PROVINCE_LOOKUP,
    _dedup_articles_sql,
)
from anaram.auth import _connect, _utc_now, init_accounts_db
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import PERSIAN_STOPWORDS, nlp_dir, tokenize_persian_clean
from anaram.nlp_framing import FRAMING_META, TONE_META
from anaram.normalize import normalize_dari, sql_term_match, term_regex


# ==================== SAVED QUERIES ====================

def save_query(
    user_id: int,
    name: str,
    filters: Dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Query name is required.")
    con = _connect(data_dir)
    try:
        now = _utc_now()
        cur = con.execute(
            "INSERT INTO saved_queries(user_id, name, filters_json, created_at) VALUES (?, ?, ?, ?)",
            (int(user_id), clean_name, json.dumps(filters, ensure_ascii=False), now),
        )
        con.commit()
        return {"id": int(cur.lastrowid), "name": clean_name, "filters": filters, "created_at": now}
    finally:
        con.close()


def list_saved_queries(user_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            "SELECT id, name, filters_json, created_at FROM saved_queries WHERE user_id = ? ORDER BY id DESC",
            (int(user_id),),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "filters": json.loads(r["filters_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        con.close()


def delete_saved_query(user_id: int, query_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        cur = con.execute(
            "DELETE FROM saved_queries WHERE id = ? AND user_id = ?",
            (int(query_id), int(user_id)),
        )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


# ==================== CUSTOM KEYWORD & TOPIC DICTIONARIES ====================

def save_custom_dictionary(
    user_id: int,
    name: str,
    terms: List[str],
    description: str = "",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    init_accounts_db(data_dir)
    clean_name = name.strip()
    clean_terms = [normalize_dari(t).strip() for t in terms if normalize_dari(t).strip()]
    clean_terms = list(dict.fromkeys(clean_terms))
    if not clean_name or not clean_terms:
        raise ValueError("Dictionary name and at least one term are required.")
    con = _connect(data_dir)
    try:
        now = _utc_now()
        cur = con.execute(
            "INSERT INTO custom_dictionaries(user_id, name, description, terms_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (int(user_id), clean_name, description.strip(), json.dumps(clean_terms, ensure_ascii=False), now),
        )
        con.commit()
        return {
            "id": int(cur.lastrowid),
            "name": clean_name,
            "description": description.strip(),
            "terms": clean_terms,
            "created_at": now,
        }
    finally:
        con.close()


def list_custom_dictionaries(user_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        rows = con.execute(
            "SELECT id, name, description, terms_json, created_at FROM custom_dictionaries WHERE user_id = ? ORDER BY id DESC",
            (int(user_id),),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "name": r["name"],
                "description": r["description"],
                "terms": json.loads(r["terms_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        con.close()


def delete_custom_dictionary(user_id: int, dict_id: int, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    init_accounts_db(data_dir)
    con = _connect(data_dir)
    try:
        cur = con.execute(
            "DELETE FROM custom_dictionaries WHERE id = ? AND user_id = ?",
            (int(dict_id), int(user_id)),
        )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def evaluate_custom_dictionary(
    name: str,
    terms: List[str],
    start_year: int = 2014,
    end_year: int = 2026,
    outlet: Optional[str] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Run live corpus analytics for a user-defined custom topic/keyword dictionary."""
    clean_terms = list(dict.fromkeys([normalize_dari(t).strip() for t in terms if normalize_dari(t).strip()]))
    if not clean_terms:
        raise ValueError("Provide at least one non-empty keyword.")

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    combined_pat = "|".join(term_regex(t) for t in clean_terms).replace("'", "''")

    where_parts = [f"year BETWEEN {int(start_year)} AND {int(end_year)}"]
    if outlet:
        where_parts.append(f"outlet = '{outlet.replace(chr(39), chr(39)*2)}'")
    where_sql = " AND ".join(where_parts)

    term_exprs = [
        f"SUM(CASE WHEN {sql_term_match(t, 'title_norm', 'body_norm')} THEN 1 ELSE 0 END) AS t_{i}"
        for i, t in enumerate(clean_terms[:25])
    ]

    summary_row = con.execute(
        f"""
        WITH dedup AS ({cte}),
        matched AS (
            SELECT * FROM dedup
            WHERE {where_sql} AND regexp_matches(title_norm || ' ' || body_norm, '{combined_pat}')
        )
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN published_date_gregorian < '2021-08-15' THEN 1 ELSE 0 END) AS pre_2021,
            SUM(CASE WHEN published_date_gregorian >= '2021-08-15' THEN 1 ELSE 0 END) AS post_2021,
            {', '.join(term_exprs)}
        FROM matched
        """
    ).fetchone()

    total_matched = int(summary_row[0] or 0)
    pre_2021 = int(summary_row[1] or 0)
    post_2021 = int(summary_row[2] or 0)
    term_counts = [
        {"term": t, "articles": int(summary_row[3 + i] or 0)}
        for i, t in enumerate(clean_terms[:25])
    ]
    term_counts.sort(key=lambda x: x["articles"], reverse=True)

    yearly_rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT year, COUNT(*) AS cnt
        FROM dedup
        WHERE {where_sql} AND regexp_matches(title_norm || ' ' || body_norm, '{combined_pat}')
        GROUP BY year
        ORDER BY year
        """
    ).fetchall()

    outlet_rows = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT outlet, COUNT(*) AS cnt
        FROM dedup
        WHERE {where_sql} AND regexp_matches(title_norm || ' ' || body_norm, '{combined_pat}')
        GROUP BY outlet
        ORDER BY cnt DESC
        """
    ).fetchall()

    pre_rate = pre_2021 / 7.62
    post_rate = post_2021 / 5.38
    shift_pct = round(100.0 * (post_rate - pre_rate) / max(pre_rate, 0.1), 1) if pre_2021 else (100.0 if post_2021 else 0.0)

    return {
        "dictionary_name": name,
        "terms": clean_terms,
        "total_matches": total_matched,
        "pre_2021": pre_2021,
        "post_2021": post_2021,
        "era_rate_shift_pct": shift_pct,
        "term_breakdown": term_counts,
        "by_outlet": [
            {
                "outlet": r[0],
                "label_en": OUTLET_LABELS.get(r[0], (r[0], r[0]))[0],
                "label_fa": OUTLET_LABELS.get(r[0], (r[0], r[0]))[1],
                "articles": int(r[1]),
            }
            for r in outlet_rows
        ],
        "timeline_chart": {
            "type": "line",
            "title": f"Custom Dictionary «{name}» Coverage Timeline ({start_year}–{end_year})",
            "labels": [str(r[0]) for r in yearly_rows],
            "datasets": [
                {
                    "label": name,
                    "data": [int(r[1]) for r in yearly_rows],
                    "borderColor": ANARAM_PALETTE["rosewood"],
                    "backgroundColor": "rgba(180,106,114,0.16)",
                }
            ],
        },
    }


# ==================== CUSTOM COHORT COMPARISON ====================

def _fetch_cohort_rows(cohort: Dict[str, Any], data_dir: Path) -> List[Dict[str, Any]]:
    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    n_dir = nlp_dir(data_dir)
    framing_path = n_dir / "article_framing.parquet"
    topics_path = n_dir / "article_topics.parquet"
    mentions_path = n_dir / "entity_mentions.parquet"

    joins = []
    select_extra = ["'diplomacy_governance' AS framing", "'neutral_wire' AS tone", "-1 AS topic_id"]
    if framing_path.exists():
        joins.append(f"LEFT JOIN read_parquet('{framing_path}') f ON d.article_id = f.article_id")
        select_extra[0] = "COALESCE(f.framing, 'diplomacy_governance') AS framing"
        select_extra[1] = "COALESCE(f.tone, 'neutral_wire') AS tone"
    if topics_path.exists():
        joins.append(f"LEFT JOIN read_parquet('{topics_path}') t ON d.article_id = t.article_id")
        select_extra[2] = "COALESCE(t.topic_id, -1) AS topic_id"

    start_y = int(cohort.get("start_year") or 2014)
    end_y = int(cohort.get("end_year") or 2026)
    where_parts = [f"d.year BETWEEN {start_y} AND {end_y}"]

    if cohort.get("outlet"):
        safe_o = str(cohort["outlet"]).replace("'", "''")
        where_parts.append(f"d.outlet = '{safe_o}'")
    if cohort.get("province"):
        pe = PROVINCE_LOOKUP.get(str(cohort["province"]).strip().lower()) or PROVINCE_LOOKUP.get(str(cohort["province"]).strip())
        if pe:
            where_parts.append(f"regexp_matches(d.title_norm || ' ' || d.body_norm, '{pe[2].replace(chr(39), chr(39)*2)}')")
    if cohort.get("keyword"):
        kw = normalize_dari(str(cohort["keyword"])).strip()
        if kw:
            where_parts.append(sql_term_match(kw, "d.title_norm", "d.body_norm"))
    if cohort.get("framing") and framing_path.exists():
        where_parts.append(f"f.framing = '{str(cohort['framing']).replace(chr(39), chr(39)*2)}'")
    if cohort.get("tone") and framing_path.exists():
        where_parts.append(f"f.tone = '{str(cohort['tone']).replace(chr(39), chr(39)*2)}'")
    if cohort.get("topic_id") is not None and str(cohort.get("topic_id")) != "" and topics_path.exists():
        where_parts.append(f"t.topic_id = {int(cohort['topic_id'])}")
    if cohort.get("entity") and mentions_path.exists():
        ent = normalize_dari(str(cohort["entity"])).strip().replace("'", "''")
        where_parts.append(
            f"d.article_id IN (SELECT DISTINCT article_id FROM read_parquet('{mentions_path}') WHERE entity = '{ent}' OR lower(entity_en) = lower('{ent}'))"
        )

    sql = f"""
        WITH dedup AS ({cte})
        SELECT d.article_id, d.outlet, d.year, d.title_norm, substr(d.body_norm, 1, 1000) AS body_head,
               {', '.join(select_extra)}
        FROM dedup d
        {' '.join(joins)}
        WHERE {' AND '.join(where_parts)}
    """
    rows = con.execute(sql).fetchall()
    return [
        {
            "article_id": r[0],
            "outlet": r[1],
            "year": int(r[2]),
            "title_norm": r[3] or "",
            "body_head": r[4] or "",
            "framing": r[5],
            "tone": r[6],
            "topic_id": int(r[7]),
        }
        for r in rows
    ]


def compare_custom_cohorts(
    cohort_a: Dict[str, Any],
    cohort_b: Dict[str, Any],
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Compare any two user-defined media cohorts across volume, framing, tone, and distinctive keywords."""
    rows_a = _fetch_cohort_rows(cohort_a, data_dir)
    rows_b = _fetch_cohort_rows(cohort_b, data_dir)

    label_a = str(cohort_a.get("label") or "Cohort A").strip()
    label_b = str(cohort_b.get("label") or "Cohort B").strip()

    framing_keys = list(FRAMING_META.keys())
    tone_keys = list(TONE_META.keys())

    def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(rows))
        fc = Counter(r["framing"] for r in rows)
        tc = Counter(r["tone"] for r in rows)
        oc = Counter(r["outlet"] for r in rows)
        return {
            "articles": len(rows),
            "framing_pct": {k: round(100.0 * fc.get(k, 0) / n, 1) for k in framing_keys},
            "tone_pct": {k: round(100.0 * tc.get(k, 0) / n, 1) for k in tone_keys},
            "top_outlets": [
                {"outlet": o, "label_en": OUTLET_LABELS.get(o, (o, o))[0], "articles": c}
                for o, c in oc.most_common(4)
            ],
        }

    sum_a = _summarize(rows_a)
    sum_b = _summarize(rows_b)

    # Distinctive TF-IDF keywords separating Cohort A vs Cohort B
    distinct_a: List[Dict[str, Any]] = []
    distinct_b: List[Dict[str, Any]] = []
    if rows_a and rows_b:
        doc_a = " ".join(
            " ".join(tokenize_persian_clean(f"{r['title_norm']} {r['body_head']}", min_len=3)[:80])
            for r in rows_a[:1200]
        )
        doc_b = " ".join(
            " ".join(tokenize_persian_clean(f"{r['title_norm']} {r['body_head']}", min_len=3)[:80])
            for r in rows_b[:1200]
        )
        if doc_a.strip() and doc_b.strip():
            vec = TfidfVectorizer(
                token_pattern=r"[\u0600-\u06ff\u200c]{3,}",
                stop_words=list(PERSIAN_STOPWORDS),
                sublinear_tf=True,
                max_features=6000,
            )
            M = vec.fit_transform([doc_a, doc_b]).toarray()
            vocab = vec.get_feature_names_out()
            diff = M[0] - M[1]
            top_a = np.argsort(diff)[::-1][:12]
            top_b = np.argsort(diff)[:12]
            distinct_a = [{"term": str(vocab[i]), "delta": round(float(diff[i]), 4)} for i in top_a if diff[i] > 0]
            distinct_b = [{"term": str(vocab[i]), "delta": round(float(-diff[i]), 4)} for i in top_b if diff[i] < 0]

    return {
        "cohort_a": {"label": label_a, "filters": cohort_a, **sum_a, "distinctive_keywords": distinct_a},
        "cohort_b": {"label": label_b, "filters": cohort_b, **sum_b, "distinctive_keywords": distinct_b},
        "chart_framing_compare": {
            "type": "bar",
            "title": f"Framing Comparison: {label_a} vs. {label_b} (%)",
            "labels": [FRAMING_META[k]["fa"] for k in framing_keys],
            "datasets": [
                {
                    "label": label_a,
                    "data": [sum_a["framing_pct"][k] for k in framing_keys],
                    "backgroundColor": "#2D3A47",
                },
                {
                    "label": label_b,
                    "data": [sum_b["framing_pct"][k] for k in framing_keys],
                    "backgroundColor": "#B46A72",
                },
            ],
        },
        "chart_tone_compare": {
            "type": "bar",
            "title": f"Tone & Stance Comparison: {label_a} vs. {label_b} (%)",
            "labels": [TONE_META[k]["fa"] for k in tone_keys],
            "datasets": [
                {
                    "label": label_a,
                    "data": [sum_a["tone_pct"][k] for k in tone_keys],
                    "backgroundColor": "#A8B58A",
                },
                {
                    "label": label_b,
                    "data": [sum_b["tone_pct"][k] for k in tone_keys],
                    "backgroundColor": "#B46A72",
                },
            ],
        },
    }
