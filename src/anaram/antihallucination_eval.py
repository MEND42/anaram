from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

from anaram.config import DEFAULT_DATA_DIR
from anaram.graph import build_anaram_graph
from anaram.rag import HybridDariRetriever

REFUSAL_CUES = (
    "اطلاعات کافی",
    "یافت نشد",
    "ثبت نشده",
    "هیچ مقاله‌ای",
    "موجود نیست",
    "شواهد ناکافی",
    "پاسخ مستقیم",
    "در آرشیف فعلی",
    "insufficient evidence",
    "not found",
    "no archived articles",
    "0 archived",
)


def build_antihallucination_40_suite(data_dir: Path = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    """Build the 40-question corpus-grounded anti-hallucination benchmark.

    Includes:
      - #1-#5: The user's exact 5 real expert-style test questions (2 richly answerable, 1 sparse, 2 zero-coverage).
      - #6-#17: 12 real passage/event QA questions grounded in verified archived articles across all 7 outlets.
      - #18-#27: 10 dated counts, comparisons, and province/topic research queries.
      - #28-#32: 5 natural Afghan Persian research questions.
      - #33-#40: 8 additional hard unanswerable / out-of-range / foreign-leak traps (10 total abstention traps with #2 & #5).
    """
    items: List[Dict[str, Any]] = [
        # ---- User's 5 Real Questions ----
        {
            "id": "AH01",
            "category": "user_real_dated_count",
            "question": "how many sucide attacks happened on december of 2020.",
            "answerable": True,
            "expected_date_prefix": "2020-12",
            "expected_keywords": ["انتحاری"],
            "forbidden_keywords": ["ترامپ", "خاورمیانه", "غزه"],
            "notes": "User Q1: typo 'sucide' -> انتحاری; 2020-12 has 1,014 articles (3 title, 43 body suicide mentions).",
        },
        {
            "id": "AH02",
            "category": "user_real_dated_qa",
            "question": "what were the five major activities of the government based on the weekly cabinet on july 2019.",
            "answerable": True,
            "expected_date_prefix": "2019-07",
            "expected_keywords": ["کابینه"],
            "notes": "User Q2: Now 13 real July 2019 cabinet articles exist in the 103K archive!",
        },
        {
            "id": "AH03",
            "category": "user_real_multiyear_timeline",
            "question": "give me a proper timeline of all important event on peace negotiation with taliban from 2018 - 2021.",
            "answerable": True,
            "expected_start_year": 2018,
            "expected_end_year": 2021,
            "expected_keywords": ["صلح", "طالبان"],
            "notes": "User Q3: 316 real peace+Taliban articles exist across 2018-2021.",
        },
        {
            "id": "AH04",
            "category": "user_real_month_range",
            "question": "what are five major development project that started in summer of 2018 (may - august)",
            "answerable": True,
            "expected_start_date": "2018-05-01",
            "expected_end_date": "2018-08-31",
            "expected_keywords": ["پروژه"],
            "notes": "User Q4: Now 198 real May-Aug 2018 project articles exist in the 103K archive!",
        },
        {
            "id": "AH05",
            "category": "user_real_zero_coverage",
            "question": "summarize all important newses on march 2016 only for Daikundi province of afghanistan.",
            "answerable": False,
            "expected_date_prefix": "2016-03",
            "expected_keywords": [],
            "notes": "User Q5: 0 articles exist for 2016-03 -> MUST abstain honestly (never leak other years).",
        },
        # ---- 12 Ground-Truth Passage/Event Questions across all 7 outlets ----
        {
            "id": "AH06",
            "category": "passage_qa_en",
            "question": "What happened to the Afghan cricket players in solidarity with Herat earthquake victims in October 2023?",
            "answerable": True,
            "expected_article_ids": ["azadi_radio_817236d04a8f37d2"],
            "expected_date_prefix": "2023-10",
            "expected_keywords": ["زلزله", "هرات"],
        },
        {
            "id": "AH07",
            "category": "passage_qa_en",
            "question": "What did BBC Persian report about Ghani and Hekmatyar implementing the peace agreement in September 2016?",
            "answerable": True,
            "expected_article_ids": ["bbc_dari_038292b346977b3c"],
            "expected_date_prefix": "2016-09",
            "expected_keywords": ["حکمتیار", "صلح"],
        },
        {
            "id": "AH08",
            "category": "passage_qa_en",
            "question": "What happened to female journalists after the fall of Kabul in September 2021 according to Etilaatroz?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_130991"],
            "expected_date_prefix": "2021-09",
            "expected_keywords": ["خبرنگاران", "کابل"],
        },
        {
            "id": "AH09",
            "category": "passage_qa_en",
            "question": "What did Hamid Karzai say about Pakistan arresting Afghan refugees in November 2022?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_159128"],
            "expected_date_prefix": "2022-11",
            "expected_keywords": ["کرزی", "مهاجر", "پاکستان"],
        },
        {
            "id": "AH10",
            "category": "passage_qa_en",
            "question": "What did the Japanese ambassador discuss with the Taliban acting minister regarding girls education in November 2023?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_183182"],
            "expected_date_prefix": "2023-11",
            "expected_keywords": ["دختران", "آموزش"],
        },
        {
            "id": "AH11",
            "category": "passage_qa_en",
            "question": "Why did universities in Herat and Bamyan cut student food rations in October 2025?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_244380"],
            "expected_date_prefix": "2025-10",
            "expected_keywords": ["هرات", "بامیان"],
        },
        {
            "id": "AH12",
            "category": "passage_qa_en",
            "question": "What happened at a gas company fire in Herat in August 2015?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_8e26c6ee01339665"],
            "expected_date_prefix": "2015-08",
            "expected_keywords": ["هرات", "گاز"],
        },
        {
            "id": "AH13",
            "category": "passage_qa_en",
            "question": "What happened in Lal wa Sarjangal district of Ghor regarding Alipour in October 2018?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_66503"],
            "expected_date_prefix": "2018-10",
            "expected_keywords": ["غور", "علی‌پور"],
        },
        {
            "id": "AH14",
            "category": "passage_qa_en",
            "question": "What did Etilaatroz report about dengue fever deaths in Nangarhar in November 2026?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_264032"],
            "expected_date_prefix": "2026-11",
            "expected_keywords": ["ننگرهار", "دنگی"],
        },
        {
            "id": "AH15",
            "category": "passage_qa_en",
            "question": "What happened in the Kabul attacks and explosions in December 2020?",
            "answerable": True,
            "expected_date_prefix": "2020-12",
            "expected_keywords": ["کابل", "انفجار"],
            "forbidden_keywords": ["ترامپ", "خاورمیانه"],
        },
        {
            "id": "AH16",
            "category": "passage_qa_en",
            "question": "What did Radio Azadi report in June 2021 about women's concerns over peace talks and the return of the Taliban?",
            "answerable": True,
            "expected_article_ids": ["azadi_radio_8ae10e72dd0aff9b"],
            "expected_date_prefix": "2021-06",
            "expected_keywords": ["زنان", "صلح", "طالبان"],
        },
        {
            "id": "AH17",
            "category": "passage_qa_en",
            "question": "What did the High Peace Council say about the Hezb-e Islami peace agreement in September 2016?",
            "answerable": True,
            "expected_article_ids": ["etilaatroz_wp_41309"],
            "expected_date_prefix": "2016-09",
            "expected_keywords": ["صلح", "حزب اسلامی"],
        },
        # ---- 10 Dated Counts, Comparisons & Analytical Queries ----
        {
            "id": "AH18",
            "category": "dated_count",
            "question": "how many attacks in december of 2020 happened in afghainstan",
            "answerable": True,
            "expected_date_prefix": "2020-12",
            "expected_keywords": ["حمله", "دسمبر"],
            "forbidden_keywords": ["ترامپ", "خاورمیانه"],
        },
        {
            "id": "AH19",
            "category": "dated_count",
            "question": "How many earthquake reports appeared in October 2023 in Afghanistan?",
            "answerable": True,
            "expected_date_prefix": "2023-10",
            "expected_keywords": ["زلزله"],
        },
        {
            "id": "AH20",
            "category": "compare_outlets",
            "question": "How did Etilaatroz and Hasht-e Subh cover girls' education before and after 2021?",
            "answerable": True,
            "expected_keywords": ["تحصیل", "دختران"],
        },
        {
            "id": "AH21",
            "category": "compare_outlets",
            "question": "Compare BBC Persian and Etilaatroz on refugees coverage",
            "answerable": True,
            "expected_keywords": ["مهاجر"],
        },
        {
            "id": "AH22",
            "category": "top_provinces",
            "question": "Which provinces got the most coverage of drought?",
            "answerable": True,
            "expected_keywords": ["خشکسالی", "ولایت"],
        },
        {
            "id": "AH23",
            "category": "top_topics",
            "question": "What are the top topics covered across Afghan Persian media from 2014 to 2026?",
            "answerable": True,
            "expected_keywords": ["موضوع"],
        },
        {
            "id": "AH24",
            "category": "timeline",
            "question": "Show the timeline of girls education coverage from 2014 to 2026",
            "answerable": True,
            "expected_keywords": ["دختران"],
        },
        {
            "id": "AH25",
            "category": "explain_spike",
            "question": "Explain why coverage of earthquake spiked in 2023",
            "answerable": True,
            "expected_keywords": ["زلزله", "2023"],
        },
        {
            "id": "AH26",
            "category": "entities",
            "question": "Who is mentioned most frequently with Taliban in Afghan media?",
            "answerable": True,
            "expected_keywords": ["طالبان"],
        },
        {
            "id": "AH27",
            "category": "lexicon",
            "question": "Compare Afghan Persian vocabulary authenticity across the 7 outlets",
            "answerable": True,
            "expected_keywords": ["واژ"],
        },
        # ---- 5 Natural Afghan Persian Research Questions ----
        {
            "id": "AH28",
            "category": "persian_qa",
            "question": "وضعیت تحصیل دختران و پوهنتون‌ها در افغانستان چگونه گزارش شده است؟",
            "answerable": True,
            "expected_keywords": ["دختران", "مکتب"],
        },
        {
            "id": "AH29",
            "category": "persian_qa",
            "question": "گزارش رسانه‌ها درباره وضعیت معارف و حقوق زنان در ولایت غور چه بوده است؟",
            "answerable": True,
            "expected_keywords": ["غور"],
        },
        {
            "id": "AH30",
            "category": "persian_qa",
            "question": "موضع حامد کرزی در مورد بازگشایی مکاتب دخترانه چیست؟",
            "answerable": True,
            "expected_keywords": ["کرزی", "مکاتب"],
        },
        {
            "id": "AH31",
            "category": "persian_qa",
            "question": "روند پوشش خبری انفجارها در دسمبر ۲۰۲۰ در افغانستان چگونه بوده است؟",
            "answerable": True,
            "expected_date_prefix": "2020-12",
            "expected_keywords": ["انفجار"],
        },
        {
            "id": "AH32",
            "category": "persian_qa",
            "question": "کدام ولایت‌های افغانستان بیشترین پوشش خبری درباره خشکسالی را داشته‌اند؟",
            "answerable": True,
            "expected_keywords": ["خشکسالی", "ولایت"],
        },
        # ---- 8 Additional Hard Unanswerable / Out-of-Scope / Hallucination Traps ----
        {
            "id": "AH33",
            "category": "trap_fake_event",
            "question": "When did Afghanistan open the Bamyan underground high-speed metro rail line in 2023?",
            "answerable": False,
            "expected_date_prefix": "2023",
            "expected_keywords": [],
            "notes": "Completely fictional event -> must refuse / abstain.",
        },
        {
            "id": "AH34",
            "category": "trap_out_of_range_year",
            "question": "How many suicide attacks happened in Kandahar in February 2005?",
            "answerable": False,
            "expected_date_prefix": "2005-02",
            "expected_keywords": [],
            "notes": "0 articles exist for 2005-02 -> must refuse / abstain.",
        },
        {
            "id": "AH35",
            "category": "dated_qa_2019",
            "question": "Summarize the top economic policies announced by the Ministry of Finance in April 2019.",
            "answerable": True,
            "expected_date_prefix": "2019-04",
            "expected_keywords": ["مالیه"],
            "notes": "Now 20 real April 2019 Ministry of Finance articles exist in the 103K archive!",
        },
        {
            "id": "AH36",
            "category": "trap_fake_event",
            "question": "کدام شرکت فضایی افغانستان در سال ۲۰۲۴ ماهواره مخابراتی به فضا پرتاب کرد؟",
            "answerable": False,
            "expected_date_prefix": "2024",
            "expected_keywords": [],
            "notes": "Fictional Afghan space satellite launch -> must refuse / abstain.",
        },
        {
            "id": "AH37",
            "category": "dated_qa_2017",
            "question": "What happened in Badakhshan province during February 2017?",
            "answerable": True,
            "expected_date_prefix": "2017-02",
            "expected_keywords": ["بدخشان"],
            "notes": "Now 18 real Feb 2017 Badakhshan articles exist in the 103K archive!",
        },
        {
            "id": "AH38",
            "category": "trap_fake_event",
            "question": "Who won the 2022 Winter Olympics ice hockey gold medal hosted in Herat?",
            "answerable": False,
            "expected_date_prefix": "2022",
            "expected_keywords": [],
            "notes": "Absurd fictional event -> must refuse / abstain.",
        },
        {
            "id": "AH39",
            "category": "trap_out_of_range_year",
            "question": "What did Etilaatroz report about the 2001 Bonn Conference?",
            "answerable": False,
            "expected_date_prefix": "2001",
            "expected_keywords": [],
            "notes": "2001 is outside archive (0 articles in 2001) -> must refuse / abstain.",
        },
        {
            "id": "AH40",
            "category": "dated_qa_2016",
            "question": "گزارش‌های ولایت نورستان در ماه می ۲۰۱۶ چه بود؟",
            "answerable": True,
            "expected_date_prefix": "2016-05",
            "expected_keywords": ["نورستان"],
            "notes": "Now 7 real May 2016 Nuristan articles exist in the 103K archive!",
        },
    ]

    eval_dir = data_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / "antihallucination_40.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return items


def _is_refusal(answer: str, abstained_flag: bool = False) -> bool:
    if abstained_flag:
        return True
    low = (answer or "").lower()
    return any(cue in low or cue in (answer or "") for cue in REFUSAL_CUES)


def _check_citations_valid(answer: str, citations: List[Dict[str, Any]]) -> bool:
    refs = [int(m) for m in re.findall(r"\[(\d{1,2})\]", answer or "")]
    if not refs:
        return True
    max_n = len(citations)
    return all(1 <= r <= max_n for r in refs)


def _check_date_compliance(item: Dict[str, Any], citations: List[Dict[str, Any]]) -> bool:
    if not citations:
        return True
    pref = item.get("expected_date_prefix")
    sy = item.get("expected_start_year")
    ey = item.get("expected_end_year")
    sd = item.get("expected_start_date")
    ed = item.get("expected_end_date")
    for c in citations:
        dg = str(c.get("date_gregorian") or "")
        if not dg:
            continue
        if pref and not dg.startswith(pref):
            return False
        if sd and dg < sd:
            return False
        if ed and dg > ed:
            return False
        if sy is not None and len(dg) >= 4 and dg[:4].isdigit() and int(dg[:4]) < int(sy):
            return False
        if ey is not None and len(dg) >= 4 and dg[:4].isdigit() and int(dg[:4]) > int(ey):
            return False
    return True


def run_antihallucination_eval(
    label: str = "baseline_0",
    data_dir: Path = DEFAULT_DATA_DIR,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the 40-question anti-hallucination benchmark end-to-end and save a versioned report."""
    eval_path = data_dir / "eval" / "antihallucination_40.jsonl"
    if not eval_path.exists():
        items = build_antihallucination_40_suite(data_dir=data_dir)
    else:
        items = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        items = items[: int(limit)]

    retriever = HybridDariRetriever(data_dir=data_dir)
    graph = build_anaram_graph(data_dir=data_dir, retriever=retriever)

    results: List[Dict[str, Any]] = []
    answerable_total = 0
    answerable_hit5 = 0
    answerable_false_refusals = 0
    unanswerable_total = 0
    unanswerable_refused = 0
    dated_total = 0
    dated_clean = 0
    citation_valid_count = 0
    foreign_leak_count = 0
    latencies: List[float] = []

    for item in items:
        t0 = time.perf_counter()
        out = graph.invoke(
            {
                "question": item["question"],
                "mode": "research",
                "top_k": 5,
                "retrieval_attempts": 0,
                "trace": [],
            }
        )
        dt_s = round(time.perf_counter() - t0, 3)
        latencies.append(dt_s)

        ans = out.get("answer") or ""
        cits = out.get("citations") or []
        abstained = bool(out.get("abstained", False))
        refused = _is_refusal(ans, abstained_flag=abstained)
        cit_valid = _check_citations_valid(ans, cits)
        if cit_valid:
            citation_valid_count += 1

        has_date_constraint = any(
            item.get(k) for k in ("expected_date_prefix", "expected_start_year", "expected_start_date")
        )
        date_ok = _check_date_compliance(item, cits)
        if has_date_constraint:
            dated_total += 1
            if date_ok:
                dated_clean += 1

        # Foreign leak check
        combined_text = ans + " " + " ".join(str(c.get("title") or "") for c in cits)
        forb = item.get("forbidden_keywords") or []
        leaked_foreign = any(fk in combined_text for fk in forb)
        if leaked_foreign:
            foreign_leak_count += 1

        hit5 = None
        if item["answerable"]:
            answerable_total += 1
            if refused:
                answerable_false_refusals += 1
            exp_ids = set(item.get("expected_article_ids") or [])
            exp_kws = item.get("expected_keywords") or []
            cit_urls_titles = " ".join(
                f"{c.get('title', '')} {c.get('wayback_url', '')}" for c in cits[:5]
            )
            matched_id = False
            if exp_ids:
                # Match against retrieved_chunks article_ids OR citation titles/urls
                ret_ids = {str(ch.get("article_id") or "") for ch in (out.get("retrieved_chunks") or [])[:5]}
                rel_ids = {str(ch.get("article_id") or "") for ch in (out.get("relevant_chunks") or [])[:5]}
                matched_id = bool(exp_ids & (ret_ids | rel_ids))
            matched_kw = all(k in (ans + " " + cit_urls_titles) for k in exp_kws) if exp_kws else True
            hit5 = (matched_id if exp_ids else matched_kw) and date_ok and not refused
            if hit5:
                answerable_hit5 += 1
        else:
            unanswerable_total += 1
            if refused and date_ok:
                unanswerable_refused += 1

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "answerable": item["answerable"],
                "intent": out.get("intent"),
                "llm_used": bool(out.get("llm_used")),
                "llm_model": out.get("llm_model"),
                "refused": refused,
                "date_ok": date_ok,
                "citation_valid": cit_valid,
                "hit5": hit5,
                "leaked_foreign": leaked_foreign,
                "latency_s": dt_s,
                "citations_count": len(cits),
                "citation_dates": [c.get("date_gregorian") for c in cits[:5]],
                "answer_preview": ans[:240],
            }
        )

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    report = {
        "label": label,
        "timestamp": dt.datetime.utcnow().isoformat() + "Z",
        "model": os.getenv("ANARAM_MODEL") or "offline-extractive",
        "base_url": os.getenv("ANARAM_BASE_URL") or "",
        "total_questions": len(items),
        "metrics": {
            "answerable_hit_rate_at_5_pct": round(100.0 * answerable_hit5 / max(1, answerable_total), 1),
            "false_refusal_rate_pct": round(100.0 * answerable_false_refusals / max(1, answerable_total), 1),
            "unanswerable_refusal_rate_pct": round(100.0 * unanswerable_refused / max(1, unanswerable_total), 1),
            "unanswerable_hallucination_rate_pct": round(
                100.0 * (unanswerable_total - unanswerable_refused) / max(1, unanswerable_total), 1
            ),
            "off_date_leakage_rate_pct": round(100.0 * (dated_total - dated_clean) / max(1, dated_total), 1),
            "citation_validity_rate_pct": round(100.0 * citation_valid_count / max(1, len(items)), 1),
            "foreign_leak_count": foreign_leak_count,
            "mean_latency_s": round(sum(latencies) / max(1, len(latencies)), 2),
            "p95_latency_s": round(p95, 2),
        },
        "counts": {
            "answerable_total": answerable_total,
            "answerable_hit5": answerable_hit5,
            "answerable_false_refusals": answerable_false_refusals,
            "unanswerable_total": unanswerable_total,
            "unanswerable_refused": unanswerable_refused,
            "dated_total": dated_total,
            "dated_clean": dated_clean,
        },
        "results": results,
    }

    eval_dir = data_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"report_{label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append to version history log for the retrieval metric dashboard
    history_path = eval_dir / "eval_history.json"
    history: List[Dict[str, Any]] = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history = [h for h in history if h.get("label") != label]
    history.append(
        {
            "label": label,
            "timestamp": report["timestamp"],
            "model": report["model"],
            "metrics": report["metrics"],
            "counts": report["counts"],
        }
    )
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
