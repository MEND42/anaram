from __future__ import annotations

import json
import logging
from pathlib import Path
import random
from typing import Any, Dict, List

from anaram.analytics import AFGHAN_PROVINCES, OUTLET_LABELS
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_ner import CANONICAL_ORGS, CANONICAL_PERSONS

logger = logging.getLogger(__name__)

TOOL_ROUTER_SYSTEM_PROMPT = (
    "You are the Anaram (آنارام) query router for a 22,408-article Afghan Persian media archive (2014–2026). "
    "Convert the user's question into ONE valid JSON object: {\"tool\": \"...\", \"arguments\": {...}}. "
    "Available tools: timeline(term/terms, outlet, province, start_year, end_year), "
    "compare(a, b, by=outlet|era|province|term, term), "
    "top(what=provinces|entities|topics|terms|events, term, entity, outlet, limit), "
    "find_articles(query, outlet, province), "
    "summarize(scope=province|period|event, province, start_year, end_year, outlet), "
    "explain_spike(term, period, outlet, province), "
    "lexicon(outlet). "
    "Always translate English subject terms to authentic Afghan Persian (e.g. drought->خشکسالی, university->پوهنتون, girls' education->تحصیل دختران). "
    "Output ONLY valid JSON with no prose."
)

_TOPICS_BI = [
    ("drought", "خشکسالی"),
    ("girls' education", "تحصیل دختران"),
    ("universities", "پوهنتون"),
    ("schools", "مکاتب"),
    ("women's rights", "حقوق زنان"),
    ("economy", "اقتصاد"),
    ("poverty", "فقر"),
    ("refugees", "مهاجرین"),
    ("peace talks", "صلح"),
    ("elections", "انتخابات"),
    ("earthquakes", "زلزله"),
    ("floods", "سیلاب"),
    ("humanitarian aid", "بشردوستانه"),
    ("public health", "صحت"),
    ("central bank", "بانک"),
    ("Afghani currency", "افغانی"),
    ("journalists", "خبرنگاران"),
    ("press freedom", "آزادی بیان"),
    ("explosions", "انفجار"),
    ("agriculture", "زراعت"),
    ("water", "آب"),
    ("mining", "معادن"),
]


def _make_record(question: str, tool: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    clean_args = {k: v for k, v in arguments.items() if v is not None}
    return {
        "messages": [
            {"role": "system", "content": TOOL_ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": json.dumps({"tool": tool, "arguments": clean_args}, ensure_ascii=False)},
        ],
        "meta": {"task": "tool_call_routing", "tool": tool},
    }


def build_tool_call_sft_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    target_examples: int = 2400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate thousands of diverse Afghan Persian & English question -> JSON tool call SFT examples.

    Designed for a fast Round-2 LoRA pass on Anaram-4B so the compact model reliably outputs
    schema-valid tool calls for DuckDB analytics without hallucinating numbers.
    """
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    outlets = list(OUTLET_LABELS.items())
    provinces = [(en, fa) for en, fa, _ in AFGHAN_PROVINCES]
    actors = [(fa, en) for fa, en, _ in (CANONICAL_PERSONS[:18] + CANONICAL_ORGS[:16])]
    years = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    # 1. timeline() examples (single-term, outlet-filtered, province-filtered, multi-term)
    for en_t, fa_t in _TOPICS_BI:
        records.append(_make_record(f"How did coverage of {en_t} change from 2014 to 2026?", "timeline", {"term": fa_t, "start_year": 2014, "end_year": 2026}))
        records.append(_make_record(f"روند سهم پوشش «{fa_t}» از ۲۰۱۴ تا ۲۰۲۶ چگونه بوده است؟", "timeline", {"term": fa_t, "start_year": 2014, "end_year": 2026}))
        records.append(_make_record(f"Show me the yearly trend for {en_t}.", "timeline", {"term": fa_t}))
        records.append(_make_record(f"نمودار تغییرات سالانه گزارش‌های {fa_t} را نشان بده.", "timeline", {"term": fa_t}))

    for _ in range(280):
        en_t, fa_t = rng.choice(_TOPICS_BI)
        o_key, (o_en, o_fa) = rng.choice(outlets)
        p_en, p_fa = rng.choice(provinces)
        mode = rng.choice(["outlet_en", "outlet_fa", "prov_en", "prov_fa", "multi_en", "multi_fa"])
        if mode == "outlet_en":
            records.append(_make_record(f"Timeline of {en_t} coverage in {o_en}", "timeline", {"term": fa_t, "outlet": o_key}))
        elif mode == "outlet_fa":
            records.append(_make_record(f"روند پوشش {fa_t} در رسانه {o_fa} چطور تغییر کرده است؟", "timeline", {"term": fa_t, "outlet": o_key}))
        elif mode == "prov_en":
            records.append(_make_record(f"How has coverage of {en_t} in {p_en} shifted over time?", "timeline", {"term": fa_t, "province": p_en}))
        elif mode == "prov_fa":
            records.append(_make_record(f"روند گزارش‌های {fa_t} در ولایت {p_fa} را نشان بده", "timeline", {"term": fa_t, "province": p_en}))
        elif mode == "multi_en":
            en2, fa2 = rng.choice(_TOPICS_BI)
            if fa2 != fa_t:
                records.append(_make_record(f"Track {en_t} and {en2} over time from 2014 to 2026", "timeline", {"terms": [fa_t, fa2]}))
        else:
            _, fa2 = rng.choice(_TOPICS_BI)
            if fa2 != fa_t:
                records.append(_make_record(f"روند پوشش «{fa_t}» و «{fa2}» را با هم مقایسه کن", "timeline", {"terms": [fa_t, fa2]}))

    # 2. compare() examples (outlet vs outlet, era vs era, province vs province, multi-term across outlets)
    for _ in range(420):
        mode = rng.choice(["outlet_en", "outlet_fa", "era_en", "era_fa", "prov_en", "prov_fa", "terms_en"])
        en_t, fa_t = rng.choice(_TOPICS_BI)
        if mode in {"outlet_en", "outlet_fa"}:
            (oa, (oa_en, oa_fa)), (ob, (ob_en, ob_fa)) = rng.sample(outlets, 2)
            if mode == "outlet_en":
                records.append(_make_record(f"How did {oa_en} and {ob_en} cover {en_t} differently?", "compare", {"by": "outlet", "a": oa, "b": ob, "term": fa_t}))
            else:
                records.append(_make_record(f"تفاوت پوشش {oa_fa} و {ob_fa} درباره {fa_t} چیست؟", "compare", {"by": "outlet", "a": oa, "b": ob, "term": fa_t}))
        elif mode in {"era_en", "era_fa"}:
            if mode == "era_en":
                records.append(_make_record(f"Compare coverage of {en_t} before and after August 2021.", "compare", {"by": "era", "term": fa_t}))
            else:
                records.append(_make_record(f"پوشش {fa_t} را پیش و پس از اگست ۲۰۲۱ مقایسه کن.", "compare", {"by": "era", "term": fa_t}))
        elif mode in {"prov_en", "prov_fa"}:
            (pa_en, pa_fa), (pb_en, pb_fa) = rng.sample(provinces, 2)
            if mode == "prov_en":
                records.append(_make_record(f"Compare {pa_en} and {pb_en} media coverage of {en_t}", "compare", {"by": "province", "a": pa_en, "b": pb_en, "term": fa_t}))
            else:
                records.append(_make_record(f"مقایسه پوشش رسانه‌ای ولایت {pa_fa} و ولایت {pb_fa} درباره {fa_t}", "compare", {"by": "province", "a": pa_en, "b": pb_en, "term": fa_t}))
        else:
            t_sample = rng.sample(_TOPICS_BI, 3)
            records.append(_make_record(
                f"Compare {', '.join(x[0] for x in t_sample)} across all 7 outlets",
                "compare",
                {"by": "term", "terms": [x[1] for x in t_sample]},
            ))

    # 3. top() examples (provinces, entities/co-occurrence, topics, terms, events)
    for _ in range(420):
        mode = rng.choice(["prov_en", "prov_fa", "ent_en", "ent_fa", "topics_en", "topics_fa", "terms_en", "terms_fa", "events"])
        en_t, fa_t = rng.choice(_TOPICS_BI)
        a_fa, a_en = rng.choice(actors)
        if mode == "prov_en":
            records.append(_make_record(f"Which provinces got more coverage of {en_t}?", "top", {"what": "provinces", "term": fa_t, "limit": 10}))
        elif mode == "prov_fa":
            records.append(_make_record(f"کدام ولایت‌ها بیشترین سهم پوشش {fa_t} را داشته‌اند؟", "top", {"what": "provinces", "term": fa_t, "limit": 10}))
        elif mode == "ent_en":
            records.append(_make_record(f"Who is mentioned most with {a_en} and how has that changed since 2021?", "top", {"what": "entities", "entity": a_fa, "limit": 10}))
        elif mode == "ent_fa":
            records.append(_make_record(f"«{a_fa}» بیشتر با کدام شخصیت‌ها و نهادها هم‌رخدادی داشته است؟", "top", {"what": "entities", "entity": a_fa, "limit": 10}))
        elif mode == "topics_en":
            records.append(_make_record("What are the top learned topics across all archived articles?", "top", {"what": "topics", "limit": 8}))
        elif mode == "topics_fa":
            records.append(_make_record("موضوعات برتر کشف‌شده در کل آرشیف رسانه‌های فارسی افغانستان کدام‌اند؟", "top", {"what": "topics", "limit": 8}))
        elif mode == "terms_en":
            records.append(_make_record("Which words rose or fell most after August 2021?", "top", {"what": "terms", "limit": 10}))
        elif mode == "terms_fa":
            records.append(_make_record("کدام واژگان پس از اگست ۲۰۲۱ بیشترین افزایش یا کاهش را داشته‌اند؟", "top", {"what": "terms", "limit": 10}))
        else:
            records.append(_make_record("Which major cross-outlet events had the widest coverage?", "top", {"what": "events", "limit": 6}))

    # 4. explain_spike() examples
    for _ in range(360):
        en_t, fa_t = rng.choice(_TOPICS_BI)
        yr = rng.choice(years)
        if rng.random() < 0.5:
            records.append(_make_record(f"Why did coverage of {en_t} spike in {yr}?", "explain_spike", {"term": fa_t, "period": str(yr)}))
        else:
            records.append(_make_record(f"چرا پوشش {fa_t} در سال {yr} جهش داشت و کدام گزارش‌ها محرک آن بودند؟", "explain_spike", {"term": fa_t, "period": str(yr)}))

    # 5. summarize() examples (provinces & periods)
    for p_en, p_fa in provinces:
        records.append(_make_record(f"Policy brief on {p_en} coverage from 2014 to 2026", "summarize", {"scope": "province", "province": p_en, "start_year": 2014, "end_year": 2026}))
        records.append(_make_record(f"خلاصه تحلیلی پوشش رسانه‌ای ولایت {p_fa} را تهیه کن", "summarize", {"scope": "province", "province": p_en}))
    for _ in range(180):
        p_en, p_fa = rng.choice(provinces)
        sy = rng.choice([2014, 2018, 2021, 2022])
        records.append(_make_record(f"Summarize media coverage in {p_en} from {sy} to 2026", "summarize", {"scope": "province", "province": p_en, "start_year": sy, "end_year": 2026}))
        records.append(_make_record(f"یک جمع‌بندی از تحولات رسانه‌ای افغانستان از {sy} تا ۲۰۲۶ بده", "summarize", {"scope": "period", "start_year": sy, "end_year": 2026}))

    # 6. lexicon() examples
    for o_key, (o_en, o_fa) in outlets:
        records.append(_make_record(f"Analyze Afghan Persian vocabulary and Pashto loanwords in {o_en}", "lexicon", {"outlet": o_key}))
        records.append(_make_record(f"اصالت واژگانی فارسی افغانستان در رسانه {o_fa} چگونه است؟", "lexicon", {"outlet": o_key}))
    for _ in range(40):
        records.append(_make_record("Compare Afghan Persian vs Iranian Persian vocabulary across all 7 outlets", "lexicon", {}))

    # 7. find_articles() narrative RAG examples (teaches the 4B model when NOT to force an analytics chart!)
    rag_prompts = [
        ("What happened during the closure of Kabul University to female students?", "بسته شدن پوهنتون کابل به روی دختران"),
        ("گزارش‌های رسانه‌ها درباره وضعیت بانکنوت‌های افغانی و د افغانستان بانک چه می‌گویند؟", "بانکنوت‌های افغانی د افغانستان بانک"),
        ("Find earlier coverage of the Kamal Khan Dam inauguration.", "افتتاح بند کمال خان"),
        ("Find reports quoting Ahmad Massoud about Panjshir.", "احمد مسعود پنجشیر"),
        ("رسانه‌ها درباره تاثیرات زلزله هرات بر بی‌جاشدگان چه گزارش داده‌اند؟", "زلزله هرات بی‌جاشدگان"),
        ("What did UNAMA report about journalists detained in Afghanistan?", "گزارش یوناما درباره بازداشت خبرنگاران"),
        ("گزارش‌های مربوط به سرک حلقوی هرات و تجارت مرزی را پیدا کن", "سرک حلقوی هرات تجارت"),
        ("Find investigative reporting on poppy cultivation bans and farmers.", "ممنوعیت کشت کوکنار دهاقین"),
    ]
    for _ in range(360):
        q_txt, q_norm = rng.choice(rag_prompts)
        p_en, p_fa = rng.choice(provinces)
        if rng.random() < 0.45:
            records.append(_make_record(q_txt, "find_articles", {"query": q_norm}))
        else:
            en_t, fa_t = rng.choice(_TOPICS_BI)
            records.append(_make_record(f"Find archived reports about {en_t} in {p_en}", "find_articles", {"query": f"{fa_t} {p_fa}", "province": p_en}))

    rng.shuffle(records)
    records = records[:target_examples]

    out_dir = data_dir / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "anaram_tool_calls_sft.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tool_dist: Dict[str, int] = {}
    for rec in records:
        t = rec["meta"]["tool"]
        tool_dist[t] = tool_dist.get(t, 0) + 1

    summary = {
        "output_path": str(out_path),
        "total_examples": len(records),
        "tool_distribution": tool_dist,
    }
    logger.info("Generated %d tool-call SFT examples at %s", len(records), out_path)
    return summary
