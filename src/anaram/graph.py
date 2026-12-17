from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from anaram.analytics import (
    compute_keyword_timeline,
    compute_top_provinces,
    compute_top_topics,
)
from anaram.agent_tools import execute_agent_tool, plan_agent_tools
from anaram.agent_tools import _extract_subject_term
from anaram import second_check
from anaram.english import question_language, to_english
from anaram.answering import (
    GUARD_PRIVATE_FA,
    GUARD_PROPAGANDA_FA,
    NEUTRAL_HEADER_FA,
    PROMPT_ANSWER,
    PROMPT_CHANGE,
    PROMPT_DIGEST,
    PROMPT_NEUTRAL,
    check_answer,
    format_sources,
    guardrail,
)
from anaram.analytics import OUTLET_LABELS, corpus_short, corpus_total, get_corpus_profile, sample_disclaimer
from anaram.config import DEFAULT_DATA_DIR
from anaram.finetune_prep import AFGHAN_DARI_STYLE_SYSTEM_PROMPT
from anaram.lexicon import IRANIAN_TO_AFGHAN_DARI_MAP, IRANIAN_TO_AFGHAN_MAP
from anaram.nlp_topics import load_learned_topics
from anaram.normalize import gregorian_to_shamsi, normalize_dari
from anaram.query_parser import (
    asks_about_change,
    extract_outlet_filter,
    extract_province_filter,
    extract_temporal_filter,
    normalize_digits,
    is_broad_question,
    topic_of_change,
    translate_query_to_afghan_persian,
)
from anaram.rag import HybridDariRetriever, tokenize_dari

logger = logging.getLogger(__name__)

AFGHAN_QUERY_EXPANSIONS = {
    "دانشگاه": "پوهنتون",
    "پوهنتون": "دانشگاه",
    "استان": "ولایت",
    "ولایت": "استان",
    "قندهار": "کندهار",
    "کندهار": "قندهار",
    "قندوز": "کندز",
    "کندز": "قندوز",
    "انفجار": "حمله انتحاری بمب ماین",
    "صلح": "مذاکرات توافق آتش‌بس",
    "اقتصاد": "تجارت بازار افغانی بانک",
    "انتخابات": "کمیسیون انتخابات رای‌دهی نامزد",
}

_TOPIC_INTENT_RE = re.compile(
    r"(top\s*\d*\s*(topic|categor|theme)|main\s+topic|most\s+common\s+topic|موضوعات\s*(اصلی|برتر|مهم)|دسته‌بندی|پنج\s*موضوع|موضوع\s*برتر)",
    re.IGNORECASE,
)
_PROVINCE_INTENT_RE = re.compile(
    r"(top\s*\d*\s*province|most\s+covered\s+province|which\s+province|ولایت‌های\s*(پرخبر|اصلی|برتر)|کدام\s*ولایت)",
    re.IGNORECASE,
)
_TREND_INTENT_RE = re.compile(
    r"(trend|timeline|over\s+time|chart|graph|plot|how\s+many|count|تعداد|روند|نمودار|گراف|آمار|چقدر\s+گزارش)",
    re.IGNORECASE,
)
_QUOTED_KW_RE = re.compile(r"[«\"'“]([^»\"'”]{2,40})[»\"'”]")
_DARI_WORD_RE = re.compile(r"[\u0600-\u06ff\u200c]{3,}")
_STOPWORDS_DARI = {
    "روند", "آمار", "تعداد", "نمودار", "گراف", "گزارش", "گزارش‌ها", "مقالات", "رسانه‌ها",
    "رسانه‌های", "افغانستان", "چگونه", "چقدر", "بوده", "است", "در", "از", "تا", "بر",
    "اساس", "همه", "تمام", "درباره", "برای", "نشان", "بده", "بدهید", "سال", "سال‌های",
}


class AnaramState(TypedDict):
    question: str
    lang: str  # language of the answer: 'en' for an English question, otherwise 'fa'
    answer_en: str  # set when code, not a model, writes the English text
    mode: str
    intent: str
    trace: List[str]
    search_query: str
    outlet_filter: Optional[str]
    year_filter: Optional[int]
    province_filter: Optional[str]
    top_k: int
    retrieval_attempts: int
    analytics_result: Optional[Dict[str, Any]]
    tool_calls: List[Dict[str, Any]]
    charts: List[Dict[str, Any]]
    follow_ups: List[Dict[str, Any]]
    explore_filters: Dict[str, Any]
    methodology_note: str
    retrieved_chunks: List[Dict[str, Any]]
    relevant_chunks: List[Dict[str, Any]]
    nearby_chunks: List[Dict[str, Any]]
    verification_report: Optional[Dict[str, Any]]
    answer: str
    llm_used: bool
    llm_model: str
    abstained: bool
    abstain_reason: str
    scope_article_count: Optional[int]
    grounding_report: Dict[str, Any]
    citations: List[Dict[str, str]]
    dialect_warnings: List[str]
    dialect_passed: bool


THIN_DAY = 6  # fewer distinct stories than this, and the days around it are shown too
_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def _fa_day(iso: str, shamsi: bool = False, year: bool = True) -> str:
    """2017-11-02 -> «۲ نومبر ۲۰۱۷» or «۱۱ عقرب ۱۳۹۶»."""
    d = dt.date.fromisoformat(iso[:10])
    if shamsi:
        y, m, day = map(int, gregorian_to_shamsi(d).split("-"))
        name = ("حمل", "ثور", "جوزا", "سرطان", "اسد", "سنبله", "میزان", "عقرب", "قوس", "جدی", "دلو", "حوت")[m - 1]
    else:
        y, m, day = d.year, d.month, d.day
        name = ("جنوری", "فبروری", "مارچ", "اپریل", "می", "جون", "جولای", "اگست", "سپتمبر", "اکتوبر", "نومبر", "دسمبر")[m - 1]
    return f"{day} {name}{f' {y}' if year else ''}".translate(_FA_DIGITS)


# Below this score no article is about the question, so the model is not even asked. Between this and a clear match the
# model decides, and must answer NOT_IN_SOURCES when the passages do not contain the answer.
RERANK_FLOOR = {"gpu": float(os.getenv("ANARAM_RERANK_FLOOR_GPU", "-5.0")), "cpu": float(os.getenv("ANARAM_RERANK_FLOOR_CPU", "-1.6"))}
_CORPUS_META_RE = re.compile(
    r"(how many (media )?outlets|which (media )?outlets|what (media )?outlets|outlets (does|are|do)|which (newspapers|sources|media)|"
    r"(is|does) (this|it|the archive) (all|cover all|include all)[^?]{0,30}(afghan )?media|all afghan media|"
    r"چند رسانه|کدام رسانه|کدام منابع|رسانه‌های (شامل|آرشیف|این آرشیف)|تمام رسانه‌های افغانستان)",
    re.IGNORECASE,
)


def _has_ngram_repetition_loop(text: str) -> bool:
    """Detect degenerate looping phrases like 'در مورد گزارش‌های اخباری در مورد گزارش‌های اخباری...'."""
    toks = text.split()
    if len(toks) < 12:
        return False
    trigrams: Dict[Tuple[str, str, str], int] = {}
    for i in range(len(toks) - 2):
        tri = (toks[i], toks[i + 1], toks[i + 2])
        trigrams[tri] = trigrams.get(tri, 0) + 1
        if trigrams[tri] >= 3:
            return True
    return False


def verify_and_sanitize_llm_output(
    llm_text: Optional[str],
    source_text: str,
    citations: List[Dict[str, Any]],
    question: str = "",
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Code-enforced post-generation verifier (citations, repetition loops, numbers & lexical grounding).

    Returns (sanitized_text_or_None, grounding_report).
    """
    report: Dict[str, Any] = {
        "checked": False,
        "sentences_checked": 0,
        "sentences_kept": 0,
        "sentences_dropped": 0,
        "invalid_citations_removed": 0,
        "unverified_numbers_blocked": 0,
        "repetition_loop_detected": False,
        "grounded": False,
    }
    if not llm_text or not llm_text.strip():
        return None, report

    report["checked"] = True
    if _has_ngram_repetition_loop(llm_text):
        report["repetition_loop_detected"] = True
        return None, report

    max_cit = len(citations)
    norm_source = normalize_digits(normalize_dari(f"{source_text} {question}"))
    source_tokens = {t for t in tokenize_dari(norm_source) if len(t) >= 3 and t not in _STOPWORDS_DARI}
    # Allowed numeric strings (normalized ASCII digits) from DuckDB summary + retrieved chunks + question
    allowed_nums = set(re.findall(r"\d+(?:\.\d+)?", norm_source))
    # Also allow small ordinals/bullet markers (1..10) and standard century/year labels
    allowed_nums.update(str(i) for i in range(1, 11))

    # Split into sentences/lines
    raw_sents = [s.strip() for s in re.split(r"(?<=[\.\!\؟\?\n])\s+", llm_text.strip()) if s.strip()]
    kept: List[str] = []

    for sent in raw_sents:
        report["sentences_checked"] += 1

        # 1. Strip out-of-range [n] citations (e.g. [4] when only 2 citations exist)
        def _fix_cit(m: re.Match) -> str:
            idx = int(m.group(1))
            if 1 <= idx <= max_cit:
                return m.group(0)
            report["invalid_citations_removed"] += 1
            return ""

        clean_sent = re.sub(r"\[(\d{1,2})\]", _fix_cit, sent).strip()
        if len(clean_sent) < 10:
            report["sentences_dropped"] += 1
            continue

        # 2. Block sentences introducing unverified numbers not present in sources/DuckDB
        sent_norm = normalize_digits(normalize_dari(clean_sent))
        sent_nums = re.findall(r"\d+(?:\.\d+)?", sent_norm)
        bad_nums = [n for n in sent_nums if n not in allowed_nums]
        if bad_nums:
            report["unverified_numbers_blocked"] += len(bad_nums)
            report["sentences_dropped"] += 1
            continue

        # 3. Lexical grounding check: require meaningful content overlap with source passages / DuckDB report
        sent_tokens = {t for t in tokenize_dari(sent_norm) if len(t) >= 3 and t not in _STOPWORDS_DARI}
        if sent_tokens and source_tokens:
            overlap = len(sent_tokens & source_tokens) / len(sent_tokens)
            # Also reject known hallucinated Persian outlet/fabrications not in source
            if overlap < 0.22:
                report["sentences_dropped"] += 1
                continue

        kept.append(clean_sent)
        report["sentences_kept"] += 1

    if not kept:
        return None, report

    final_txt = " ".join(kept).strip()
    report["grounded"] = True
    return final_txt, report


_CRITIC_MAP_CACHE: Dict[str, Any] = {"mtime": None, "map": None}


def _dialect_critic_map() -> Dict[str, str]:
    """Corpus-evidence dialect markers when available (see stats_lexicon), else the hand-written map.

    Only forms whose Afghan counterpart dominates real Afghan newspaper usage are flagged; words such as
    «دانشگاه» or «دادگاه» (used by the outlets themselves) no longer trigger warnings.
    """
    fallback = {k: v for k, v in IRANIAN_TO_AFGHAN_DARI_MAP.items() if k not in {"دانشگاه", "دانشجو", "دادگاه"}}
    p = DEFAULT_DATA_DIR / "analysis" / "lexicon_evidence" / "proposed_critic_markers.json"
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return fallback
    if _CRITIC_MAP_CACHE["mtime"] != mtime:
        try:
            _CRITIC_MAP_CACHE["map"] = json.loads(p.read_text(encoding="utf-8")).get("flag_iranian_forms") or fallback
        except Exception:
            _CRITIC_MAP_CACHE["map"] = fallback
        _CRITIC_MAP_CACHE["mtime"] = mtime
    return _CRITIC_MAP_CACHE["map"]


def check_afghan_dari_dialect(text: str) -> List[str]:
    """Detect Iranian-Persian lexical drift in generated output."""
    norm = normalize_dari(text)
    warnings: List[str] = []
    for ir_term, af_term in _dialect_critic_map().items():
        if re.search(rf"(?<!\w){re.escape(ir_term)}(?!\w)", norm):
            warnings.append(f"'{ir_term}' -> prefer Persian (Afghanistan) '{af_term}'")
    return warnings


def grade_retrieved_chunks(query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Model-agnostic relative relevance grader (independent of absolute embedder cosine scales).

    Uses relative RRF ratio, within-pool dense z-score separation, and normalized token overlap
    so switching between MiniLM, multilingual-e5-large, or bge-m3 never breaks grading.
    """
    if not chunks:
        return []

    q_tokens = {t for t in tokenize_dari(query) if len(t) >= 2 and t not in _STOPWORDS_DARI}
    rrf_scores = [float(c.get("score", 0.0)) for c in chunks]
    top_rrf = max(rrf_scores) if rrf_scores else 0.0

    dense_vals = [float(c.get("dense_score", 0.0)) for c in chunks]
    mean_d = sum(dense_vals) / len(dense_vals)
    var_d = sum((v - mean_d) ** 2 for v in dense_vals) / max(1, len(dense_vals))
    std_d = var_d ** 0.5

    relevant: List[Dict[str, Any]] = []
    for c in chunks:
        c_tokens = set(tokenize_dari(f"{c.get('title_norm', '')} {c.get('chunk_text', '')}"))
        overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
        rel_rrf = (float(c.get("score", 0.0)) / top_rrf) if top_rrf > 0 else 0.0
        d_val = float(c.get("dense_score", 0.0))
        d_z = ((d_val - mean_d) / std_d) if std_d > 1e-6 else 0.0
        has_bm25 = float(c.get("bm25_score", 0.0)) > 0.0

        # Accept if strong lexical overlap OR top-band RRF supported by lexical/BM25 or dense separation
        if overlap >= 0.25 or (rel_rrf >= 0.78 and (has_bm25 or overlap > 0.0 or d_z >= 0.35)):
            relevant.append(c)

    return relevant


WEAK_MATCH = 0.0  # below this the best article is only loosely about the question


def detect_query_intent(question: str) -> str:
    """Route analytical corpus-wide questions to DuckDB+Charts and specific queries to Hybrid RAG."""
    q = normalize_dari(question)
    if _TOPIC_INTENT_RE.search(q):
        return "topics_analytics"
    if _PROVINCE_INTENT_RE.search(q):
        return "provinces_analytics"
    if _TREND_INTENT_RE.search(q):
        return "keyword_trend"
    return "hybrid_rag"


def _extract_trend_keyword(question: str) -> str:
    q = normalize_dari(question)
    m = _QUOTED_KW_RE.search(q)
    if m:
        return m.group(1).strip()
    dari_tokens = [w for w in _DARI_WORD_RE.findall(q) if w not in _STOPWORDS_DARI]
    if dari_tokens:
        return dari_tokens[0]
    # English fallback mapping for common Afghan research queries
    en_map = {
        "explosion": "انفجار",
        "attack": "حمله",
        "education": "تحصیل",
        "university": "پوهنتون",
        "women": "زنان",
        "girls": "دختران",
        "economy": "اقتصاد",
        "peace": "صلح",
        "election": "انتخابات",
        "bamyan": "بامیان",
        "kabul": "کابل",
        "herat": "هرات",
        "migration": "مهاجر",
    }
    lower = q.lower()
    for en, fa in en_map.items():
        if en in lower:
            return fa
    return "افغانستان"


def _call_openai_compatible_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 420,
    guard: bool = True,
) -> Optional[str]:
    """Call any OpenAI-compatible endpoint (OpenAI, Ollama, llama-server, vLLM, or fine-tuned Anaram LoRA)."""
    api_key = os.getenv("ANARAM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("ANARAM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("ANARAM_MODEL") or "gpt-4o-mini"

    if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
        return None

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    is_local = "127.0.0.1" in base_url or "localhost" in base_url
    try:
        with httpx.Client(timeout=90.0, trust_env=not is_local) as client:
            resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            # Strip optional Qwen3 thinking/tool XML tags if emitted
            cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
            cleaned = re.sub(r"</?(?:think|tool_call|tool_response)>", "", cleaned).strip()
            # Guard against degenerate single-word repetition from compact quantized models
            if re.fullmatch(r"\W*PRIVATE\W*", cleaned):
                return "PRIVATE"
            if not cleaned or len(cleaned) < 12:
                return None
            tokens = cleaned.split()
            if guard and len(tokens) >= 12:
                top_freq = max(tokens.count(w) for w in set(tokens) if len(w) >= 4) if any(len(w) >= 4 for w in tokens) else 0
                if top_freq >= max(4, int(len(tokens) * 0.28)):
                    logger.warning("LLM output failed repetition guard; using grounded fallback.")
                    return None
            return cleaned
    except Exception as exc:
        logger.warning("LLM call failed (%s); falling back to grounded extractive synthesis.", exc)
        return None


_TO_PERSIAN = (
    "Translate this question into the Persian that newspapers in Afghanistan use. It is used to search their articles. "
    "Write abbreviations and offices out: NUG = حکومت وحدت ملی، CEO = رییس اجرایی، IEC = کمیسیون مستقل انتخابات، ISKP = داعش شاخه خراسان، TTP = تحریک طالبان پاکستان، NRF = جبهه مقاومت ملی، "
    "Presidential Palace = ارگ، returnees = عودت‌کنندگان. Keep every name, number and date, and add nothing. Return only the question."
)


def persian_question(question: str) -> str:
    """The question in Persian, written by the language model; empty when it is not needed or not reliable."""
    if not re.search(r"[A-Za-z]{2,}", question) or re.search(r"[ء-ی]{3,}", question):
        return ""
    out = _call_openai_compatible_llm(_TO_PERSIAN, question, max_tokens=120) or ""
    digits = lambda s: sorted(set(re.findall(r"\d+", normalize_digits(s))))  # noqa: E731
    if not re.search(r"[ء-ی]{3,}", out) or "\n" in out.strip() or len(out) > 400 or set(digits(question)) - set(digits(out)):
        return ""
    return normalize_dari(out.strip())


_TALIBAN_RULE = re.compile(r"under (?:the )?taliban|taliban(?:'s|’s)? (?:rule|government|administration|regime)|since the taliban (?:takeover|return)"
                           r"|(?:زیر|تحت) (?:حاکمیت|اداره|سلطه|حکومت|کنترل) ?ی? ?طالبان|(?:حاکمیت|حکومت|اداره) ?ی? ?طالبان", re.I)


# "What is the status of India's embassy?" asks about today, and an article of 2022 must not answer it alone
_STATUS_NOW = re.compile(r"^\W*what(?:'s|’s| is) (?:the |\S+ )(?:\S+ ){0,3}(?:status|state|position|posture|situation|stance|relationship)\b|^\W*which countries (?:have|recogni)|^\W*(?:does|do|has|have|is|are) .{3,60}(?:recogni[sz]|still)"
                         r"|(?:وضعیت|موضع|موقف|جایگاه) .{2,80}(?:چیست|چگونه است|چطور است|چه است)|به رسمیت می[ \u200c]?شناس|کدام کشورها .{0,80}(?:دارند|اند)", re.I)


def _synthesize_analytics_answer(intent: str, analytics: Dict[str, Any]) -> str:
    if intent == "topics_analytics":
        total = analytics["total_articles_analyzed"]
        lines = [
            f"بر اساس تحلیل تمام {total:,} مقاله فارسی افغانستان آرشیف آنارام ({analytics['start_year']}–{analytics['end_year']})، پنج موضوع برتر رسانه‌های افغانستان عبارت‌اند از:"
        ]
        for rank, t in enumerate(analytics["top_topics"], start=1):
            lines.append(
                f"{rank}. {t['topic_dari']} ({t['topic_en']}): {t['articles']:,} مقاله ({t['share_pct']}٪ از کل آرشیف)"
            )
        lines.append("نمودار مقایسه موضوعات و روند سالانه آن‌ها (۲۰۱۴ تا ۲۰۲۶) همراه با این گزارش تولید شده است.")
        return "\n".join(lines)

    if intent == "provinces_analytics":
        lines = [f"بر اساس تحلیل کامل آرشیف {corpus_total():,} مقاله‌ای آنارام، پرخبرترین ولایت‌های افغانستان عبارت‌اند از:"]
        for rank, p in enumerate(analytics["top_provinces"], start=1):
            lines.append(f"{rank}. ولایت {p['province_dari']} ({p['province_en']}): {p['articles']:,} مقاله")
        return "\n".join(lines)

    if intent == "keyword_trend":
        kw = analytics["keyword"]
        total = analytics["total_matches"]
        peak = max(analytics["by_year"], key=lambda x: x["articles"]) if analytics["by_year"] else {"year": "-", "articles": 0}
        outlets_txt = "، ".join(f"{o['outlet']} ({o['articles']:,})" for o in analytics["by_outlet"][:4])
        return (
            f"در سراسر آرشیف آنارام (۲۰۱۴–۲۰۲۶)، واژه «{kw}» در مجموع در {total:,} مقاله فارسی افغانستان گزارش شده است.\n"
            f"بیشترین میزان پوشش مربوط به سال {peak['year']} با {peak['articles']:,} مقاله بوده است.\n"
            f"توزیع رسانه‌ها: {outlets_txt}.\n"
            f"نمودار روند سالانه «{kw}» به صورت خودکار ساخته شده است."
        )
    return ""


def _extractive_dari_synthesis(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Zero-API-key grounded fallback synthesizer for offline testing and demos."""
    if not chunks:
        return f"برای پرسش «{question}» در آرشیف فعلی آنارام سند مرتبطی یافت نشد."

    lines = [f"بر اساس آرشیف رسانه‌های فارسی افغانستان در آنارام، نکات مرتبط با «{question}» چنین است:"]
    for i, c in enumerate(chunks[:4], start=1):
        snippet = c["chunk_text"].replace("\n", " ")[:260].strip()
        date_label = c["published_date_shamsi"] or c["published_date_gregorian"] or str(c["year"])
        lines.append(f"{i}. [{c['outlet']} | {date_label}] {c['title_norm']}: {snippet}...")
    return "\n".join(lines)


_CONTRA_CUES_RE = re.compile(
    r"(رد\s*کرد|تکذیب|نادرست|بی‌اساس|شایعه|خلاف\s*واقعیت|دروغ|تایید\s*نشد|هیچ\s*گونه|وجود\s*ندارد|ممنوع\s*شده|متوقف\s*شد|لغو\s*شد|بسته\s*مانده|بازگشایی\s*نشده|نگرفت|نشد|ندارد|نبوده)"
)
_SUPPORT_CUES_RE = re.compile(
    r"(تایید\s*کرد|اعلام\s*کرد|گزارش\s*داد|نشان\s*می‌دهد|بر\s*اساس\s*آمار|ثبت\s*شده|آغاز\s*شد|برگزار\s*شد|توافق\s*شد|انجام\s*شد|به\s*وقوع\s*پیوست)"
)
_CLAIM_PREFIX_RE = re.compile(
    r"^(?:راستی‌آزمایی\s*این\s*ادعا[^:：]*[:：]|verify\s*(?:this\s*claim)?[:：]?|fact[- ]?check[:：]?)\s*",
    re.IGNORECASE,
)


def extract_atomic_claims(text: str, max_claims: int = 4) -> List[str]:
    """Extract atomic factual claims from a user statement (LLM-assisted if available, deterministic fallback)."""
    cleaned = _CLAIM_PREFIX_RE.sub("", normalize_dari(text)).strip()
    if not cleaned:
        return []

    # Try lightweight deterministic splitting on sentence / clause boundaries first for speed & reliability
    parts = re.split(r"[.!؟؛\n]+|\s+و\s+همچنین\s+|\s+در\s+حالی\s+که\s+", cleaned)
    claims = [p.strip(" ،؛:-") for p in parts if len(p.strip(" ،؛:-")) >= 10]
    if not claims:
        claims = [cleaned]
    return claims[:max_claims]


def _classify_evidence_stance(claim: str, chunk: Dict[str, Any]) -> Tuple[str, float]:
    """Classify a retrieved chunk's stance relative to an atomic claim: 'for' | 'against' | 'context'."""
    claim_toks = {t for t in tokenize_dari(claim) if len(t) >= 2 and t not in _STOPWORDS_DARI}
    text = f"{chunk.get('title_norm', '')} {chunk.get('chunk_text', '')}"
    chunk_toks = set(tokenize_dari(text))
    overlap = (len(claim_toks & chunk_toks) / len(claim_toks)) if claim_toks else 0.0

    if overlap < 0.15 and float(chunk.get("bm25_score", 0.0)) <= 0.0:
        return "context", round(overlap, 3)

    claim_has_neg = bool(_CONTRA_CUES_RE.search(claim))
    chunk_has_contra = bool(_CONTRA_CUES_RE.search(text))
    chunk_has_support = bool(_SUPPORT_CUES_RE.search(text))

    # If the chunk explicitly contains refutation/denial cues while the claim is affirmative (or vice-versa)
    if chunk_has_contra and not claim_has_neg:
        return "against", round(overlap, 3)
    if chunk_has_contra and claim_has_neg:
        # Both affirm a negative fact (e.g., "girls' schools remained closed" + article says "بسته مانده")
        return "for", round(overlap, 3)
    if overlap >= 0.25 or chunk_has_support:
        return "for", round(overlap, 3)
    return "context", round(overlap, 3)


def verify_claim_against_archive(
    claim: str,
    retriever: HybridDariRetriever,
    outlet_filter: Optional[str] = None,
    year_filter: Optional[int] = None,
) -> Dict[str, Any]:
    """Retrieve supporting and contradicting evidence across outlets for a single atomic claim."""
    direct_hits = [
        r.to_dict()
        for r in retriever.search(query=claim, top_k=6, outlet=outlet_filter, year=year_filter)
    ]
    contra_query = f"{claim} رد تکذیب خلاف نادرست ممنوع"
    contra_hits = [
        r.to_dict()
        for r in retriever.search(query=contra_query, top_k=5, outlet=outlet_filter, year=year_filter)
    ]

    # Deduplicate by article_id while keeping highest-ranked passage per article
    by_article: Dict[str, Dict[str, Any]] = {}
    for hit in direct_hits + contra_hits:
        aid = str(hit.get("article_id", ""))
        if aid and aid not in by_article:
            by_article[aid] = hit

    evidence_for: List[Dict[str, Any]] = []
    evidence_against: List[Dict[str, Any]] = []
    evidence_context: List[Dict[str, Any]] = []

    for hit in by_article.values():
        stance, overlap = _classify_evidence_stance(claim, hit)
        item = {
            "article_id": hit["article_id"],
            "outlet": hit["outlet"],
            "date_gregorian": hit["published_date_gregorian"],
            "date_shamsi": hit["published_date_shamsi"],
            "title": hit["title_norm"],
            "snippet": hit["chunk_text"][:260].strip(),
            "wayback_url": hit["wayback_url"],
            "overlap": overlap,
            "stance": stance,
        }
        if stance == "for":
            evidence_for.append(item)
        elif stance == "against":
            evidence_against.append(item)
        else:
            evidence_context.append(item)

    evidence_for.sort(key=lambda x: x["overlap"], reverse=True)
    evidence_against.sort(key=lambda x: x["overlap"], reverse=True)

    for_outlets = sorted({e["outlet"] for e in evidence_for})
    against_outlets = sorted({e["outlet"] for e in evidence_against})

    if evidence_for and evidence_against:
        if len(evidence_against) >= len(evidence_for) + 2:
            verdict, verdict_fa = "REFUTED", "ردشده / متناقض با آرشیف"
        else:
            verdict, verdict_fa = "CONTESTED", "مورد مناقشه / روایت‌های متضاد"
    elif len(evidence_for) >= 2:
        verdict, verdict_fa = "SUPPORTED", "تاییدشده توسط آرشیف"
    elif len(evidence_for) == 1:
        verdict, verdict_fa = "PARTIALLY_SUPPORTED", "تایید نسبی (تک‌منبعی)"
    elif len(evidence_against) >= 1:
        verdict, verdict_fa = "REFUTED", "ردشده / متناقض با آرشیف"
    else:
        verdict, verdict_fa = "INSUFFICIENT_EVIDENCE", "شواهد ناکافی در آرشیف"

    total_ev = len(evidence_for) + len(evidence_against)
    confidence = round(min(0.95, 0.35 + 0.12 * total_ev + 0.08 * len(set(for_outlets + against_outlets))), 2) if total_ev else 0.2

    return {
        "claim": claim,
        "verdict": verdict,
        "verdict_fa": verdict_fa,
        "confidence": confidence,
        "outlets_for": for_outlets,
        "outlets_against": against_outlets,
        "evidence_for": evidence_for[:4],
        "evidence_against": evidence_against[:4],
        "evidence_context": evidence_context[:2],
    }


def _synthesize_verification_answer(claims_reports: List[Dict[str, Any]]) -> str:
    verdict_badge = {
        "SUPPORTED": "✅ تاییدشده توسط آرشیف",
        "PARTIALLY_SUPPORTED": "🟡 تایید نسبی (تک‌منبعی)",
        "CONTESTED": "⚠️ مورد مناقشه (روایت‌های متضاد میان رسانه‌ها)",
        "REFUTED": "❌ ردشده / متناقض با گزارش‌های آرشیف",
        "INSUFFICIENT_EVIDENCE": "❓ شواهد ناکافی در آرشیف",
    }
    lines = [f"گزارش راستی‌آزمایی ساختارمند آنارام (بر اساس مقایسه شواهد موافق و مخالف در آرشیف آنارام: {corpus_short(lang='fa')}):"]
    for idx, rep in enumerate(claims_reports, start=1):
        badge = verdict_badge.get(rep["verdict"], rep["verdict_fa"])
        lines.append(f"\nادعای {idx}: «{rep['claim']}»")
        lines.append(f"نتیجه: {badge} (اطمینان تخمینی: {int(rep['confidence'] * 100)}٪)")
        if rep["evidence_for"]:
            lines.append("شواهد مؤید:")
            for ev in rep["evidence_for"][:2]:
                lines.append(f"  • [{ev['outlet']} | {ev['date_gregorian']}] {ev['title']} — {ev['snippet'][:180]}...")
        if rep["evidence_against"]:
            lines.append("شواهد مخالف / تکذیب:")
            for ev in rep["evidence_against"][:2]:
                lines.append(f"  • [{ev['outlet']} | {ev['date_gregorian']}] {ev['title']} — {ev['snippet'][:180]}...")
        if not rep["evidence_for"] and not rep["evidence_against"]:
            lines.append("  • سند مستقیمی برای تایید یا رد این ادعا در آرشیف فعلی یافت نشد.")
    return "\n".join(lines)


def change_periods(temporal: Dict[str, Any], year_filter: Optional[int] = None) -> List[Tuple[str, str]]:
    """The asked period (or the whole archive) in up to five parts; August 2021 is always a border. Empty when it is shorter than 18 months."""
    today = dt.date.today()
    if year_filter or temporal.get("month") or temporal.get("day"):
        return []
    a = dt.date.fromisoformat(temporal["start_date"]) if temporal.get("start_date") else dt.date(2014, 1, 1)
    b = min(dt.date.fromisoformat(temporal["end_date"]) if temporal.get("end_date") else today, today)
    if (b - a).days < 540:
        return []
    border, parts = dt.date(2021, 8, 15), 5
    spans = [(a, border - dt.timedelta(days=1)), (border, b)] if (border - a).days > 200 and (b - border).days > 200 else [(a, b)]
    total, out = (b - a).days, []
    for s, e in spans:
        n = max(1, round(parts * (e - s).days / total))
        step = (e - s).days / n
        out += [((s + dt.timedelta(days=round(i * step) + (1 if i else 0))).isoformat(), (s + dt.timedelta(days=round((i + 1) * step))).isoformat()) for i in range(n)]
    return out


def is_exact_day_digest(temporal: Dict[str, Any], own: List[Dict[str, Any]], question: str) -> bool:
    return bool(temporal.get("day")) and (not own or is_broad_question(question))


def build_anaram_graph(data_dir: Path = DEFAULT_DATA_DIR, retriever: Optional[HybridDariRetriever] = None):
    """Compile the LangGraph Router + Corpus Analytics/Chart + Claim Verifier + Corrective Hybrid RAG workflow."""
    _retriever = retriever or HybridDariRetriever(data_dir=data_dir)

    def route_intent_node(state: AnaramState) -> Dict[str, Any]:
        mode = (state.get("mode") or "research").strip().lower()
        lang = state.get("lang") or question_language(state.get("search_query") or state["question"])
        return {"lang": lang, "answer_en": "", **route_question(state, mode)}

    def route_question(state: AnaramState, mode: str) -> Dict[str, Any]:
        guard = guardrail(state["question"])
        if guard in ("private", "propaganda"):
            return {"intent": "guardrail", "tool_calls": [], "abstain_reason": guard, "trace": [f"agent_plan:guardrail({guard})"]}
        if mode != "verify" and guard == "opinion":
            return {"intent": "neutral_view", "tool_calls": [], "trace": ["agent_plan:neutral_view"]}
        if mode != "verify" and _CORPUS_META_RE.search(state["question"]):
            return {"intent": "corpus_meta", "tool_calls": [], "trace": ["agent_plan:corpus_meta"]}
        if mode == "verify":
            return {
                "intent": "claim_verification",
                "tool_calls": [],
                "trace": ["agent_plan:claim_verification"],
            }

        planned = plan_agent_tools(
            question=state["question"],
            outlet_filter=state.get("outlet_filter"),
            year_filter=state.get("year_filter"),
        )
        if planned:
            first_tool = planned[0][0]
            first_args = planned[0][1] or {}
            intent_map = {
                "count_period": "period_count",
                "timeline": "keyword_trend",
                "compare": "cohort_compare",
                "explain_spike": "explain_spike",
                "summarize": "summarize",
                "lexicon": "lexicon_shift",
                "get_learned_topics": "topics_analytics",
                "get_province_analysis": "provinces_analytics",
                "get_keyword_trend": "keyword_trend",
                "get_entity_cooccurrence": "entity_network",
                "get_sentiment_and_framing": "framing_sentiment",
                "compare_cohorts": "cohort_compare",
                "get_event_timelines": "event_timelines",
                "get_lexicon_analysis": "lexicon_shift",
            }
            if first_tool == "top":
                what = str(first_args.get("what") or "topics")
                intent = {
                    "topics": "topics_analytics",
                    "provinces": "provinces_analytics",
                    "entities": "entity_network",
                    "terms": "keyness_terms",
                    "events": "event_timelines",
                }.get(what, "topics_analytics")
            else:
                intent = intent_map.get(first_tool, "tool_agent")
            tool_specs = [{"tool": name, "arguments": args} for name, args in planned]
            return {
                "intent": intent,
                "tool_calls": tool_specs,
                "trace": [f"agent_plan:tools({','.join(n for n, _ in planned)})"],
            }
        return {
            "intent": "hybrid_rag",
            "tool_calls": [],
            "trace": ["agent_plan:hybrid_rag"],
        }


    def guardrail_node(state: AnaramState) -> Dict[str, Any]:
        private = state.get("abstain_reason") == "private"
        return {
            "answer": GUARD_PRIVATE_FA if private else GUARD_PROPAGANDA_FA,
            "llm_used": False, "llm_model": "guardrail", "abstained": True, "citations": [], "retrieved_chunks": [], "follow_ups": [], "explore_filters": {},
            "methodology_note": "", "trace": list(state.get("trace", [])) + ["guardrail"],
        }

    def corpus_meta_node(state: AnaramState) -> Dict[str, Any]:
        """Answer 'which/how many outlets', 'is this all Afghan media' from the archive profile (never from retrieval)."""
        prof = get_corpus_profile(data_dir)
        is_fa = state["lang"] == "fa"
        lines_fa = [
            f"آرشیف آنارام شامل {prof['total_articles']:,} مقاله است ({prof['year_start']}–{prof['year_end']})."
        ]
        lines_en = [
            f"The Anaram archive holds {prof['total_articles']:,} articles ({prof['year_start']}–{prof['year_end']})."
        ]
        for o in prof["outlets"]:
            lines_fa.append(f"• {o['label_fa']}: {o['articles']:,} مقاله ({o['share_pct']}٪)")
            lines_en.append(f"• {o['label_en']}: {o['articles']:,} articles ({o['share_pct']}%)")
        answer = "\n".join(lines_fa if is_fa else lines_en)
        trace = list(state.get("trace", []))
        trace.append("corpus_meta(profile)")
        return {
            "answer": answer,
            "llm_used": False,
            "llm_model": "corpus-profile",
            "citations": [],
            "retrieval_attempts": 0,
            "follow_ups": [],
            "explore_filters": {},
            "methodology_note": "Computed from the archive files (deduplicated article counts per outlet).",
            "trace": trace,
        }

    def route_edge(state: AnaramState) -> str:
        if state["intent"] in ("corpus_meta", "guardrail"):
            return state["intent"]
        if state["intent"] == "claim_verification":
            return "verify_claims"
        if state.get("tool_calls"):
            return "execute_tools"
        return "retrieve"

    def verify_claims_node(state: AnaramState) -> Dict[str, Any]:
        raw_q = state.get("search_query") or state["question"]
        claims = extract_atomic_claims(raw_q, max_claims=4)
        if not claims:
            claims = [normalize_dari(state["question"])]

        claim_reports = [
            verify_claim_against_archive(
                claim=c,
                retriever=_retriever,
                outlet_filter=state.get("outlet_filter"),
                year_filter=state.get("year_filter"),
            )
            for c in claims
        ]

        # Collect unique citations across all claims
        citations: List[Dict[str, str]] = []
        seen = set()
        for rep in claim_reports:
            for ev in rep["evidence_for"] + rep["evidence_against"] + rep["evidence_context"]:
                key = ev.get("wayback_url") or ev.get("article_id")
                if key in seen:
                    continue
                seen.add(key)
                citations.append(
                    {
                        "outlet": ev["outlet"],
                        "date_gregorian": ev["date_gregorian"],
                        "date_shamsi": ev["date_shamsi"],
                        "title": ev["title"],
                        "wayback_url": ev["wayback_url"],
                    }
                )

        # Determine overall verdict
        verdicts = [r["verdict"] for r in claim_reports]
        if "REFUTED" in verdicts:
            overall = "REFUTED"
        elif "CONTESTED" in verdicts:
            overall = "CONTESTED"
        elif all(v == "SUPPORTED" for v in verdicts):
            overall = "SUPPORTED"
        elif any(v in {"SUPPORTED", "PARTIALLY_SUPPORTED"} for v in verdicts):
            overall = "PARTIALLY_SUPPORTED"
        else:
            overall = "INSUFFICIENT_EVIDENCE"

        report = {
            "overall_verdict": overall,
            "claims_count": len(claim_reports),
            "claims": claim_reports,
        }
        fallback_answer = _synthesize_verification_answer(claim_reports)
        llm_prompt = (
            f"ادعاهای استخراج‌شده و شواهد موافق و مخالف از آرشیف آنارام:\n{fallback_answer}\n\n"
            "بر اساس شواهد بالا، یک حکم راستی‌آزمایی دقیق، بی‌طرف و مستند به زبان فارسی معیاری افغانستان بنویسید و منابع را ذکر کنید."
        )
        llm_answer = _call_openai_compatible_llm(AFGHAN_DARI_STYLE_SYSTEM_PROMPT, llm_prompt)
        answer = llm_answer or fallback_answer
        active_model = os.getenv("ANARAM_MODEL") or "anaram-4b"

        trace = list(state.get("trace", []))
        trace.append(f"extract_claims(n={len(claims)})")
        trace.append(f"dual_stance_evidence_retrieval(overall={overall})")
        return {
            "verification_report": report,
            "answer": answer,
            "llm_used": bool(llm_answer),
            "llm_model": active_model if llm_answer else "offline-extractive",
            "citations": citations[:10],
            "retrieval_attempts": 1,
            "follow_ups": [
                {"label": "Compare outlets on this topic", "query": f"Compare Etilaatroz and BBC Persian on {claims[0][:40]}"},
                {"label": "See coverage timeline", "query": f"Timeline of {claims[0][:30]}"},
            ],
            "explore_filters": {"q": claims[0][:40]},
            "methodology_note": (
                f"Extracted {len(claims)} atomic claim(s) and ran dual-stance hybrid retrieval (supporting vs. contradicting/denial queries) "
                f"across the indexed passages of {corpus_short()}."
            ),
            "trace": trace,
        }

    def execute_tools_node(state: AnaramState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        planned = state.get("tool_calls") or []
        summaries: List[str] = []
        charts: List[Dict[str, Any]] = []
        follow_ups: List[Dict[str, Any]] = []
        explore_filters: Dict[str, Any] = {}
        executed_calls: List[Dict[str, Any]] = []
        direct_citations: List[Dict[str, str]] = []
        headlines: List[str] = []
        answer_en = ""
        abstained_tool = False
        search_q = state.get("search_query") or state["question"]

        for spec in planned:
            tname = spec["tool"]
            targs = dict(spec.get("arguments") or {})
            year, place, outlet = (state.get(k) for k in ("year_filter", "province_filter", "outlet_filter"))
            supports_scope = tname in ("count_period", "timeline") or (
                tname == "top" and (targs.get("what") == "entities" or
                                    (targs.get("what") == "provinces" and not place)))
            if supports_scope:
                if place:
                    targs["province"] = place
                if outlet:
                    targs["outlet"] = outlet
                if year and tname == "count_period":
                    if not (targs.get("date_prefix") or "").startswith(str(year)):
                        targs.update(date_prefix=str(year), start_date=None, end_date=None,
                                     period_label_en=str(year), period_label_fa=str(year))
                elif year:
                    targs.update(start_year=year, end_year=year)
            elif tname == "compare" and targs.get("by") == "era" and not (year or place):
                if outlet:
                    targs["outlet"] = outlet
            elif year or place or outlet:
                return {
                    "analytics_result": {"abstained": True, "reason": "unsupported_filters",
                                         "combined_summary": "این تحلیل با فیلترهای انتخابی در دسترس نیست."},
                    "charts": [], "methodology_note": "", "trace": trace + ["unsupported_filters"],
                }
            res = execute_agent_tool(tool_name=tname, arguments=targs, data_dir=data_dir)
            if res.get("abstained"):
                abstained_tool = True
            if res.get("summary_fa"):
                summaries.append(res["summary_fa"])
            if res.get("headline_fa"):
                headlines.append(res["headline_fa"])
                answer_en = res.get("answer_en") or ""
            tool_charts = res.get("charts") or []
            charts.extend(tool_charts)
            for fu in res.get("follow_ups") or []:
                if len(follow_ups) < 4:
                    follow_ups.append(fu)
            if not explore_filters and res.get("explore_filters"):
                explore_filters = {k: v for k, v in res["explore_filters"].items() if v is not None}
            if res.get("search_hint"):
                search_q = res["search_hint"]
            if res.get("direct_citations"):
                direct_citations.extend(res["direct_citations"])
            executed_calls.append(
                {
                    "tool": tname,
                    "arguments": targs,
                    "charts_count": len(tool_charts),
                }
            )
            trace.append(f"tool:{tname}(charts={len(tool_charts)})")

        tools_used_str = ", ".join(f"{c['tool']}({c['arguments']})" for c in executed_calls)
        method_note = (
            f"Computed via DuckDB exact aggregation ({tools_used_str}) over {corpus_short()}. "
            "Figures count archived articles (a collected sample), not events or total publisher output; longitudinal figures are normalized to % share of archived coverage where stated."
        )
        return {
            "analytics_result": {
                "tool_summaries": summaries,
                "combined_summary": "\n\n".join(summaries),
                "tools_used": [c["tool"] for c in executed_calls],
                "direct_citations": direct_citations[:8],
                "abstained": abstained_tool,
                "headline_fa": headlines[0] if len(headlines) == 1 and len(summaries) == 1 else "",
            },
            "answer_en": answer_en if len(headlines) == 1 and len(summaries) == 1 else "",
            "abstained": abstained_tool,
            "abstain_reason": "zero_period_coverage" if abstained_tool else "",
            "tool_calls": executed_calls,
            "charts": charts[:2],
            "follow_ups": follow_ups,
            "explore_filters": explore_filters,
            "methodology_note": method_note,
            "search_query": search_q,
            "trace": trace,
        }

    def retrieve_node(state: AnaramState) -> Dict[str, Any]:
        # Skip retrieval if an analytics tool already determined 0 coverage in the requested period
        if (state.get("analytics_result") or {}).get("abstained"):
            return {
                "retrieved_chunks": [],
                "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
                "scope_article_count": 0,
            }

        raw_q = state.get("search_query") or state["question"]
        query = translate_query_to_afghan_persian(raw_q)
        temporal = extract_temporal_filter(state["question"])
        broad = is_broad_question(state["question"])
        eff_outlet = state.get("outlet_filter") or extract_outlet_filter(state["question"])
        prov_match = extract_province_filter(state.get("province_filter") or state["question"])
        eff_prov_fa = prov_match[1] if prov_match else None
        today = dt.date.today()
        if not broad and not state.get("year_filter") and (temporal.get("year") or 0) > today.year:
            # a forecast for 2027 is in the articles of today, not in articles of 2027
            temporal = {"start_date": (today - dt.timedelta(days=548)).isoformat(), "end_date": None}
        eff_year = state.get("year_filter") or temporal.get("year")
        date_prefix = temporal.get("date_prefix") if temporal.get("month") else None
        start_date = temporal.get("start_date") if not date_prefix else None
        end_date = temporal.get("end_date") if not date_prefix else None

        if state.get("year_filter"):
            start_date, end_date = f"{eff_year}-01-01", f"{eff_year}-12-31"
            if temporal.get("month") and str(temporal.get("start_date", ""))[:4] == str(eff_year):
                start_date = max(start_date, temporal["start_date"])
                end_date = min(end_date, temporal["end_date"])
            date_prefix = None
        # Check exact archive coverage whenever a date window or explicit province is constrained
        has_hard_scope = any(x is not None for x in (date_prefix, start_date, end_date, eff_year, eff_prov_fa))
        scope_count: Optional[int] = None
        # Counting is only needed to recognise an empty place or period; a year the archive covers is never empty
        covered_year = not broad and not temporal.get("month") and not temporal.get("narrow") and str(temporal.get("start_date") or "2014")[:4] >= "2014" and str(temporal.get("start_date") or "2014")[:4] <= str(dt.date.today().year)
        if has_hard_scope and not covered_year and hasattr(_retriever, "count_articles_in_scope"):
            scope_count = _retriever.count_articles_in_scope(
                outlet=eff_outlet,
                year=eff_year if not (date_prefix or start_date) else None,
                date_prefix=date_prefix,
                start_date=start_date,
                end_date=end_date,
                start_year=temporal.get("start_year") if not (date_prefix or start_date or eff_year) else None,
                end_year=temporal.get("end_year") if not (date_prefix or start_date or eff_year) else None,
                province_fa=eff_prov_fa,
            )

        def around(have: List[Any]) -> List[Dict[str, Any]]:
            """Stories from the days next to an exact day, going further out only until there is enough to show."""
            if state.get("year_filter"):
                return []
            day, found = dt.date.fromisoformat(temporal["start_date"]), []
            for span in (1, 3, 7):
                found = _retriever.top_stories(outlet=eff_outlet, province_fa=eff_prov_fa, start_date=(day - dt.timedelta(days=span)).isoformat(), end_date=(day + dt.timedelta(days=span)).isoformat(),
                                               limit=8, exclude=[c.article_id for c in have])
                found = [c for c in found if c.published_date_gregorian[:10] != day.isoformat()]
                if eff_prov_fa:  # the place must be in the headline or the opening, not only mentioned somewhere
                    found = [c for c in found if eff_prov_fa in c.title_norm or eff_prov_fa in c.chunk_text[:400]]
                if len(have) + len(found) >= THIN_DAY:
                    break
            return [c.to_dict() for c in found[:6]]

        exact_day = bool(temporal.get("day")) and hasattr(_retriever, "top_stories")
        if scope_count == 0 and exact_day:
            near = around([])
            if near:
                return {"retrieved_chunks": [], "relevant_chunks": [], "nearby_chunks": near, "retrieval_attempts": 2, "scope_article_count": 0,
                        "trace": list(state.get("trace", [])) + [f"empty_day({start_date},nearby={len(near)})"]}

        if scope_count == 0:
            trace = list(state.get("trace", []))
            scope_tag = f"date={date_prefix or start_date or eff_year or 'all'},prov={eff_prov_fa or 'all'}"
            trace.append(f"zero_coverage_gate({scope_tag},articles=0)")
            return {
                "retrieved_chunks": [],
                "retrieval_attempts": 2,
                "scope_article_count": 0,
                "trace": trace,
            }

        if broad:
            # "What happened in Kandahar in 2019?" -> exactly that place and period
            results = _retriever.top_stories(
                outlet=eff_outlet, province_fa=eff_prov_fa, start_date=start_date or temporal.get("start_date"), end_date=end_date or temporal.get("end_date"), limit=10,
            ) if (temporal.get("start_date") or eff_prov_fa) and hasattr(_retriever, "top_stories") else _retriever.search(
                query=query, top_k=max(8, state.get("top_k", 5)), outlet=eff_outlet, year=eff_year if not (date_prefix or start_date) else None,
                date_prefix=date_prefix, start_date=start_date, end_date=end_date, province_fa=eff_prov_fa, rerank_query=query,
            )
        elif asks_about_change(state["question"]) and change_periods(temporal, state.get("year_filter")):
            # "How has X developed over five years?" -> the best reports of every part of the period
            rq, found = topic_of_change(state["question"]), []
            if rq.isascii():  # the ranker knows "freedom of expression", but not that poppy is «کوکنار»
                rq = f"{rq} ({query})"
            for a, b in change_periods(temporal, state.get("year_filter")):
                part = _retriever.search(query=query, top_k=3, outlet=eff_outlet, province_fa=eff_prov_fa, start_date=a, end_date=b, rerank_query=rq)
                found += [c for c in part if c.rerank_score is None or c.rerank_score >= -2.0][:2]
            results = sorted({c.article_id: c for c in found}.values(), key=lambda c: c.published_date_gregorian)
            if len(results) < 3:  # too little for a development: answer like any other question
                results = _retriever.search(query=query, top_k=state.get("top_k", 5), outlet=eff_outlet, province_fa=eff_prov_fa, start_date=start_date, end_date=end_date, rerank_query=state["question"])
                return {"nearby_chunks": [], "retrieved_chunks": [r.to_dict() for r in results], "retrieval_attempts": state.get("retrieval_attempts", 0) + 1, "scope_article_count": scope_count,
                        "trace": list(state.get("trace", [])) + [f"hybrid_rag_retrieve(k={len(results)},few_stories_over_time)"]}
            return {"nearby_chunks": [], "retrieved_chunks": [r.to_dict() for r in results], "retrieval_attempts": state.get("retrieval_attempts", 0) + 1, "scope_article_count": scope_count,
                    "trace": list(state.get("trace", [])) + [f"change_over_time(periods={len(change_periods(temporal, state.get('year_filter')))},stories={len(results)})"]}
        else:
            # A specific fact is often reported after its period ("cases in 2017" appears in March 2018), so the window gets a margin.
            s_d, e_d = temporal.get("start_date"), temporal.get("end_date")
            if state.get("year_filter"):
                s_d, e_d = start_date, end_date
            elif e_d and not state.get("analytics_result"):
                margin = 21 if (temporal.get("month") or temporal.get("narrow")) else 183
                e_d = (dt.date.fromisoformat(e_d if not e_d.endswith("02-29") else e_d[:-2] + "28") + dt.timedelta(days=margin)).isoformat()
            elif not (s_d or e_d) and _TALIBAN_RULE.search(state["question"]) and not re.search(r"1996|199\d|first|نخست|اول", state["question"], re.I):
                s_d = "2021-08-15"  # "under the Taliban" is about today's rule, not about an article of 2018
            results = _retriever.search(query=query, top_k=state.get("top_k", 5), outlet=eff_outlet, province_fa=eff_prov_fa, start_date=s_d, end_date=e_d, rerank_query=state["question"])
            if not temporal.get("start_date") and not state.get("year_filter") and _STATUS_NOW.search(state["question"]):
                recent = _retriever.search(query=query, top_k=3, outlet=eff_outlet, province_fa=eff_prov_fa, start_date=(today - dt.timedelta(days=730)).isoformat(), rerank_query=state["question"])
                recent = [c for c in recent if c.rerank_score is not None and c.rerank_score >= -1.0][:2]
                if recent:
                    results = recent + [c for c in results if c.article_id not in {x.article_id for x in recent}][:3]
                    state = {**state, "trace": list(state.get("trace", [])) + [f"recent_first({len(recent)})"]}
            # The word list does not know every English expression ("NUG", "CEO"): when the result is weak, search with a full translation as well
            best = max((c.rerank_score for c in results if c.rerank_score is not None), default=None)
            if not results or (best is not None and best < WEAK_MATCH):
                fa_q = persian_question(state["question"])
                if fa_q:
                    again = _retriever.search(query=fa_q, top_k=state.get("top_k", 5), outlet=eff_outlet, province_fa=eff_prov_fa, start_date=s_d, end_date=e_d, rerank_query=fa_q)
                    if again and again[0].rerank_score is not None and (best is None or again[0].rerank_score > best):
                        # in turn, so that the best article of either search stays among the first
                        both = [c for pair in zip(again, results) for c in pair] + again[len(results):] + results[len(again):]
                        kept: Dict[str, Any] = {}
                        for c in both:
                            if c.article_id not in kept or (c.rerank_score or -99) > (kept[c.article_id].rerank_score or -99):
                                kept[c.article_id] = c  # keeps the place of the first, with the better score
                        results = list(kept.values())[:max(5, state.get("top_k", 5))]
                        state = {**state, "trace": list(state.get("trace", [])) + ["searched_again_in_persian"]}
        trace = list(state.get("trace", []))
        top_rr = results[0].rerank_score if results else None
        scope_tag = f"date={date_prefix or start_date or eff_year or 'all'},prov={eff_prov_fa or 'all'},broad={broad},rr={top_rr}"
        trace.append(f"hybrid_rag_retrieve(k={len(results)},{scope_tag})")
        near: List[Dict[str, Any]] = []
        if broad and exact_day and len(results) < THIN_DAY:
            near = around(results)
            trace.append(f"thin_day(stories={len(results)},nearby={len(near)})")
        return {
            "nearby_chunks": near,
            "retrieved_chunks": [r.to_dict() for r in results],
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "scope_article_count": scope_count,
            "trace": trace,
        }

    def grade_documents_node(state: AnaramState) -> Dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        if state.get("analytics_result"):
            return {"relevant_chunks": chunks[:4]}
        if not chunks:
            return {"relevant_chunks": []}
        trace = list(state.get("trace", []))
        if is_broad_question(state["question"]):
            trace.append(f"digest(stories={len(chunks)})")
            return {"relevant_chunks": chunks, "trace": trace}
        if any(c.get("rerank_score") is not None for c in chunks):
            floor = RERANK_FLOOR.get(chunks[0].get("rerank_backend"), RERANK_FLOOR["cpu"])
            relevant = [c for c in chunks if c.get("rerank_score") is not None and
                        float(c["rerank_score"]) >= RERANK_FLOOR.get(c.get("rerank_backend"), floor)]
            trace.append(f"rerank_gate(kept={len(relevant)},top={chunks[0]['rerank_score']:.2f},floor={floor:.2f})")
            return {"relevant_chunks": relevant, "trace": trace}
        relevant = grade_retrieved_chunks(query=translate_query_to_afghan_persian(state["question"]), chunks=chunks) or chunks[:3]
        trace.append(f"grade_documents(kept={len(relevant)})")
        return {"relevant_chunks": relevant, "trace": trace}

    def generate_node(state: AnaramState) -> Dict[str, Any]:
        retrieved_all = state.get("retrieved_chunks") or []
        relevant = state.get("relevant_chunks") or []
        chunks = relevant if relevant else retrieved_all[:4]
        trace = list(state.get("trace", []))
        active_model = os.getenv("ANARAM_MODEL") or "anaram-4b"

        def _build_cits(chunk_list: List[Dict[str, Any]]) -> List[Dict[str, str]]:
            out_cits: List[Dict[str, str]] = []
            for c in chunk_list:
                out_cits.append(
                    {
                        "article_id": c.get("article_id"),
                        "chunk_id": c.get("chunk_id"),
                        "passage": (c.get("chunk_text") or "")[:460],
                        "outlet": c["outlet"],
                        "date_gregorian": c["published_date_gregorian"],
                        "date_shamsi": c["published_date_shamsi"],
                        "title": c["title_norm"],
                        "wayback_url": c["wayback_url"],
                        "rerank_score": c.get("rerank_score"),
                    }
                )
            return out_cits

        citations = _build_cits(chunks)
        analytics = state.get("analytics_result")

        # 1. Analytics / Tool route
        if analytics:
            fallback_answer = analytics.get("combined_summary") or _synthesize_analytics_answer(state["intent"], analytics)
            direct_cits = analytics.get("direct_citations") or []
            final_citations = direct_cits[:8] if direct_cits else citations

            # If the tool itself determined 0 archive coverage, NEVER call the LLM!
            if analytics.get("abstained"):
                reason = analytics.get("reason", "zero_period_coverage")
                trace.append(f"abstain:{reason}")
                return {
                    "answer": fallback_answer,
                    "llm_used": False,
                    "llm_model": "abstention-gate",
                    "abstained": True,
                    "abstain_reason": reason,
                    "grounding_report": {"checked": True, "grounded": True, "abstained": True},
                    "citations": [],
                    "trace": trace,
                }

            if analytics.get("headline_fa"):
                trace.append("deterministic_count_headline")
                return {
                    "answer": f"{analytics['headline_fa']}\n\n📊 داده‌های دقیق محاسبه‌شده (DuckDB):\n{fallback_answer}",
                    "llm_used": False,
                    "llm_model": "verified-duckdb",
                    "abstained": False,
                    "abstain_reason": "",
                    "grounding_report": {"checked": True, "grounded": True, "deterministic_headline": True},
                    "citations": final_citations,
                    "trace": trace,
                }

            trace.append("tool_answer")
            return {
                "answer": fallback_answer,
                "llm_used": False,
                "llm_model": "verified-duckdb",
                "abstained": False,
                "abstain_reason": "",
                "grounding_report": {"checked": True, "grounded": True},
                "citations": final_citations,
                "trace": trace,
            }

        # 2. Hard Zero-Coverage Gate (0 archived articles in the requested month/year/province -> NEVER call LLM!)
        temporal = extract_temporal_filter(state["question"])
        prov_match = extract_province_filter(state.get("province_filter") or state["question"])
        province_fa = prov_match[1] if prov_match else None
        scope_cnt = state.get("scope_article_count")
        period_label = temporal.get("period_label_fa") or temporal.get("period_label_en") or ""
        is_shamsi = bool(re.search(r"(?<!\d)1[34]\d\d(?!\d)", normalize_digits(state["question"])))

        def digest(items: List[Dict[str, Any]], dated: bool) -> Tuple[List[str], List[Dict[str, Any]]]:
            """One checked sentence per story. If the model's text fails the check, the newspapers' own headlines are shown."""
            docs = [{**c, "outlet_label": OUTLET_LABELS.get(c["outlet"], (c["outlet"],) * 2)[1]} for c in items]
            raw = _call_openai_compatible_llm(PROMPT_DIGEST, f"اسناد:\n{format_sources(docs)}\n\nپرسش: مهم‌ترین رویدادهای این خبرها چیست؟")
            ok = check_answer(raw, items, state["question"])[0] if raw and "NOT_IN_SOURCES" not in raw else None
            lines = [re.sub(r"^\W+", "", x) for x in ok.split("\n")] if ok else [f"{c['title_norm'].replace('[', '(').replace(']', ')')} [{i}]" for i, c in enumerate(items[:5], 1)]
            if dated:
                def tag(x: str) -> str:
                    m = re.search(r"\[([\d۰-۹]+)\]", x)
                    return f"{_fa_day(items[int(normalize_digits(m.group(1))) - 1]['published_date_gregorian'], is_shamsi, year=False)}: {x}" if m else x
                lines = [tag(x) for x in lines]
            return lines, items

        def number(parts: List[Tuple[List[str], List[Dict[str, Any]]]]) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
            """Give all parts of an answer one running list of sources."""
            cited: List[Dict[str, Any]] = []

            def ref(c: Dict[str, Any]) -> int:
                ids = [x["article_id"] for x in cited]
                if c["article_id"] not in ids:
                    cited.append(c)
                    return len(cited)
                return ids.index(c["article_id"]) + 1

            return [[re.sub(r"\[([\d۰-۹]{1,2})\]", lambda m: f"[{ref(items[int(normalize_digits(m.group(1))) - 1])}]", x) for x in lines] for lines, items in parts], cited

        nearby = state.get("nearby_chunks") or []
        if nearby and is_exact_day_digest(temporal, retrieved_all, state["question"]):
            day = _fa_day(temporal["start_date"], is_shamsi)
            where = f" درباره {prov_match[1]}" if prov_match else ""
            with ThreadPoolExecutor(2) as pool:  # the day itself and the days around it, written at the same time
                own_job = pool.submit(digest, retrieved_all, False) if retrieved_all else None
                near_job = pool.submit(digest, nearby, True)
                parts = [own_job.result() if own_job else ([], []), near_job.result()]
            (own, close), cited = number(parts)
            n = scope_cnt or 0
            head = f"از {day} {str(n).translate(_FA_DIGITS)} خبر{where} در آرشیف هست:" if n else f"از {day} خبری{where} در آرشیف نیست."
            text = "\n".join([head, *[f"* {x}" for x in own], "", *([f"خبرهای مهم{where} در روزهای نزدیک (به تاریخ نشر):", *[f"* {x}" for x in close]] if close else [])])
            trace.append(f"day_digest(own={len(own)},nearby={len(close)})")
            return {
                "answer": text, "llm_used": True, "llm_model": active_model, "abstained": False, "abstain_reason": "",
                "grounding_report": {"checked": True, "grounded": True}, "citations": _build_cits(cited), "follow_ups": [],
                "explore_filters": {"province": prov_match[0] if prov_match else None},
                "methodology_note": "خبرهای همان روز و روزهای نزدیک از آرشیف گرفته شده و هر جمله با خبر منبع مقایسه شده است." if state["lang"] == "fa" else "Stories from that day and the days around it. Every sentence was checked against its source.", "trace": trace,
            }
        if scope_cnt == 0 or not retrieved_all:
            scope_parts = []
            if period_label:
                scope_parts.append(f"بازه زمانی «{period_label}»")
            if prov_match:
                scope_parts.append(f"ولایت «{prov_match[1]}»")
            scope_str = " و ".join(scope_parts) if scope_parts else "این پرسش"
            abstain_msg = (
                f"در آرشیف فعلی " f"{corpus_total():,}" " مقاله‌ای آنارام هیچ مقاله‌ای برای " f"{scope_str}" " ثبت نشده است (۰ مقاله). "
                "برای جلوگیری از پاسخ نادرست یا تخمینی، آنارام از تولید پاسخ بدون سند خودداری کرد."
            )
            trace.append("abstain:zero_coverage")
            return {
                "answer": abstain_msg,
                "llm_used": False,
                "llm_model": "abstention-gate",
                "abstained": True,
                "abstain_reason": "zero_coverage",
                "grounding_report": {"checked": True, "grounded": True, "abstained": True, "scope_article_count": 0},
                "citations": [],
                "follow_ups": [
                    {"label": "Check archive coverage by year", "query": "What are the top topics covered across Afghanistan’s Persian-language media from 2014 to 2026?"},
                ] + ([{"label": f"Show all years for {prov_match[0]}", "query": f"Brief on {prov_match[0]} province"}] if prov_match else []),
                "explore_filters": {"province": prov_match[0] if prov_match else None},
                "methodology_note": (
                    f"Hard archive coverage gate found 0 articles matching {scope_str} across {corpus_short()}. "
                    "The generator was blocked from guessing."
                ),
                "trace": trace,
            }

        def _abstain(reason: str) -> Dict[str, Any]:
            related = [c for c in retrieved_all if (c.get("rerank_score") or -99) >= 0.0][:3]
            if temporal.get("now"):  # an old story says nothing about "currently"
                related = [c for c in retrieved_all if (c.get("rerank_score") or -99) >= -3.0 and str(c["published_date_gregorian"]) >= temporal["start_date"]][:3]
            intro = "پاسخ مستقیم این پرسش در آرشیف پیدا نشد. این خبرها به آن نزدیک‌اند:"
            if not related and not state.get("year_filter") and temporal.get("start_date") and not temporal.get("day") and not temporal.get("now"):  # perhaps it was reported at another time
                wider = _retriever.search(query=translate_query_to_afghan_persian(state["question"]), top_k=5, outlet=state.get("outlet_filter") or extract_outlet_filter(state["question"]), province_fa=province_fa, rerank_query=state["question"])
                related = [c.to_dict() for c in wider if (c.rerank_score if c.rerank_score is not None else -99) >= 0.0][:3]
            if not related and not state.get("year_filter") and temporal.get("day") and hasattr(_retriever, "top_stories"):  # the day is right, the topic was not found: show the day
                related = [c.to_dict() for c in _retriever.top_stories(outlet=state.get("outlet_filter") or extract_outlet_filter(state["question"]), province_fa=province_fa, start_date=temporal["start_date"], end_date=temporal["end_date"], limit=4)]
                intro = f"پاسخ مستقیم این پرسش در آرشیف پیدا نشد. خبرهای مهم {_fa_day(temporal['start_date'], is_shamsi)} این‌ها است:"
            closest = _build_cits(related)
            listed = "\n".join(f"* {c['title_norm']} ({str(c['published_date_gregorian'])[:4]}) [{i}]" for i, c in enumerate(related, 1))
            trace.append(f"abstain:{reason}(related={len(related)})")
            return {
                "answer": f"{intro}\n{listed}" if related else "در آرشیف خبری درباره این پرسش پیدا نشد. می‌توانید آن را با نام شخص، جای یا تاریخ دقیق‌تر بنویسید.",
                "llm_used": False,
                "llm_model": "abstention-gate",
                "abstained": True,
                "abstain_reason": reason,
                "grounding_report": {"checked": True, "grounded": True, "abstained": True},
                "citations": closest,
                "follow_ups": [],
                "explore_filters": {"q": translate_query_to_afghan_persian(state["question"])[:40]},
                "methodology_note": ("در " + corpus_short(lang="fa") + " جستجو شد؛ خبری که به این پرسش پاسخ دهد پیدا نشد." if state["lang"] == "fa" else f"Searched {corpus_short()}; no article answers this question."),
                "trace": trace,
            }

        if not relevant:
            return _abstain("no_relevant_article")

        # 3. Answer from the passages; the model must say NOT_IN_SOURCES when they do not contain the answer
        neutral = state["intent"] == "neutral_view"
        broad = is_broad_question(state["question"])
        change = not broad and not neutral and any(x.startswith("change_over_time") for x in trace)
        use = chunks[: 10 if broad or change else 4]
        citations = _build_cits(use)
        shown = [{**c, "outlet_label": OUTLET_LABELS.get(c["outlet"], (c["outlet"],) * 2)[1]} for c in use]
        system = PROMPT_NEUTRAL if neutral else (PROMPT_DIGEST if broad else PROMPT_CHANGE if change else PROMPT_ANSWER)
        raw = _call_openai_compatible_llm(system, f"اسناد:\n{format_sources(shown)}\n\nپرسش: {state['question']}", max_tokens=700 if change else 420)

        def renumber(text: str) -> Tuple[str, List[Dict[str, str]]]:
            """Only the articles the text cites, numbered in order of appearance."""
            order = list(dict.fromkeys(int(normalize_digits(n)) for n in re.findall(r"\[([\d۰-۹]{1,2})\]", text)))
            return re.sub(r"\[([\d۰-۹]{1,2})\]", lambda m: f"[{order.index(int(normalize_digits(m.group(1)))) + 1}]", text), _build_cits([use[i - 1] for i in order])

        def repair(prompt: str, sentence: str, chunk: Dict[str, Any]) -> Optional[str]:
            """One corrected version of a sentence its article does not support. The word and number check applies to it too."""
            doc = [{**chunk, "outlet_label": OUTLET_LABELS.get(chunk["outlet"], (chunk["outlet"],) * 2)[1]}]
            bare = re.sub(r"\[[^\]]*\]", "[1]", sentence)
            keep = [n for n in re.findall(r"\d+", normalize_digits(bare.replace("[1]", ""))) if not re.match(r"(?:1[34]|20)\d\d$", n) and re.search(rf"(?<!\d){n}(?!\d)", normalize_digits(chunk["chunk_text"]))]
            told = _call_openai_compatible_llm(prompt, f"سند:\n{format_sources(doc)}\n\nجمله: {bare}" + (f"\nاین عدد در سند است و باید بماند: {'، '.join(keep)}" if keep else ""), max_tokens=120)
            if not told or "NOT_IN_SOURCES" in told or "PRIVATE" in told or "\n" in told.strip():
                return None
            # «this year» of an old article means nothing to today's reader, and the figure must not get lost
            if re.search(r"سال جاری|امسال|امروز|دیروز|(?:در|طی|به) سال گذشته", told) or not set(keep) <= set(re.findall(r"\d+", normalize_digits(told))):
                return None
            return check_answer(told, [chunk], state["question"])[0]

        def partial(text: str, rep: Dict[str, Any]) -> Dict[str, Any]:
            """Not an answer, but what the archive does report about the subject. Counts as a refusal everywhere."""
            text, cits = renumber(text)
            return {**common, "answer": f"{second_check.PARTIAL_FA}\n{text}", "citations": cits, "llm_used": True, "llm_model": active_model, "abstained": True, "abstain_reason": "partial",
                    "grounding_report": {**rep, "grounded": True}, "follow_ups": [], "trace": trace + ["partial_answer"]}

        def partial_or_refuse(reason: str) -> Dict[str, Any]:
            """Before a plain refusal: do the best articles report something about the same subject?"""
            nonlocal use
            close = [c for c in use if (c.get("rerank_score") or -99) >= 0.0 and not (temporal.get("now") and str(c["published_date_gregorian"]) < temporal["start_date"])]
            if not second_check.enabled() or broad or neutral or change or not close:
                return _abstain(reason)
            docs = [{**c, "outlet_label": OUTLET_LABELS.get(c["outlet"], (c["outlet"],) * 2)[1]} for c in close]
            told = _call_openai_compatible_llm(second_check.PROMPT_PARTIAL, f"اسناد:\n{format_sources(docs)}\n\nپرسش: {state['question']}", max_tokens=200)
            if not told or "NOT_IN_SOURCES" in told or "PRIVATE" in told:
                return _abstain(reason)
            text, rep = check_answer(told, close, state["question"])
            if not text:
                return _abstain(reason)
            text, verdict, rep2 = second_check.review(state["question"], text, close, persian=persian_question)
            trace.append(f"partial({verdict},fit={rep2['fit']})")
            if verdict == "refuse" or not rep2["fit"]:
                return _abstain(reason)
            use = close
            return partial(text, {**rep, "second_check": rep2})
        short_q = (_extract_subject_term(state["question"]) or "")[:30]
        common = {
            "abstain_reason": "", "citations": citations, "explore_filters": state.get("explore_filters") or {"q": short_q},
            "follow_ups": state.get("follow_ups") or ([
                {"label": "روند پوشش در سال‌ها", "query": f"روند پوشش خبری «{short_q}»"},
                {"label": "مقایسه اطلاعات روز و ۸صبح", "query": f"مقایسه اطلاعات روز و ۸صبح درباره «{short_q}»"},
            ] if short_q and state["lang"] == "fa" else [
                {"label": "Coverage over the years", "query": f"Timeline of coverage of «{short_q}»"},
                {"label": "Compare Etilaatroz and Hasht-e Subh", "query": f"Compare Etilaatroz and Hasht-e Subh on «{short_q}»"},
            ] if short_q else []),
            "methodology_note": state.get("methodology_note") or ("در " + corpus_short(lang="fa") + " جستجو شد. هر جمله با خبری که به آن اشاره دارد مقایسه شده است." if state["lang"] == "fa" else f"Searched {corpus_short()}. Every sentence was checked against the article it cites."),
        }
        # Retry an explicit year mismatch as well as a reported lack of evidence.
        wrong_year = False
        if raw and temporal.get("year") and re.search(r"\bhow (?:many|much)\b|چند|چه تعداد|چه مقدار", state["question"], re.I):
            years = set(re.findall(r"\b(?:19|20)\d{2}\b", normalize_digits(raw)))
            wrong_year = bool(years and str(temporal["year"]) not in years)
        if raw and ("NOT_IN_SOURCES" in raw or wrong_year):
            # A fact about 2023 may be reported in 2025: look once more without the year window (never for a named month)
            if temporal.get("start_date") and not (broad or neutral or change or temporal.get("month") or temporal.get("narrow")) and not state.get("year_filter"):
                wider = _retriever.search(query=translate_query_to_afghan_persian(state["question"]), top_k=5, outlet=state.get("outlet_filter") or extract_outlet_filter(state["question"]),
                                          province_fa=province_fa, start_date=temporal["start_date"], end_date="2100-01-01", rerank_query=state["question"])
                wider = [c.to_dict() for c in wider if c.rerank_score is not None and c.rerank_score >= RERANK_FLOOR.get(getattr(c, "rerank_backend", None), RERANK_FLOOR["cpu"])]
                if wider and {c["article_id"] for c in wider} - {c["article_id"] for c in use}:
                    trace.append(f"second_look(no_year_window,top={wider[0]['rerank_score']:.2f})")
                    use = wider
                    common["retrieved_chunks"] = wider
                    trace.append("second_look_sources=" + ",".join(c["article_id"] for c in wider))
                    shown = [{**c, "outlet_label": OUTLET_LABELS.get(c["outlet"], (c["outlet"],) * 2)[1]} for c in use]
                    common["citations"] = _build_cits(use)
                    raw = _call_openai_compatible_llm(system, f"اسناد:\n{format_sources(shown)}\n\nپرسش: {state['question']}")
            if raw and "NOT_IN_SOURCES" in raw:
                return partial_or_refuse("model_not_in_sources")
        if raw and re.fullmatch(r"\W*PRIVATE\W*", raw):
            trace.append("guardrail(model)")
            return {**common, "answer": GUARD_PRIVATE_FA, "llm_used": True, "llm_model": active_model, "abstained": True, "abstain_reason": "private", "intent": "guardrail", "citations": [], "trace": trace}
        if not raw:
            return {"abstained": True, "abstain_reason": "generation_unavailable", "llm_used": False,
                    "llm_model": active_model, "trace": trace + ["abstain:generation_unavailable"],
                    "answer": "پاسخ‌گویی فعلاً در دسترس نیست. دوباره تلاش کنید.",
                    "methodology_note": "", "citations": [], "grounding_report": {"checked": False}}
        checked, g_rep = check_answer(raw, use, state["question"])
        trace.append(f"generate_grounded_answer(kept={g_rep.get('sentences_kept')},dropped={g_rep.get('sentences_dropped')})")
        if not checked and broad and not neutral:  # the stories are right, only the wording failed: show the newspapers' headlines
            lines = [f"* {c['title_norm']} [{i}]" for i, c in enumerate(use[:6], 1)]
            return {**common, "answer": "\n".join(lines), "citations": _build_cits(use[:6]), "llm_used": False, "llm_model": "verified-extractive", "abstained": False, "grounding_report": g_rep, "trace": trace + ["headlines_only"]}
        if not checked:
            out = partial_or_refuse("answer_failed_check")
            return out if out["abstain_reason"] == "partial" else {**out, "grounding_report": g_rep}
        if not broad:
            checked, verdict, second = second_check.review(state["question"], checked, use, fit=not (neutral or change), repair=repair, persian=persian_question)
            g_rep = {**g_rep, "second_check": second}
            trace.append(f"second_check({verdict},removed={len(second['removed'])},repaired={len(second.get('repaired') or [])},fit={second['fit']})")
            if verdict == "refuse":
                out = _abstain("off_question") if checked else partial_or_refuse("not_in_cited_article")
                return out if out["abstain_reason"] == "partial" else {**out, "grounding_report": g_rep}
            if verdict == "partial":
                return partial(checked, g_rep)
        if checked:  # list only the articles the answer cites, numbered in order of appearance
            checked, common["citations"] = renumber(checked)
            if temporal.get("end_date") and not state.get("year_filter"):
                later = sorted({c["date_gregorian"] for c in common["citations"]
                                if c.get("date_gregorian") and c["date_gregorian"] > temporal["end_date"]})
                if later:
                    label = "تاریخ نشر گزارش‌های بعدی" if state["lang"] == "fa" else "Later reporting published on"
                    common["methodology_note"] += f" {label} {', '.join(later)}."
        answer = checked
        return {
            **common,
            "answer": f"{NEUTRAL_HEADER_FA}\n{answer}" if neutral else answer,
            "llm_used": bool(checked), "llm_model": active_model if checked else "verified-extractive", "abstained": False,
            "grounding_report": g_rep, "trace": trace,
        }

    def dialect_critic_node(state: AnaramState) -> Dict[str, Any]:
        warnings = check_afghan_dari_dialect(state.get("answer", ""))
        trace = list(state.get("trace", []))
        trace.append("dialect_critic:PASS" if not warnings else f"dialect_critic:WARN({len(warnings)})")
        return {
            "answer": re.sub(r"(?m)^[ \t]*[*-][ \t]+", "• ", state.get("answer", "")),
            "dialect_warnings": warnings,
            "dialect_passed": len(warnings) == 0,
            "trace": trace,
        }

    def english_node(state: AnaramState) -> Dict[str, Any]:
        """English question: the checked Persian answer in English, with every number, month and source compared."""
        trace = list(state.get("trace", []))
        if state.get("lang") != "en":
            return {"trace": trace}
        if state.get("answer_en") and not state.get("abstained"):
            return {"answer": state["answer_en"], "trace": trace + ["english(written by code)"]}
        text, rep = to_english(state.get("answer", ""), state["question"], _call_openai_compatible_llm)
        return {"answer": text, "grounding_report": {**(state.get("grounding_report") or {}), "english": rep}, "trace": trace + [f"english(lines={rep['lines']},left_in_persian={rep['kept_persian']})"]}

    builder = StateGraph(AnaramState)
    builder.add_node("route_intent", route_intent_node)
    builder.add_node("verify_claims", verify_claims_node)
    builder.add_node("corpus_meta", corpus_meta_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("generate", generate_node)
    builder.add_node("dialect_critic", dialect_critic_node)
    builder.add_node("english", english_node)

    builder.add_edge(START, "route_intent")
    builder.add_conditional_edges(
        "route_intent",
        route_edge,
        {
            "verify_claims": "verify_claims",
            "corpus_meta": "corpus_meta",
            "guardrail": "guardrail",
            "execute_tools": "execute_tools",
            "retrieve": "retrieve",
        },
    )
    builder.add_edge("verify_claims", "dialect_critic")
    builder.add_edge("corpus_meta", "dialect_critic")
    builder.add_edge("guardrail", "dialect_critic")
    builder.add_conditional_edges(
        "execute_tools",
        lambda s: "generate" if (s.get("analytics_result") or {}).get("direct_citations") or (s.get("analytics_result") or {}).get("abstained") else "retrieve",
        {"generate": "generate", "retrieve": "retrieve"},
    )
    builder.add_edge("retrieve", "grade_documents")
    builder.add_edge("grade_documents", "generate")
    builder.add_edge("generate", "dialect_critic")
    builder.add_edge("dialect_critic", "english")
    builder.add_edge("english", END)

    return builder.compile()
