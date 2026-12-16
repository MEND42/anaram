from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    write_analysis_meta,
)
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

# Institutional role classifier for attributed Afghan Persian speakers
_ROLE_RULES: List[Tuple[str, re.Pattern]] = [
    ("head_of_state", re.compile(r"(رییس‌جمهور|رییس\s+جمهور|رئیس‌جمهور|رئیس\s+جمهور|نخست‌وزیر|رییس\s+اجراییه|معاون\s+اول)")),
    ("spokesperson", re.compile(r"(سخنگو|سخنگوی|دفتر\s+مطبوعاتی)")),
    ("minister_official", re.compile(r"(وزیر|سرپرست\s+وزارت|معین|معاون\s+وزارت|ریاست\s+عمومی|رییس\s+اداره|مسوول)")),
    ("governor_local", re.compile(r"(والی|ولسوال|شاروال|شهردار|شورای\s+ولایتی|مقام\s+محلی)")),
    ("security_military", re.compile(r"(قوماندان|فرمانده|جنرال|پلیس|پولیس|ارتش|اردو|امنیت\s+ملی|وزارت\s+دفاع|وزارت\s+داخله)")),
    ("taliban_official", re.compile(r"(طالبان|امارت\s+اسلامی|ذبیح‌الله\s+مجاهد|متقی|حقانی|ملا\s+برادر|ملا\s+هبت‌الله|ملا\s+یعقوب)")),
    ("diplomat_un", re.compile(r"(سفیر|نماینده\s+ویژه|سازمان\s+ملل|یوناما|ناتو|اتحادیه\s+اروپا|دبیرکل|خلیل‌زاد)")),
    ("civil_society_rights", re.compile(r"(فعال\s+حقوق|مدافع\s+حقوق|حقوق\s+بشر|حقوق\s+زنان|جامعه\s+مدنی|معترض)")),
    ("journalist_media", re.compile(r"(خبرنگار|روزنامه‌نگار|مدیرمسوول|اتحادیه\s+خبرنگاران)")),
    ("academic_analyst", re.compile(r"(استاد\s+پوهنتون|استاد\s+دانشگاه|تحلیل‌گر|تحلیلگر|آگاه\s+امور|پژوهشگر|کارشناس)")),
    ("parliament_politics", re.compile(r"(نماینده\s+مجلس|عضو\s+مجلس|ولسی\s+جرگه|مشرانو\s+جرگه|سناتور|نامزد|رهبر\s+حزب)")),
    ("citizen_witness", re.compile(r"(باشنده|شاهد\s+عینی|شهروند|ساکن|منبع\s+محلی|منابع\s+محلی|یک\s+منبع)")),
]

_SPEECH_VERBS = r"(?:گفت|گفته\s+است|می‌گوید|افزود|تاکید\s+کرد|تأکید\s+کرد|اعلام\s+کرد|تصریح\s+کرد|اظهار\s+داشت|ادعا\s+کرد|خواستار|هشدار\s+داد|خاطرنشان\s+کرد|بیان\s+کرد|نوشت|توییت\s+کرد)"

# Pattern 1: Speaker [, role] + speech verb + : «quote»
_DIRECT_PRE_RE = re.compile(
    r"(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})"
    r"(?:،\s*(?P<role>[^،\.\n«»]{4,70})،?)?\s+"
    + _SPEECH_VERBS
    + r"\s*(?:که)?\s*:?\s*«(?P<quote>[^»]{12,420})»",
    re.UNICODE,
)

# Pattern 2: «quote» + به گفته/از زبان Speaker
_DIRECT_POST_RE = re.compile(
    r"«(?P<quote>[^»]{12,420})»\s*(?:را\s+)?(?:به\s+گفته|به‌گفته|به\s+نقل\s+از)?\s*"
    r"(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})\s+"
    + _SPEECH_VERBS,
    re.UNICODE,
)

# Pattern 3: Reported speech "Speaker [, role] گفت که <clause>."
_REPORTED_RE = re.compile(
    r"(?:^|[\.\n؛])\s*(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})"
    r"(?:،\s*(?P<role>[^،\.\n]{4,70})،?)?\s+"
    + _SPEECH_VERBS
    + r"\s+که\s+(?P<quote>[^\.\n]{18,320})",
    re.UNICODE,
)

# Response / quoting-whom cues inside the quote or context
_REPLY_TARGET_RE = re.compile(
    r"(?:در\s+واکنش\s+به|در\s+پاسخ\s+به|خطاب\s+به|علیه|درباره|از)\s+"
    r"(?P<target>طالبان|حکومت|اشرف\s+غنی|حامد\s+کرزی|عبدالله\s+عبدالله|امریکا|پاکستان|ایران|سازمان\s+ملل|ناتو|داعش|وزارت\s+[\u0600-\u06ff\u200c]+|کابل|شورای\s+عالی\s+صلح)",
    re.UNICODE,
)

# A speaker must be a known person, a titled or role-described name, or an institution. Anything else is dropped:
# a wrong name on a quote is worse than a missing quote.
_HONORIFIC = r"(?:آقای|خانم|بانو|داکتر|دکتر|جنرال|جنرل|دگروال|سمونوال|مولوی|ملا|مفتی|قاری|شیخ|استاد|پوهاند|پوهنوال|انجنیر|مهندس|حاجی|الحاج|قاضی|مارشال|سناتور|سفیر)"
_INSTITUTION = re.compile(
    r"^(?:وزارت|ریاست|اداره|کمیسیون|کمیته|سازمان|شورای|اتحادیه|بانک|قوماندانی|فرماندهی|ستره محکمه|دادگاه عالی|لوی سارنوالی|دادستانی|ارگ|دفتر|صندوق|انجمن|کمیساریای|برنامه جهانی|جبهه|حزب|"
    r"یوناما|یونیسف|اوچا|ناتو|داعش|طالبان|پنتاگون|دیده‌بان|عفو|صلیب سرخ|هلال احمر|شهرداری|شاروالی|پولیس|امنیت ملی|نهاد|مرکز|بنیاد|موسسه|مؤسسه|نی)(?=$|[\s\u200c])"
)
_ANON = re.compile(r"(?:^|\s)(?:یک )?(?:منبع|منابع|باشنده|باشنده‌گان|باشندگان|شاهدان|شاهد|شهروندان|شهروند|معترضان|خانواده|خانواده‌ها)(?:$|[\s\u200c])")
_NOT_NAME = set("""در به از که این آن با بر تا اما ولی اگر چون هم نیز همچنان هم‌چنان همچنین هم‌چنین او وی آن‌ها آنها آنان ایشان یک دو سه همه برخی بعضی شماری طی پس پیش قبل بعد روز ماه سال امروز دیروز هفته گزارش خبر
حال همین همان چنین جریان باره مورد ادامه پایان آغاز ضمن حالی نقل گفته سخنان سخنرانی نشست خبری مصاحبه گفت‌وگو صفحه پیام اعلامیه خبرنامه بیانیه توییت ایکس فیسبوک روزنامه اطلاعات صبح رادیو آزادی نهاد وزارت کشور
دیگر جدید قبلی شده است بود شد کرد کرده دارد می‌شود واگذار می‌کند میکند خیر یا رسما رسماً مشترک تازه اخیر پیشین سابق مسوول مسئول مقام مقام‌ها مسئولان مسوولان سخنگو سخنگوی رییس رئیس معاون عضو وزیر والی فرمانده قوماندان شنبه یک‌شنبه دوشنبه سه‌شنبه چهارشنبه پنج‌شنبه پنجشنبه جمعه یکشنبه""".split())
_SURNAMES = {
    "غنی": "اشرف غنی", "کرزی": "حامد کرزی", "خلیل‌زاد": "زلمی خلیلزاد", "خلیلزاد": "زلمی خلیلزاد", "محب": "حمدالله محب", "اتمر": "حنیف اتمر", "دانش": "سرور دانش",
    "متقی": "امیرخان متقی", "مجاهد": "ذبیح‌الله مجاهد", "حکمتیار": "گلبدین حکمتیار", "بنت": "ریچارد بنت", "گوترش": "آنتونیو گوترش", "بایدن": "جو بایدن", "ترامپ": "دونالد ترامپ", "ترمپ": "دونالد ترامپ",
    "دوستم": "عبدالرشید دوستم", "عبدالله": "عبدالله عبدالله", "محقق": "محمد محقق", "خلیلی": "کریم خلیلی", "سیاف": "عبدرب الرسول سیاف", "اوتونبایوا": "رزا اوتونبایوا",
}
_KNOWN_ROLES = {
    "اشرف غنی": "head_of_state", "حامد کرزی": "head_of_state", "عبدالله عبدالله": "head_of_state", "سرور دانش": "head_of_state", "امرالله صالح": "head_of_state", "حمدالله محب": "security_military", "حنیف اتمر": "minister_official",
    "ذبیح‌الله مجاهد": "taliban_official", "امیرخان متقی": "taliban_official", "هبت‌الله آخندزاده": "taliban_official", "ملا عبدالغنی برادر": "taliban_official", "سراج‌الدین حقانی": "taliban_official", "ملا محمد یعقوب": "taliban_official",
    "ملا حسن آخند": "taliban_official", "شیرمحمد عباس استانکزی": "taliban_official", "زلمی خلیلزاد": "diplomat_un", "آنتونیو گوترش": "diplomat_un", "ریچارد بنت": "diplomat_un", "رزا اوتونبایوا": "diplomat_un", "توماس وست": "diplomat_un",
    "جو بایدن": "foreign_leader", "دونالد ترامپ": "foreign_leader", "عمران خان": "foreign_leader", "شهباز شریف": "foreign_leader", "ولادیمیر پوتین": "foreign_leader", "ابراهیم رئیسی": "foreign_leader", "حسن روحانی": "foreign_leader",
    "گلبدین حکمتیار": "parliament_politics", "محمد محقق": "parliament_politics", "کریم خلیلی": "parliament_politics", "عبدالرشید دوستم": "parliament_politics", "عطامحمد نور": "parliament_politics", "احمد مسعود": "parliament_politics",
}
ANONYMOUS_SPEAKER = "منبع یا باشنده بی‌نام"


_NOT_NAME_TAIL = set("هم‌چنان همچنان هم‌چنین همچنین هر چند نیز هم که را در به از با بر و اما امروز دیروز گفته سپس دیگر بار اخیرا اخیراً رسما رسماً تازه کشور مشترک".split())


def _tidy_institution(name: str) -> str:
    """One name per institution: «وزارت خارجه‌ی طالبان», «وزارت امور خارجه طالبان» -> «وزارت خارجه طالبان»."""
    n = re.sub(r"(?<=[هی])‌(?:ی|ئ)(?=\s|$)", "", name)
    n = re.sub(r"^وزارت\s+(?:امور\s+)", "وزارت ", n)
    n = re.sub(r"\s+ملی$", "", n) if n.startswith("وزارت دفاع") else n
    return {"سازمان ملل متحد": "سازمان ملل", "سازمان صحی جهان": "سازمان جهانی صحت", "کمیسیون انتخابات": "کمیسیون مستقل انتخابات", "کمیسیون حقوق بشر": "کمیسیون مستقل حقوق بشر"}.get(n, n)


def _known_person(text: str) -> Optional[str]:
    from anaram.nlp_ner import CANONICAL_PERSONS

    for fa, _, pat in CANONICAL_PERSONS:
        if re.search(rf"(?<![\u0621-\u06d3])(?:{pat})(?![\u0621-\u06d3])", text):
            return fa
    return None


def _name_ok(toks: List[str]) -> bool:
    return bool(toks) and all((w not in _NOT_NAME or (i and w == "ولی")) and 2 <= len(w) <= 16 and not w.startswith("می‌") and not w.endswith(("‌اند", "‌است", "‌های", "‌ها")) and not re.search(r"\d", w) for i, w in enumerate(toks))


def _clean_speaker(raw: str, role_hint: str = "") -> Optional[str]:
    s = normalize_dari(raw or "").strip(" ،:؛«».-")
    if not s:
        return None
    # drop trailing words that belong to the sentence, not the name ("وزارت زراعت هم‌چنان", "آقای همایون هر چند")
    words = s.split()
    while words and (words[-1] in _NOT_NAME_TAIL or words[-1].startswith("می‌")):
        words.pop()
    s = " ".join(words)
    if not s:
        return None
    known = _known_person(s)
    if known:
        return known
    m = re.search(rf"{_HONORIFIC}\s+(.+)$", s)
    if m:
        toks = m.group(1).split()[:3]
        if _name_ok(toks):
            if len(toks) == 1 and toks[0] in _SURNAMES:
                return _SURNAMES[toks[0]]
            return s[m.start():] if len(toks) > 1 or not s[m.start():].startswith(("آقای", "خانم")) else s[m.start():]
    toks = s.split()
    for i in range(len(toks)):  # an institution may follow a few leading words ("امروز وزارت صحت")
        tail = " ".join(toks[i:])
        if _INSTITUTION.search(tail):
            tail = _tidy_institution(tail)
            return tail if len(tail.split()) > 1 or tail in ("یوناما", "یونیسف", "اوچا", "ناتو", "داعش", "طالبان", "ارگ", "پنتاگون") else None
    if _ANON.search(s):
        return ANONYMOUS_SPEAKER
    while toks and toks[0] in _NOT_NAME:
        toks.pop(0)
    # a bare two- or three-word name counts only when the text also states the person's role
    if 2 <= len(toks) <= 3 and _name_ok(toks) and any(pat.search(role_hint) for _, pat in _ROLE_RULES):
        return " ".join(toks)
    return None


def _infer_speaker_role(speaker: str, role_hint: str, context: str = "") -> str:
    """Role from the known-person list, else from the speaker's own description. Never from nearby text."""
    if speaker in _KNOWN_ROLES:
        return _KNOWN_ROLES[speaker]
    if speaker == ANONYMOUS_SPEAKER:
        return "citizen_witness"
    combined = f"{speaker} {role_hint}"
    if re.search(r"طالبان|امارت اسلامی", combined):
        return "taliban_official"
    for role_key, pat in _ROLE_RULES:
        if pat.search(combined):
            return role_key
    if _INSTITUTION.search(speaker):
        return "government_institution" if re.match(r"وزارت|ریاست|اداره|کمیسیون|شهرداری|شاروالی|ارگ|دادگاه|ستره|لوی|دادستانی|بانک مرکزی", speaker) else "organisation"
    return "unknown"


_SPEECH_VERB_CHECK_RE = re.compile(_SPEECH_VERBS, re.UNICODE)

# Fast anchor-based direct quote regex: find «quote» first (zero backtracking!), then look left/right
_GUILLEMET_RE = re.compile(r"«(?P<quote>[^»]{12,420})»", re.UNICODE)
_LEFT_ATTRIB_RE = re.compile(
    r"(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})"
    r"(?:،\s*(?P<role>[^،\.\n«»]{4,70})،?)?\s+"
    + _SPEECH_VERBS
    + r"\s*(?:که)?\s*:?\s*$",
    re.UNICODE,
)
_RIGHT_ATTRIB_RE = re.compile(
    r"^\s*(?:را\s+)?(?:به\s+گفته|به‌گفته|به\s+نقل\s+از)?\s*"
    r"(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})\s+"
    + _SPEECH_VERBS,
    re.UNICODE,
)
_REPORTED_VERB_RE = re.compile(
    r"(?P<verb>" + _SPEECH_VERBS + r")\s+که\s+(?P<quote>[^\.\n«»]{18,320})",
    re.UNICODE,
)
_LEFT_SPEAKER_RE = re.compile(
    r"(?:^|[\.\n؛،:])\s*(?P<speaker>[\u0600-\u06ff\u200c]{2,22}(?:\s+[\u0600-\u06ff\u200c]{2,22}){0,3})"
    r"(?:،\s*(?P<role>[^،\.\n]{4,70})،?)?\s*$",
    re.UNICODE,
)


def extract_quotes_from_article(title_norm: str, body_norm: str, max_quotes: int = 8) -> List[Dict[str, Any]]:
    """Extract direct & reported quotes with speaker, institutional role, character offsets, and reply target.

    Anchor-based O(N) scanning around `«...»` and speech verbs prevents regex backtracking on 100K+ articles.
    """
    text = normalize_dari((body_norm or "")[:3500])
    if not text:
        return []
    found: List[Dict[str, Any]] = []
    used_spans: List[Tuple[int, int]] = []

    def _record(sp_raw: str, role_hint: str, quote_raw: str, q_start: int, q_end: int, qtype: str) -> None:
        if len(found) >= max_quotes:
            return
        if any(not (q_end <= s or q_start >= e) for s, e in used_spans):
            return
        sp = _clean_speaker(sp_raw, role_hint)
        if not sp:
            return
        quote_txt = quote_raw.strip()
        if len(quote_txt) < 14:
            return
        ctx = text[max(0, q_start - 110) : min(len(text), q_end + 60)]
        role = _infer_speaker_role(sp, role_hint.strip(), ctx)
        rt_m = _REPLY_TARGET_RE.search(ctx)
        reply_target = normalize_dari(rt_m.group("target")) if rt_m else ""
        if reply_target == sp:
            reply_target = ""
        found.append(
            {
                "speaker": sp,
                "speaker_role": role,
                "role_text": role_hint.strip()[:100],
                "quote_type": qtype,
                "quote_text": quote_txt[:360],
                "span_start": int(q_start),
                "span_end": int(q_end),
                "reply_target": reply_target,
            }
        )
        used_spans.append((q_start, q_end))

    # 1. Direct guillemet quotes (only if `«` exists in text)
    if "«" in text:
        for gm in _GUILLEMET_RE.finditer(text):
            if len(found) >= max_quotes:
                break
            q_start, q_end = gm.start("quote"), gm.end("quote")
            left_win = text[max(0, gm.start() - 120) : gm.start()]
            lm = _LEFT_ATTRIB_RE.search(left_win)
            if lm:
                _record(lm.group("speaker"), lm.groupdict().get("role") or "", gm.group("quote"), q_start, q_end, "direct_guillemet")
                continue
            right_win = text[gm.end() : min(len(text), gm.end() + 90)]
            rm = _RIGHT_ATTRIB_RE.search(right_win)
            if rm:
                _record(rm.group("speaker"), "", gm.group("quote"), q_start, q_end, "direct_guillemet")

    # 2. Reported speech anchored on "<speech_verb> که ..." (fast linear scan!)
    if len(found) < max_quotes and "که" in text and _SPEECH_VERB_CHECK_RE.search(text):
        for vm in _REPORTED_VERB_RE.finditer(text):
            if len(found) >= max_quotes:
                break
            left_win = text[max(0, vm.start() - 110) : vm.start()]
            sm = _LEFT_SPEAKER_RE.search(left_win)
            if sm:
                _record(
                    sm.group("speaker"),
                    sm.groupdict().get("role") or "",
                    vm.group("quote"),
                    vm.start("quote"),
                    vm.end("quote"),
                    "reported_speech",
                )

    return found


def build_quotes_and_network(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    max_quotes_per_article: int = 6,
) -> Dict[str, Any]:
    """A3: Extract attributed quotes with speaker, role & exact offsets + build quote/response network."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A3 Quotes extraction.")

    quote_rows: List[Dict[str, Any]] = []
    outlet_speaker_edges: Counter = Counter()
    speaker_target_edges: Counter = Counter()
    speaker_roles: Dict[str, Counter] = {}
    speaker_eras: Dict[str, Counter] = {}

    for r in df[df["published_date_gregorian"].astype(str) >= "2014-01-01"].to_dict("records"):
        aid = str(r["article_id"])
        outlet = str(r["outlet"])
        year = int(r["year"]) if pd.notna(r["year"]) else 0
        dg = str(r["published_date_gregorian"] or "")
        era = str(r.get("era") or ("post_2021" if dg >= "2021-08-15" else "pre_2021"))

        qs = extract_quotes_from_article(str(r["title_norm"] or ""), str(r["body_norm"] or ""), max_quotes=max_quotes_per_article)
        for q in qs:
            sp = q["speaker"]
            quote_rows.append(
                {
                    "article_id": aid,
                    "outlet": outlet,
                    "year": year,
                    "published_date_gregorian": dg,
                    "era": era,
                    **q,
                }
            )
            outlet_speaker_edges[(outlet, sp)] += 1
            if q["reply_target"]:
                speaker_target_edges[(sp, q["reply_target"], era)] += 1
            speaker_roles.setdefault(sp, Counter())[q["speaker_role"]] += 1
            speaker_eras.setdefault(sp, Counter())[era] += 1

    out_dir = analysis_dir("quotes", data_dir=data_dir)
    quotes_df = pd.DataFrame(quote_rows)
    if not quotes_df.empty:
        pq.write_table(pa.Table.from_pandas(quotes_df, preserve_index=False), out_dir / "quotes.parquet", compression="zstd")
    else:
        empty_s = pa.schema([
            ("article_id", pa.string()), ("outlet", pa.string()), ("year", pa.int64()),
            ("published_date_gregorian", pa.string()), ("era", pa.string()), ("speaker", pa.string()),
            ("speaker_role", pa.string()), ("role_text", pa.string()), ("quote_type", pa.string()),
            ("quote_text", pa.string()), ("span_start", pa.int64()), ("span_end", pa.int64()), ("reply_target", pa.string()),
        ])
        pq.write_table(pa.Table.from_pylist([], schema=empty_s), out_dir / "quotes.parquet", compression="zstd")

    # Speaker stats table
    sp_rows = []
    for sp, era_c in speaker_eras.items():
        top_role = speaker_roles[sp].most_common(1)[0][0]
        pre_n = int(era_c.get("pre_2021", 0))
        post_n = int(era_c.get("post_2021", 0))
        sp_rows.append(
            {
                "speaker": sp,
                "primary_role": top_role,
                "total_quotes": pre_n + post_n,
                "pre_2021_quotes": pre_n,
                "post_2021_quotes": post_n,
            }
        )
    sp_df = pd.DataFrame(sp_rows).sort_values("total_quotes", ascending=False) if sp_rows else pd.DataFrame()
    if not sp_df.empty:
        pq.write_table(pa.Table.from_pandas(sp_df, preserve_index=False), out_dir / "speaker_stats.parquet", compression="zstd")

    # Quote network edges (who quotes / responds to whom)
    net_rows = [
        {"edge_type": "speaker_responds_to", "source": sp, "target": tgt, "era": era, "weight": int(w)}
        for (sp, tgt, era), w in speaker_target_edges.items()
    ] + [
        {"edge_type": "outlet_quotes_speaker", "source": out, "target": sp, "era": "all", "weight": int(w)}
        for (out, sp), w in outlet_speaker_edges.items()
        if w >= (3 if len(df) >= 200 else 1)
    ]
    net_df = pd.DataFrame(net_rows).sort_values("weight", ascending=False) if net_rows else pd.DataFrame()
    if not net_df.empty:
        pq.write_table(pa.Table.from_pandas(net_df, preserve_index=False), out_dir / "quote_network_edges.parquet", compression="zstd")

    role_dist = {str(k): int(v) for k, v in quotes_df["speaker_role"].value_counts().to_dict().items()} if not quotes_df.empty else {}
    top_resp = [
        {"speaker": sp, "target": tgt, "era": era, "weight": int(w)}
        for (sp, tgt, era), w in speaker_target_edges.most_common(40)
    ]

    summary = {
        "total_quotes_extracted": int(len(quotes_df)),
        "unique_speakers": int(len(sp_df)),
        "direct_guillemet_quotes": int((quotes_df["quote_type"] == "direct_guillemet").sum()) if not quotes_df.empty else 0,
        "reported_speech_quotes": int((quotes_df["quote_type"] == "reported_speech").sum()) if not quotes_df.empty else 0,
        "role_distribution": role_dist,
        "top_speakers": sp_df.head(30).to_dict(orient="records") if not sp_df.empty else [],
        "top_response_edges": top_resp,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="quotes",
        method="Persian (Afghanistan) guillemet («...») + reported-speech attribution extractor with institutional role rules, exact character offsets, and speaker-response / outlet-speaker quotation network",
        parameters={"max_quotes_per_article": max_quotes_per_article},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Speaker prominence reflects quoted sources in the sampled Persian-language outlets in Afghanistan; outlets with larger archived volume contribute more total quotes unless normalized per outlet.",
        validation_status="none",
        limits_note="Speakers are known persons, titled names, names with a stated role, or institutions; unnamed sources are grouped; everything else is dropped. Coreference resolution for pronouns ('او گفت' / 'وی افزود') is intentionally skipped to avoid false speaker attribution; only explicit named/titled speakers are extracted.",
        artifacts=["quotes.parquet", "speaker_stats.parquet", "quote_network_edges.parquet", "summary.json", "meta.json"],
        extra={
            "total_quotes": int(len(quotes_df)),
            "unique_speakers": int(len(sp_df)),
            "response_edges": len(speaker_target_edges),
        },
        data_dir=data_dir,
    )
    logger.info("A3 complete: %d quotes from %d unique speakers (%d response edges)", len(quotes_df), len(sp_df), len(speaker_target_edges))
    return {"summary": summary, "meta": meta}
