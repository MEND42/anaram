from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.analytics import AFGHAN_PROVINCES_CORE as AFGHAN_PROVINCES
from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import PERSIAN_STOPWORDS, load_dedup_articles_df, nlp_dir
from anaram.normalize import AFGHAN_SHAMSI_NAMES, normalize_dari

logger = logging.getLogger(__name__)

# Canonical Afghan & International Persons: (canonical_fa, canonical_en, regex_pattern)
CANONICAL_PERSONS: List[Tuple[str, str, str]] = [
    ("اشرف غنی", "Ashraf Ghani", r"(محمد\s*اشرف\s*غنی|اشرف\s*غنی)"),
    ("حامد کرزی", "Hamid Karzai", r"حامد\s*کرزی"),
    ("عبدالله عبدالله", "Abdullah Abdullah", r"(عبدالله\s*عبدالله|داکتر\s*عبدالله)"),
    ("زلمی خلیلزاد", "Zalmay Khalilzad", r"زلمی\s*خلیل‌?زاد"),
    ("هبت‌الله آخندزاده", "Hibatullah Akhundzada", r"(هبت‌?الله\s*آخندزاده|هیبت‌?الله\s*آخندزاده)"),
    ("ملا عبدالغنی برادر", "Mullah Abdul Ghani Baradar", r"(ملا\s*عبدالغنی\s*برادر|ملا\s*برادر|عبدالغنی\s*برادر)"),
    ("سراج‌الدین حقانی", "Sirajuddin Haqqani", r"سراج‌?الدین\s*حقانی"),
    ("ملا محمد یعقوب", "Mullah Mohammad Yaqoob", r"(ملا\s*محمد\s*یعقوب|ملا\s*یعقوب|یعقوب\s*مجاهد)"),
    ("امیرخان متقی", "Amir Khan Muttaqi", r"امیر\s*خان\s*متقی"),
    ("ذبیح‌الله مجاهد", "Zabihullah Mujahid", r"ذبیح‌?الله\s*مجاهد"),
    ("احمد مسعود", "Ahmad Massoud", r"احمد\s*مسعود"),
    ("امرالله صالح", "Amrullah Saleh", r"امرالله\s*صالح"),
    ("عطامحمد نور", "Atta Mohammad Noor", r"عطا\s*محمد\s*نور"),
    ("عبدالرشید دوستم", "Abdul Rashid Dostum", r"(عبدالرشید\s*دوستم|مارشال\s*دوستم|جنرال\s*دوستم)"),
    ("گلبدین حکمتیار", "Gulbuddin Hekmatyar", r"گلبدین\s*حکمتیار"),
    ("محمد محقق", "Mohammad Mohaqiq", r"(محمد\s*محقق|حاجی\s*محقق)"),
    ("کریم خلیلی", "Karim Khalili", r"(محمد\s*کریم\s*خلیلی|کریم\s*خلیلی)"),
    ("صلاح‌الدین ربانی", "Salahuddin Rabbani", r"صلاح‌?الدین\s*ربانی"),
    ("حنیف اتمر", "Hanif Atmar", r"(محمد\s*حنیف\s*اتمر|حنیف\s*اتمر)"),
    ("رحمت‌الله نبیل", "Rahmatullah Nabil", r"رحمت‌?الله\s*نبیل"),
    ("سرور دانش", "Sarwar Danish", r"سرور\s*دانش"),
    ("حمدالله محب", "Hamdullah Mohib", r"حمدالله\s*محب"),
    ("بشیر احمد ته‌ینج", "Bashir Ahmad Tahyenj", r"ته‌?ینج"),
    ("اسماعیل خان", "Ismail Khan", r"اسماعیل\s*خان"),
    ("عبدرب الرسول سیاف", "Abdul Rasul Sayyaf", r"(عبدرب\s*الرسول\s*سیاف|استاد\s*سیاف)"),
    ("ملا حسن آخند", "Mullah Hasan Akhund", r"(ملا\s*محمد\s*حسن\s*آخند|ملا\s*حسن\s*آخند)"),
    ("شیرمحمد عباس استانکزی", "Sher Mohammad Abbas Stanikzai", r"(عباس\s*استانکزی|عباس\s*ستنکزی)"),
    ("جو بایدن", "Joe Biden", r"(جو\s*بایدن|بایدن)"),
    ("دونالد ترامپ", "Donald Trump", r"(دونالد\s*ترامپ|ترامپ)"),
    ("عمران خان", "Imran Khan", r"عمران\s*خان"),
    ("شهباز شریف", "Shehbaz Sharif", r"شهباز\s*شریف"),
    ("ولادیمیر پوتین", "Vladimir Putin", r"(ولادیمیر\s*پوتین|پوتین)"),
    ("آنتونیو گوترش", "Antonio Guterres", r"(آنتونیو\s*گوترش|گوترش)"),
    ("ریچارد بنت", "Richard Bennett", r"ریچارد\s*بنت"),
    ("رزا اوتونبایوا", "Roza Otunbayeva", r"(رزا\s*اوتونبایوا|روزا\s*اوتونبایوا)"),
    ("توماس وست", "Thomas West", r"(توماس\s*وست|تام\s*وست)"),
    ("ابراهیم رئیسی", "Ebrahim Raisi", r"ابراهیم\s*رئیسی"),
    ("حسن روحانی", "Hassan Rouhani", r"حسن\s*روحانی"),
    ("مسعود پزشکیان", "Masoud Pezeshkian", r"مسعود\s*پزشکیان"),
]

# Canonical Organizations & Institutions
CANONICAL_ORGS: List[Tuple[str, str, str]] = [
    ("طالبان", "Taliban", r"طالبان"),
    ("داعش", "ISIS-K (Daesh)", r"(داعش|دولت\s*اسلامی\s*شاخه\s*خراسان)"),
    ("سازمان ملل متحد", "United Nations", r"(سازمان\s*ملل|ملل\s*متحد)"),
    ("یوناما", "UNAMA", r"یوناما"),
    ("شورای امنیت", "UN Security Council", r"شورای\s*امنیت"),
    ("ناتو", "NATO", r"ناتو"),
    ("جبهه مقاومت ملی", "National Resistance Front", r"جبهه\s*مقاومت\s*ملی"),
    ("جبهه آزادی افغانستان", "Afghanistan Freedom Front", r"جبهه\s*آزادی"),
    ("ولسی جرگه / پارلمان", "Parliament / Wolesi Jirga", r"(ولسی\s*جرگه|پارلمان|شورای\s*ملی|مشرانو\s*جرگه)"),
    ("کمیسیون مستقل انتخابات", "Independent Election Commission", r"کمیسیون\s*(مستقل\s*)?انتخابات"),
    ("کمیسیون حقوق بشر", "Human Rights Commission", r"کمیسیون\s*(مستقل\s*)?حقوق\s*بشر"),
    ("د افغانستان بانک", "Central Bank (DAB)", r"(د\s*افغانستان\s*بانک|بانک\s*مرکزی)"),
    ("بانک جهانی", "World Bank", r"بانک\s*جهانی"),
    ("یونیسف", "UNICEF", r"(یونیسف|صندوق\s*وجهی\s*اطفال)"),
    ("سازمان جهانی صحت", "WHO", r"(سازمان\s*جهانی\s*صحت|سازمان\s*بهداشت\s*جهانی)"),
    ("برنامه جهانی غذا", "WFP", r"برنامه\s*جهانی\s*غذا"),
    ("عفو بین‌الملل", "Amnesty International", r"(عفو\s*بین‌الملل|سازمان\s*عفو\s*بین‌الملل)"),
    ("دیده‌بان حقوق بشر", "Human Rights Watch", r"دیده‌?بان\s*حقوق\s*بشر"),
    ("دادگاه بین‌المللی جرایم", "ICC", r"(دادگاه\s*بین‌المللی\s*جرایم|محکمه\s*بین‌المللی\s*جرایم)"),
    ("اتحادیه اروپا", "European Union", r"اتحادیه\s*اروپا"),
    ("تحریک طالبان پاکستان", "TTP", r"(تحریک\s*طالبان\s*پاکستان|تی‌?تی‌?پی)"),
    ("القاعده", "Al-Qaeda", r"القاعده"),
    ("وزارت معارف", "Ministry of Education", r"وزارت\s*معارف"),
    ("وزارت تحصیلات عالی", "Ministry of Higher Education", r"وزارت\s*تحصیلات\s*عالی"),
    ("وزارت امر به معروف", "Ministry of Vice & Virtue", r"وزارت\s*امر\s*به\s*معروف"),
    ("وزارت خارجه", "Ministry of Foreign Affairs", r"وزارت\s*(امور\s*)?خارجه"),
    ("وزارت داخله", "Ministry of Interior", r"وزارت\s*(امور\s*)?داخله"),
    ("وزارت دفاع", "Ministry of Defense", r"وزارت\s*دفاع"),
    ("وزارت صحت عامه", "Ministry of Public Health", r"وزارت\s*صحت(\s*عامه)?"),
    ("پوهنتون کابل", "Kabul University", r"(پوهنتون\s*کابل|دانشگاه\s*کابل)"),
    ("اردوی ملی", "Afghan National Army", r"(اردوی\s*ملی|نیروهای\s*امنیتی\s*و\s*دفاعی)"),
    ("شورای عالی مصالحه", "High Council for National Reconciliation", r"شورای\s*عالی\s*(مصالحه|صلح)"),
    ("سازمان همکاری اسلامی", "OIC", r"سازمان\s*همکاری\s*اسلامی"),
]

# Key Geopolitical Locations beyond the 34 Afghan provinces
EXTRA_LOCATIONS: List[Tuple[str, str, str]] = [
    ("پاکستان", "Pakistan", r"(پاکستان|اسلام‌آباد|پشاور|کویته)"),
    ("ایران", "Iran", r"(ایران|تهران|مشهد)"),
    ("امریکا", "United States", r"(ایالات\s*متحده|امریکا|آمریکا|واشنگتن)"),
    ("چین", "China", r"(چین|پکن|بیجینگ)"),
    ("روسیه", "Russia", r"(روسیه|مسکو)"),
    ("قطر / دوحه", "Qatar / Doha", r"(قطر|دوحه)"),
    ("هند", "India", r"(هند|هندوستان|دهلی\s*نو)"),
    ("ترکیه", "Turkey", r"(ترکیه|انقره|استانبول)"),
    ("ازبکستان", "Uzbekistan", r"(ازبکستان|تاشکند)"),
    ("تاجیکستان", "Tajikistan", r"(تاجیکستان|دوشنبه)"),
    ("آلمان", "Germany", r"(آلمان|جرمنی|برلین)"),
    ("بریتانیا", "United Kingdom", r"(بریتانیا|انگلستان|لندن)"),
    ("عربستان سعودی", "Saudi Arabia", r"(عربستان\s*سعودی|ریاض)"),
    ("امارات متحده عربی", "UAE", r"(امارات\s*متحده\s*عربی|دبی|ابوظبی)"),
]

# Dynamic honorific-based person pattern (catches lesser-known figures not in canonical roster)
_HONORIFIC_PERSON_RE = re.compile(
    r"(?:داکتر|مولوی|جنرال|پوهاند|سفیر|والی|وزیر)\s+([\u0600-\u06ff\u200c]{3,14}\s+[\u0600-\u06ff\u200c]{3,16})"
)

# Shamsi & Gregorian explicit historical date extraction (e.g., "15 اگست 2021", "24 اسد 1400", "حمل 1402")
_SHAMSI_MONTHS_PAT = "|".join(m for m in AFGHAN_SHAMSI_NAMES if m)
_GREG_MONTHS_PAT = "جنوری|فبروری|مارچ|اپریل|می|جون|جولای|اگست|سپتمبر|اکتوبر|نومبر|دسمبر|ژانویه|فوریه|آوریل|ژوئن|ژوئیه|اوت|سپتامبر|اکتبر|نوامبر|دسامبر"
_DATE_RE = re.compile(
    rf"(?:\b\d{{1,2}}\s+)?(?:{_SHAMSI_MONTHS_PAT})\s+1[34]\d{{2}}|"
    rf"(?:\b\d{{1,2}}\s+)?(?:{_GREG_MONTHS_PAT})\s+20[12]\d"
)


def _compile_gazetteer() -> List[Tuple[str, str, str, re.Pattern]]:
    items: List[Tuple[str, str, str, re.Pattern]] = []
    for fa, en, pat in CANONICAL_PERSONS:
        items.append((fa, en, "PERSON", re.compile(rf"(?<![\u0600-\u06ff])(?:{pat})(?![\u0600-\u06ff])")))
    for fa, en, pat in CANONICAL_ORGS:
        items.append((fa, en, "ORG", re.compile(rf"(?<![\u0600-\u06ff])(?:{pat})(?![\u0600-\u06ff])")))
    for en, fa, pat in AFGHAN_PROVINCES:
        items.append((fa, en, "LOC", re.compile(rf"(?<![\u0600-\u06ff])(?:{pat})(?![\u0600-\u06ff])")))
    for fa, en, pat in EXTRA_LOCATIONS:
        items.append((fa, en, "LOC", re.compile(rf"(?<![\u0600-\u06ff])(?:{pat})(?![\u0600-\u06ff])")))
    return items


def extract_entities_from_text(
    text: str,
    gazetteer: Optional[List[Tuple[str, str, str, re.Pattern]]] = None,
) -> List[Tuple[str, str, str]]:
    """Extract unique (canonical_fa, canonical_en, entity_type) entities from normalized Afghan Persian text."""
    norm = normalize_dari(text)
    gaz = gazetteer or _compile_gazetteer()
    found: Dict[Tuple[str, str], str] = {}
    for fa, en, etype, pat in gaz:
        if pat.search(norm):
            found[(fa, etype)] = en

    # Extract explicit date expressions (up to 3 per article to keep table focused)
    date_hits = _DATE_RE.findall(norm)
    for d in list(dict.fromkeys(date_hits))[:3]:
        clean_d = re.sub(r"\s+", " ", d).strip()
        if clean_d:
            found[(clean_d, "DATE")] = clean_d

    # Discover additional titled persons if not already captured and clean of stopwords
    for m in _HONORIFIC_PERSON_RE.finditer(norm):
        cand = m.group(1).strip()
        parts = cand.split()
        if len(parts) == 2 and parts[0] not in PERSIAN_STOPWORDS and parts[1] not in PERSIAN_STOPWORDS:
            if not any(cand in k[0] or k[0] in cand for k in found if k[1] == "PERSON"):
                found[(cand, "PERSON")] = cand

    return [(fa, en, etype) for (fa, etype), en in found.items()]


def build_ner_and_cooccurrence(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_dynamic_person_freq: int = 12,
    top_graph_nodes: int = 42,
    top_graph_edges: int = 120,
) -> Dict[str, Any]:
    """Extract PERSON/ORG/LOC/DATE entities across the corpus and construct an era-aware co-occurrence graph.

    Persists:
      - data/nlp/entity_mentions.parquet
      - data/nlp/entity_cooccurrence.parquet
      - data/nlp/ner_summary.json
    """
    df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles found for NER extraction.")

    gaz = _compile_gazetteer()
    canonical_keys = {(fa, etype) for fa, _, etype, _ in gaz}
    en_lookup = {(fa, etype): en for fa, en, etype, _ in gaz}

    # Pass 1: Extract entities per article
    article_entities: List[List[Tuple[str, str]]] = []
    dynamic_person_counts: Counter = Counter()
    date_counts: Counter = Counter()

    titles = df["title_norm"].fillna("").tolist()
    bodies = df["body_norm"].fillna("").tolist()

    for title, body in zip(titles, bodies):
        text = f"{title}\n{body[:3500]}"
        ents = extract_entities_from_text(text, gazetteer=gaz)
        kept: List[Tuple[str, str]] = []
        for fa, en, etype in ents:
            if etype == "DATE":
                date_counts[fa] += 1
                kept.append((fa, "DATE"))
            elif (fa, etype) in canonical_keys:
                kept.append((fa, etype))
            elif etype == "PERSON":
                dynamic_person_counts[fa] += 1
                kept.append((fa, "PERSON"))
        article_entities.append(kept)

    # Filter low-frequency dynamic person extractions so noise stays out of the entity table
    eff_min_dyn = min_dynamic_person_freq if len(df) >= 200 else 2
    valid_dynamic_persons = {p for p, c in dynamic_person_counts.items() if c >= eff_min_dyn}
    valid_dates = {d for d, c in date_counts.items() if c >= (3 if len(df) >= 200 else 1)}

    mention_aids: List[str] = []
    mention_ents: List[str] = []
    mention_ens: List[str] = []
    mention_types: List[str] = []
    mention_eras: List[str] = []
    mention_years: List[int] = []
    mention_outlets: List[str] = []

    entity_stats: Dict[Tuple[str, str], Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "pre_2021": 0, "post_2021": 0, "outlets": Counter()}
    )
    pair_stats: Dict[Tuple[Tuple[str, str], Tuple[str, str]], Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "pre_2021": 0, "post_2021": 0}
    )

    pre_docs = max(1, int((df["era"] == "pre_2021").sum()))
    post_docs = max(1, int((df["era"] == "post_2021").sum()))

    for idx, ents in enumerate(article_entities):
        aid = str(df.iat[idx, 0])
        outlet = str(df.iat[idx, 1])
        year = int(df.iat[idx, 2])
        era = str(df.iloc[idx]["era"])

        filtered = []
        for fa, etype in ents:
            if etype == "DATE" and fa not in valid_dates:
                continue
            if etype == "PERSON" and (fa, "PERSON") not in canonical_keys and fa not in valid_dynamic_persons:
                continue
            filtered.append((fa, etype))

        # Record mentions
        for fa, etype in filtered:
            en = en_lookup.get((fa, etype), fa)
            mention_aids.append(aid)
            mention_ents.append(fa)
            mention_ens.append(en)
            mention_types.append(etype)
            mention_eras.append(era)
            mention_years.append(year)
            mention_outlets.append(outlet)

            st = entity_stats[(fa, etype)]
            st["total"] += 1
            st[era] += 1
            st["outlets"][outlet] += 1

        # Record co-occurrence pairs among PERSON/ORG/LOC (skip DATE to keep social/political graph crisp)
        graph_ents = sorted({(fa, etype) for fa, etype in filtered if etype in {"PERSON", "ORG", "LOC"}})
        if len(graph_ents) > 1:
            # Cap at 14 entities per article to avoid quadratic blowup on omnibus listicles
            for a, b in combinations(graph_ents[:14], 2):
                ps = pair_stats[(a, b)]
                ps["total"] += 1
                ps[era] += 1

    # Save mentions Parquet
    out_dir = nlp_dir(data_dir)
    mentions_table = pa.Table.from_pydict(
        {
            "article_id": mention_aids,
            "entity": mention_ents,
            "entity_en": mention_ens,
            "entity_type": mention_types,
            "era": mention_eras,
            "year": mention_years,
            "outlet": mention_outlets,
        }
    )
    pq.write_table(mentions_table, out_dir / "entity_mentions.parquet", compression="zstd")

    # Build & save co-occurrence Parquet
    min_edge_weight = 5 if len(df) >= 500 else 1
    cooc_rows = []
    for (src, tgt), ps in pair_stats.items():
        if ps["total"] < min_edge_weight:
            continue
        pre_rate = ps["pre_2021"] / pre_docs
        post_rate = ps["post_2021"] / post_docs
        shift_pct = round(100.0 * (post_rate - pre_rate) / max(pre_rate, 0.0005), 1)
        cooc_rows.append(
            {
                "source": src[0],
                "source_en": en_lookup.get(src, src[0]),
                "source_type": src[1],
                "target": tgt[0],
                "target_en": en_lookup.get(tgt, tgt[0]),
                "target_type": tgt[1],
                "total_weight": ps["total"],
                "pre_2021_weight": ps["pre_2021"],
                "post_2021_weight": ps["post_2021"],
                "shift_pct": shift_pct,
            }
        )
    cooc_rows.sort(key=lambda r: r["total_weight"], reverse=True)

    if cooc_rows:
        cooc_table = pa.Table.from_pylist(cooc_rows)
    else:
        cooc_table = pa.Table.from_pydict(
            {
                "source": [], "source_en": [], "source_type": [],
                "target": [], "target_en": [], "target_type": [],
                "total_weight": [], "pre_2021_weight": [], "post_2021_weight": [], "shift_pct": [],
            }
        )
    pq.write_table(cooc_table, out_dir / "entity_cooccurrence.parquet", compression="zstd")

    # Build top entities by type
    top_by_type: Dict[str, List[Dict[str, Any]]] = {}
    all_entities_list: List[Dict[str, Any]] = []
    for (fa, etype), st in entity_stats.items():
        pre_share = round(100.0 * st["pre_2021"] / pre_docs, 2)
        post_share = round(100.0 * st["post_2021"] / post_docs, 2)
        item = {
            "entity": fa,
            "entity_en": en_lookup.get((fa, etype), fa),
            "entity_type": etype,
            "total": st["total"],
            "pre_2021": st["pre_2021"],
            "post_2021": st["post_2021"],
            "pre_2021_pct": pre_share,
            "post_2021_pct": post_share,
            "era_shift_pp": round(post_share - pre_share, 2),
            "top_outlet": st["outlets"].most_common(1)[0][0] if st["outlets"] else "",
        }
        all_entities_list.append(item)

    for etype in ("PERSON", "ORG", "LOC", "DATE"):
        subset = [e for e in all_entities_list if e["entity_type"] == etype]
        subset.sort(key=lambda x: x["total"], reverse=True)
        top_by_type[etype] = subset[:25]

    # Build compact D3 graph payload (top N PERSON + ORG + top LOC nodes)
    graph_candidates = [e for e in all_entities_list if e["entity_type"] in {"PERSON", "ORG", "LOC"}]
    graph_candidates.sort(key=lambda x: x["total"], reverse=True)
    selected_nodes = graph_candidates[:top_graph_nodes]
    node_set = {n["entity"] for n in selected_nodes}

    graph_edges = [
        e for e in cooc_rows if e["source"] in node_set and e["target"] in node_set
    ][:top_graph_edges]

    # Biggest rising & falling PERSON/ORG entities since Aug 2021
    actors = [e for e in all_entities_list if e["entity_type"] in {"PERSON", "ORG"} and e["total"] >= (20 if len(df) >= 200 else 1)]
    risers = sorted(actors, key=lambda x: x["era_shift_pp"], reverse=True)[:10]
    fallers = sorted(actors, key=lambda x: x["era_shift_pp"])[:10]

    summary = {
        "total_articles": len(df),
        "total_mentions": len(mention_aids),
        "unique_entities": len(entity_stats),
        "cooccurrence_edges_count": len(cooc_rows),
        "top_by_type": top_by_type,
        "era_risers": risers,
        "era_fallers": fallers,
        "graph": {
            "nodes": selected_nodes,
            "edges": graph_edges,
        },
    }
    (out_dir / "ner_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "NER complete: %d mentions, %d unique entities, %d co-occurrence edges.",
        len(mention_aids),
        len(entity_stats),
        len(cooc_rows),
    )
    return summary


def load_ner_summary(data_dir: Path = DEFAULT_DATA_DIR) -> Optional[Dict[str, Any]]:
    path = nlp_dir(data_dir) / "ner_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def query_entity_cooccurrence(
    entity: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    limit: int = 20,
) -> Dict[str, Any]:
    """Return an entity's co-occurring neighbors across pre-2021 and post-2021 eras."""
    cooc_path = nlp_dir(data_dir) / "entity_cooccurrence.parquet"
    mentions_path = nlp_dir(data_dir) / "entity_mentions.parquet"
    if not cooc_path.exists():
        return {"entity": entity, "neighbors": [], "yearly": []}

    norm_q = normalize_dari(entity).strip()
    safe_q = norm_q.replace("'", "''")
    con = duckdb.connect()

    rows = con.execute(
        f"""
        SELECT
            CASE WHEN source = '{safe_q}' OR lower(source_en) = lower('{safe_q}') THEN target ELSE source END AS neighbor,
            CASE WHEN source = '{safe_q}' OR lower(source_en) = lower('{safe_q}') THEN target_en ELSE source_en END AS neighbor_en,
            CASE WHEN source = '{safe_q}' OR lower(source_en) = lower('{safe_q}') THEN target_type ELSE source_type END AS neighbor_type,
            total_weight,
            pre_2021_weight,
            post_2021_weight,
            shift_pct
        FROM read_parquet('{cooc_path}')
        WHERE source = '{safe_q}' OR target = '{safe_q}'
           OR lower(source_en) = lower('{safe_q}') OR lower(target_en) = lower('{safe_q}')
        ORDER BY total_weight DESC
        LIMIT {int(limit)}
        """
    ).fetchall()

    yearly = []
    if mentions_path.exists():
        y_rows = con.execute(
            f"""
            SELECT year, COUNT(*) AS mentions
            FROM read_parquet('{mentions_path}')
            WHERE entity = '{safe_q}' OR lower(entity_en) = lower('{safe_q}')
            GROUP BY year
            ORDER BY year
            """
        ).fetchall()
        yearly = [{"year": int(r[0]), "mentions": int(r[1])} for r in y_rows]

    return {
        "entity": norm_q,
        "neighbors": [
            {
                "entity": r[0],
                "entity_en": r[1],
                "entity_type": r[2],
                "total": int(r[3]),
                "pre_2021": int(r[4]),
                "post_2021": int(r[5]),
                "shift_pct": float(r[6]),
            }
            for r in rows
        ],
        "yearly": yearly,
    }
