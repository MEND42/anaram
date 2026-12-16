from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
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
from anaram.nlp_quotes import extract_quotes_from_article
from anaram.normalize import normalize_dari

logger = logging.getLogger(__name__)

# Curated Afghan Persian female & male given names (extraction only; Claude C1 owns expert validation!)
# Strict policy: ambiguous names are omitted so classifier defaults to `unknown`.
FEMALE_GIVEN_NAMES: Set[str] = {
    "فاطمه", "زهرا", "مریم", "زینب", "عایشه", "خدیجه", "سارا", "سمیه", "سمیرا", "نازیه",
    "نادیه", "ناهید", "نگینه", "نیلوفر", "فوزیه", "شکریه", "سیما", "حبیبه", "حلیمه", "حمیده",
    "کریمه", "لطیفه", "مرضیه", "منیژه", "مهناز", "مهتاب", "مژگان", "معصومه", "ملالی", "مسعوده",
    "نسرین", "نرگس", "نفیسه", "نوریه", "پروین", "پریسا", "رابعه", "راحله", "رحیمه", "رقیه",
    "رویا", "زرمینه", "زرغونه", "سحر", "سعیده", "سکینه", "سوسن", "شکیبا", "شبنم", "شهلا",
    "شیما", "شیرین", "صدیقه", "صفیه", "طاهره", "طیبه", "عارفه", "عاطفه", "عزیزه", "فرشته",
    "فرزانه", "فریبا", "فریده", "قدسیه", "کبرا", "کبری", "گلثوم", "لاله", "لیلا", "مریم",
    "محبوبه", "محدثه", "مدینه", "مرسل", "مژده", "مهدیه", "مهسا", "میهن", "نازنین", "نجیبه",
    "هانیه", "هدیه", "یلدا", "یگانه", "آرزو", "آمنه", "آسیا", "انیسه", "بنفشه", "بهاره",
    "بهشته", "تمنا", "ثریا", "جمیله", "حسنا", "حمیرا", "خاطره", "درخشانی", "ذکیه", "راضیه",
    "زلیخا", "سودابه", "سهیلا", "شریفه", "شفیقه", "صالحه", "عالیه", "فرحناز", "کریمه", "ماریا",
    "میترا", "وحیده", "وژمه", "هاجره", "هیلاری", "آنگلا", "میشل", "رزا", "هیدر", "رینا",
    "آلیسون", "کاترین", "املی", "سوفیا", "مارگارت", "آنتونیا",
}

MALE_GIVEN_NAMES: Set[str] = {
    "احمد", "محمد", "محمود", "حامد", "اشرف", "عبدالله", "عبدالرحمن", "عبدالغنی", "عبدالسلام",
    "عبدالکبیر", "عبدالرشید", "عبدالقیوم", "عبدالمتین", "عبدالحق", "ذبیح‌الله", "سراج‌الدین",
    "هبت‌الله", "امیرخان", "امیر", "اسماعیل", "ابراهیم", "اسحاق", "یعقوب", "یوسف", "یونس",
    "داوود", "داود", "سلیمان", "علی", "حسن", "حسین", "جعفر", "صادق", "کاظم", "رضا", "مهدی",
    "اکبر", "اصغر", "مصطفی", "مرتضی", "مجتبی", "وحید", "حمید", "سعید", "فرید", "مجید", "رشید",
    "امید", "نوید", "جاوید", "پرویز", "فرهاد", "بهرام", "شهرام", "کامران", "عرفان", "احسان",
    "ایمان", "سلمان", "عثمان", "عمر", "ابوبکر", "خالد", "طارق", "بلال", "زبیر", "طلحه",
    "کریم", "رحیم", "حلیم", "عظیم", "نجیب", "حبیب", "نصیب", "شکیب", "منیر", "بشیر", "نذیر",
    "قدیر", "سمیر", "نصیر", "بصیر", "شریف", "لطیف", "حنیف", "عزیز", "حفیظ", "رفیع", "شفیع",
    "سمیع", "ولی", "نبی", "غنی", "تقی", "نقی", "ضیا", "بهادر", "نادر", "قادر", "ظاهر", "طاهر",
    "ناصر", "یاسر", "نثار", "مختار", "ستار", "جبار", "غفار", "وهاب", "شهاب", "سهراب", "داراب",
    "سیف", "فیض", "غلام", "میر", "شیر", "سید", "عطاء", "عطا", "صفی", "خیر", "گلبدین",
    "صلاح‌الدین", "برهان‌الدین", "شهاب‌الدین", "نورالدین", "کمال‌الدین", "جلال‌الدین",
    "عمران", "شهباز", "آصف", "نواز", "جو", "دونالد", "آنتونی", "آنتونیو", "ولادیمیر",
    "زلمی", "حکمت", "رحمت", "عصمت‌الله", "هدایت‌الله", "شمس‌الله", "عزت‌الله", "بصیرت",
    "هارون", "قاسم", "هاشم", "باقر", "جواد", "توفیق", "مصدق", "امرالله", "اسدالله", "عنایت‌الله",
    "کفایت‌الله", "صبغت‌الله", "نعمت‌الله", "لطف‌الله", "حبیب‌الله", "امان‌الله", "سمیع‌الله",
    "عتیق‌الله", "فریدون", "مسعود", "منصور", "تیمور", "صفر", "اکرم", "اشرف", "انور", "سرور",
}

_FEMALE_TITLE_RE = re.compile(r"(?:^|\s)(?:بانو|خانم|دوشیزه|دختر|زن|زنان|خواهر|مادر|بانوان)(?:\s|$)")
_MALE_TITLE_RE = re.compile(r"(?:^|\s)(?:آقای|آقا|مولوی|ملا|حاجی|شیخ|قاری|مفتی|اخندزاده|آخندزاده|جنرال|ستر\s+جنرال|دگرجنرال|پسر|پدر|برادر)(?:\s|$)")

_ORG_OR_ROLE_RE = re.compile(
    r"(وزارت|سازمان|سخنگو|سخنگوی|کمیسیون|شورای|دادگاه|محکمه|پولیس|پلیس|اردو|نیروهای|"
    r"طالبان|داعش|جبهه|حزب|اتحادیه|سفارت|یوناما|یونیسف|عفو|دیده‌بان|بانک|صلیب\s+سرخ|"
    r"ریاست|اداره|مقامات|مسئولان|منابع|منبع|خبرگزاری|روزنامه|تلویزیون|رادیو|مقام|فرماندهی|قوماندانی|"
    r"حکومت|دولت|ارگ|کاخ\s+سفید|پنتاگون|سازمان\s+ملل|گروه|هیات|هیئت|شفاخانه)"
)

# Public-figure role categories (matches A3 nlp_quotes roles; exempt from private-individual redaction)
_PUBLIC_FIGURE_ROLES: Set[str] = {
    "head_of_state",
    "spokesperson",
    "minister_official",
    "governor_local",
    "security_military",
    "taliban_official",
    "diplomat_un",
    "parliament_politics",
    "republic_government",
    "foreign_government",
    "un_international",
    "political_party_opposition",
    "armed_group",
}

_PUBLIC_FIGURE_NAMES: Set[str] = {
    "اشرف غنی", "محمد اشرف غنی", "حامد کرزی", "عبدالله عبدالله", "امرالله صالح",
    "ذبیح‌الله مجاهد", "امیرخان متقی", "سراج‌الدین حقانی", "ملا برادر", "ملا هبت‌الله",
    "احمد مسعود", "فوزیه کوفی", "سیما سمر", "شکریه بارکزی", "حبیبه سرابی",
    "زلمی خلیلزاد", "جو بایدن", "دونالد ترامپ", "آنتونیو گوترش", "رزا اوتونبایوا",
    "رینا امیری", "هیدر بار", "ریچارد بنت", "عمران خان", "شهباز شریف",
}


def classify_speaker_gender(
    speaker: str,
    speaker_role: str = "other_or_unspecified",
) -> Tuple[str, str, bool]:
    """Classify speaker as ('female'|'male'|'organization_or_role'|'unknown', basis, is_public_figure).

    Strict research-ethics policy:
    - Never guess on ambiguous or surname-only speakers -> default to `unknown`.
    - Flag whether the speaker is a public figure vs. private individual so private names can be redacted.
    """
    norm = normalize_dari(speaker or "").strip()
    if not norm:
        return "unknown", "empty", False

    # 1. Explicit gender titles take precedence if combined with a person name
    has_female_title = bool(_FEMALE_TITLE_RE.search(norm))
    has_male_title = bool(_MALE_TITLE_RE.search(norm))
    is_public = (speaker_role in _PUBLIC_FIGURE_ROLES) or (norm in _PUBLIC_FIGURE_NAMES)

    # Check institutional / collective source first (unless explicit personal title + name)
    if _ORG_OR_ROLE_RE.search(norm) and not (has_female_title or has_male_title):
        # Check if a clear personal given name follows a short title (e.g., "سخنگوی ... ذبیح‌الله مجاهد")
        toks = [t for t in norm.split() if len(t) >= 2]
        if len(toks) <= 3 and any(t in FEMALE_GIVEN_NAMES for t in toks):
            return "female", "given_name_with_role", True
        if len(toks) <= 3 and any(t in MALE_GIVEN_NAMES for t in toks):
            return "male", "given_name_with_role", True
        return "organization_or_role", "institutional_cue", True

    if has_female_title and not has_male_title:
        return "female", "explicit_title", is_public
    if has_male_title and not has_female_title:
        return "male", "explicit_title", is_public

    # 2. Check first given name token (skipping honorifics like دکتر/داکتر/انجنیر/استاد)
    honorifics = {"دکتر", "داکتر", "انجنیر", "استاد", "پوهاند", "پوهنوال", "سناتور", "وکیل", "شهردار", "والی"}
    toks = [t for t in norm.split() if t not in honorifics and len(t) >= 2]
    if toks:
        first = toks[0]
        if first in FEMALE_GIVEN_NAMES:
            return "female", "curated_given_name", is_public
        if first in MALE_GIVEN_NAMES:
            return "male", "curated_given_name", is_public
        # Compound first names (e.g. "محمد اشرف", "سید حسین")
        if len(toks) >= 2 and toks[1] in FEMALE_GIVEN_NAMES:
            return "female", "curated_given_name", is_public
        if len(toks) >= 2 and toks[1] in MALE_GIVEN_NAMES:
            return "male", "curated_given_name", is_public

    return "unknown", "ambiguous_or_unlisted", is_public


def _redact_name(name: str, salt: str = "anaram-a10-privacy-v1") -> str:
    digest = hashlib.sha256(f"{salt}:{name}".encode("utf-8")).hexdigest()[:10]
    return f"private_source_{digest}"


def build_gender_of_sources(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    quotes_df: Optional[pd.DataFrame] = None,
    redact_private: bool = True,
    opt_out_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """A10: Gender-of-sources extraction ONLY (Claude owns C1 validation; private opt-out redaction enabled)."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A10 gender-of-sources extraction.")

    df = df.reset_index(drop=True).copy()
    if "era" not in df.columns:
        df["era"] = np.where(
            (df["published_date_gregorian"].fillna("") >= "2021-08-15") | (df["year"] >= 2022),
            "post_2021",
            "pre_2021",
        )

    out_dir = analysis_dir("gender_sources", data_dir=data_dir)

    # Load optional opt-out suppression list from disk + caller argument
    opt_out_set: Set[str] = {normalize_dari(n).strip() for n in (opt_out_names or []) if n.strip()}
    opt_out_file = out_dir / "opt_out_names.txt"
    if opt_out_file.exists():
        for line in opt_out_file.read_text(encoding="utf-8").splitlines():
            clean = normalize_dari(line).strip()
            if clean and not clean.startswith("#"):
                opt_out_set.add(clean)

    # Load A3 quotes if available
    if quotes_df is None:
        qp = data_dir / "analysis" / "quotes" / "quotes.parquet"
        if qp.exists():
            quotes_df = pd.read_parquet(qp)

    if quotes_df is None:
        q_rows: List[Dict[str, Any]] = []
        for r in df.itertuples(index=False):
            qs = extract_quotes_from_article(str(r.title_norm or ""), str(r.body_norm or ""))
            for q in qs:
                q_rows.append(
                    {
                        "article_id": str(r.article_id),
                        "outlet": str(r.outlet),
                        "published_date_gregorian": str(r.published_date_gregorian or ""),
                        "era": str(r.era),
                        **q,
                    }
                )
        quotes_df = pd.DataFrame(q_rows)

    rows: List[Dict[str, Any]] = []
    redacted_count = 0
    opt_out_redacted = 0

    if quotes_df is not None and not quotes_df.empty:
        for r in quotes_df.itertuples(index=False):
            raw_speaker = normalize_dari(str(getattr(r, "speaker", "")).strip())
            role = str(getattr(r, "speaker_role", "other_or_unspecified"))
            outlet = str(getattr(r, "outlet", ""))
            dstr = str(getattr(r, "published_date_gregorian", ""))
            year = int(dstr[:4]) if len(dstr) >= 4 and dstr[:4].isdigit() else 0
            era = str(getattr(r, "era", "pre_2021"))
            aid = str(getattr(r, "article_id", ""))

            gender, basis, is_public = classify_speaker_gender(raw_speaker, role)

            # Privacy & opt-out enforcement
            is_opted_out = raw_speaker in opt_out_set
            if is_opted_out:
                display_speaker = _redact_name(raw_speaker, salt="anaram-optout-v1")
                opt_out_redacted += 1
                redacted_count += 1
                is_redacted = True
            elif redact_private and not is_public and gender in {"female", "male", "unknown"}:
                display_speaker = _redact_name(raw_speaker)
                redacted_count += 1
                is_redacted = True
            else:
                display_speaker = raw_speaker
                is_redacted = False

            rows.append(
                {
                    "article_id": aid,
                    "outlet": outlet,
                    "published_date_gregorian": dstr,
                    "year": year,
                    "era": era,
                    "speaker_display": display_speaker,
                    "speaker_role": role,
                    "inferred_gender": gender,
                    "classification_basis": basis,
                    "is_public_figure": bool(is_public),
                    "is_redacted": bool(is_redacted),
                }
            )

    sp_df = pd.DataFrame(rows)
    if not sp_df.empty:
        pq.write_table(pa.Table.from_pandas(sp_df, preserve_index=False), out_dir / "speaker_gender.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("article_id", pa.string()), ("outlet", pa.string()), ("published_date_gregorian", pa.string()),
                ("year", pa.int64()), ("era", pa.string()), ("speaker_display", pa.string()),
                ("speaker_role", pa.string()), ("inferred_gender", pa.string()), ("classification_basis", pa.string()),
                ("is_public_figure", pa.bool_()), ("is_redacted", pa.bool_()),
            ])),
            out_dir / "speaker_gender.parquet",
            compression="zstd",
        )

    # Aggregated outlet x era gender shares (over identifiable gendered persons AND total quotes)
    outlet_rows: List[Dict[str, Any]] = []
    if not sp_df.empty:
        for (outlet, era), grp in sp_df.groupby(["outlet", "era"]):
            n_f = int((grp["inferred_gender"] == "female").sum())
            n_m = int((grp["inferred_gender"] == "male").sum())
            n_org = int((grp["inferred_gender"] == "organization_or_role").sum())
            n_unk = int((grp["inferred_gender"] == "unknown").sum())
            n_id = n_f + n_m
            outlet_rows.append(
                {
                    "outlet": str(outlet),
                    "era": str(era),
                    "total_quotes": int(len(grp)),
                    "female_count": n_f,
                    "male_count": n_m,
                    "organization_or_role_count": n_org,
                    "unknown_count": n_unk,
                    "identified_person_quotes": n_id,
                    "female_share_of_identified_pct": round((n_f / max(1, n_id)) * 100.0, 2) if n_id > 0 else 0.0,
                    "unknown_rate_pct": round((n_unk / max(1, len(grp))) * 100.0, 2),
                }
            )
    outlet_df = pd.DataFrame(outlet_rows)
    if not outlet_df.empty:
        pq.write_table(pa.Table.from_pandas(outlet_df, preserve_index=False), out_dir / "outlet_gender_share.parquet", compression="zstd")
    else:
        pq.write_table(
            pa.Table.from_pylist([], schema=pa.schema([
                ("outlet", pa.string()), ("era", pa.string()), ("total_quotes", pa.int64()),
                ("female_count", pa.int64()), ("male_count", pa.int64()), ("organization_or_role_count", pa.int64()),
                ("unknown_count", pa.int64()), ("identified_person_quotes", pa.int64()),
                ("female_share_of_identified_pct", pa.float64()), ("unknown_rate_pct", pa.float64()),
            ])),
            out_dir / "outlet_gender_share.parquet",
            compression="zstd",
        )

    # Yearly female share trend
    yearly_rows: List[Dict[str, Any]] = []
    if not sp_df.empty:
        for y, grp in sp_df[sp_df["year"].between(2014, 2026)].groupby("year"):
            n_f = int((grp["inferred_gender"] == "female").sum())
            n_m = int((grp["inferred_gender"] == "male").sum())
            n_id = n_f + n_m
            yearly_rows.append(
                {
                    "year": int(y),
                    "total_quotes": int(len(grp)),
                    "female_count": n_f,
                    "male_count": n_m,
                    "identified_person_quotes": n_id,
                    "female_share_of_identified_pct": round((n_f / max(1, n_id)) * 100.0, 2) if n_id > 0 else 0.0,
                }
            )
    yearly_df = pd.DataFrame(yearly_rows)
    if not yearly_df.empty:
        pq.write_table(pa.Table.from_pandas(yearly_df, preserve_index=False), out_dir / "yearly_gender_share.parquet", compression="zstd")

    total_q = int(len(sp_df))
    n_f_tot = int((sp_df["inferred_gender"] == "female").sum()) if not sp_df.empty else 0
    n_m_tot = int((sp_df["inferred_gender"] == "male").sum()) if not sp_df.empty else 0
    n_org_tot = int((sp_df["inferred_gender"] == "organization_or_role").sum()) if not sp_df.empty else 0
    n_unk_tot = int((sp_df["inferred_gender"] == "unknown").sum()) if not sp_df.empty else 0
    n_id_tot = n_f_tot + n_m_tot

    summary = {
        "total_quotes_evaluated": total_q,
        "female_quotes": n_f_tot,
        "male_quotes": n_m_tot,
        "organization_or_role_quotes": n_org_tot,
        "unknown_quotes": n_unk_tot,
        "female_share_of_identified_pct": round((n_f_tot / max(1, n_id_tot)) * 100.0, 2) if n_id_tot > 0 else 0.0,
        "privacy_redacted_quotes": int(redacted_count),
        "opt_out_redacted_quotes": int(opt_out_redacted),
        "redact_private_enabled": bool(redact_private),
        "outlet_era_breakdown": outlet_rows,
        "yearly_trend": yearly_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="gender_sources",
        method="Extraction-only gender-of-quoted-sources pipeline using curated Persian (Afghanistan) given-name & title lexicons with strict 'unknown' default, institutional separation, and default private-individual name redaction + opt-out list",
        parameters={
            "redact_private": bool(redact_private),
            "female_lexicon_size": len(FEMALE_GIVEN_NAMES),
            "male_lexicon_size": len(MALE_GIVEN_NAMES),
            "opt_out_count": len(opt_out_set),
        },
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Reflects quoted sources explicitly named in archived Persian-language articles from Afghanistan; unattributed quotes and pronoun references are excluded, and outlet shares vary with archival composition.",
        validation_status="none",
        limits_note="SENSITIVE EXTRACTION ONLY — not yet validated (Claude C1 owns expert validation). Name-based gender inference cannot capture self-identification and leaves ambiguous or surname-only speakers as 'unknown'. Private individual names are hashed/redacted by default and any name added to opt_out_names.txt is suppressed.",
        artifacts=[
            "speaker_gender.parquet",
            "outlet_gender_share.parquet",
            "yearly_gender_share.parquet",
            "summary.json",
            "meta.json",
        ],
        extra={
            "total_quotes_evaluated": total_q,
            "female_share_of_identified_pct": summary["female_share_of_identified_pct"],
            "privacy_redacted_quotes": int(redacted_count),
        },
        data_dir=data_dir,
    )
    logger.info(
        "A10 complete: %d quotes evaluated (female=%d, male=%d, org=%d, unknown=%d, redacted=%d)",
        total_q, n_f_tot, n_m_tot, n_org_tot, n_unk_tot, redacted_count,
    )
    return {"summary": summary, "meta": meta}
