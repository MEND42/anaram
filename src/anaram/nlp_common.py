from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import numpy as np
import pyarrow.parquet as pq

from anaram.analytics import _dedup_articles_sql
from anaram.config import DEFAULT_DATA_DIR
from anaram.normalize import normalize_dari

# Comprehensive Afghan Persian stopword list for c-TF-IDF, keyness, collocations, and NER filtering
PERSIAN_STOPWORDS: Set[str] = {
    "و", "در", "به", "از", "که", "این", "را", "با", "است", "برای", "آن", "یک", "خود", "تا",
    "کرد", "شد", "بر", "هم", "نیز", "می", "های", "ها", "هایش", "بود", "شده", "شود", "کنند",
    "کرده", "می‌شود", "می‌کند", "می‌کنند", "دارد", "دارند", "داشت", "داشته", "باشد", "باشند",
    "هست", "هستند", "نیست", "نیستند", "اما", "ولی", "اگر", "یا", "چون", "زیرا", "پس", "همه",
    "هر", "هیچ", "بسیار", "خیلی", "بیشتر", "کمتر", "دیگر", "دیگری", "دیگران", "همچنین",
    "همچنان", "چند", "چگونه", "چرا", "کجا", "کی", "چه", "کسی", "کسانی", "چیزی", "چیزهای",
    "ما", "شما", "او", "آن‌ها", "آنها", "ایشان", "وی", "من", "تو", "خودش", "خودشان",
    "بین", "میان", "روی", "زیر", "پیش", "قبل", "بعد", "پس", "نزد", "نزدیک", "دور", "کنار",
    "داخل", "خارج", "طی", "هنگام", "زمان", "وقتی", "حالا", "اکنون", "امروز", "دیروز", "فردا",
    "گذشته", "آینده", "سال", "ماه", "روز", "هفته", "ساعت", "دقیقه", "تازه", "جدید", "اخیر",
    "اخیرا", "اخیراً", "همیشه", "هنوز", "دیگر", "فقط", "تنها", "حتی", "باید", "نباید",
    "توان", "می‌تواند", "می‌توانند", "توانست", "نتوانست", "خواهد", "خواهند", "کردند", "شدند",
    "بودند", "داشتند", "گفت", "گفتند", "گفته", "می‌گوید", "می‌گویند", "افزود", "بیان",
    "اعلام", "گزارش", "خبر", "نوشت", "نوشته", "نشان", "دهد", "می‌دهد", "داد", "داده", "دادند",
    "گرفت", "گرفته", "می‌گیرد", "یافت", "یافته", "آمد", "آمده", "رفت", "رفته", "ماند", "مانده",
    "ساخت", "ساخته", "رسید", "رسیده", "کردن", "شدن", "بودن", "داشتن", "دادن", "گرفتن",
    "قرار", "صورت", "حالت", "مورد", "باره", "درباره", "اساس", "براساس", "بر اساس", "طبق",
    "مطابق", "عنوان", "به عنوان", "به‌عنوان", "طریق", "وسیله", "توسط", "سوی", "از سوی",
    "جانب", "طرف", "مقابل", "برابر", "نسبت", "علت", "دلیل", "خاطر", "بابت", "جهت", "منظور",
    "هدف", "نتیجه", "اثر", "پی", "دنبال", "ادامه", "آغاز", "شروع", "پایان", "انجام", "ایجاد",
    "تاکید", "تأکید", "تصریح", "خاطرنشان", "اضافه", "اشاره", "توضیح", "یادآوری", "مطرح",
    "برگزاری", "برگزار", "حضور", "شرکت", "مشارکت", "ارایه", "ارائه", "بررسی", "توجه",
    "بخش", "بخشی", "تعداد", "تعدادی", "شمار", "شماری", "گروه", "گروهی", "دسته", "نوع",
    "سطح", "میزان", "حد", "اندازه", "مقدار", "شکل", "گونه", "روش", "راه", "مسیر",
    "نقطه", "جای", "محل", "مکان", "منطقه", "مناطق", "نقاط", "کشور", "کشورهای", "جهان",
    "دنیا", "مردم", "شهروندان", "افراد", "اشخاص", "نفر", "تن", "کسی", "هموطنان",
    "اول", "دوم", "سوم", "چهارم", "پنجم", "نخست", "نخستین", "اولین", "دومین", "آخرین",
    "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده", "صد", "هزار", "میلیون",
    "ملیون", "میلیارد", "درصد", "فیصد", "تومان", "گزارش‌ها", "مقاله", "مطلب", "صفحه",
    "سایت", "وبسایت", "وب‌سایت", "لینک", "ادامه", "بیشتر", "همین", "همان", "چنین", "چنان",
    "اینکه", "آنکه", "وقتی‌که", "درحالی‌که", "در حالی که", "به‌گفته", "به گفته", "به‌نقل",
    "به نقل", "به‌تازگی", "به تازگی", "به‌طور", "به طور", "به‌ویژه", "به ویژه", "به‌شدت",
    "می‌باشد", "می‌باشند", "گردید", "گردیده", "می‌گردد", "نمود", "نموده", "می‌نماید",
    "استفاده", "مختلف", "متفاوت", "مهم", "اصلی", "بزرگ", "کوچک", "بالا", "پایین", "زیاد",
    "کم", "خوب", "بد", "لازم", "ضروری", "ممکن", "موجود", "فعلی", "کنونی", "پیشین", "سابق",
    "اطلاعات", "روزنامه", "خبرگزاری", "تلویزیون", "رادیو", "پژواک", "طلوع", "بی‌بی‌سی",
    "هشت صبح", "۸صبح", "اطلاعات روز", "افغانستان اینترنشنال",
}

_TOKEN_RE = re.compile(r"[\u0600-\u06ff\u200c]{2,}")


def nlp_dir(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    d = data_dir / "nlp"
    d.mkdir(parents=True, exist_ok=True)
    return d


def analysis_dir(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Return canonical output directory `data/analysis/<name>/` per docs/task_analysis_split.md."""
    d = data_dir / "analysis" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_corpus_version(data_dir: Path = DEFAULT_DATA_DIR) -> str:
    """Derive a reproducible corpus version tag from the RAG index or article count."""
    meta_p = data_dir / "rag" / "index_meta.json"
    if meta_p.exists():
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            n_art = m.get("num_articles") or m.get("num_chunks") or 0
            return f"anaram-corpus-{n_art}"
        except Exception:
            pass
    return "anaram-corpus-v1"


def build_df_coverage_stats(df) -> Dict[str, Any]:
    """Compute canonical n_articles, date_range, and outlets_covered from a deduplicated articles DataFrame."""
    if df is None or len(df) == 0:
        return {
            "n_articles": 0,
            "date_range": {"min": "", "max": ""},
            "outlets_covered": {},
        }
    dates = [str(d) for d in df["published_date_gregorian"].dropna().tolist() if len(str(d)) >= 7]
    outlets = {str(k): int(v) for k, v in df["outlet"].value_counts().to_dict().items()}
    return {
        "n_articles": int(len(df)),
        "date_range": {"min": min(dates) if dates else "", "max": max(dates) if dates else ""},
        "outlets_covered": outlets,
    }


def write_analysis_meta(
    *,
    name: str,
    method: str,
    parameters: Dict[str, Any],
    n_articles: int,
    date_range: Dict[str, str],
    outlets_covered: Dict[str, int],
    sampling_caveat: str,
    limits_note: str,
    validation_status: str = "none",
    artifacts: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Dict[str, Any]:
    """Write the required `data/analysis/<name>/meta.json` contract for Codex UI & Claude C1 validation."""
    if validation_status not in {"none", "internal", "expert"}:
        raise ValueError(f"Invalid validation_status: {validation_status}")
    out_dir = analysis_dir(name, data_dir=data_dir)
    meta: Dict[str, Any] = {
        "name": name,
        "owner": "antigravity",
        "method": method,
        "parameters": parameters,
        "n_articles": int(n_articles),
        "date_range": date_range,
        "outlets_covered": outlets_covered,
        "sampling_caveat": sampling_caveat,
        "validation_status": validation_status,
        "limits_note": limits_note,
        "corpus_version": get_corpus_version(data_dir),
        "split": "full_corpus_unsplit",
        "artifacts": artifacts or [],
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    if extra:
        meta["summary"] = extra
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def tokenize_persian_clean(text: str, min_len: int = 2) -> List[str]:
    """Tokenize normalized Afghan Persian text, removing stopwords and numeric noise."""
    norm = normalize_dari(text)
    out: List[str] = []
    for tok in _TOKEN_RE.findall(norm):
        clean = tok.strip("\u200c")
        if len(clean) < min_len or clean in PERSIAN_STOPWORDS:
            continue
        out.append(clean)
    return out


def load_dedup_articles_df(data_dir: Path = DEFAULT_DATA_DIR):
    """Load deduplicated articles via DuckDB into a pandas DataFrame ordered by article_id."""
    import pandas as pd

    con = duckdb.connect()
    cte = _dedup_articles_sql(data_dir)
    df = con.execute(
        f"""
        WITH dedup AS ({cte})
        SELECT
            article_id,
            outlet,
            year,
            published_date_gregorian,
            published_date_shamsi,
            title_norm,
            body_norm,
            word_count,
            wayback_url,
            original_url
        FROM dedup
        ORDER BY published_date_gregorian ASC, article_id ASC
        """
    ).df()
    if not isinstance(df, pd.DataFrame):
        return pd.DataFrame()
    df["era"] = np.where(
        (df["published_date_gregorian"].fillna("") >= "2021-08-15") | (df["year"] >= 2022),
        "post_2021",
        "pre_2021",
    )
    return df


def compute_article_embeddings(
    data_dir: Path = DEFAULT_DATA_DIR,
    article_ids: List[str] | None = None,
) -> Tuple[List[str], np.ndarray]:
    """Pool existing chunk embeddings into L2-normalized article-level vectors.

    Lead chunks (chunk_index == 0, which include the title + opening paragraph) receive
    1.5x weight so the article embedding captures the primary subject cleanly.
    """
    v2 = data_dir / "rag_v2"
    if (v2 / "index_meta.json").exists():  # bge-m3 vector of title + lead: much better at "same story?" than pooled MiniLM
        import sqlite3

        con = sqlite3.connect(f"file:{data_dir / 'rag' / 'chunks_fts.db'}?mode=ro", uri=True)
        rows = np.load(v2 / "row_ids.npy")
        aid_of = dict(con.execute("SELECT row_id, article_id FROM chunks"))
        pos = {aid_of[int(r)]: i for i, r in enumerate(rows)}
        vec = np.load(v2 / "vectors.f16.npy", mmap_mode="r")
        want = list(article_ids) if article_ids is not None else list(pos)
        out = np.zeros((len(want), vec.shape[1]), dtype=np.float32)
        hit = [(k, pos[a]) for k, a in enumerate(want) if a in pos]
        if hit:
            k_idx, v_idx = np.array(hit).T
            out[k_idx] = np.asarray(vec[v_idx], dtype=np.float32)
        return want, out

    rag_dir = data_dir / "rag"
    chunks_path = rag_dir / "chunks.parquet"
    emb_path = rag_dir / "embeddings.npy"
    if not chunks_path.exists() or not emb_path.exists():
        raise FileNotFoundError("RAG chunks.parquet and embeddings.npy are required.")

    table = pq.read_table(chunks_path, columns=["article_id", "chunk_index"])
    chunk_aids = table["article_id"].to_pylist()
    chunk_idxs = table["chunk_index"].to_pylist()
    emb = np.load(emb_path, mmap_mode="r")
    dim = int(emb.shape[1])

    # Map article_id -> row index
    if article_ids is None:
        ordered_ids = list(dict.fromkeys(chunk_aids))
    else:
        ordered_ids = list(article_ids)
    id_to_idx: Dict[str, int] = {aid: i for i, aid in enumerate(ordered_ids)}

    sums = np.zeros((len(ordered_ids), dim), dtype=np.float32)
    weights = np.zeros(len(ordered_ids), dtype=np.float32)

    batch_size = 8192
    n_chunks = len(chunk_aids)
    for start in range(0, n_chunks, batch_size):
        end = min(n_chunks, start + batch_size)
        block = np.asarray(emb[start:end], dtype=np.float32)
        for offset in range(end - start):
            aid = chunk_aids[start + offset]
            row_idx = id_to_idx.get(aid)
            if row_idx is None:
                continue
            w = 1.5 if int(chunk_idxs[start + offset]) == 0 else 1.0
            sums[row_idx] += block[offset] * w
            weights[row_idx] += w

    valid_mask = weights > 0
    sums[valid_mask] /= weights[valid_mask, None]
    norms = np.linalg.norm(sums, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    sums = (sums / norms).astype(np.float32)
    return ordered_ids, sums
