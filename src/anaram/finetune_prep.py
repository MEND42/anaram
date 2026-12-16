from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

import duckdb

from anaram.config import DEFAULT_DATA_DIR

logger = logging.getLogger(__name__)

# Curated Afghan Persian -> Iranian Persian mapping used to construct dialect-discipline DPO pairs
# (chosen = authentic Afghan Persian from real Afghan media; rejected = Iranian-Persian drift)
# Only words where the Afghan form dominates in Etilaatroz and Hasht-e Subh (data/analysis/lexicon_evidence).
# «پوهنتون/دانشگاه» and similar pairs were removed: these outlets write «دانشگاه» 96% of the time.
AFGHAN_TO_IRANIAN_DRIFT = {
    "ولایت": "استان",
    "ولایت‌های": "استان‌های",
    "ولسوالی": "شهرستان",
    "موتر": "ماشین",
    "حمل": "فروردین",
    "ثور": "اردیبهشت",
    "جوزا": "خرداد",
    "سنبله": "شهریور",
    "عقرب": "آبان",
    "قوس": "آذر",
    "دلو": "بهمن",
    "حوت": "اسفند",
}

AFGHAN_DARI_STYLE_SYSTEM_PROMPT = (
    "شما آنارام هستید، یک دستیار هوش مصنوعی متخصص در زبان فارسی افغانستان و رسانه‌های افغانستان. "
    "همیشه با لحن طبیعی، دقیق و معیاری فارسی افغانستان بنویسید و از اصطلاحات و نام ماه‌های خورشیدی افغانستان "
    "(حمل، ثور، جوزا، سرطان، اسد، سنبله، میزان، عقرب، قوس، جدی، دلو، حوت) استفاده کنید."
)


def make_dialect_dpo_pair(title: str, paragraph: str) -> Tuple[str, str, int]:
    """Create a (chosen_afghan_dari, rejected_iranian_drift, num_replacements) tuple."""
    drifted = paragraph
    replacements = 0
    for af_term, ir_term in AFGHAN_TO_IRANIAN_DRIFT.items():
        pattern = re.compile(rf"(?<!\w){re.escape(af_term)}(?!\w)")
        drifted, n = pattern.subn(ir_term, drifted)
        replacements += n
    return paragraph, drifted, replacements


def _split_lead_and_rest(body: str) -> tuple[str, str]:
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        return paragraphs[0], "\n\n".join(paragraphs[1:])
    sentences = [s.strip() for s in body.split("۔") if s.strip()]
    if len(sentences) < 2:
        sentences = [s.strip() for s in body.split(".") if s.strip()]
    if len(sentences) >= 2:
        return sentences[0] + ".", " ".join(sentences[1:])
    return body[:240], body


def build_training_datasets(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_words: int = 80,
) -> Dict[str, Any]:
    """Generate clean SFT (ChatML/Messages) & Continued-Pretraining JSONL datasets from mined Afghan Persian articles."""
    articles_glob = str(data_dir / "articles" / "**" / "*.parquet")
    training_dir = data_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT
            article_id,
            outlet,
            year,
            published_date_gregorian,
            published_date_shamsi,
            title_norm,
            body_norm,
            word_count,
            wayback_url
        FROM read_parquet('{articles_glob}', union_by_name=true, hive_partitioning=false)
        WHERE word_count >= {int(min_words)}
        QUALIFY ROW_NUMBER() OVER (PARTITION BY original_url ORDER BY wayback_timestamp ASC) = 1
            AND ROW_NUMBER() OVER (PARTITION BY content_hash ORDER BY wayback_timestamp ASC) = 1
        ORDER BY year DESC, outlet
        """
    ).fetchall()

    columns = [
        "article_id",
        "outlet",
        "year",
        "published_date_gregorian",
        "published_date_shamsi",
        "title_norm",
        "body_norm",
        "word_count",
        "wayback_url",
    ]
    records = [dict(zip(columns, r)) for r in rows]

    # Held-out articles are never trained on (evaluation questions and expert labels come from them)
    from anaram.corpus_splits import load_heldout_ids

    heldout = load_heldout_ids(data_dir)
    if heldout:
        records = [r for r in records if r["article_id"] not in heldout]

    cpt_path = training_dir / "anaram_dari_cpt.jsonl"
    sft_path = training_dir / "anaram_dari_sft.jsonl"
    dpo_path = training_dir / "anaram_dari_dpo.jsonl"

    sft_examples: List[Dict[str, Any]] = []
    dpo_examples: List[Dict[str, Any]] = []
    with cpt_path.open("w", encoding="utf-8") as cpt_f:
        for rec in records:
            title = rec["title_norm"]
            body = rec["body_norm"]
            outlet = rec["outlet"]
            shamsi = rec["published_date_shamsi"]

            # 1) Continued-Pretraining (CPT) document format for Afghan Persian domain adaptation
            cpt_doc = {
                "id": rec["article_id"],
                "outlet": outlet,
                "year": rec["year"],
                "date_shamsi": shamsi,
                "text": f"عنوان: {title}\n\n{body}",
            }
            cpt_f.write(json.dumps(cpt_doc, ensure_ascii=False) + "\n")

            # 2) Supervised Fine-Tuning (SFT) Task A: Headline generation in Afghan Persian
            if title and len(title.split()) >= 4:
                sft_examples.append(
                    {
                        "task": "headline_generation",
                        "article_id": rec["article_id"],
                        "outlet": outlet,
                        "messages": [
                            {"role": "system", "content": AFGHAN_DARI_STYLE_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": f"برای گزارش خبری زیر یک عنوان دقیق، کوتاه و معیاری به زبان فارسی افغانستان بنویسید:\n\n{body[:1800]}",
                            },
                            {"role": "assistant", "content": title},
                        ],
                    }
                )

            # 3) SFT Task B: Lead-paragraph news summarization in Afghan Persian
            lead, rest = _split_lead_and_rest(body)
            if len(lead.split()) >= 15 and len(rest.split()) >= 45:
                sft_examples.append(
                    {
                        "task": "news_lead_summary",
                        "article_id": rec["article_id"],
                        "outlet": outlet,
                        "messages": [
                            {"role": "system", "content": AFGHAN_DARI_STYLE_SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": f"متن خبر زیر را در یک پاراگراف کوتاه و دقیق به سبک فارسی افغانستان خلاصه کنید:\n\nعنوان: {title}\n\n{rest[:2200]}",
                            },
                            {"role": "assistant", "content": lead},
                        ],
                    }
                )

                # 4) DPO Dialect-Discipline Pair: Prefer authentic Afghan Persian over Iranian-Persian drift
                chosen, rejected, n_rep = make_dialect_dpo_pair(title, lead)
                if n_rep >= 1 and chosen != rejected:
                    dpo_examples.append(
                        {
                            "article_id": rec["article_id"],
                            "outlet": outlet,
                            "dialect_markers": n_rep,
                            "prompt": (
                                f"متن خبر زیر را با اصطلاحات معیاری فارسی افغانستان خلاصه کنید:\n\n"
                                f"عنوان: {title}\n\n{rest[:1800]}"
                            ),
                            "chosen": chosen,
                            "rejected": rejected,
                        }
                    )

    with sft_path.open("w", encoding="utf-8") as sft_f:
        for ex in sft_examples:
            sft_f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with dpo_path.open("w", encoding="utf-8") as dpo_f:
        for ex in dpo_examples:
            dpo_f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    summary = {
        "articles_used": len(records),
        "cpt_documents": len(records),
        "sft_examples": len(sft_examples),
        "dpo_examples": len(dpo_examples),
        "cpt_path": str(cpt_path),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
    }
    (training_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Built training sets: %s", summary)
    return summary
