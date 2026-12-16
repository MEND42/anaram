from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from anaram.analytics import (
    compute_corpus_overview,
    compute_province_dossier,
    compute_province_map_matrix,
    compute_top_topics,
    export_articles_csv,
    get_full_article,
    import_trainer_state,
    load_training_logs,
    search_archive_articles,
)
from anaram.extractor import ARTICLE_SCHEMA
from anaram.graph import grade_retrieved_chunks
from anaram.rag import HybridDariRetriever, build_rag_index


class _DeterministicHashEmbedder:
    """Fast deterministic embedder for CI/unit testing without downloading ONNX weights."""

    model_name = "test/deterministic-hash-64"

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.split():
            h = abs(hash(token)) % self.dim
            vec[h] += 1.0
        norm = float(np.linalg.norm(vec)) + 1e-12
        return vec / norm

    def embed_passages(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return np.ascontiguousarray(np.stack([self._encode_one(t) for t in texts]), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def _seed_synthetic_corpus(tmp_path: Path) -> Path:
    """Create a clean multi-outlet, multi-era synthetic Afghan Persian Parquet corpus."""
    rows = [
        {
            "article_id": "etilaatroz_001",
            "outlet": "etilaatroz",
            "year": 2018,
            "original_url": "https://etilaatroz.com/101/",
            "wayback_url": "https://web.archive.org/web/20180501/https://etilaatroz.com/101/",
            "wayback_timestamp": "20180501000000",
            "published_date_gregorian": "2018-05-01",
            "published_date_shamsi": "1397-02-11",
            "title_raw": "توسعه گردشگری فرهنگی و معارف در ولایت بامیان",
            "title_norm": "توسعه گردشگری فرهنگی و معارف در ولایت بامیان",
            "body_norm": (
                "ولایت بامیان در مرکز افغانستان به دلیل آثار باستانی، بودای بامیان و فرهنگ غنی خود همواره میزبان گردشگران "
                "و پژوهشگران بوده است. محصلان پوهنتون بامیان و باشندگان این ولایت بر گسترش معارف و حمایت از اقتصاد محلی "
                "تاکید دارند. " + ("متن تکمیلی گزارش خبری درباره بامیان و فرهنگ افغانستان. " * 18)
            ),
            "author": "",
            "categories": "[]",
            "tags": "[]",
            "word_count": 190,
            "persian_ratio": 0.98,
            "pashto_ratio": 0.0,
            "content_hash": "hash_001",
            "extracted_at_utc": "2026-12-14T00:00:00Z",
        },
        {
            "article_id": "hashte_subh_002",
            "outlet": "hashte_subh",
            "year": 2023,
            "original_url": "https://8am.media/fa/202/",
            "wayback_url": "https://web.archive.org/web/20230410/https://8am.media/fa/202/",
            "wayback_timestamp": "20230410000000",
            "published_date_gregorian": "2023-04-10",
            "published_date_shamsi": "1402-01-21",
            "title_raw": "گزارش اقتصادی درباره بازار، تجارت و بانک در کابل و هرات",
            "title_norm": "گزارش اقتصادی درباره بازار، تجارت و بانک در کابل و هرات",
            "body_norm": (
                "بازار کابل و ولایت هرات در ماه حمل شاهد نوسان نرخ افغانی در برابر دالر بود. تاجران می‌گویند "
                "سرمایه‌گذاری در اقتصاد و تجارت مرزی می‌تواند بیکاری و فقر را کاهش دهد و صادرات افغانستان را افزایش دهد."
            ),
            "author": "",
            "categories": "[]",
            "tags": "[]",
            "word_count": 48,
            "persian_ratio": 0.99,
            "pashto_ratio": 0.0,
            "content_hash": "hash_002",
            "extracted_at_utc": "2026-12-14T00:00:00Z",
        },
        {
            "article_id": "azadi_003",
            "outlet": "azadi_radio",
            "year": 2022,
            "original_url": "https://da.azadiradio.com/a/303.html",
            "wayback_url": "https://web.archive.org/web/20220915/https://da.azadiradio.com/a/303.html",
            "wayback_timestamp": "20220915000000",
            "published_date_gregorian": "2022-09-15",
            "published_date_shamsi": "1401-06-24",
            "title_raw": "واکنش سازمان ملل به محدودیت تحصیل دختران در پوهنتون‌های کابل",
            "title_norm": "واکنش سازمان ملل به محدودیت تحصیل دختران در پوهنتون‌های کابل",
            "body_norm": (
                "سازمان ملل متحد و نهادهای حقوق بشر خواستار بازگشایی مکاتب و پوهنتون‌ها به روی دختران و زنان "
                "در کابل، بامیان و سایر ولایت‌های افغانستان شدند و بر آزادی بیان و حق آموزش تاکید کردند."
            ),
            "author": "",
            "categories": "[]",
            "tags": "[]",
            "word_count": 45,
            "persian_ratio": 0.99,
            "pashto_ratio": 0.0,
            "content_hash": "hash_003",
            "extracted_at_utc": "2026-12-14T00:00:00Z",
        },
        # Intentional duplicate of etilaatroz_001 from a later Wayback crawl to test dedup
        {
            "article_id": "etilaatroz_001_dup",
            "outlet": "etilaatroz",
            "year": 2020,
            "original_url": "https://etilaatroz.com/101/",
            "wayback_url": "https://web.archive.org/web/20200101/https://etilaatroz.com/101/",
            "wayback_timestamp": "20200101000000",
            "published_date_gregorian": "2018-05-01",
            "published_date_shamsi": "1397-02-11",
            "title_raw": "توسعه گردشگری فرهنگی و معارف در ولایت بامیان",
            "title_norm": "توسعه گردشگری فرهنگی و معارف در ولایت بامیان",
            "body_norm": "نسخه تکراری با لینک یکسان",
            "author": "",
            "categories": "[]",
            "tags": "[]",
            "word_count": 5,
            "persian_ratio": 0.99,
            "pashto_ratio": 0.0,
            "content_hash": "hash_001",
            "extracted_at_utc": "2026-12-14T00:00:00Z",
        },
    ]

    out = tmp_path / "articles" / "outlet=synthetic" / "year=2023.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=ARTICLE_SCHEMA), out)
    return tmp_path


def test_analytics_dedup_topics_and_provinces(tmp_path: Path):
    data_dir = _seed_synthetic_corpus(tmp_path)

    overview = compute_corpus_overview(data_dir=data_dir)
    assert overview["total_articles"] == 3  # 4th duplicate row cleanly excluded
    assert len(overview["outlets"]) == 3

    topics = compute_top_topics(data_dir=data_dir, top_n=5)
    assert topics["total_articles_analyzed"] == 3
    assert len(topics["top_topics"]) == 5
    assert topics["chart"]["type"] == "bar"

    matrix = compute_province_map_matrix(data_dir=data_dir)
    assert len(matrix["provinces"]) == 34
    assert matrix["by_name"]["Bamyan"]["articles"] == 2
    assert matrix["by_name"]["Kabul"]["articles"] == 2
    assert matrix["by_name"]["Herat"]["articles"] == 1

    dossier = compute_province_dossier("Bamyan", data_dir=data_dir)
    assert dossier["province_en"] == "Bamyan"
    assert dossier["province_fa"] == "بامیان"
    assert dossier["pre_2021"] == 1
    assert dossier["post_2021"] == 1
    assert len(dossier["articles"]) == 2

    with pytest.raises(ValueError):
        compute_province_dossier("Atlantis", data_dir=data_dir)


def test_fair_use_article_display_and_metadata_only_csv(tmp_path: Path, monkeypatch):
    data_dir = _seed_synthetic_corpus(tmp_path)
    monkeypatch.delenv("ANARAM_ARTICLE_DISPLAY_MODE", raising=False)

    # Default mode must be fair-use 'snippet' (truncated excerpt + attribution notice)
    snippet_doc = get_full_article("etilaatroz_001", data_dir=data_dir)
    assert snippet_doc is not None
    assert snippet_doc["display_mode"] == "snippet"
    assert snippet_doc["is_truncated"] is True
    assert len(snippet_doc["body"]) <= 470
    assert "Fair-use excerpt" in snippet_doc["attribution_notice"]
    assert "@article{" in snippet_doc["citation_bibtex"]

    # Explicit 'full' opt-in returns complete body
    full_doc = get_full_article("etilaatroz_001", data_dir=data_dir, display_mode="full")
    assert full_doc is not None
    assert full_doc["display_mode"] == "full"
    assert full_doc["is_truncated"] is False
    assert len(full_doc["body"]) > len(snippet_doc["body"])

    # CSV export must be UTF-8 BOM and strictly metadata-only (no body_norm column)
    csv_data = export_articles_csv(data_dir=data_dir, province="Bamyan")
    assert csv_data.startswith("\ufeff")
    header = csv_data.lstrip("\ufeff").splitlines()[0]
    assert "body" not in header.lower()
    assert "archive_url" in header
    assert "توسعه گردشگری فرهنگی" in csv_data


def test_real_training_log_import_and_empty_default(tmp_path: Path):
    data_dir = _seed_synthetic_corpus(tmp_path)
    assert load_training_logs(data_dir=data_dir) == []

    state_file = tmp_path / "trainer_state.json"
    state_file.write_text(
        json.dumps(
            {
                "log_history": [
                    {"step": 10, "loss": 2.15},
                    {"step": 20, "loss": 1.32},
                    {"step": 30, "eval_loss": 1.25},  # non-train entry skipped
                    {"step": 40, "loss": 0.94},
                ]
            }
        ),
        encoding="utf-8",
    )
    imported = import_trainer_state(state_file, model_name="Anaram-4B", stage="SFT", data_dir=data_dir)
    assert imported["steps"] == [10, 20, 40]
    assert imported["loss"] == [2.15, 1.32, 0.94]

    loaded = load_training_logs(data_dir=data_dir)
    assert len(loaded) == 1
    assert loaded[0]["model"] == "Anaram-4B"


def test_disk_backed_faiss_and_fts5_hybrid_retriever(tmp_path: Path):
    data_dir = _seed_synthetic_corpus(tmp_path)
    embedder = _DeterministicHashEmbedder(dim=64)

    meta = build_rag_index(data_dir=data_dir, model_name=embedder.model_name, embedder=embedder)
    assert meta["num_articles"] == 3
    assert Path(meta["faiss_path"]).exists()
    assert Path(meta["fts_db_path"]).exists()

    retriever = HybridDariRetriever(data_dir=data_dir, embedder=embedder)
    # Verify no full-corpus Python dict list or in-memory BM25Okapi attribute exists
    assert not hasattr(retriever, "chunks")
    assert not hasattr(retriever, "bm25")

    hits = retriever.search("بازار تجارت بانک هرات", top_k=3)
    assert len(hits) >= 1
    assert hits[0].article_id == "hashte_subh_002"
    assert hits[0].bm25_score > 0.0

    # Metadata filtering by outlet and year works cleanly on disk
    filtered = retriever.search("بامیان", top_k=3, outlet="etilaatroz", year=2018)
    assert len(filtered) >= 1
    assert all(h.outlet == "etilaatroz" and h.year == 2018 for h in filtered)


def test_model_agnostic_relevance_grader_across_embedder_scales():
    # Low-scale cosine embedder (like MiniLM) vs high-scale cosine embedder (like E5-Large)
    for base_dense in (0.35, 0.85):
        candidates = [
            {
                "title_norm": "گزارش معارف در بامیان",
                "chunk_text": "محصلان پوهنتون بامیان درباره آموزش و معارف گفتگو کردند.",
                "score": 0.032,
                "dense_score": base_dense + 0.08,
                "bm25_score": 4.2,
            },
            {
                "title_norm": "خبر ورزشی فوتبال",
                "chunk_text": "تیم ملی فوتبال در مسابقه دوستانه پیروز شد.",
                "score": 0.015,
                "dense_score": base_dense - 0.05,
                "bm25_score": 0.0,
            },
        ]
        kept = grade_retrieved_chunks("معارف پوهنتون بامیان", candidates)
        assert len(kept) == 1
        assert "بامیان" in kept[0]["title_norm"]


def test_search_archive_articles_pagination_and_era_shift(tmp_path: Path):
    data_dir = _seed_synthetic_corpus(tmp_path)
    res = search_archive_articles(data_dir=data_dir, query="کابل")
    assert res["total"] == 2
    assert res["post_2021"] == 2
    assert len(res["articles"]) == 2
