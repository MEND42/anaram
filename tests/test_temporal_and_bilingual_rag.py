from __future__ import annotations

import numpy as np
from pathlib import Path

from anaram.agent_tools import plan_agent_tools
from anaram.query_parser import (
    extract_temporal_filter,
    requires_afghanistan_scope,
    translate_query_to_afghan_persian,
)
from anaram.rag import HybridDariRetriever, _write_faiss_index, _write_sqlite_fts


class _DummyEmbedder:
    def embed_query(self, text: str) -> np.ndarray:
        # Constant vector so FAISS returns all chunks and tests SQLite date/geo filtering strictly
        v = np.ones(8, dtype=np.float32)
        return v / np.linalg.norm(v)


def test_temporal_parser_december_2020_and_typo():
    q = "how many attacks in december of 2020 happened in afghainstan"
    t = extract_temporal_filter(q)
    assert t["year"] == 2020
    assert t["month"] == 12
    assert t["date_prefix"] == "2020-12"
    assert requires_afghanistan_scope(q) is True
    assert requires_afghanistan_scope("Trump denounces Iran attack on Middle East in 2026") is False

    fa_q = translate_query_to_afghan_persian(q)
    assert "حمله" in fa_q
    assert "افغانستان" in fa_q


def test_plan_agent_tools_routes_december_2020_attack_count():
    q = "how many attacks in december of 2020 happened in afghainstan"
    plan = plan_agent_tools(q)
    assert plan
    tool_name, args = plan[0]
    assert tool_name == "count_period"
    assert args["date_prefix"] == "2020-12"
    assert args["term"] == "حمله"
    assert args["afghan_only"] is True


def test_hybrid_retriever_enforces_date_prefix_and_afghan_scope(tmp_path: Path):
    rag_dir = tmp_path / "rag"
    rag_dir.mkdir(parents=True)
    chunks = [
        {
            "chunk_id": "c1",
            "article_id": "a1",
            "chunk_index": 0,
            "outlet": "etilaatroz",
            "year": 2020,
            "published_date_gregorian": "2020-12-31",
            "published_date_shamsi": "1399-10-11",
            "title_norm": "انفجاری در شهر کابل یک کشته بر جای گذاشت",
            "chunk_text": "حمله و انفجار در شهر کابل افغانستان باعث کشته شدن یک غیرنظامی شد.",
            "wayback_url": "https://example.org/2020-12-kabul",
            "original_url": "https://example.org/2020-12-kabul",
        },
        {
            "chunk_id": "c2",
            "article_id": "a2",
            "chunk_index": 0,
            "outlet": "afghanistan_intl",
            "year": 2026,
            "published_date_gregorian": "2026-03-14",
            "published_date_shamsi": "1404-12-24",
            "title_norm": "ترامپ حمله ایران به خاورمیانه را محکوم کرد",
            "chunk_text": "دونالد ترامپ حمله موشکی ایران در خاورمیانه را به شدت محکوم کرد.",
            "wayback_url": "https://example.org/2026-03-trump-iran",
            "original_url": "https://example.org/2026-03-trump-iran",
        },
        {
            "chunk_id": "c3",
            "article_id": "a3",
            "chunk_index": 0,
            "outlet": "bbc_dari",
            "year": 2020,
            "published_date_gregorian": "2020-12-15",
            "published_date_shamsi": "1399-09-25",
            "title_norm": "ترامپ حمله در خاورمیانه را محکوم کرد",
            "chunk_text": "ترامپ درباره تنش‌ها در خاورمیانه و ایران صحبت کرد.",
            "wayback_url": "https://example.org/2020-12-foreign",
            "original_url": "https://example.org/2020-12-foreign",
        },
    ]
    vecs = np.ones((3, 8), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    import json
    _write_faiss_index(vecs, rag_dir / "vectors.faiss")
    _write_sqlite_fts(chunks, rag_dir / "chunks_fts.db")
    (rag_dir / "index_meta.json").write_text(
        json.dumps({"num_chunks": 3, "embedding_dim": 8, "model_name": "dummy"}),
        encoding="utf-8",
    )

    retriever = HybridDariRetriever(data_dir=tmp_path, embedder=_DummyEmbedder())
    hits = retriever.search(
        query="attacks in december of 2020 in afghanistan",
        top_k=5,
        date_prefix="2020-12",
        afghan_only=True,
    )
    assert len(hits) == 1
    assert hits[0].article_id == "a1"
    assert hits[0].published_date_gregorian.startswith("2020-12")


def test_code_enforced_citation_and_grounding_verifier():
    from anaram.graph import verify_and_sanitize_llm_output

    source = "در دسمبر ۲۰۲۰ سه گزارش حمله انتحاری در کابل ثبت شد و اطلاعات روز و هشت صبح آن را پوشش دادند."
    cits = [{"title": "گزارش کابل"}, {"title": "گزارش دوم"}]

    # Hallucinated sentence with invented number (280 million) + out-of-range citation [5] + grounded sentence [1]
    llm = (
        "در دسمبر ۲۰۲۰ سه گزارش حمله انتحاری در کابل توسط اطلاعات روز ثبت شد [1]. "
        "پایگاه داده ۲۸۰ میلیون بار در هفته کارخانه پتروشیمی ساخت [5]."
    )
    cleaned, rep = verify_and_sanitize_llm_output(llm, source, cits, question="how many suicide attacks in december 2020")
    assert cleaned is not None
    assert "۲۸۰" not in cleaned
    assert "[5]" not in cleaned
    assert "[1]" in cleaned
    assert rep["unverified_numbers_blocked"] >= 1
    assert rep["invalid_citations_removed"] >= 1
    assert rep["sentences_dropped"] == 1

    # Degenerate repetition loop must be rejected completely
    loop_txt = "در مورد گزارش‌های اخباری در مورد گزارش‌های اخباری در مورد گزارش‌های اخباری در مورد گزارش‌های اخباری."
    cleaned2, rep2 = verify_and_sanitize_llm_output(loop_txt, source, cits)
    assert cleaned2 is None
    assert rep2["repetition_loop_detected"] is True


def test_expert_reviews_storage_and_jsonl_export(tmp_path: Path):
    from anaram.expert_reviews import export_expert_reviews_jsonl, get_expert_reviews_summary, save_expert_review

    saved = save_expert_review(
        question="how many sucide attacks happened on december of 2020.",
        answer="3 direct headline reports",
        verdict="accurate",
        reviewer_name="Dr. Rahimi",
        expert_note="Exact count and clean dates.",
        abstained=False,
        llm_used=True,
        llm_model="anaram-4b",
        index_version="minilm+jina-reranker-v2",
        latency_ms=1450,
        retrieved_chunks=[{"chunk_id": "c1", "rerank_score": 0.42}],
        data_dir=tmp_path,
    )
    assert saved["id"] == 1
    summary = get_expert_reviews_summary(data_dir=tmp_path)
    assert summary["total_reviews"] == 1
    assert summary["verdict_counts"]["accurate"] == 1
    jsonl = export_expert_reviews_jsonl(data_dir=tmp_path)
    assert "Dr. Rahimi" in jsonl and "minilm+jina-reranker-v2" in jsonl
