from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.graph import (
    build_anaram_graph,
    check_afghan_dari_dialect,
    extract_atomic_claims,
    verify_claim_against_archive,
)
from anaram.lexicon import IRANIAN_TO_AFGHAN_MAP, PASHTO_LOANWORDS, compute_lexicon_analysis
from anaram.nlp_events import build_event_clusters
from anaram.nlp_framing import build_sentiment_and_framing
from anaram.nlp_keyness import build_keyness_and_collocations
from anaram.nlp_ner import build_ner_and_cooccurrence, query_entity_cooccurrence
from anaram.nlp_summaries import summarize_event, summarize_period, summarize_province
from anaram.nlp_topics import build_learned_topics
from anaram.rag import HybridDariRetriever, build_disk_indexes_from_existing
from anaram.web import create_app


def _seed_nlp_workspace(tmp_path: Path) -> Path:
    """Create a synthetic Afghan Persian corpus with embeddings spanning 2018-2024 and 3 outlets."""
    art_dir = tmp_path / "articles" / "outlet=etilaatroz"
    art_dir.mkdir(parents=True)

    rows = [
        # Event 1 (same 2-day window, 2 outlets, Bamyan university / education)
        {
            "article_id": "n01",
            "outlet": "etilaatroz",
            "year": 2019,
            "published_date_gregorian": "2019-04-10",
            "published_date_shamsi": "1398-01-21",
            "wayback_timestamp": "20190410100000",
            "wayback_url": "https://web.archive.org/web/20190410/etilaatroz/n01",
            "original_url": "https://etilaatroz.com/n01",
            "content_hash": "nh01",
            "title_norm": "افتتاح کتابخانه جدید در پوهنتون بامیان با حضور محصلان",
            "body_norm": "در ولایت بامیان کتابخانه جدید پوهنتون بامیان در ماه حمل با حضور محصلان، استادان و والی بامیان افتتاح شد و توسعه آموزش عالی در معارف مورد استقبال قرار گرفت. اشرف غنی و وزارت تحصیلات عالی بر رشد پوهنتون‌ها تاکید کردند.",
            "word_count": 40,
        },
        {
            "article_id": "n02",
            "outlet": "hashte_subh",
            "year": 2019,
            "published_date_gregorian": "2019-04-11",
            "published_date_shamsi": "1398-01-22",
            "wayback_timestamp": "20190411100000",
            "wayback_url": "https://web.archive.org/web/20190411/8am/n02",
            "original_url": "https://8am.media/n02",
            "content_hash": "nh02",
            "title_norm": "گشایش کتابخانه پوهنتون بامیان و استقبال محصلان از امکانات جدید",
            "body_norm": "محصلان پوهنتون بامیان در ولایت بامیان از افتتاح کتابخانه جدید در ماه حمل استقبال کردند. والی بامیان و وزارت تحصیلات عالی اعلام کردند که این برنامه برای پیشرفت آموزش و معارف اجرا شده است.",
            "word_count": 36,
        },
        # Event 2 (post-2021, 2 outlets, Kabul girls education restriction / rights + contradiction test)
        {
            "article_id": "n03",
            "outlet": "etilaatroz",
            "year": 2023,
            "published_date_gregorian": "2023-09-10",
            "published_date_shamsi": "1402-06-19",
            "wayback_timestamp": "20230910100000",
            "wayback_url": "https://web.archive.org/web/20230910/etilaatroz/n03",
            "original_url": "https://etilaatroz.com/n03",
            "content_hash": "nh03",
            "title_norm": "انتقاد شدید سازمان ملل از ادامه ممنوعیت تحصیل دختران در پوهنتون کابل",
            "body_norm": "سازمان ملل متحد و یوناما در کابل نسبت به نقض حقوق بشر و ممنوعیت تحصیل دختران در پوهنتون کابل و مکاتب دخترانه ابراز نگرانی عمیق کردند. طالبان این انتقادها را رد کرد و مدعی شد شرایط در حال بررسی است.",
            "word_count": 42,
        },
        {
            "article_id": "n04",
            "outlet": "bbc_dari",
            "year": 2023,
            "published_date_gregorian": "2023-09-12",
            "published_date_shamsi": "1402-06-21",
            "wayback_timestamp": "20230912100000",
            "wayback_url": "https://web.archive.org/web/20230912/bbc/n04",
            "original_url": "https://bbc.com/persian/n04",
            "content_hash": "nh04",
            "title_norm": "واکنش سازمان ملل به ممنوعیت تحصیل دختران و بسته ماندن دانشگاه‌ها در کابل",
            "body_norm": "گزارشگر ویژه سازمان ملل و یوناما در کابل ممنوعیت تحصیل دختران و بسته ماندن دانشگاه کابل را محکوم کرد. خبرگزاری‌ها گزارش دادند که دانشجویان و استادان خواستار بازگشایی مکاتب دخترانه و رعایت حقوق زنان شدند.",
            "word_count": 39,
        },
        # Economy & Currency (post-2021)
        {
            "article_id": "n05",
            "outlet": "pajhwok_dari",
            "year": 2024,
            "published_date_gregorian": "2024-05-14",
            "published_date_shamsi": "1403-02-25",
            "wayback_timestamp": "20240514100000",
            "wayback_url": "https://web.archive.org/web/20240514/pajhwok/n05",
            "original_url": "https://pajhwok.com/n05",
            "content_hash": "nh05",
            "title_norm": "ثبات نرخ افغانی در برابر دالر در بازار سرای شهزاده کابل",
            "body_norm": "د افغانستان بانک اعلام کرد که نرخ دالر در بازار کابل با ثبات بوده و تجارت و صادرات از طریق گمرک هرات و سرک حلقوی افزایش یافته است. اتاق تجارت از رشد بازار خبر داد.",
            "word_count": 38,
        },
        {
            "article_id": "n06",
            "outlet": "etilaatroz",
            "year": 2024,
            "published_date_gregorian": "2024-06-20",
            "published_date_shamsi": "1403-03-31",
            "wayback_timestamp": "20240620100000",
            "wayback_url": "https://web.archive.org/web/20240620/etilaatroz/n06",
            "original_url": "https://etilaatroz.com/n06",
            "content_hash": "nh06",
            "title_norm": "افزایش فقر و بیکاری در ولایت هرات و نگرانی از وضعیت اقتصاد",
            "body_norm": "بر اساس گزارش بانک جهانی، فقر و بیکاری در ولایت هرات و ولسوالی‌های اطراف افزایش یافته و قیمت مواد غذایی در بازار بالا رفته است. د افغانستان بانک سیاست جدیدی برای ثبات افغانی و دالر اعلام کرد.",
            "word_count": 39,
        },
        # Security (pre-2021)
        {
            "article_id": "n07",
            "outlet": "hashte_subh",
            "year": 2018,
            "published_date_gregorian": "2018-07-02",
            "published_date_shamsi": "1397-04-11",
            "wayback_timestamp": "20180702100000",
            "wayback_url": "https://web.archive.org/web/20180702/8am/n07",
            "original_url": "https://8am.media/n07",
            "content_hash": "nh07",
            "title_norm": "انفجار خونین و حمله انتحاری در کابل تلفات سنگین برجا گذاشت",
            "body_norm": "انفجار و حمله انتحاری در سرک دارالامان کابل موجب کشته و زخمی شدن ده‌ها تن شد. اشرف غنی و عبدالله عبدالله این حمله تروریستی داعش را محکوم کردند و نیروهای امنیتی عملیات نظامی را آغاز کردند.",
            "word_count": 40,
        },
        {
            "article_id": "n08",
            "outlet": "pajhwok_dari",
            "year": 2020,
            "published_date_gregorian": "2020-02-29",
            "published_date_shamsi": "1398-12-10",
            "wayback_timestamp": "20200229100000",
            "wayback_url": "https://web.archive.org/web/20200229/pajhwok/n08",
            "original_url": "https://pajhwok.com/n08",
            "content_hash": "nh08",
            "title_norm": "امضای توافق دوحه میان امریکا و طالبان با حضور زلمی خلیلزاد",
            "body_norm": "زلمی خلیلزاد و ملا عبدالغنی برادر توافق‌نامه صلح دوحه را در قطر امضا کردند. اشرف غنی در ارگ کابل نشست خبری برگزار کرد و وزارت خارجه پاکستان از مذاکرات صلح استقبال کرد.",
            "word_count": 34,
        },
    ]

    pq.write_table(pa.Table.from_pylist(rows), art_dir / "year=mixed.parquet")

    # Build synthetic deterministic 8D embeddings reflecting the topical clusters + identical event vectors
    rag_dir = tmp_path / "rag"
    rag_dir.mkdir(parents=True)
    chunks = [
        {
            "chunk_id": f"{r['article_id']}_c0",
            "article_id": r["article_id"],
            "chunk_index": 0,
            "outlet": r["outlet"],
            "year": r["year"],
            "published_date_gregorian": r["published_date_gregorian"],
            "published_date_shamsi": r["published_date_shamsi"],
            "title_norm": r["title_norm"],
            "wayback_url": r["wayback_url"],
            "original_url": r["original_url"],
            "chunk_text": f"{r['title_norm']}\n\n{r['body_norm']}",
        }
        for r in rows
    ]
    pq.write_table(pa.Table.from_pylist(chunks), rag_dir / "chunks.parquet")

    raw_vecs = np.array(
        [
            [0.95, 0.20, 0.05, 0.00, 0.00, 0.00, 0.00, 0.00],  # n01 Bamyan univ
            [0.94, 0.22, 0.04, 0.00, 0.00, 0.00, 0.00, 0.00],  # n02 Bamyan univ (same event!)
            [0.10, 0.94, 0.15, 0.05, 0.00, 0.00, 0.00, 0.00],  # n03 Kabul rights/girls
            [0.12, 0.93, 0.14, 0.06, 0.00, 0.00, 0.00, 0.00],  # n04 Kabul rights/girls (same event!)
            [0.00, 0.05, 0.96, 0.10, 0.05, 0.00, 0.00, 0.00],  # n05 Economy
            [0.00, 0.08, 0.95, 0.12, 0.05, 0.00, 0.00, 0.00],  # n06 Economy
            [0.00, 0.00, 0.05, 0.97, 0.10, 0.05, 0.00, 0.00],  # n07 Security
            [0.00, 0.05, 0.10, 0.15, 0.95, 0.10, 0.00, 0.00],  # n08 Doha diplomacy
        ],
        dtype=np.float32,
    )
    raw_vecs /= np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    np.save(rag_dir / "embeddings.npy", raw_vecs)
    (rag_dir / "index_meta.json").write_text(
        json.dumps({"model_name": "test-8d", "num_chunks": len(chunks), "embedding_dim": 8}),
        encoding="utf-8",
    )
    build_disk_indexes_from_existing(data_dir=tmp_path)
    return tmp_path


def test_expanded_lexicon_and_analysis(tmp_path: Path):
    data_dir = _seed_nlp_workspace(tmp_path)
    assert len(IRANIAN_TO_AFGHAN_MAP) >= 75
    assert len(PASHTO_LOANWORDS) >= 30

    # Dialect drift catches corpus-confirmed Iranian markers such as بیمارستان, استان and Iranian month names
    warnings = check_afghan_dari_dialect("در فروردین در بیمارستان استان تهران")
    assert len(warnings) >= 3

    lex = compute_lexicon_analysis(data_dir=data_dir)
    assert lex["articles_analyzed"] == 8
    assert lex["by_outlet"]
    # BBC Persian sample contains دانشگاه/دانشجویان so its Afghan ratio < Etilaatroz
    by_o = {o["outlet"]: o for o in lex["by_outlet"]}
    assert by_o["etilaatroz"]["afghan_authenticity_pct"] > by_o["bbc_dari"]["afghan_authenticity_pct"]


def test_learned_topics_ner_framing_events_keyness_pipeline(tmp_path: Path):
    data_dir = _seed_nlp_workspace(tmp_path)

    # 1. Learned topics
    topics = build_learned_topics(data_dir=data_dir)
    assert topics["discovered_topics_count"] >= 2
    assert topics["total_articles"] == 8
    assert topics["topics"][0]["keywords"]

    # 2. NER + Co-occurrence
    ner = build_ner_and_cooccurrence(data_dir=data_dir)
    assert ner["total_mentions"] > 10
    assert ner["cooccurrence_edges_count"] > 0
    ego = query_entity_cooccurrence("طالبان", data_dir=data_dir)
    assert ego["neighbors"]

    # 3. Sentiment & Framing classifier
    framing = build_sentiment_and_framing(data_dir=data_dir)
    assert framing["total_articles"] == 8
    assert len(framing["by_outlet"]) == 4

    # 4. Event clustering & timelines (must pair n01+n02 and n03+n04!)
    events = build_event_clusters(data_dir=data_dir, window_days=5, sim_threshold=0.75, min_shared_tokens=2)
    assert events["total_cross_outlet_events"] >= 2
    first_evt = events["events"][0]
    assert first_evt["outlet_count"] >= 2
    assert first_evt["first_outlet"] in {"etilaatroz", "hashte_subh", "bbc_dari"}

    # 5. Keyness & Collocations
    keyness = build_keyness_and_collocations(data_dir=data_dir)
    assert keyness["total_articles"] == 8
    assert keyness["outlet_keywords"]

    # 6. Grounded summaries (province, period, event)
    with patch("anaram.nlp_summaries._call_openai_compatible_llm", return_value=None):
        p_sum = summarize_province("Bamyan", data_dir=data_dir)
        assert p_sum["scope"] == "province"
        assert "بامیان" in p_sum["summary_fa"]

        per_sum = summarize_period(2021, 2026, data_dir=data_dir)
        assert per_sum["scope"] == "period"

        evt_sum = summarize_event(first_evt["event_id"], data_dir=data_dir)
        assert evt_sum["scope"] == "event"


def test_structured_claim_verification_and_nlp_api(tmp_path: Path):
    data_dir = _seed_nlp_workspace(tmp_path)
    build_learned_topics(data_dir=data_dir)
    build_ner_and_cooccurrence(data_dir=data_dir)
    build_sentiment_and_framing(data_dir=data_dir)
    events = build_event_clusters(data_dir=data_dir, window_days=5, sim_threshold=0.75, min_shared_tokens=2)
    build_keyness_and_collocations(data_dir=data_dir)

    claims = extract_atomic_claims("کتابخانه پوهنتون بامیان افتتاح شد. سازمان ملل از ممنوعیت تحصیل دختران انتقاد کرد.")
    assert len(claims) == 2

    # Mock embedder query vector for fast offline test
    dummy_qvec = np.array([0.10, 0.94, 0.15, 0.05, 0.00, 0.00, 0.00, 0.00], dtype=np.float32)
    dummy_qvec /= np.linalg.norm(dummy_qvec)

    class _DummyEmbedder:
        def embed_query(self, _q: str) -> np.ndarray:
            return dummy_qvec

    retriever = HybridDariRetriever(data_dir=data_dir, embedder=_DummyEmbedder())

    with patch("anaram.graph._call_openai_compatible_llm", return_value=None):
        rep = verify_claim_against_archive(
            "سازمان ملل از ممنوعیت تحصیل دختران در پوهنتون کابل انتقاد کرد",
            retriever=retriever,
        )
        assert rep["verdict"] in {"SUPPORTED", "CONTESTED", "PARTIALLY_SUPPORTED", "REFUTED"}
        assert len(rep["evidence_for"]) + len(rep["evidence_against"]) >= 1

        graph = build_anaram_graph(data_dir=data_dir, retriever=retriever)
        out = graph.invoke(
            {
                "question": "سازمان ملل از ممنوعیت تحصیل دختران در پوهنتون کابل انتقاد کرد",
                "mode": "verify",
                "intent": "",
                "trace": [],
                "search_query": "سازمان ملل از ممنوعیت تحصیل دختران در پوهنتون کابل انتقاد کرد",
                "outlet_filter": None,
                "year_filter": None,
                "top_k": 5,
                "retrieval_attempts": 0,
                "analytics_result": None,
                "tool_calls": [],
                "charts": [],
                "follow_ups": [],
                "explore_filters": {},
                "methodology_note": "",
                "retrieved_chunks": [],
                "relevant_chunks": [],
                "verification_report": None,
                "answer": "",
                "llm_used": False,
                "llm_model": "offline-extractive",
                "citations": [],
                "dialect_warnings": [],
                "dialect_passed": True,
            }
        )
        assert out["intent"] == "claim_verification"
        assert out["verification_report"] is not None
        assert out["verification_report"]["claims_count"] >= 1

    # Verify all new FastAPI NLP & Summary endpoints with a Pro API key
    from anaram.auth import create_api_key, register_user, set_user_plan

    u = register_user("pro@anaram.test", "secret123", "Pro Tester", data_dir=data_dir)
    set_user_plan(u["user_id"], "pro", data_dir=data_dir)
    key = create_api_key(u["user_id"], "test-key", data_dir=data_dir)["api_key"]
    hdr = {"X-API-Key": key}

    app = create_app(data_dir=data_dir)
    client = TestClient(app)

    assert client.get("/api/nlp/topics", headers=hdr).status_code == 200
    assert client.get("/api/nlp/entities", headers=hdr).status_code == 200
    assert client.get("/api/nlp/entities/cooccurrence?entity=طالبان", headers=hdr).status_code == 200
    assert client.get("/api/nlp/framing", headers=hdr).status_code == 200
    assert client.get("/api/nlp/events", headers=hdr).status_code == 200
    assert client.get("/api/nlp/lexicon", headers=hdr).status_code == 200
    assert client.get("/api/nlp/keyness", headers=hdr).status_code == 200

    with patch("anaram.nlp_summaries._call_openai_compatible_llm", return_value=None):
        assert client.get("/api/summary/province/Bamyan", headers=hdr).status_code == 200
        assert client.get("/api/summary/period?start_year=2021&end_year=2026", headers=hdr).status_code == 200
        eid = events["events"][0]["event_id"]
        assert client.get(f"/api/summary/event/{eid}", headers=hdr).status_code == 200
