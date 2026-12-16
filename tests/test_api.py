from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from anaram.rag import HybridDariRetriever, build_rag_index
from anaram.web import create_app
from test_analytics_and_rag import _DeterministicHashEmbedder, _seed_synthetic_corpus


def _build_test_client(tmp_path: Path, monkeypatch) -> TestClient:
    data_dir = _seed_synthetic_corpus(tmp_path)
    embedder = _DeterministicHashEmbedder(dim=64)
    build_rag_index(data_dir=data_dir, model_name=embedder.model_name, embedder=embedder)

    # Inject deterministic embedder so API tests never download Hugging Face models
    orig_init = HybridDariRetriever.__init__

    def _patched_init(self, data_dir=data_dir, embedder=embedder):
        orig_init(self, data_dir=data_dir, embedder=embedder)

    monkeypatch.setattr(HybridDariRetriever, "__init__", _patched_init)
    monkeypatch.delenv("ANARAM_ARTICLE_DISPLAY_MODE", raising=False)
    app = create_app(data_dir=data_dir)
    return TestClient(app)


def test_api_home_and_overview_without_hardcoded_training_curve(tmp_path: Path, monkeypatch):
    client = _build_test_client(tmp_path, monkeypatch)

    home = client.get("/")
    assert home.status_code == 200
    assert "آنارام" in home.text

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert body["total_articles"] == 3
    assert body["article_display_mode"] == "snippet"
    assert body["training_runs"] == []  # No hard-coded curve when training_logs.json absent!
    assert "qwen4_training_curve" not in body


def test_api_map_provinces_and_dossier(tmp_path: Path, monkeypatch):
    client = _build_test_client(tmp_path, monkeypatch)

    m = client.get("/api/map/provinces?start_year=2014&end_year=2026")
    assert m.status_code == 200
    assert len(m.json()["provinces"]) == 34

    bamyan = client.get("/api/map/province/Bamyan")
    assert bamyan.status_code == 200
    assert bamyan.json()["province_fa"] == "بامیان"
    assert bamyan.json()["total_articles"] == 2

    missing = client.get("/api/map/province/UnknownProvince")
    assert missing.status_code == 404


def test_api_archive_search_article_reader_and_csv_export(tmp_path: Path, monkeypatch):
    client = _build_test_client(tmp_path, monkeypatch)

    search = client.get("/api/archive/search?q=بامیان")
    assert search.status_code == 200
    assert search.json()["total"] == 2

    art = client.get("/api/article/etilaatroz_001")
    assert art.status_code == 200
    art_json = art.json()
    assert art_json["display_mode"] == "snippet"
    assert art_json["is_truncated"] is True

    assert client.get("/api/article/does_not_exist").status_code == 404

    csv_resp = client.get("/api/export/csv?province=Bamyan")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "etilaatroz_001" in csv_resp.text


def test_api_ask_langgraph_analytics_and_hybrid_rag(tmp_path: Path, monkeypatch):
    client = _build_test_client(tmp_path, monkeypatch)

    # Analytical route -> computes topics across corpus + generates charts
    r1 = client.post("/api/ask", json={"question": "What are the top 5 topics across all articles?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["intent"] == "topics_analytics"
    assert len(d1["charts"]) == 2
    assert d1["dialect_passed"] is True

    # Hybrid RAG route -> uses disk-backed FAISS + FTS5
    monkeypatch.setattr("anaram.graph._call_openai_compatible_llm",
                        lambda *a, **kw: "بازار کابل و ولایت هرات شاهد نوسان نرخ افغانی در برابر دالر بود [1].")
    r2 = client.post("/api/ask", json={"question": "وضعیت بازار و تجارت در هرات چگونه بوده است؟"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["intent"] == "hybrid_rag"
    assert len(d2["citations"]) >= 1
