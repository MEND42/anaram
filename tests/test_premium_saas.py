from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from anaram.agent_tools import plan_agent_tools
from anaram.auth import create_api_key, register_user, set_user_plan
from anaram.graph import build_anaram_graph
from anaram.nlp_events import build_event_clusters
from anaram.nlp_framing import build_sentiment_and_framing
from anaram.nlp_keyness import build_keyness_and_collocations
from anaram.nlp_ner import build_ner_and_cooccurrence
from anaram.nlp_topics import build_learned_topics
from anaram.rag import HybridDariRetriever
from anaram.web import create_app
from test_nlp_suite import _seed_nlp_workspace


def _prepare_full_saas_env(tmp_path: Path):
    data_dir = _seed_nlp_workspace(tmp_path)
    build_learned_topics(data_dir=data_dir)
    build_ner_and_cooccurrence(data_dir=data_dir)
    build_sentiment_and_framing(data_dir=data_dir)
    build_event_clusters(data_dir=data_dir, window_days=5, sim_threshold=0.75, min_shared_tokens=2)
    build_keyness_and_collocations(data_dir=data_dir)
    return data_dir


def test_accounts_api_keys_free_quotas_and_pro_gating(tmp_path: Path):
    data_dir = _prepare_full_saas_env(tmp_path)
    app = create_app(data_dir=data_dir)
    client = TestClient(app)

    # 1. Free anonymous visitor is blocked from Pro NLP & JSONL endpoints with 402
    assert client.get("/api/nlp/topics").status_code == 402
    assert client.get("/api/export/jsonl").status_code == 402
    assert client.post("/api/reports/generate", json={"format": "pdf", "scope": "province", "province": "Bamyan"}).status_code == 402

    # 2. Free user gets 3 /api/ask calls per day, 4th call returns 429
    dummy_vec = np.ones(8, dtype=np.float32) / np.sqrt(8)
    with patch("anaram.rag.DariEmbedder.embed_query", return_value=dummy_vec), patch(
        "anaram.rag.DariEmbedder.__init__", return_value=None
    ), patch("anaram.graph._call_openai_compatible_llm", return_value=None):
        for i in range(3):
            r = client.post("/api/ask", json={"question": "What are the top topics?"})
            assert r.status_code == 200, f"Ask #{i+1} failed: {r.text}"
            assert r.json()["quota"]["used_today"] == i + 1
            assert r.json()["quota"]["remaining"] == 3 - (i + 1)

        r4 = client.post("/api/ask", json={"question": "What are the top topics?"})
        assert r4.status_code == 429

    # 3. Register -> Login -> Upgrade to Pro -> Create API Key -> Unlimited Asks & Pro Endpoints
    reg = client.post(
        "/api/auth/register",
        json={"email": "journalist@kabul.af", "password": "strongpassword", "display_name": "Sara"},
    )
    assert reg.status_code == 200
    token = reg.json()["token"]
    auth_hdr = {"Authorization": f"Bearer {token}"}

    me_free = client.get("/api/auth/me", headers=auth_hdr).json()
    assert me_free["plan"] == "free"
    assert me_free["is_pro"] is False

    upg = client.post("/api/auth/upgrade-demo", json={"plan": "pro"}, headers=auth_hdr)
    assert upg.status_code == 200
    assert upg.json()["updated"]["plan"] == "pro"

    k_res = client.post("/api/auth/keys", json={"name": "Newsroom Script"}, headers=auth_hdr)
    assert k_res.status_code == 200
    raw_key = k_res.json()["api_key"]
    key_id = k_res.json()["id"]
    key_hdr = {"X-API-Key": raw_key}

    # Pro API key unlocks NLP endpoints and JSONL export
    assert client.get("/api/nlp/topics", headers=key_hdr).status_code == 200
    jsonl_r = client.get("/api/export/jsonl", headers=key_hdr)
    assert jsonl_r.status_code == 200
    lines = [l for l in jsonl_r.text.splitlines() if l.strip()]
    assert len(lines) == 8
    first_rec = json.loads(lines[0])
    assert "body_norm" not in first_rec  # copyright-safe metadata + NLP annotations only
    assert "framing" in first_rec

    # Revoking API key immediately blocks Pro access
    assert client.delete(f"/api/auth/keys/{key_id}", headers=auth_hdr).status_code == 200
    assert client.get("/api/nlp/topics", headers=key_hdr).status_code == 402


def test_tool_using_agent_multi_tool_execution(tmp_path: Path):
    data_dir = _prepare_full_saas_env(tmp_path)

    # Multi-tool planning: asks about BOTH sentiment/framing AND comparing two outlets
    planned = plan_agent_tools("Compare sentiment and framing between Etilaatroz and BBC Persian")
    tool_names = [n for n, _ in planned]
    assert "compare" in tool_names
    assert "get_sentiment_and_framing" in tool_names

    # Entity co-occurrence planning via parameterized top(what="entities")
    planned_ner = plan_agent_tools("Who is mentioned with طالبان and how has that changed?")
    assert planned_ner[0][0] == "top"
    assert planned_ner[0][1]["what"] == "entities"
    assert planned_ner[0][1]["entity"] == "طالبان"

    # Explain spike planning
    planned_spk = plan_agent_tools("Why did coverage of universities spike in 2022?")
    assert planned_spk[0][0] == "explain_spike"
    assert planned_spk[0][1]["term"] == "پوهنتون"
    assert planned_spk[0][1]["period"] == "2022"

    # Run inside compiled LangGraph with offline mock embedder
    class _DummyEmb:
        def embed_query(self, _q: str) -> np.ndarray:
            v = np.ones(8, dtype=np.float32)
            return v / np.linalg.norm(v)

    retriever = HybridDariRetriever(data_dir=data_dir, embedder=_DummyEmb())
    graph = build_anaram_graph(data_dir=data_dir, retriever=retriever)

    with patch("anaram.graph._call_openai_compatible_llm", return_value=None):
        out = graph.invoke(
            {
                "question": "Compare sentiment and framing between Etilaatroz and BBC Persian",
                "mode": "research",
                "intent": "",
                "trace": [],
                "search_query": "Compare sentiment and framing between Etilaatroz and BBC Persian",
                "outlet_filter": None,
                "year_filter": None,
                "top_k": 4,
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
    called = [tc["tool"] for tc in out["tool_calls"]]
    assert "compare" in called
    assert "get_sentiment_and_framing" in called
    assert len(out["charts"]) >= 2
    assert out["charts"][0]["normalized"] is True
    assert out["charts"][0]["methodology"]["formula"]
    assert len(out["follow_ups"]) >= 1
    assert out["methodology_note"]
    assert out["answer"]


def test_multi_filters_custom_analysis_alerts_and_pdf_docx_reports(tmp_path: Path):
    data_dir = _prepare_full_saas_env(tmp_path)
    u = register_user("analyst@anaram.af", "pass12345", "Analyst", data_dir=data_dir)
    set_user_plan(u["user_id"], "pro", data_dir=data_dir)
    key = create_api_key(u["user_id"], "pro", data_dir=data_dir)["api_key"]
    hdr = {"X-API-Key": key}

    app = create_app(data_dir=data_dir)
    client = TestClient(app)

    # 1. Bring-your-own multi-filter archive search (province + entity + framing + outlet)
    r_multi = client.get("/api/archive/search?province=Kabul&entity=طالبان")
    assert r_multi.status_code == 200
    assert r_multi.json()["total"] >= 1
    assert r_multi.json()["articles"][0]["framing"] is not None

    # 2. Saved Queries
    sq = client.post(
        "/api/custom/queries",
        json={"name": "Kabul Taliban Watch", "filters": {"province": "Kabul", "entity": "طالبان"}},
        headers=hdr,
    )
    assert sq.status_code == 200
    listed_sq = client.get("/api/custom/queries", headers=hdr).json()["queries"]
    assert len(listed_sq) == 1

    # 3. Custom Keyword Dictionary
    dr = client.post(
        "/api/custom/dictionaries/run",
        json={"name": "Higher Education", "terms": ["پوهنتون", "محصلان", "معارف"], "save": True},
        headers=hdr,
    )
    assert dr.status_code == 200
    assert dr.json()["analysis"]["total_matches"] >= 3
    assert dr.json()["saved"]["id"] >= 1

    # 4. Custom Cohort Comparison
    cc = client.post(
        "/api/custom/compare",
        json={
            "cohort_a": {"label": "2018-2020", "start_year": 2018, "end_year": 2020},
            "cohort_b": {"label": "2023-2024", "start_year": 2023, "end_year": 2024},
        },
        headers=hdr,
    )
    assert cc.status_code == 200
    assert cc.json()["cohort_a"]["articles"] >= 3
    assert cc.json()["cohort_b"]["articles"] >= 3

    # 5. Coverage Spike Alerts
    al = client.post(
        "/api/alerts",
        json={"name": "University Alert", "keyword": "پوهنتون", "threshold_multiplier": 1.2, "cadence": "weekly"},
        headers=hdr,
    )
    assert al.status_code == 200
    assert al.json()["initial_evaluation"]["peak_period"]
    run_res = client.post("/api/alerts/run", headers=hdr)
    assert run_res.status_code == 200
    assert run_res.json()["evaluated"] == 1

    # 6. PDF & Word (.docx) Policy Brief Generation with charts & citations
    with patch("anaram.nlp_summaries._call_openai_compatible_llm", return_value=None):
        pdf_r = client.post(
            "/api/reports/generate",
            json={"format": "pdf", "scope": "province", "province": "Bamyan", "start_year": 2014, "end_year": 2026},
            headers=hdr,
        )
        assert pdf_r.status_code == 200
        assert pdf_r.headers["content-type"].startswith("application/pdf")
        assert pdf_r.content.startswith(b"%PDF-")
        assert len(pdf_r.content) > 5000

        docx_r = client.post(
            "/api/reports/generate",
            json={"format": "docx", "scope": "province", "province": "Bamyan", "start_year": 2014, "end_year": 2026},
            headers=hdr,
        )
        assert docx_r.status_code == 200
        assert "wordprocessingml" in docx_r.headers["content-type"]
        assert docx_r.content.startswith(b"PK\x03\x04")
        assert len(docx_r.content) > 5000

    # 7. Shareable Saved Analysis (Pro creates, public link reads)
    sh = client.post(
        "/api/analyses/share",
        json={"title": "Bamyan Brief", "question": "Brief on Bamyan", "payload": {"answer": "خلاصه بامیان", "charts": [], "citations": []}},
        headers=hdr,
    )
    assert sh.status_code == 200
    sid = sh.json()["share_id"]
    fetched = client.get(f"/api/analyses/shared/{sid}")
    assert fetched.status_code == 200
    assert fetched.json()["question"] == "Brief on Bamyan"


def test_tool_sft_generator_and_100_question_eval(tmp_path: Path):
    from anaram.eval_suite import generate_100_question_eval_set, run_eval_suite
    from anaram.tool_sft_gen import build_tool_call_sft_dataset

    data_dir = _prepare_full_saas_env(tmp_path)
    sft = build_tool_call_sft_dataset(data_dir=data_dir, target_examples=120)
    assert sft["total_examples"] == 120
    assert Path(sft["output_path"]).exists()

    ev_path = generate_100_question_eval_set(data_dir=data_dir)
    lines = [l for l in ev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 100

    rep = run_eval_suite(data_dir=data_dir, model_label="test-eval", execute_tools_sample=6)
    assert rep["total_questions"] == 100
    assert rep["tool_routing_accuracy_pct"] >= 95.0
    assert rep["afghan_persian_dialect_purity_pct"] == 100.0
