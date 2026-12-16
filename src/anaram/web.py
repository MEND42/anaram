from __future__ import annotations

import dataclasses
import json
import threading
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from anaram.explore_data import add_explore_routes
from anaram.alerts import (
    create_alert_rule,
    delete_alert_rule,
    evaluate_alert_rule,
    list_alert_events,
    list_alert_rules,
    run_user_alerts,
)
from anaram.analytics import (
    get_corpus_profile,
    OUTLET_LABELS,
    PROVINCE_LOOKUP,
    ANARAM_PALETTE,
    compute_corpus_overview,
    compute_keyword_timeline,
    compute_province_dossier,
    compute_province_map_matrix,
    compute_top_provinces,
    compute_top_topics,
    export_articles_csv,
    export_articles_jsonl,
    get_article_display_mode,
    get_full_article,
    load_sample_dpo_pairs,
    load_training_logs,
    search_archive_articles,
)
from anaram.auth import (
    PLAN_LIMITS,
    Principal,
    check_and_consume_ask_quota,
    create_api_key,
    get_daily_usage,
    get_shared_analysis,
    init_accounts_db,
    is_demo_upgrade_allowed,
    invited_member,
    is_plan_enforcement_enabled,
    list_api_keys,
    list_shared_analyses,
    login_user,
    register_user,
    resolve_principal,
    revoke_api_key,
    save_shared_analysis,
    set_user_plan,
)
from anaram.capture import TESTER_DAILY_CAP, answers_today, capture_router, install_private_mode, identify, log_answer
from anaram.config import DEFAULT_DATA_DIR
from anaram.english import question_language
from anaram.eval_suite import load_latest_eval_report
from anaram.expert_reviews import (
    export_expert_reviews_jsonl,
    get_expert_reviews_summary,
    save_expert_review,
)
from anaram.custom_analysis import (
    compare_custom_cohorts,
    delete_custom_dictionary,
    delete_saved_query,
    evaluate_custom_dictionary,
    list_custom_dictionaries,
    list_saved_queries,
    save_custom_dictionary,
    save_query,
)
from anaram.graph import build_anaram_graph
from anaram.lexicon import compute_lexicon_analysis
from anaram.nlp_common import nlp_dir
from anaram.nlp_events import load_events_summary
from anaram.nlp_framing import load_framing_summary
from anaram.nlp_keyness import load_keyness_summary
from anaram.nlp_ner import load_ner_summary, query_entity_cooccurrence
from anaram.nlp_summaries import summarize_event, summarize_period, summarize_province
from anaram.nlp_topics import load_learned_topics
from anaram.rag import HybridDariRetriever
from anaram.reports import (
    build_report_payload,
    generate_policy_brief_docx,
    generate_policy_brief_pdf,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    mode: str = Field("research", pattern="^(research|brief)$")
    outlet: Optional[str] = Field(None, max_length=40)
    year: Optional[int] = Field(None, ge=1900, le=2100)
    province: Optional[str] = Field(None, max_length=40)
    top_k: int = Field(5, ge=1, le=10)
    answer_lang: Optional[str] = Field(None, pattern="^(fa|en)$")  # only for suggested questions; otherwise the language of the question


class AuthRegisterRequest(BaseModel):
    email: str
    password: str
    display_name: str = ""


class AuthLoginRequest(BaseModel):
    email: str
    password: str


class CreateApiKeyRequest(BaseModel):
    name: str = "Research API Key"


class DemoPlanRequest(BaseModel):
    plan: str = "pro"  # free | pro


class SaveQueryRequest(BaseModel):
    name: str
    filters: Dict[str, Any]


class CustomDictionaryRequest(BaseModel):
    name: str
    terms: List[str]
    description: str = ""
    start_year: int = Field(2014, ge=1900, le=2100)
    end_year: int = Field(2026, ge=1900, le=2100)
    outlet: Optional[str] = None
    save: bool = False


class CohortCompareRequest(BaseModel):
    cohort_a: Dict[str, Any]
    cohort_b: Dict[str, Any]


class CreateAlertRequest(BaseModel):
    name: str = ""
    keyword: str
    outlet: Optional[str] = None
    province: Optional[str] = None
    threshold_multiplier: float = 1.8
    cadence: str = "weekly"
    webhook_url: Optional[str] = None


class GenerateReportRequest(BaseModel):
    format: str = "pdf"  # pdf | docx
    scope: str = "custom"  # custom | province | event | period
    title: str = ""
    answer_text: str = ""
    province: Optional[str] = None
    event_id: Optional[str] = None
    start_year: int = 2014
    end_year: int = 2026
    outlet: Optional[str] = None
    charts: Optional[List[Dict[str, Any]]] = None
    citations: Optional[List[Dict[str, Any]]] = None


class ShareAnalysisRequest(BaseModel):
    title: str = ""
    question: str
    payload: Dict[str, Any]


def create_app(data_dir: Path = DEFAULT_DATA_DIR) -> FastAPI:
    init_accounts_db(data_dir)
    app = FastAPI(
        title="آنارام (Anaram) — Media Intelligence and News Archive for Afghanistan",
        version="3.1.0",
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(capture_router(data_dir, STATIC_DIR))
    if os.getenv("ANARAM_PRIVATE", "false").strip().lower() == "true":
        install_private_mode(app, data_dir)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> Dict[str, Any]:
        return {"ok": True}

    state: Dict[str, Any] = {"graph": None, "overview": None}
    graph_lock = threading.Lock()

    def get_graph():
        with graph_lock:
            if state["graph"] is None:
                retriever = HybridDariRetriever(data_dir=data_dir)
                state["graph"] = build_anaram_graph(data_dir=data_dir, retriever=retriever)
        return state["graph"]

    members: Dict[int, int] = {}

    def get_principal(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> Principal:
        client_ip = request.client.host if request.client else "127.0.0.1"
        principal = resolve_principal(
            authorization=authorization,
            x_api_key=x_api_key,
            client_ip=client_ip,
            data_dir=data_dir,
        )
        tester = identify(request, data_dir)
        if tester is not None:  # invited experts are not limited by the free plan
            principal = dataclasses.replace(principal, plan="pro", subject_key=f"tester:{tester['id']}")
            if principal.user_id is None:  # their own lists and alerts, without an account or a password
                if tester["id"] not in members:
                    members[tester["id"]] = invited_member(tester["id"], tester["name"], data_dir=data_dir)
                principal = dataclasses.replace(principal, user_id=members[tester["id"]], display_name=tester["name"], auth_method="invite")
        elif not is_plan_enforcement_enabled():  # no plans: everyone has every tool
            principal = dataclasses.replace(principal, plan="pro")
        return principal

    def require_authenticated(principal: Principal = Depends(get_principal)) -> Principal:
        if principal.user_id is None or principal.auth_method == "invite":
            raise HTTPException(
                status_code=401,
                detail="Please sign in or pass a valid X-API-Key header to use this endpoint.",
            )
        return principal

    def require_pro(feature_name: str):
        def _dep(principal: Principal = Depends(get_principal)) -> Principal:
            if is_plan_enforcement_enabled() and not principal.is_pro:
                raise HTTPException(
                    status_code=402,
                    detail={
                        "message": f"'{feature_name}' requires Researcher & Newsroom Pro.",
                        "plan_required": "pro",
                        "current_plan": principal.plan,
                        "feature": feature_name,
                    },
                )
            return principal

        return _dep

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        ico = STATIC_DIR / "favicon.ico"
        if ico.exists():
            return FileResponse(str(ico), media_type="image/x-icon")
        raise HTTPException(status_code=404)

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    # ==================== ACCOUNTS, API KEYS & PLAN QUOTAS ====================

    @app.post("/api/auth/register")
    def api_register(req: AuthRegisterRequest) -> Dict[str, Any]:
        try:
            user = register_user(
                email=req.email,
                password=req.password,
                display_name=req.display_name,
                plan="free",
                data_dir=data_dir,
            )
            return user
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/auth/login")
    def api_login(req: AuthLoginRequest) -> Dict[str, Any]:
        try:
            return login_user(email=req.email, password=req.password, data_dir=data_dir)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc))

    @app.get("/api/auth/me")
    def api_me(principal: Principal = Depends(get_principal)) -> Dict[str, Any]:
        used = get_daily_usage(principal.subject_key, endpoint="ask", data_dir=data_dir)
        return {
            **principal.to_dict(asks_used_today=used),
            "plan_enforcement": is_plan_enforcement_enabled(),
            "demo_upgrade_allowed": is_demo_upgrade_allowed(),
            "plans": PLAN_LIMITS,
        }

    @app.post("/api/auth/upgrade-demo")
    def api_upgrade_demo(
        req: DemoPlanRequest,
        principal: Principal = Depends(require_authenticated),
    ) -> Dict[str, Any]:
        if not is_demo_upgrade_allowed():
            raise HTTPException(status_code=403, detail="Instant demo upgrades are disabled in production.")
        updated = set_user_plan(int(principal.user_id), plan=req.plan, data_dir=data_dir)
        return {"updated": updated, "limits": PLAN_LIMITS.get(updated["plan"], PLAN_LIMITS["free"])}

    @app.get("/api/auth/keys")
    def api_list_keys(principal: Principal = Depends(require_authenticated)) -> Dict[str, Any]:
        return {"keys": list_api_keys(int(principal.user_id), data_dir=data_dir)}

    @app.post("/api/auth/keys")
    def api_create_key(
        req: CreateApiKeyRequest,
        principal: Principal = Depends(require_authenticated),
    ) -> Dict[str, Any]:
        try:
            return create_api_key(int(principal.user_id), name=req.name, data_dir=data_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/auth/keys/{key_id}")
    def api_revoke_key(
        key_id: int,
        principal: Principal = Depends(require_authenticated),
    ) -> Dict[str, Any]:
        ok = revoke_api_key(int(principal.user_id), key_id=key_id, data_dir=data_dir)
        if not ok:
            raise HTTPException(status_code=404, detail="API key not found.")
        return {"revoked": True, "id": key_id}

    # ==================== CORE ATLAS, MULTI-FILTER ARCHIVE & EXPORTS ====================

    @app.get("/api/overview")
    def api_overview(principal: Principal = Depends(get_principal)) -> Dict[str, Any]:
        if state["overview"] is None:
            state["overview"] = compute_corpus_overview(data_dir=data_dir)
        learned_topics = load_learned_topics(data_dir=data_dir)
        events = load_events_summary(data_dir=data_dir)
        ner = load_ner_summary(data_dir=data_dir)
        used = get_daily_usage(principal.subject_key, endpoint="ask", data_dir=data_dir)

        # Expose lightweight filter catalogs (learned topic names + top entity names) for UI multi-filters
        learned_catalog = [
            {"topic_id": t["topic_id"], "label_fa": t["label_fa"], "label_en": t["label_en"], "articles": t["articles"]}
            for t in (learned_topics.get("topics", []) if learned_topics else [])
        ]
        entity_catalog = []
        if ner:
            for etype in ("PERSON", "ORG"):
                for e in ner.get("top_by_type", {}).get(etype, [])[:15]:
                    entity_catalog.append({"entity": e["entity"], "entity_en": e["entity_en"], "type": etype, "total": e["total"]})

        return {
            **state["overview"],
            "corpus_profile": get_corpus_profile(data_dir),
            "palette": ANARAM_PALETTE,
            "article_display_mode": get_article_display_mode(),
            "training_runs": load_training_logs(data_dir=data_dir),
            "sample_dpo": load_sample_dpo_pairs(data_dir=data_dir, limit=6),
            "eval_report": load_latest_eval_report(data_dir=data_dir),
            "learned_topics_catalog": learned_catalog,
            "entity_filter_catalog": entity_catalog,
            "account": principal.to_dict(asks_used_today=used),
            "nlp_status": {
                "learned_topics_ready": learned_topics is not None,
                "discovered_topics_count": learned_topics["discovered_topics_count"] if learned_topics else 0,
                "events_ready": events is not None,
                "events_count": events["total_cross_outlet_events"] if events else 0,
                "ner_ready": ner is not None,
                "unique_entities": ner["unique_entities"] if ner else 0,
            },
        }

    @app.get("/api/map/provinces")
    def api_map_provinces(
        topic_index: Optional[int] = Query(None, ge=0, le=7),
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
        q: Optional[str] = None,
    ) -> Dict[str, Any]:
        return compute_province_map_matrix(
            data_dir=data_dir,
            topic_index=topic_index,
            start_year=start_year,
            end_year=end_year,
            outlet=outlet or None,
            keyword=q or None,
        )

    @app.get("/api/map/province/{province_name}")
    def api_province_dossier(
        province_name: str,
        topic_index: Optional[int] = Query(None, ge=0, le=7),
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
        q: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            dossier = compute_province_dossier(
                province=province_name,
                data_dir=data_dir,
                topic_index=topic_index,
                start_year=start_year,
                end_year=end_year,
                outlet=outlet or None,
                keyword=q or None,
            )
            keyness = load_keyness_summary(data_dir=data_dir)
            dossier["distinctive_keywords"] = (
                keyness.get("province_keywords", {}).get(dossier["province_en"], []) if keyness else []
            )
            return dossier
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/archive/search")
    def api_archive_search(
        q: Optional[str] = None,
        province: Optional[str] = None,
        outlet: Optional[str] = None,
        topic_index: Optional[int] = Query(None, ge=0, le=7),
        learned_topic_id: Optional[int] = Query(None, ge=0),
        entity: Optional[str] = None,
        framing: Optional[str] = None,
        tone: Optional[str] = None,
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        limit: int = Query(24, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ) -> Dict[str, Any]:
        return search_archive_articles(
            data_dir=data_dir,
            query=q or None,
            province=province or None,
            outlet=outlet or None,
            topic_index=topic_index,
            learned_topic_id=learned_topic_id,
            entity=entity or None,
            framing=framing or None,
            tone=tone or None,
            start_year=start_year,
            end_year=end_year,
            limit=limit,
            offset=offset,
        )

    add_explore_routes(app, data_dir)

    @app.get("/api/article/{article_id}")
    def api_article(article_id: str) -> Dict[str, Any]:
        article = get_full_article(article_id=article_id, data_dir=data_dir)
        if not article:
            raise HTTPException(status_code=404, detail="Article not found in archive.")
        return article

    @app.get("/api/export/csv")
    def api_export_csv(
        q: Optional[str] = None,
        province: Optional[str] = None,
        outlet: Optional[str] = None,
        topic_index: Optional[int] = Query(None, ge=0, le=7),
        learned_topic_id: Optional[int] = Query(None, ge=0),
        entity: Optional[str] = None,
        framing: Optional[str] = None,
        tone: Optional[str] = None,
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        limit: Optional[int] = Query(None, ge=1, le=25000),
        principal: Principal = Depends(get_principal),
    ) -> Response:
        plan_cap = int(principal.limits["max_export_rows"])
        max_rows = min(limit, plan_cap) if limit else plan_cap
        csv_text = export_articles_csv(
            data_dir=data_dir,
            query=q or None,
            province=province or None,
            outlet=outlet or None,
            topic_index=topic_index,
            learned_topic_id=learned_topic_id,
            entity=entity or None,
            framing=framing or None,
            tone=tone or None,
            start_year=start_year,
            end_year=end_year,
            max_rows=max_rows,
        )
        fname = f"anaram_{province or 'afghanistan'}_{start_year}_{end_year}.csv".replace(" ", "_")
        return Response(
            content=csv_text.encode("utf-8"),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{fname}"',
                "X-Anaram-Export-Cap": str(plan_cap),
                "X-Anaram-Plan": principal.plan,
            },
        )

    @app.get("/api/export/jsonl")
    def api_export_jsonl(
        q: Optional[str] = None,
        province: Optional[str] = None,
        outlet: Optional[str] = None,
        topic_index: Optional[int] = Query(None, ge=0, le=7),
        learned_topic_id: Optional[int] = Query(None, ge=0),
        entity: Optional[str] = None,
        framing: Optional[str] = None,
        tone: Optional[str] = None,
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        limit: int = Query(5000, ge=1, le=25000),
        principal: Principal = Depends(require_pro("Bulk JSONL Export")),
    ) -> Response:
        jsonl_text = export_articles_jsonl(
            data_dir=data_dir,
            query=q or None,
            province=province or None,
            outlet=outlet or None,
            topic_index=topic_index,
            learned_topic_id=learned_topic_id,
            entity=entity or None,
            framing=framing or None,
            tone=tone or None,
            start_year=start_year,
            end_year=end_year,
            max_rows=min(limit, int(principal.limits["max_export_rows"])),
        )
        fname = f"anaram_{province or 'afghanistan'}_{start_year}_{end_year}.jsonl".replace(" ", "_")
        return Response(
            content=jsonl_text.encode("utf-8"),
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )

    @app.get("/api/analytics/topics")
    def api_topics(
        top_n: int = Query(5, ge=3, le=8),
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
    ) -> Dict[str, Any]:
        return compute_top_topics(
            data_dir=data_dir,
            top_n=top_n,
            start_year=start_year,
            end_year=end_year,
            outlet=outlet or None,
        )

    @app.get("/api/analytics/provinces")
    def api_provinces(
        top_n: int = Query(10, ge=5, le=34),
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
    ) -> Dict[str, Any]:
        return compute_top_provinces(
            data_dir=data_dir,
            top_n=top_n,
            start_year=start_year,
            end_year=end_year,
        )

    @app.get("/api/analytics/keyword")
    def api_keyword(
        q: str = Query(..., min_length=1),
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            return compute_keyword_timeline(
                keyword=q,
                data_dir=data_dir,
                start_year=start_year,
                end_year=end_year,
                outlet=outlet or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ==================== PRO NLP INTELLIGENCE ENDPOINTS ====================

    @app.get("/api/nlp/topics")
    def api_nlp_learned_topics(_: Principal = Depends(require_pro("Learned Topics (BERTopic)"))) -> Dict[str, Any]:
        data = load_learned_topics(data_dir=data_dir)
        if not data:
            raise HTTPException(status_code=404, detail="Learned topics not built yet. Run: anaram build-nlp")
        return data

    @app.get("/api/nlp/entities")
    def api_nlp_entities(_: Principal = Depends(require_pro("NER & Co-occurrence Graph"))) -> Dict[str, Any]:
        data = load_ner_summary(data_dir=data_dir)
        if not data:
            raise HTTPException(status_code=404, detail="NER & co-occurrence not built yet. Run: anaram build-nlp")
        return data

    @app.get("/api/nlp/entities/cooccurrence")
    def api_nlp_entity_ego(
        entity: str = Query(..., min_length=1),
        limit: int = Query(20, ge=5, le=50),
        _: Principal = Depends(require_pro("Entity Co-occurrence Inspector")),
    ) -> Dict[str, Any]:
        return query_entity_cooccurrence(entity=entity, data_dir=data_dir, limit=limit)

    @app.get("/api/nlp/framing")
    def api_nlp_framing(_: Principal = Depends(require_pro("Sentiment, Stance & Framing Analytics"))) -> Dict[str, Any]:
        data = load_framing_summary(data_dir=data_dir)
        if not data:
            raise HTTPException(status_code=404, detail="Framing & tone classifier not built yet. Run: anaram build-nlp")
        return data

    @app.get("/api/nlp/events")
    def api_nlp_events(
        era: Optional[str] = None,
        outlet: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = Query(30, ge=1, le=120),
        _: Principal = Depends(require_pro("Cross-Outlet Event Clustering & Timelines")),
    ) -> Dict[str, Any]:
        data = load_events_summary(data_dir=data_dir)
        if not data:
            raise HTTPException(status_code=404, detail="Event clusters not built yet. Run: anaram build-nlp")
        events = list(data.get("events", []))
        if era in {"pre_2021", "post_2021"}:
            events = [e for e in events if e.get("era") == era]
        if outlet:
            events = [
                e for e in events if any(o.get("outlet") == outlet for o in e.get("outlet_comparison", []))
            ]
        if q:
            q_clean = q.strip()
            events = [
                e
                for e in events
                if q_clean in e.get("headline", "")
                or any(q_clean in kw for kw in e.get("keywords", []))
                or any(q_clean in it.get("title", "") for it in e.get("timeline", []))
            ]
        return {
            **data,
            "filtered_count": len(events),
            "events": events[:limit],
        }

    @app.get("/api/nlp/lexicon")
    def api_nlp_lexicon(
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
        _: Principal = Depends(require_pro("Persian Lexicon Observatory for Afghanistan")),
    ) -> Dict[str, Any]:
        if start_year == 2014 and end_year == 2026 and not outlet:
            cache_file = nlp_dir(data_dir) / "lexicon_summary.json"
            if cache_file.exists():
                return json.loads(cache_file.read_text(encoding="utf-8"))
        return compute_lexicon_analysis(
            data_dir=data_dir,
            start_year=start_year,
            end_year=end_year,
            outlet=outlet or None,
        )

    @app.get("/api/nlp/keyness")
    def api_nlp_keyness(_: Principal = Depends(require_pro("Keyness & Collocations"))) -> Dict[str, Any]:
        data = load_keyness_summary(data_dir=data_dir)
        if not data:
            raise HTTPException(status_code=404, detail="Keyness & collocations not built yet. Run: anaram build-nlp")
        return data

    # ==================== PRO CUSTOM ANALYSIS (SAVED QUERIES, DICTIONARIES, COHORTS) ====================

    @app.get("/api/custom/queries")
    def api_list_saved_queries(principal: Principal = Depends(require_pro("Saved Queries"))) -> Dict[str, Any]:
        if principal.user_id is None:
            return {"queries": []}
        return {"queries": list_saved_queries(int(principal.user_id), data_dir=data_dir)}

    @app.post("/api/custom/queries")
    def api_save_query(
        req: SaveQueryRequest,
        principal: Principal = Depends(require_pro("Saved Queries")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in to save queries.")
        try:
            return save_query(int(principal.user_id), name=req.name, filters=req.filters, data_dir=data_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/custom/queries/{query_id}")
    def api_delete_saved_query(
        query_id: int,
        principal: Principal = Depends(require_pro("Saved Queries")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        ok = delete_saved_query(int(principal.user_id), query_id=query_id, data_dir=data_dir)
        if not ok:
            raise HTTPException(status_code=404, detail="Saved query not found.")
        return {"deleted": True}

    @app.get("/api/custom/dictionaries")
    def api_list_dictionaries(principal: Principal = Depends(require_pro("Custom Dictionaries"))) -> Dict[str, Any]:
        if principal.user_id is None:
            return {"dictionaries": []}
        return {"dictionaries": list_custom_dictionaries(int(principal.user_id), data_dir=data_dir)}

    @app.post("/api/custom/dictionaries/run")
    def api_run_dictionary(
        req: CustomDictionaryRequest,
        principal: Principal = Depends(require_pro("Custom Keyword Dictionaries")),
    ) -> Dict[str, Any]:
        try:
            saved = None
            if req.save and principal.user_id is not None:
                saved = save_custom_dictionary(
                    int(principal.user_id),
                    name=req.name,
                    terms=req.terms,
                    description=req.description,
                    data_dir=data_dir,
                )
            analysis = evaluate_custom_dictionary(
                name=req.name,
                terms=req.terms,
                start_year=req.start_year,
                end_year=req.end_year,
                outlet=req.outlet or None,
                data_dir=data_dir,
            )
            return {"saved": saved, "analysis": analysis}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/custom/dictionaries/{dict_id}")
    def api_delete_dictionary(
        dict_id: int,
        principal: Principal = Depends(require_pro("Custom Dictionaries")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        ok = delete_custom_dictionary(int(principal.user_id), dict_id=dict_id, data_dir=data_dir)
        if not ok:
            raise HTTPException(status_code=404, detail="Dictionary not found.")
        return {"deleted": True}

    @app.post("/api/custom/compare")
    def api_compare_cohorts(
        req: CohortCompareRequest,
        _: Principal = Depends(require_pro("Custom Cohort Comparison")),
    ) -> Dict[str, Any]:
        try:
            return compare_custom_cohorts(req.cohort_a, req.cohort_b, data_dir=data_dir)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Check the cohort dates and filters.") from exc

    # ==================== PRO SPIKE ALERTS & SCHEDULED REPORTS ====================

    @app.get("/api/alerts")
    def api_list_alerts(principal: Principal = Depends(require_pro("Coverage Spike Alerts"))) -> Dict[str, Any]:
        if principal.user_id is None:
            return {"rules": [], "events": []}
        return {
            "rules": list_alert_rules(int(principal.user_id), data_dir=data_dir),
            "events": list_alert_events(int(principal.user_id), data_dir=data_dir),
        }

    @app.post("/api/alerts")
    def api_create_alert(
        req: CreateAlertRequest,
        principal: Principal = Depends(require_pro("Coverage Spike Alerts")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in to create spike alerts.")
        try:
            rule = create_alert_rule(
                user_id=int(principal.user_id),
                name=req.name,
                keyword=req.keyword,
                outlet=req.outlet,
                province=req.province,
                threshold_multiplier=req.threshold_multiplier,
                cadence=req.cadence,
                webhook_url=req.webhook_url,
                data_dir=data_dir,
            )
            evaluation = evaluate_alert_rule(
                {**rule, "user_id": int(principal.user_id)},
                data_dir=data_dir,
                record_event=True,
            )
            return {"rule": rule, "initial_evaluation": evaluation}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/alerts/run")
    def api_run_alerts(principal: Principal = Depends(require_pro("Coverage Spike Alerts"))) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        results = run_user_alerts(user_id=int(principal.user_id), data_dir=data_dir)
        return {"evaluated": len(results), "results": results}

    @app.delete("/api/alerts/{rule_id}")
    def api_delete_alert(
        rule_id: int,
        principal: Principal = Depends(require_pro("Coverage Spike Alerts")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        ok = delete_alert_rule(int(principal.user_id), rule_id=rule_id, data_dir=data_dir)
        if not ok:
            raise HTTPException(status_code=404, detail="Alert rule not found.")
        return {"deleted": True}

    # ==================== GROUNDED AI SUMMARIES & PDF / WORD POLICY BRIEFS ====================

    @app.get("/api/summary/province/{province_name}")
    def api_summary_province(
        province_name: str,
        start_year: int = Query(2014, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        refresh: bool = False,
    ) -> Dict[str, Any]:
        try:
            return summarize_province(
                province=province_name,
                start_year=start_year,
                end_year=end_year,
                data_dir=data_dir,
                force_refresh=refresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/summary/period")
    def api_summary_period(
        start_year: int = Query(2021, ge=2000, le=2026),
        end_year: int = Query(2026, ge=2000, le=2026),
        outlet: Optional[str] = None,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        return summarize_period(
            start_year=start_year,
            end_year=end_year,
            outlet=outlet or None,
            data_dir=data_dir,
            force_refresh=refresh,
        )

    @app.get("/api/summary/event/{event_id}")
    def api_summary_event(
        event_id: str,
        refresh: bool = False,
        _: Principal = Depends(require_pro("Event Synthesis Summary")),
    ) -> Dict[str, Any]:
        try:
            return summarize_event(
                event_id=event_id,
                data_dir=data_dir,
                force_refresh=refresh,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/reports/generate")
    def api_generate_report(
        req: GenerateReportRequest,
        principal: Principal = Depends(require_pro("PDF & Word Policy Brief Generation")),
    ) -> Response:
        try:
            payload = build_report_payload(
                scope=req.scope,
                title=req.title,
                answer_text=req.answer_text,
                province=req.province,
                event_id=req.event_id,
                start_year=req.start_year,
                end_year=req.end_year,
                outlet=req.outlet,
                charts=req.charts,
                citations=req.citations,
                prepared_for=principal.display_name or principal.email,
                data_dir=data_dir,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        fmt = req.format.strip().lower()
        slug = (req.province or req.event_id or req.scope or "brief").replace(" ", "_")
        if fmt == "docx":
            blob = generate_policy_brief_docx(payload)
            return Response(
                content=blob,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="anaram_{slug}_policy_brief.docx"'},
            )
        blob = generate_policy_brief_pdf(payload)
        return Response(
            content=blob,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="anaram_{slug}_policy_brief.pdf"'},
        )

    @app.post("/api/analyses/share")
    def api_share_analysis(
        req: ShareAnalysisRequest,
        principal: Principal = Depends(require_pro("Saved & Shareable Analyses")),
    ) -> Dict[str, Any]:
        saved = save_shared_analysis(
            title=req.title,
            question=req.question,
            payload=req.payload,
            user_id=principal.user_id,
            data_dir=data_dir,
        )
        return {**saved, "share_url": f"/?shared={saved['share_id']}"}

    @app.get("/api/analyses/shared")
    def api_list_shared_analyses(
        principal: Principal = Depends(require_pro("Saved & Shareable Analyses")),
    ) -> Dict[str, Any]:
        if principal.user_id is None:
            return {"analyses": []}
        return {"analyses": list_shared_analyses(int(principal.user_id), data_dir=data_dir)}

    @app.get("/api/analyses/shared/{share_id}")
    def api_get_shared_analysis(share_id: str) -> Dict[str, Any]:
        item = get_shared_analysis(share_id=share_id, data_dir=data_dir)
        if not item:
            raise HTTPException(status_code=404, detail="Shared analysis not found.")
        return item

    # ==================== TOOL-USING LANGGRAPH AGENT & CLAIM VERIFIER (QUOTA-GATED) ====================

    @app.post("/api/ask")
    def api_ask(
        req: AskRequest,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> Dict[str, Any]:
        if req.province and req.province.strip().lower() not in PROVINCE_LOOKUP:
            raise HTTPException(status_code=422, detail="Unknown province")
        if req.outlet and req.outlet not in OUTLET_LABELS:
            raise HTTPException(status_code=422, detail="Unknown outlet")
        tester = identify(request, data_dir)
        if tester is not None and answers_today(tester["id"], data_dir) >= TESTER_DAILY_CAP:
            raise HTTPException(status_code=429, detail="امروز به سقف پرسش‌ها رسیده‌اید. فردا ادامه دهید.")
        if tester is None and is_plan_enforcement_enabled():
            allowed, used_after, daily_limit = check_and_consume_ask_quota(principal, data_dir=data_dir)
            if not allowed:
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": f"Free plan daily limit reached ({daily_limit} /api/ask calls per day). Upgrade to Researcher Pro for unlimited tool-using agent queries.",
                        "plan_required": "pro",
                        "daily_limit": daily_limit,
                        "used_today": used_after,
                    },
                )
        else:
            used_after, daily_limit = 0, None

        graph = get_graph()
        prompt_q = req.question.strip()
        if req.province:
            prompt_q = f"{prompt_q} (ولایت {req.province})"
        if req.mode == "brief":
            prompt_q = f"یک یادداشت سیاستی و تحلیلی مستند درباره این موضوع بنویسید: {prompt_q}"

        t0 = time.perf_counter()
        result = graph.invoke(
            {
                "question": prompt_q,
                "lang": req.answer_lang or question_language(req.question),
                "mode": req.mode,
                "intent": "",
                "trace": [],
                "search_query": req.question.strip(),
                "outlet_filter": req.outlet or None,
                "year_filter": req.year,
                "province_filter": req.province,
                "top_k": req.top_k,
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
                "abstained": False,
                "abstain_reason": "",
                "scope_article_count": None,
                "grounding_report": {},
                "citations": [],
                "dialect_warnings": [],
                "dialect_passed": True,
            }
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        retrieved_trace = [
            {
                "chunk_id": c.get("chunk_id"),
                "article_id": c.get("article_id"),
                "outlet": c.get("outlet"),
                "date_gregorian": c.get("published_date_gregorian"),
                "dense_backend": c.get("dense_backend", "none"),
                "rerank_backend": c.get("rerank_backend", "none"),
                "dense_score": round(float(c.get("dense_score") or 0.0), 4),
                "bm25_score": round(float(c.get("bm25_score") or 0.0), 4),
                "rerank_score": c.get("rerank_score"),
            }
            for c in (result.get("retrieved_chunks") or [])[:5]
        ]
        index_ver = ",".join(sorted({
            f"{c['dense_backend']}+fts+rerank:{c['rerank_backend']}" for c in retrieved_trace
        })) or "no_retrieved_passages"
        resp = {
            "question": req.question,
            "mode": req.mode,
            "intent": result["intent"],
            "trace": result["trace"],
            "tool_calls": result.get("tool_calls", []),
            "search_query": result["search_query"],
            "retrieval_attempts": result["retrieval_attempts"],
            "dialect_passed": result["dialect_passed"],
            "dialect_warnings": result["dialect_warnings"],
            "verification_report": result.get("verification_report"),
            "answer": result["answer"],
            "answer_lang": result.get("lang", "fa"),
            "llm_used": bool(result.get("llm_used", False)),
            "llm_model": result.get("llm_model", "offline-extractive"),
            "abstained": bool(result.get("abstained", False)),
            "abstain_reason": result.get("abstain_reason", ""),
            "grounding_report": result.get("grounding_report", {}),
            "retrieved_trace": retrieved_trace,
            "index_version": index_ver,
            "latency_ms": latency_ms,
            "charts": result["charts"],
            "follow_ups": result.get("follow_ups", []),
            "explore_filters": result.get("explore_filters", {}),
            "methodology_note": result.get("methodology_note", ""),
            "citations": result["citations"],
            "quota": {
                "plan": principal.plan,
                "used_today": used_after,
                "daily_limit": daily_limit,
                "remaining": None if daily_limit is None else max(0, daily_limit - used_after),
            },
        }
        if tester is not None:  # only invited testers are logged
            resp["answer_id"] = log_answer(resp, retrieved_trace, tester["id"], data_dir)
        return resp

    # ==================== EXPERT REVIEW LOGGER & EVALUATION METRICS ====================

    class ExpertReviewPayload(BaseModel):
        question: str
        answer: str
        verdict: str
        reviewer_name: str = "Expert"
        expert_note: str = ""
        intent: str = ""
        abstained: bool = False
        abstain_reason: str = ""
        llm_used: bool = False
        llm_model: str = ""
        index_version: str = ""
        latency_ms: int = 0
        retrieved_chunks: List[Dict[str, Any]] = []
        citations: List[Dict[str, Any]] = []
        grounding_report: Dict[str, Any] = {}

    @app.post("/api/reviews")
    def api_create_expert_review(req: ExpertReviewPayload) -> Dict[str, Any]:
        try:
            saved = save_expert_review(
                question=req.question,
                answer=req.answer,
                verdict=req.verdict,
                reviewer_name=req.reviewer_name,
                expert_note=req.expert_note,
                intent=req.intent,
                abstained=req.abstained,
                abstain_reason=req.abstain_reason,
                llm_used=req.llm_used,
                llm_model=req.llm_model,
                index_version=req.index_version,
                latency_ms=req.latency_ms,
                retrieved_chunks=req.retrieved_chunks,
                citations=req.citations,
                grounding_report=req.grounding_report,
                data_dir=data_dir,
            )
            return saved
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/reviews")
    def api_get_expert_reviews(limit: int = Query(40, ge=1, le=200)) -> Dict[str, Any]:
        return get_expert_reviews_summary(data_dir=data_dir, limit=limit)

    @app.get("/api/reviews/export.jsonl")
    def api_export_expert_reviews() -> Response:
        jsonl = export_expert_reviews_jsonl(data_dir=data_dir)
        return Response(
            content=jsonl.encode("utf-8"),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": "attachment; filename=anaram_expert_reviews.jsonl"},
        )

    # ==================== UNIFIED ANALYSIS CATALOG (data/analysis/<name>/meta.json) ====================

    @app.get("/api/analysis")
    def api_list_analyses() -> Dict[str, Any]:
        """List all available analysis modules under data/analysis/<name>/ with their meta.json contracts."""
        base = data_dir / "analysis"
        items: List[Dict[str, Any]] = []
        if base.exists():
            for child in sorted(base.iterdir()):
                meta_p = child / "meta.json"
                if child.is_dir() and meta_p.exists():
                    try:
                        m = json.loads(meta_p.read_text(encoding="utf-8"))
                        m.setdefault("name", child.name)
                        items.append(m)
                    except Exception:
                        continue
        return {
            "count": len(items),
            "analyses": items,
        }

    @app.get("/api/analysis/{analysis_name}")
    def api_get_analysis(
        analysis_name: str,
        table: Optional[str] = Query(None, description="Optional parquet artifact stem to preview"),
        limit: int = Query(50, ge=1, le=500),
    ) -> Dict[str, Any]:
        """Return meta.json, summary.json, and optional Parquet preview rows for data/analysis/<name>/."""
        if not re.fullmatch(r"[a-zA-Z0-9_\-]+", analysis_name):
            raise HTTPException(status_code=400, detail="Invalid analysis name.")
        out_dir = data_dir / "analysis" / analysis_name
        meta_p = out_dir / "meta.json"
        if not out_dir.exists() or not meta_p.exists():
            raise HTTPException(status_code=404, detail=f"Analysis '{analysis_name}' not found.")

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        summary_p = out_dir / "summary.json"
        summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
        parquet_files = sorted([p.stem for p in out_dir.glob("*.parquet")])

        preview_rows: Optional[List[Dict[str, Any]]] = None
        if table:
            if not re.fullmatch(r"[a-zA-Z0-9_\-]+", table):
                raise HTTPException(status_code=400, detail="Invalid table name.")
            pq_path = out_dir / f"{table}.parquet"
            if not pq_path.exists():
                raise HTTPException(status_code=404, detail=f"Table '{table}' not found in '{analysis_name}'.")
            import pandas as pd

            pdf = pd.read_parquet(pq_path).head(limit)
            preview_rows = json.loads(pdf.to_json(orient="records", force_ascii=False))

        return {
            "name": analysis_name,
            "meta": meta,
            "summary": summary,
            "available_tables": parquet_files,
            "preview_table": table,
            "preview_rows": preview_rows,
        }

    return app
