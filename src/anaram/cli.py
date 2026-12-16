from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import List

import duckdb

from anaram.alerts import run_user_alerts
from anaram.analytics import compute_top_provinces, compute_top_topics, import_trainer_state
from anaram.cdx import mine_cdx_manifests
from anaram.config import DEFAULT_DATA_DIR, load_outlets
from anaram.drive_sync import ensure_drive_layout, sync_directory_to_drive
from anaram.eval_suite import generate_100_question_eval_set, run_eval_suite
from anaram.extractor import extract_from_manifest
from anaram.finetune_prep import build_training_datasets
from anaram.graph import build_anaram_graph
from anaram.lexicon import compute_lexicon_analysis
from anaram.nlp_common import nlp_dir
from anaram.nlp_events import build_event_clusters
from anaram.nlp_framing import build_sentiment_and_framing, label_framing_sample_with_llm
from anaram.nlp_keyness import build_keyness_and_collocations
from anaram.nlp_ner import build_ner_and_cooccurrence
from anaram.nlp_topics import build_learned_topics
from anaram.rag import DEFAULT_EMBEDDING_MODEL, build_disk_indexes_from_existing, build_rag_index
from anaram.tool_sft_gen import build_tool_call_sft_dataset
from anaram.wp_miner import WP_OUTLET_ENDPOINTS, mine_wordpress_outlet


def _select_outlets(raw: str):
    all_outlets = load_outlets()
    if raw.strip().lower() == "all":
        return list(all_outlets.values())
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    missing = [k for k in keys if k not in all_outlets]
    if missing:
        raise SystemExit(f"Unknown outlet keys: {missing}. Available: {list(all_outlets.keys())}")
    return [all_outlets[k] for k in keys]


def cmd_cdx(args: argparse.Namespace) -> None:
    outlets = _select_outlets(args.outlets)
    paths = mine_cdx_manifests(
        outlets=outlets,
        start_year=args.start_year,
        end_year=args.end_year,
        limit_per_prefix=args.limit,
        data_dir=Path(args.data_dir),
        delay_seconds=args.delay,
        overwrite=args.overwrite,
    )
    print(json.dumps({"manifests_saved": [str(p) for p in paths]}, indent=2, ensure_ascii=False))


def cmd_extract(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    outlets = {o.key for o in _select_outlets(args.outlets)}
    manifests = sorted((data_dir / "manifests").glob("outlet=*/year=*.parquet"))

    saved: List[str] = []
    for m in manifests:
        outlet_key = m.parent.name.replace("outlet=", "")
        year = int(m.stem.replace("year=", ""))
        if outlet_key not in outlets:
            continue
        if args.start_year and year < args.start_year:
            continue
        if args.end_year and year > args.end_year:
            continue
        out = extract_from_manifest(
            manifest_path=m,
            max_articles=args.max_per_manifest,
            min_words=args.min_words,
            delay_seconds=args.delay,
            data_dir=data_dir,
        )
        if out:
            saved.append(str(out))

    print(json.dumps({"article_parquets": saved}, indent=2, ensure_ascii=False))


def cmd_wp_mine(args: argparse.Namespace) -> None:
    keys = (
        list(WP_OUTLET_ENDPOINTS.keys())
        if args.outlets.strip().lower() == "all"
        else [k.strip() for k in args.outlets.split(",") if k.strip()]
    )
    results = []
    for key in keys:
        res = mine_wordpress_outlet(
            outlet=key,
            start_year=args.start_year,
            end_year=args.end_year,
            target_per_year=args.per_year,
            min_words=args.min_words,
            delay_seconds=args.delay,
            data_dir=Path(args.data_dir),
        )
        results.append(res)
    print(json.dumps({"wp_results": results}, indent=2, ensure_ascii=False))


def cmd_embed(args: argparse.Namespace) -> None:
    meta = build_rag_index(
        data_dir=Path(args.data_dir),
        model_name=args.model,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_ask(args: argparse.Namespace) -> None:
    graph = build_anaram_graph(data_dir=Path(args.data_dir))
    result = graph.invoke(
        {
            "question": args.question,
            "mode": getattr(args, "mode", "research"),
            "intent": "",
            "trace": [],
            "search_query": args.question,
            "outlet_filter": args.outlet,
            "year_filter": args.year,
            "top_k": args.top_k,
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
    output = {
        "question": result["question"],
        "intent": result["intent"],
        "trace": result["trace"],
        "search_query": result["search_query"],
        "retrieval_attempts": result["retrieval_attempts"],
        "dialect_passed": result["dialect_passed"],
        "dialect_warnings": result["dialect_warnings"],
        "answer": result["answer"],
        "charts_generated": [c["title"] for c in result.get("charts", [])],
        "citations": result["citations"],
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


def cmd_topics(args: argparse.Namespace) -> None:
    res = compute_top_topics(
        data_dir=Path(args.data_dir),
        top_n=args.top_n,
        start_year=args.start_year,
        end_year=args.end_year,
        outlet=args.outlet,
    )
    print(json.dumps({"total_articles": res["total_articles_analyzed"], "top_topics": res["top_topics"]}, indent=2, ensure_ascii=False))


def cmd_serve(args: argparse.Namespace) -> None:
    import os
    import uvicorn
    from anaram.web import create_app

    if getattr(args, "llm_base_url", None):
        os.environ["ANARAM_BASE_URL"] = args.llm_base_url
    if getattr(args, "llm_model", None):
        os.environ["ANARAM_MODEL"] = args.llm_model
    app = create_app(data_dir=Path(args.data_dir))
    uvicorn.run(app, host=args.host, port=args.port)


def cmd_invite(args: argparse.Namespace) -> None:
    from anaram.capture import create_invite

    token = create_invite(args.name, role=args.role, data_dir=Path(args.data_dir))
    print(f"{args.base_url.rstrip('/')}/invite/{token}\n\nSend this link only to {args.name}. It is shown once and works like a password.")


def cmd_invites(args: argparse.Namespace) -> None:
    from anaram.capture import list_invites, revoke_invite

    if args.revoke:
        print(f"revoked: {revoke_invite(args.revoke, Path(args.data_dir))}")
    for i in list_invites(Path(args.data_dir)):
        print(f"{i['id']:>3} {i['name']:<24} {i['role']:<7} {'REVOKED' if i['revoked'] else 'active ':<8} last seen {i['last_seen'] or '-':<26} reviews {i['reviews']} labels {i['labels']} questions {i['questions']}")


def cmd_label_tasks(args: argparse.Namespace) -> None:
    from anaram.capture import build_label_tasks

    print(json.dumps(build_label_tasks(Path(args.data_dir), per_kind=args.per_kind), indent=2))


def cmd_build_disk_index(args: argparse.Namespace) -> None:
    meta = build_disk_indexes_from_existing(data_dir=Path(args.data_dir))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_import_training_log(args: argparse.Namespace) -> None:
    entry = import_trainer_state(
        trainer_state_path=Path(args.trainer_state),
        model_name=args.model_name,
        stage=args.stage,
        data_dir=Path(args.data_dir),
    )
    print(json.dumps(entry, indent=2, ensure_ascii=False))


def cmd_build_nlp(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    selected = set(args.only.split(",")) if args.only else {"topics", "ner", "framing", "events", "keyness", "lexicon"}
    report: dict = {}
    if "topics" in selected:
        t = build_learned_topics(data_dir=data_dir)
        report["topics"] = {
            "discovered_topics": t["discovered_topics_count"],
            "coverage_pct": t["coverage_pct"],
            "method": t["method"],
        }
    if "ner" in selected:
        n = build_ner_and_cooccurrence(data_dir=data_dir)
        report["ner"] = {
            "total_mentions": n["total_mentions"],
            "unique_entities": n["unique_entities"],
            "cooccurrence_edges": n["cooccurrence_edges_count"],
        }
    if "framing" in selected:
        f = build_sentiment_and_framing(data_dir=data_dir)
        report["framing"] = {
            "supervision": f["supervision"],
            "framing_cv_acc": f["framing_model"].get("cv_accuracy"),
            "tone_cv_acc": f["tone_model"].get("cv_accuracy"),
        }
    if "events" in selected:
        e = build_event_clusters(data_dir=data_dir)
        report["events"] = {
            "total_cross_outlet_events": e["total_cross_outlet_events"],
            "saved_events": e["saved_events_count"],
        }
    if "keyness" in selected:
        k = build_keyness_and_collocations(data_dir=data_dir)
        report["keyness"] = {
            "rising_words": len(k["rising_words_post_2021"]),
            "falling_words": len(k["falling_words_post_2021"]),
            "collocations": len(k["collocations"]),
        }
    if "lexicon" in selected:
        lex = compute_lexicon_analysis(data_dir=data_dir)
        (nlp_dir(data_dir) / "lexicon_summary.json").write_text(
            json.dumps(lex, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report["lexicon"] = {
            "lexicon_pairs": lex["lexicon_size"],
            "pashto_terms": lex["pashto_lexicon_size"],
            "articles_analyzed": lex["articles_analyzed"],
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_build_analysis(args: argparse.Namespace) -> None:
    """Run Antigravity A1-A10 computational analysis pipelines into data/analysis/<name>/."""
    import time
    from anaram.nlp_bipartite import build_bipartite_networks
    from anaram.nlp_common import load_dedup_articles_df
    from anaram.nlp_diachronic import build_diachronic_embeddings
    from anaram.nlp_dynamic_topics import build_dynamic_topics
    from anaram.nlp_entity_graph_v2 import build_entity_graph_v2
    from anaram.nlp_events_casualties import build_event_casualty_database
    from anaram.nlp_gender_sources import build_gender_of_sources
    from anaram.nlp_narrative import build_narrative_networks
    from anaram.nlp_quotes import build_quotes_and_network
    from anaram.nlp_spatial import build_spatial_analysis
    from anaram.nlp_syndication import build_syndication_clusters

    data_dir = Path(args.data_dir)
    # Canonical dependency order: A1 -> A2 -> A3 -> A6 -> A8 -> A4 -> A7 -> A5 -> A9 -> A10
    ordered_keys = ["a1", "a2", "a3", "a6", "a8", "a4", "a7", "a5", "a9", "a10"]
    alias_map = {
        "events_casualties": "a1",
        "entity_graph_v2": "a2",
        "quotes": "a3",
        "bipartite_networks": "a4",
        "narrative_networks": "a5",
        "dynamic_topics": "a6",
        "spatial": "a7",
        "syndication": "a8",
        "diachronic_embeddings": "a9",
        "gender_sources": "a10",
    }
    if args.only:
        raw_sel = [alias_map.get(k.strip().lower(), k.strip().lower()) for k in args.only.split(",") if k.strip()]
        selected = [k for k in ordered_keys if k in set(raw_sel)]
    else:
        selected = ordered_keys

    # Load deduplicated articles DataFrame once and share across pipelines!
    t_load = time.perf_counter()
    shared_df = load_dedup_articles_df(data_dir=data_dir)
    logging.info("Loaded %d deduplicated articles in %.2fs", len(shared_df), time.perf_counter() - t_load)

    runners = {
        "a1": ("events_casualties", lambda: build_event_casualty_database(data_dir=data_dir, df=shared_df)),
        "a2": ("entity_graph_v2", lambda: build_entity_graph_v2(data_dir=data_dir, df=shared_df)),
        "a3": ("quotes", lambda: build_quotes_and_network(data_dir=data_dir, df=shared_df)),
        "a6": ("dynamic_topics", lambda: build_dynamic_topics(data_dir=data_dir, df=shared_df)),
        "a8": ("syndication", lambda: build_syndication_clusters(data_dir=data_dir, df=shared_df)),
        "a4": ("bipartite_networks", lambda: build_bipartite_networks(data_dir=data_dir, df=shared_df)),
        "a7": ("spatial", lambda: build_spatial_analysis(data_dir=data_dir, df=shared_df)),
        "a5": ("narrative_networks", lambda: build_narrative_networks(data_dir=data_dir, df=shared_df)),
        "a9": ("diachronic_embeddings", lambda: build_diachronic_embeddings(data_dir=data_dir, df=shared_df)),
        "a10": ("gender_sources", lambda: build_gender_of_sources(data_dir=data_dir, df=shared_df)),
    }

    report: dict = {}
    for key in selected:
        name, fn = runners[key]
        t0 = time.perf_counter()
        res = fn()
        elapsed = round(time.perf_counter() - t0, 2)
        report[key] = {
            "name": name,
            "elapsed_sec": elapsed,
            "summary": res["meta"].get("summary", {}),
            "artifacts": res["meta"].get("artifacts", []),
            "validation_status": res["meta"].get("validation_status"),
        }
        logging.info("[%s] %s finished in %.2fs", key.upper(), name, elapsed)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_label_framing_sample(args: argparse.Namespace) -> None:
    res = label_framing_sample_with_llm(data_dir=Path(args.data_dir), sample_size=args.sample_size)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_run_alerts(args: argparse.Namespace) -> None:
    results = run_user_alerts(user_id=args.user_id, data_dir=Path(args.data_dir))
    print(json.dumps({"evaluated": len(results), "results": results}, indent=2, ensure_ascii=False))


def cmd_prep_tool_sft(args: argparse.Namespace) -> None:
    res = build_tool_call_sft_dataset(data_dir=Path(args.data_dir), target_examples=args.count)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_run_eval(args: argparse.Namespace) -> None:
    generate_100_question_eval_set(data_dir=Path(args.data_dir))
    report = run_eval_suite(data_dir=Path(args.data_dir), model_label=args.label)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_prep_finetune(args: argparse.Namespace) -> None:
    summary = build_training_datasets(data_dir=Path(args.data_dir), min_words=args.min_words)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_sync_drive(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    layout = ensure_drive_layout(root_name=args.root_name, data_dir=data_dir)
    counts = sync_directory_to_drive(data_dir=data_dir, root_name=args.root_name)
    print(json.dumps({"folders": layout, "uploaded_files": counts}, indent=2, ensure_ascii=False))


def cmd_stats(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    articles_glob = str(data_dir / "articles" / "**" / "*.parquet")
    if not list((data_dir / "articles").glob("**/*.parquet")):
        print(json.dumps({"total_articles": 0}, indent=2))
        return
    con = duckdb.connect()
    by_outlet_year = con.execute(
        f"""
        SELECT
            outlet,
            year,
            COUNT(*) AS articles,
            SUM(word_count) AS total_words,
            ROUND(AVG(word_count), 1) AS avg_words
        FROM read_parquet('{articles_glob}', union_by_name=true)
        GROUP BY outlet, year
        ORDER BY outlet, year
        """
    ).fetchall()
    total = con.execute(
        f"SELECT COUNT(*), SUM(word_count) FROM read_parquet('{articles_glob}', union_by_name=true)"
    ).fetchone()
    print(
        json.dumps(
            {
                "total_articles": total[0],
                "total_words": total[1],
                "breakdown": [
                    {
                        "outlet": r[0],
                        "year": r[1],
                        "articles": r[2],
                        "total_words": r[3],
                        "avg_words": r[4],
                    }
                    for r in by_outlet_year
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anaram",
        description="Anaram: Wayback miner for Persian-language media in Afghanistan, Hybrid RAG + LangGraph, and fine-tuning pipeline.",
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Local data cache directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cdx = sub.add_parser("cdx", help="Discover archived article URLs via Wayback CDX API")
    p_cdx.add_argument("--outlets", default="all", help="Comma-separated outlet keys or 'all'")
    p_cdx.add_argument("--start-year", type=int, default=2014)
    p_cdx.add_argument("--end-year", type=int, default=dt.date.today().year)
    p_cdx.add_argument("--limit", type=int, default=300, help="Max CDX rows per prefix per year")
    p_cdx.add_argument("--delay", type=float, default=1.0, help="Polite delay between requests (sec)")
    p_cdx.add_argument("--overwrite", action="store_true")
    p_cdx.set_defaults(func=cmd_cdx)

    p_ext = sub.add_parser("extract", help="Fetch Wayback HTML snapshots and extract clean Persian-language articles from Afghanistan")
    p_ext.add_argument("--outlets", default="all")
    p_ext.add_argument("--start-year", type=int, default=None)
    p_ext.add_argument("--end-year", type=int, default=None)
    p_ext.add_argument("--max-per-manifest", type=int, default=25)
    p_ext.add_argument("--min-words", type=int, default=40)
    p_ext.add_argument("--delay", type=float, default=0.8)
    p_ext.set_defaults(func=cmd_extract)

    p_wp = sub.add_parser("wp-mine", help="High-speed WordPress REST API miner for Etilaatroz & Hasht-e Subh")
    p_wp.add_argument("--outlets", default="all", help="Comma-separated WP outlets ('etilaatroz,hashte_subh' or 'all')")
    p_wp.add_argument("--start-year", type=int, default=2014)
    p_wp.add_argument("--end-year", type=int, default=dt.date.today().year)
    p_wp.add_argument("--per-year", type=int, default=850, help="Target Persian-language articles from Afghanistan per outlet per year")
    p_wp.add_argument("--min-words", type=int, default=40)
    p_wp.add_argument("--delay", type=float, default=0.25)
    p_wp.set_defaults(func=cmd_wp_mine)

    p_emb = sub.add_parser("embed", help="Chunk and embed Persian-language articles from Afghanistan for Hybrid RAG")
    p_emb.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    p_emb.add_argument("--max-words", type=int, default=180)
    p_emb.add_argument("--overlap-words", type=int, default=35)
    p_emb.set_defaults(func=cmd_embed)

    p_ask = sub.add_parser("ask", help="Query the Anaram LangGraph Corrective RAG agent")
    p_ask.add_argument("question", help="Question or claim in Persian (Afghanistan) or English")
    p_ask.add_argument("--mode", choices=["research", "verify", "brief"], default="research")
    p_ask.add_argument("--outlet", default=None)
    p_ask.add_argument("--year", type=int, default=None)
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.set_defaults(func=cmd_ask)

    p_ft = sub.add_parser("prep-finetune", help="Export CPT & SFT JSONL datasets for fine-tuning on Persian from Afghanistan")
    p_ft.add_argument("--min-words", type=int, default=80)
    p_ft.set_defaults(func=cmd_prep_finetune)

    p_sync = sub.add_parser("sync-drive", help="Sync manifests, Parquets, RAG index, and training sets to Drive")
    p_sync.add_argument("--root-name", default="Anaram")
    p_sync.set_defaults(func=cmd_sync_drive)

    p_stats = sub.add_parser("stats", help="Show DuckDB summary statistics of mined Persian-language articles from Afghanistan")
    p_stats.set_defaults(func=cmd_stats)

    p_topics = sub.add_parser("topics", help="Find the top topics in Persian-language reporting from Afghanistan")
    p_topics.add_argument("--top-n", type=int, default=5)
    p_topics.add_argument("--start-year", type=int, default=2014)
    p_topics.add_argument("--end-year", type=int, default=2026)
    p_topics.add_argument("--outlet", default=None)
    p_topics.set_defaults(func=cmd_topics)

    p_srv = sub.add_parser("serve", help="Launch the Anaram editorial web app (FastAPI + LangGraph + Charts)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM base URL (sets ANARAM_BASE_URL)")
    p_srv.add_argument("--llm-model", default=None, help="LLM model alias (sets ANARAM_MODEL)")
    p_srv.set_defaults(func=cmd_serve)

    p_didx = sub.add_parser("build-disk-index", help="Build FAISS HNSW + SQLite FTS5 indexes from existing embeddings")
    p_didx.set_defaults(func=cmd_build_disk_index)

    p_tlog = sub.add_parser("import-training-log", help="Import a Hugging Face trainer_state.json log for the UI")
    p_tlog.add_argument("trainer_state", help="Path to trainer_state.json")
    p_tlog.add_argument("--model-name", default="Anaram Afghan Persian Model")
    p_tlog.add_argument("--stage", default="SFT")
    p_tlog.set_defaults(func=cmd_import_training_log)

    p_nlp = sub.add_parser(
        "build-nlp",
        help="Build learned topics, NER co-occurrence, framing/tone classifier, event timelines, keyness & lexicon",
    )
    p_nlp.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated subset: topics,ner,framing,events,keyness,lexicon",
    )
    p_nlp.set_defaults(func=cmd_build_nlp)

    p_ana = sub.add_parser(
        "build-analysis",
        help="Build Antigravity A1-A10 advanced network, spatial, quote, narrative, syndication & diachronic analyses",
    )
    p_ana.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated subset: a1,a2,a3,a4,a5,a6,a7,a8,a9,a10 (or output dir names)",
    )
    p_ana.set_defaults(func=cmd_build_analysis)

    p_lbl = sub.add_parser(
        "label-framing-sample",
        help="Use configured fine-tuned LLM to label a gold sample for sentiment/framing classifier distillation",
    )
    p_lbl.add_argument("--sample-size", type=int, default=200)
    p_lbl.set_defaults(func=cmd_label_framing_sample)

    p_al = sub.add_parser("run-alerts", help="Evaluate all active coverage spike alert rules")
    p_al.add_argument("--user-id", type=int, default=None)
    p_al.set_defaults(func=cmd_run_alerts)

    p_tsft = sub.add_parser("prep-tool-sft", help="Generate question -> JSON tool call SFT dataset for Anaram-4B")
    p_tsft.add_argument("--count", type=int, default=2400)
    p_tsft.set_defaults(func=cmd_prep_tool_sft)

    p_inv = sub.add_parser("invite", help="Create a personal link for an expert tester")
    p_inv.add_argument("name")
    p_inv.add_argument("--role", default="expert", choices=["expert", "admin"])
    p_inv.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_inv.set_defaults(func=cmd_invite)

    p_invs = sub.add_parser("invites", help="List testers and their progress, or revoke a link")
    p_invs.add_argument("--revoke", default="", help="Name of the tester whose link should stop working")
    p_invs.set_defaults(func=cmd_invites)

    p_lt = sub.add_parser("label-tasks", help="Create labelling tasks from held-out articles")
    p_lt.add_argument("--per-kind", type=int, default=150)
    p_lt.set_defaults(func=cmd_label_tasks)

    p_ev = sub.add_parser("run-eval", help="Build and run the 100-question routing, execution & dialect evaluation suite")
    p_ev.add_argument("--label", default="anaram-router-baseline")
    p_ev.set_defaults(func=cmd_run_eval)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.func(args)


if __name__ == "__main__":
    main()
