from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import List

import duckdb

from anaram.cdx import mine_cdx_manifests
from anaram.config import DEFAULT_DATA_DIR, load_outlets
from anaram.drive_sync import ensure_drive_layout, sync_directory_to_drive
from anaram.extractor import extract_from_manifest
from anaram.finetune_prep import build_training_datasets
from anaram.graph import build_anaram_graph
from anaram.rag import DEFAULT_EMBEDDING_MODEL, build_rag_index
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
            "search_query": args.question,
            "outlet_filter": args.outlet,
            "year_filter": args.year,
            "top_k": args.top_k,
            "retrieval_attempts": 0,
            "retrieved_chunks": [],
            "relevant_chunks": [],
            "answer": "",
            "citations": [],
            "dialect_warnings": [],
            "dialect_passed": True,
        }
    )
    output = {
        "question": result["question"],
        "search_query": result["search_query"],
        "retrieval_attempts": result["retrieval_attempts"],
        "dialect_passed": result["dialect_passed"],
        "dialect_warnings": result["dialect_warnings"],
        "answer": result["answer"],
        "citations": result["citations"],
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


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
        description="Anaram: Afghan Dari Wayback media miner, Hybrid RAG + LangGraph, and fine-tuning pipeline.",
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

    p_ext = sub.add_parser("extract", help="Fetch Wayback HTML snapshots and extract clean Dari articles")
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
    p_wp.add_argument("--per-year", type=int, default=850, help="Target Dari articles per outlet per year")
    p_wp.add_argument("--min-words", type=int, default=40)
    p_wp.add_argument("--delay", type=float, default=0.25)
    p_wp.set_defaults(func=cmd_wp_mine)

    p_emb = sub.add_parser("embed", help="Chunk and embed Dari articles for Hybrid RAG")
    p_emb.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    p_emb.add_argument("--max-words", type=int, default=180)
    p_emb.add_argument("--overlap-words", type=int, default=35)
    p_emb.set_defaults(func=cmd_embed)

    p_ask = sub.add_parser("ask", help="Query the Anaram LangGraph Corrective RAG agent")
    p_ask.add_argument("question", help="Question in Dari or English")
    p_ask.add_argument("--outlet", default=None)
    p_ask.add_argument("--year", type=int, default=None)
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.set_defaults(func=cmd_ask)

    p_ft = sub.add_parser("prep-finetune", help="Export CPT & SFT JSONL datasets for Afghan Dari fine-tuning")
    p_ft.add_argument("--min-words", type=int, default=80)
    p_ft.set_defaults(func=cmd_prep_finetune)

    p_sync = sub.add_parser("sync-drive", help="Sync manifests, Parquets, RAG index, and training sets to Drive")
    p_sync.add_argument("--root-name", default="Anaram")
    p_sync.set_defaults(func=cmd_sync_drive)

    p_stats = sub.add_parser("stats", help="Show DuckDB summary statistics of mined Dari articles")
    p_stats.set_defaults(func=cmd_stats)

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
