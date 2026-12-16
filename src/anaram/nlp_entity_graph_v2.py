from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import igraph as ig
import leidenalg
import networkx as nx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from anaram.config import DEFAULT_DATA_DIR
from anaram.nlp_common import (
    analysis_dir,
    build_df_coverage_stats,
    load_dedup_articles_df,
    nlp_dir,
    write_analysis_meta,
)
from anaram.nlp_ner import _compile_gazetteer, extract_entities_from_text

logger = logging.getLogger(__name__)


def _extract_mentions_from_df(df: pd.DataFrame) -> pd.DataFrame:
    gaz = _compile_gazetteer()
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        text = f"{r['title_norm'] or ''}\n{str(r['body_norm'] or '')[:3500]}"
        ents = extract_entities_from_text(text, gazetteer=gaz)
        for name_fa, name_en, etype in ents:
            if etype == "DATE":
                continue
            rows.append(
                {
                    "article_id": str(r["article_id"]),
                    "outlet": str(r["outlet"]),
                    "year": int(r["year"]),
                    "era": str(r.get("era") or ("post_2021" if str(r.get("published_date_gregorian", "")) >= "2021-08-15" else "pre_2021")),
                    "entity": name_fa,
                    "entity_en": name_en,
                    "entity_type": etype,
                    "count": 1,
                }
            )
    return pd.DataFrame(rows)


def _compute_leiden_communities(
    nodes: List[str],
    edges: List[Tuple[str, str, int]],
    resolution: float = 1.0,
    seed: int = 42,
) -> Tuple[Dict[str, int], float]:
    """Run canonical Leiden community detection (RBConfigurationVertexPartition) via igraph + leidenalg."""
    if not nodes:
        return {}, 0.0
    idx_map = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), directed=False)
    g.vs["name"] = nodes
    if edges:
        edge_pairs = []
        weights = []
        for u, v, w in edges:
            if u in idx_map and v in idx_map and u != v and w > 0:
                edge_pairs.append((idx_map[u], idx_map[v]))
                weights.append(float(w))
        if edge_pairs:
            g.add_edges(edge_pairs)
            g.es["weight"] = weights
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=resolution,
                seed=seed,
            )
            modularity = float(g.modularity(part.membership, weights="weight"))
            return {nodes[i]: int(part.membership[i]) for i in range(len(nodes))}, round(modularity, 4)
    return {n: i for i, n in enumerate(nodes)}, 0.0


def _compute_graph_centrality(edges: List[Tuple[str, str, int]]) -> Dict[str, Dict[str, float]]:
    if not edges:
        return {}
    G = nx.Graph()
    for u, v, w in edges:
        if u != v and w > 0:
            G.add_edge(u, v, weight=float(w))
    if G.number_of_nodes() == 0:
        return {}

    pr = nx.pagerank(G, weight="weight")
    # Weighted shortest-path distance = 1 / weight for betweenness
    for u, v, d in G.edges(data=True):
        d["dist"] = 1.0 / max(1e-6, float(d["weight"]))
    btw = nx.betweenness_centrality(G, weight="dist", normalized=True)
    deg = dict(G.degree(weight="weight"))
    try:
        eig = nx.eigenvector_centrality(G, max_iter=300, weight="weight")
    except Exception:
        eig = {n: 0.0 for n in G.nodes()}

    out: Dict[str, Dict[str, float]] = {}
    for n in G.nodes():
        out[n] = {
            "weighted_degree": round(float(deg.get(n, 0.0)), 2),
            "pagerank": round(float(pr.get(n, 0.0)), 6),
            "betweenness": round(float(btw.get(n, 0.0)), 6),
            "eigenvector": round(float(eig.get(n, 0.0)), 6),
        }
    return out


def build_entity_graph_v2(
    data_dir: Path = DEFAULT_DATA_DIR,
    df: Optional[pd.DataFrame] = None,
    mentions_df: Optional[pd.DataFrame] = None,
    min_edge_weight: int = 3,
    top_nodes_limit: int = 180,
    resolution: float = 1.0,
) -> Dict[str, Any]:
    """A2: Entity Graph v2 — Leiden communities, centrality over time (2014-2026), and evolving ego dossiers."""
    if df is None:
        df = load_dedup_articles_df(data_dir=data_dir)
    if df.empty:
        raise ValueError("No articles available for A2 Entity Graph v2.")

    if mentions_df is None:
        cached = nlp_dir(data_dir) / "entity_mentions.parquet"
        if cached.exists() and len(df) > 1000:
            mentions_df = pq.read_table(cached).to_pandas()
        else:
            mentions_df = _extract_mentions_from_df(df)

    if mentions_df.empty:
        raise ValueError("No entity mentions available for A2 Entity Graph v2.")

    # Normalize column names across cached nlp_ner vs fresh extract
    ent_col = "entity" if "entity" in mentions_df.columns else "entity_fa"
    type_col = "entity_type" if "entity_type" in mentions_df.columns else "type"
    en_col = "entity_en" if "entity_en" in mentions_df.columns else None

    # Entity frequency & metadata
    ent_counts = mentions_df.groupby(ent_col)["article_id"].nunique().sort_values(ascending=False)
    keep_entities = set(ent_counts.head(top_nodes_limit).index.tolist())
    sub = mentions_df[mentions_df[ent_col].isin(keep_entities)].copy()

    ent_meta: Dict[str, Dict[str, Any]] = {}
    for ent, g in sub.groupby(ent_col):
        ent_meta[str(ent)] = {
            "entity": str(ent),
            "entity_en": str(g[en_col].iloc[0]) if en_col and en_col in g.columns else str(ent),
            "entity_type": str(g[type_col].iloc[0]) if type_col in g.columns else "ENTITY",
            "total_articles": int(g["article_id"].nunique()),
        }

    # Build global, era, and yearly co-occurrence edge counters
    global_edges: Counter = Counter()
    pre_edges: Counter = Counter()
    post_edges: Counter = Counter()
    yearly_edges: Dict[int, Counter] = defaultdict(Counter)

    # Map article_id -> (year, era)
    art_year = dict(zip(df["article_id"].astype(str), df["year"].astype(int)))
    art_era = dict(zip(df["article_id"].astype(str), df["era"].astype(str)))

    for aid, g in sub.groupby("article_id", sort=False):
        aid_s = str(aid)
        ents = sorted(set(g[ent_col].astype(str).tolist()))
        if len(ents) < 2:
            continue
        yr = art_year.get(aid_s, int(g["year"].iloc[0]) if "year" in g.columns else 0)
        era = art_era.get(aid_s, "post_2021" if yr >= 2022 else "pre_2021")
        for u, v in combinations(ents[:25], 2):
            pair = (u, v)
            global_edges[pair] += 1
            if era == "post_2021":
                post_edges[pair] += 1
            else:
                pre_edges[pair] += 1
            if 2014 <= yr <= 2026:
                yearly_edges[yr][pair] += 1

    eff_min_w = min_edge_weight if len(df) >= 200 else 1
    filtered_global = [(u, v, int(w)) for (u, v), w in global_edges.items() if w >= eff_min_w]
    active_nodes = sorted({n for u, v, _ in filtered_global for n in (u, v)})

    # 1. Leiden community detection on weighted global graph
    membership, modularity = _compute_leiden_communities(active_nodes, filtered_global, resolution=resolution)
    global_cent = _compute_graph_centrality(filtered_global)

    # Era-level centralities
    pre_list = [(u, v, int(w)) for (u, v), w in pre_edges.items() if w >= max(1, eff_min_w // 2)]
    post_list = [(u, v, int(w)) for (u, v), w in post_edges.items() if w >= max(1, eff_min_w // 2)]
    pre_cent = _compute_graph_centrality(pre_list)
    post_cent = _compute_graph_centrality(post_list)

    # 2. Centrality over time (yearly)
    cent_rows: List[Dict[str, Any]] = []
    for yr in sorted(yearly_edges.keys()):
        y_list = [(u, v, int(w)) for (u, v), w in yearly_edges[yr].items() if w >= 1]
        yc = _compute_graph_centrality(y_list)
        for node, vals in yc.items():
            cent_rows.append(
                {
                    "year": int(yr),
                    "entity": node,
                    "entity_type": ent_meta.get(node, {}).get("entity_type", "ENTITY"),
                    "community_id": int(membership.get(node, -1)),
                    **vals,
                }
            )

    # 3. Node communities table
    node_rows: List[Dict[str, Any]] = []
    for node in active_nodes:
        gc = global_cent.get(node, {"weighted_degree": 0.0, "pagerank": 0.0, "betweenness": 0.0, "eigenvector": 0.0})
        pr_pre = pre_cent.get(node, {}).get("pagerank", 0.0)
        pr_post = post_cent.get(node, {}).get("pagerank", 0.0)
        node_rows.append(
            {
                "entity": node,
                "entity_en": ent_meta.get(node, {}).get("entity_en", node),
                "entity_type": ent_meta.get(node, {}).get("entity_type", "ENTITY"),
                "community_id": int(membership.get(node, -1)),
                "total_articles": int(ent_meta.get(node, {}).get("total_articles", 0)),
                "pagerank": gc["pagerank"],
                "betweenness": gc["betweenness"],
                "eigenvector": gc["eigenvector"],
                "weighted_degree": gc["weighted_degree"],
                "pagerank_pre_2021": round(pr_pre, 6),
                "pagerank_post_2021": round(pr_post, 6),
                "pagerank_era_delta": round(pr_post - pr_pre, 6),
            }
        )
    nodes_df = pd.DataFrame(node_rows).sort_values("pagerank", ascending=False) if node_rows else pd.DataFrame()

    # 4. Edges table with era breakdown
    edge_rows: List[Dict[str, Any]] = []
    for u, v, w in filtered_global:
        edge_rows.append(
            {
                "source": u,
                "target": v,
                "weight": int(w),
                "pre_2021_weight": int(pre_edges.get((u, v), 0)),
                "post_2021_weight": int(post_edges.get((u, v), 0)),
                "same_community": bool(membership.get(u, -1) == membership.get(v, -2)),
            }
        )
    edges_df = pd.DataFrame(edge_rows).sort_values("weight", ascending=False) if edge_rows else pd.DataFrame()

    # 5. Evolving ego dossiers for top 40 actors (PERSON/ORG prioritized)
    ego_dossiers: List[Dict[str, Any]] = []
    if not nodes_df.empty:
        adj_pre: Dict[str, Dict[str, int]] = defaultdict(dict)
        adj_post: Dict[str, Dict[str, int]] = defaultdict(dict)
        for (u, v), w in pre_edges.items():
            adj_pre[u][v] = int(w)
            adj_pre[v][u] = int(w)
        for (u, v), w in post_edges.items():
            adj_post[u][v] = int(w)
            adj_post[v][u] = int(w)

        top_actors = nodes_df.head(40).to_dict(orient="records")
        for rec in top_actors:
            ent = rec["entity"]
            all_nb = set(adj_pre[ent].keys()) | set(adj_post[ent].keys())
            ties = []
            for nb in all_nb:
                pw = adj_pre[ent].get(nb, 0)
                qw = adj_post[ent].get(nb, 0)
                ties.append({"neighbor": nb, "pre_2021": pw, "post_2021": qw, "total": pw + qw, "delta": qw - pw})
            ties.sort(key=lambda x: x["total"], reverse=True)
            rising = sorted(ties, key=lambda x: x["delta"], reverse=True)[:5]
            falling = sorted(ties, key=lambda x: x["delta"])[:5]
            ego_dossiers.append(
                {
                    **rec,
                    "top_ties": ties[:10],
                    "rising_ties_post_2021": rising,
                    "falling_ties_post_2021": falling,
                }
            )

    # Community summaries
    comm_summaries: List[Dict[str, Any]] = []
    if not nodes_df.empty:
        for cid, g in nodes_df.groupby("community_id"):
            top_m = g.sort_values("pagerank", ascending=False).head(8)["entity"].tolist()
            comm_summaries.append(
                {
                    "community_id": int(cid),
                    "size": int(len(g)),
                    "top_members": top_m,
                    "type_mix": {str(k): int(v) for k, v in g["entity_type"].value_counts().to_dict().items()},
                }
            )
        comm_summaries.sort(key=lambda x: x["size"], reverse=True)

    out_dir = analysis_dir("entity_graph_v2", data_dir=data_dir)
    if not nodes_df.empty:
        pq.write_table(pa.Table.from_pandas(nodes_df, preserve_index=False), out_dir / "communities.parquet", compression="zstd")
    if not edges_df.empty:
        pq.write_table(pa.Table.from_pandas(edges_df, preserve_index=False), out_dir / "edges_by_era.parquet", compression="zstd")
    cent_df = pd.DataFrame(cent_rows)
    if not cent_df.empty:
        pq.write_table(pa.Table.from_pandas(cent_df, preserve_index=False), out_dir / "centrality_by_year.parquet", compression="zstd")

    summary = {
        "nodes_count": int(len(active_nodes)),
        "edges_count": int(len(filtered_global)),
        "communities_count": int(len(comm_summaries)),
        "leiden_modularity": modularity,
        "communities": comm_summaries,
        "top_central_entities": nodes_df.head(20).to_dict(orient="records") if not nodes_df.empty else [],
        "ego_dossiers": ego_dossiers,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cov = build_df_coverage_stats(df)
    meta = write_analysis_meta(
        name="entity_graph_v2",
        method="Weighted document co-occurrence graph + Leiden community detection (leidenalg RBConfigurationVertexPartition) + yearly PageRank/betweenness/eigenvector centrality + evolving pre/post-2021 ego dossiers",
        parameters={"min_edge_weight": eff_min_w, "top_nodes_limit": top_nodes_limit, "leiden_resolution": resolution},
        n_articles=cov["n_articles"],
        date_range=cov["date_range"],
        outlets_covered=cov["outlets_covered"],
        sampling_caveat="Co-occurrence frequencies reflect archived media coverage across the sampled outlets; post-2021 vs pre-2021 shifts reflect media attention and political turnover.",
        validation_status="none",
        limits_note="Entity linking currently relies on canonical Persian (Afghanistan) entity dictionaries from nlp_ner; aliases outside the dictionary may split node counts until C6 entity-linking spot checks.",
        artifacts=["communities.parquet", "edges_by_era.parquet", "centrality_by_year.parquet", "summary.json", "meta.json"],
        extra={
            "nodes": len(active_nodes),
            "edges": len(filtered_global),
            "communities": len(comm_summaries),
            "modularity": modularity,
        },
        data_dir=data_dir,
    )
    logger.info(
        "A2 complete: %d nodes, %d edges, %d Leiden communities (Q=%.4f)",
        len(active_nodes),
        len(filtered_global),
        len(comm_summaries),
        modularity,
    )
    return {"summary": summary, "meta": meta}
