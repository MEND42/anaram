from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import pytest

from anaram.nlp_bipartite import build_bipartite_networks
from anaram.nlp_diachronic import build_diachronic_embeddings
from anaram.nlp_dynamic_topics import build_dynamic_topics
from anaram.nlp_entity_graph_v2 import build_entity_graph_v2
from anaram.nlp_events_casualties import build_event_casualty_database, extract_casualties_from_text
from anaram.nlp_gender_sources import build_gender_of_sources, classify_speaker_gender
from anaram.nlp_narrative import build_narrative_networks, extract_narrative_triples_from_text
from anaram.nlp_quotes import build_quotes_and_network, extract_quotes_from_article
from anaram.nlp_spatial import build_spatial_analysis, match_districts
from anaram.nlp_syndication import build_syndication_clusters

REQUIRED_META_KEYS = {
    "method",
    "parameters",
    "n_articles",
    "date_range",
    "outlets_covered",
    "sampling_caveat",
    "validation_status",
    "limits_note",
    "generated_at",
}

ALL_TEN_ANALYSES = [
    "events_casualties",
    "entity_graph_v2",
    "quotes",
    "bipartite_networks",
    "narrative_networks",
    "dynamic_topics",
    "spatial",
    "syndication",
    "diachronic_embeddings",
    "gender_sources",
]

REAL_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _assert_meta_contract(meta_path: Path, expected_n: int | None = None) -> Dict[str, Any]:
    assert meta_path.exists(), f"Missing meta.json at {meta_path}"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = REQUIRED_META_KEYS - set(meta.keys())
    assert not missing, f"{meta_path} missing required keys: {missing}"
    assert meta["validation_status"] in {"none", "internal", "expert"}
    assert isinstance(meta["n_articles"], int) and meta["n_articles"] > 0
    if expected_n is not None:
        assert meta["n_articles"] == expected_n
    # Terminology contract: never use 'دری' or 'Dari' in user-facing notes
    for fld in ("method", "sampling_caveat", "limits_note"):
        val = str(meta.get(fld, ""))
        assert "دری" not in val, f"Forbidden term 'دری' found in {meta_path}:{fld}"
        assert "Dari" not in val, f"Forbidden term 'Dari' found in {meta_path}:{fld}"
    return meta


# ==================== A1: Event Database & Casualty Counts ====================

def test_a1_events_casualties_synthetic(tmp_path: Path) -> None:
    # Exact casualty parser check (Persian words + digits + span verification)
    body = "در نتیجه حمله انتحاری در غرب کابل ۱۲ غیرنظامی کشته و ۲۴ تن دیگر زخمی شدند."
    mentions = extract_casualties_from_text("انفجار انتحاری در کابل", body)
    assert mentions, "Expected at least one casualty mention"
    assert mentions[0]["killed"] == 12
    assert mentions[0]["wounded"] == 24
    assert mentions[0]["source_span"]

    # Two near-duplicate articles on same event across 2 outlets + 1 distinct Herat article
    df = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "outlet": "etilaatroz",
                "year": 2020,
                "published_date_gregorian": "2020-12-10",
                "published_date_shamsi": "1399-09-20",
                "era": "pre_2021",
                "title_norm": "حمله انتحاری در غرب کابل؛ ده غیرنظامی کشته و بیست تن زخمی شدند",
                "body_norm": "مقامات امنیتی کابل تایید کردند که در انفجار انتحاری صبح امروز در غرب کابل ۱۰ غیرنظامی کشته و ۲۰ تن دیگر زخمی شدند.",
                "word_count": 30,
                "wayback_url": "https://example.org/a1",
            },
            {
                "article_id": "a2",
                "outlet": "hashte_subh",
                "year": 2020,
                "published_date_gregorian": "2020-12-11",
                "published_date_shamsi": "1399-09-21",
                "era": "pre_2021",
                "title_norm": "حمله انتحاری در غرب کابل؛ ۱۲ غیرنظامی کشته و ۲۴ تن زخمی شدند",
                "body_norm": "مقامات امنیتی کابل تایید کردند که در انفجار انتحاری در غرب کابل ۱۲ غیرنظامی کشته و ۲۴ تن دیگر زخمی شدند.",
                "word_count": 30,
                "wayback_url": "https://example.org/a2",
            },
            {
                "article_id": "a3",
                "outlet": "etilaatroz",
                "year": 2020,
                "published_date_gregorian": "2020-12-25",
                "published_date_shamsi": "1399-10-05",
                "era": "pre_2021",
                "title_norm": "افتتاح نمایشگاه زعفران و محصولات زراعتی در ولایت هرات",
                "body_norm": "اتاق تجارت هرات امروز نمایشگاه بزرگ زعفران و صادرات زراعتی را با حضور دهقانان برگزار کرد.",
                "word_count": 25,
                "wayback_url": "https://example.org/a3",
            },
        ]
    )
    res = build_event_casualty_database(data_dir=tmp_path, df=df, sim_threshold=0.45, window_days=5)
    summary = res["summary"]
    assert summary["article_count"] == 3
    assert summary["dedup_event_count"] == 1  # the saffron exhibition is ordinary news, not an incident
    assert summary["multi_outlet_events"] == 1

    ev_df = pd.read_parquet(tmp_path / "analysis" / "events_casualties" / "events.parquet")
    kabul_ev = ev_df[ev_df["n_articles"] == 2].iloc[0]
    assert int(kabul_ev["killed_median"]) == 11
    assert int(kabul_ev["wounded_median"]) == 22
    _assert_meta_contract(tmp_path / "analysis" / "events_casualties" / "meta.json", expected_n=3)


# ==================== A2: Entity Graph v2 (Leiden + Centrality + Ego) ====================

def test_a2_entity_graph_v2_synthetic(tmp_path: Path) -> None:
    # Two completely disconnected cliques: {A, B, C} in 2019 & 2023, and {X, Y, Z} in 2019 & 2023
    art_rows = []
    men_rows = []
    idx = 0
    for year, era, dstr in [(2019, "pre_2021", "2019-06-01"), (2023, "post_2021", "2023-06-01")]:
        for _ in range(5):
            idx += 1
            aid = f"c1_{idx}"
            art_rows.append({"article_id": aid, "outlet": "etilaatroz", "year": year, "published_date_gregorian": dstr, "era": era, "title_norm": "t", "body_norm": "b"})
            for ent in ("اشرف غنی", "عبدالله عبدالله", "کابل"):
                men_rows.append({"article_id": aid, "outlet": "etilaatroz", "year": year, "era": era, "entity": ent, "entity_en": ent, "entity_type": "PERSON"})
        for _ in range(5):
            idx += 1
            aid = f"c2_{idx}"
            art_rows.append({"article_id": aid, "outlet": "hashte_subh", "year": year, "published_date_gregorian": dstr, "era": era, "title_norm": "t", "body_norm": "b"})
            for ent in ("هرات", "ایران", "تورخم"):
                men_rows.append({"article_id": aid, "outlet": "hashte_subh", "year": year, "era": era, "entity": ent, "entity_en": ent, "entity_type": "LOC"})

    df = pd.DataFrame(art_rows)
    mentions_df = pd.DataFrame(men_rows)
    res = build_entity_graph_v2(data_dir=tmp_path, df=df, mentions_df=mentions_df, min_edge_weight=2)
    summary = res["summary"]
    assert summary["communities_count"] == 2
    assert summary["leiden_modularity"] > 0.3

    nodes_df = pd.read_parquet(tmp_path / "analysis" / "entity_graph_v2" / "communities.parquet")
    comm_map = dict(zip(nodes_df["entity"], nodes_df["community_id"]))
    assert comm_map["اشرف غنی"] == comm_map["عبدالله عبدالله"] == comm_map["کابل"]
    assert comm_map["هرات"] == comm_map["ایران"] == comm_map["تورخم"]
    assert comm_map["اشرف غنی"] != comm_map["هرات"]

    cent_df = pd.read_parquet(tmp_path / "analysis" / "entity_graph_v2" / "centrality_by_year.parquet")
    assert set(cent_df["year"].unique().tolist()) == {2019, 2023}
    _assert_meta_contract(tmp_path / "analysis" / "entity_graph_v2" / "meta.json", expected_n=len(df))


# ==================== A3: Quotes & Quote Network ====================

def test_a3_quotes_synthetic(tmp_path: Path) -> None:
    body = (
        'ذبیح‌الله مجاهد سخنگوی طالبان گفت: «ما خواستار تعامل اقتصادی با کشورهای همسایه هستیم و امنیت مرزها تامین است.» '
        'در واکنش به این اظهارات، حامد کرزی در پاسخ به طالبان تاکید کرد که بازگشایی مکاتب دختران ضروری است.'
    )
    qs = extract_quotes_from_article("واکنش‌ها به اظهارات طالبان", body)
    assert len(qs) >= 1
    direct = [q for q in qs if q["quote_type"] == "direct_guillemet"]
    assert direct, "Expected direct guillemet quote"
    assert "ذبیح‌الله مجاهد" in direct[0]["speaker"] or "سخنگوی طالبان" in direct[0]["speaker"]
    assert direct[0]["speaker_role"] in {"spokesperson", "taliban_official"}
    assert direct[0]["span_end"] > direct[0]["span_start"]

    df = pd.DataFrame(
        [
            {
                "article_id": "q1",
                "outlet": "etilaatroz",
                "year": 2023,
                "published_date_gregorian": "2023-03-10",
                "era": "post_2021",
                "title_norm": "واکنش‌ها",
                "body_norm": body,
            }
        ]
    )
    res = build_quotes_and_network(data_dir=tmp_path, df=df)
    assert res["summary"]["total_quotes_extracted"] >= 1
    _assert_meta_contract(tmp_path / "analysis" / "quotes" / "meta.json", expected_n=1)


# ==================== A4: Bipartite Networks ====================

def test_a4_bipartite_networks_synthetic(tmp_path: Path) -> None:
    # Kabul -> Security only; Bamyan -> Education only; Outlet A quotes Karzai; Outlet B quotes Mujahid
    df = pd.DataFrame(
        [
            {
                "article_id": f"k{i}",
                "outlet": "etilaatroz",
                "year": 2020,
                "published_date_gregorian": "2020-05-01",
                "era": "pre_2021",
                "title_norm": "انفجار و درگیری مسلحانه در کابل",
                "body_norm": 'در کابل حامد کرزی گفت: «خشونت‌ها و حملات انتحاری باید متوقف شود تا صلح برقرار گردد.»',
            }
            for i in range(4)
        ]
        + [
            {
                "article_id": f"b{i}",
                "outlet": "hashte_subh",
                "year": 2023,
                "published_date_gregorian": "2023-05-01",
                "era": "post_2021",
                "title_norm": "تحصیلات و مکاتب دختران در بامیان",
                "body_norm": 'در بامیان ذبیح‌الله مجاهد گفت: «برنامه‌های معارف و پوهنتون در حال بررسی است و به زودی اعلام می‌شود.»',
            }
            for i in range(4)
        ]
    )
    res = build_bipartite_networks(data_dir=tmp_path, df=df, min_outlet_source_weight=1)
    pt_df = pd.read_parquet(tmp_path / "analysis" / "bipartite_networks" / "province_topic_edges.parquet")
    os_df = pd.read_parquet(tmp_path / "analysis" / "bipartite_networks" / "outlet_source_edges.parquet")
    assert len(pt_df) == 2
    assert all(pt_df["lift"] > 1.5)
    assert all(pt_df["pmi"] > 0.5)
    assert not os_df.empty
    assert res["summary"]["province_topic_network"]["n_edges"] == 2
    _assert_meta_contract(tmp_path / "analysis" / "bipartite_networks" / "meta.json", expected_n=8)


# ==================== A5: Narrative Networks ====================

def test_a5_narrative_networks_synthetic(tmp_path: Path) -> None:
    text = (
        "طالبان بر نیروهای امنیتی در شمال حمله کردند. "
        "سازمان ملل محدودیت‌های طالبان را محکوم کرد. "
        "خبرنگاران توسط طالبان بازداشت کردند."
    )
    triples = extract_narrative_triples_from_text(text)
    assert len(triples) >= 2
    cats = {(t["actor"], t["action_category"], t["target"]) for t in triples}
    assert ("طالبان", "attack_violence", "نیروهای امنیتی") in cats
    assert ("سازمان ملل", "condemn_criticize", "طالبان") in cats
    # Passive-voice reversal check ("خبرنگاران توسط طالبان بازداشت کردند" -> actor=طالبان, target=خبرنگاران و رسانه‌ها)
    assert ("طالبان", "arrest_ban", "خبرنگاران و رسانه‌ها") in cats
    for t in triples:
        assert t["evidence_span"] and t["span_end"] > t["span_start"]

    df = pd.DataFrame(
        [
            {
                "article_id": "n1",
                "outlet": "etilaatroz",
                "year": 2022,
                "published_date_gregorian": "2022-09-12",
                "era": "post_2021",
                "title_norm": "گزارش",
                "body_norm": text,
            }
        ]
    )
    res = build_narrative_networks(data_dir=tmp_path, df=df)
    assert res["summary"]["total_triples"] >= 3
    _assert_meta_contract(tmp_path / "analysis" / "narrative_networks" / "meta.json", expected_n=1)


# ==================== A6: Dynamic Topics ====================

def test_a6_dynamic_topics_synthetic(tmp_path: Path) -> None:
    # Topic 0 = 100% pre_2021; Topic 1 = 100% post_2021 across both outlets
    rows = []
    t_rows = []
    for i in range(12):
        aid = f"pre_{i}"
        out = "etilaatroz" if i % 2 == 0 else "hashte_subh"
        rows.append({"article_id": aid, "outlet": out, "year": 2018, "published_date_gregorian": "2018-04-10", "era": "pre_2021", "title_norm": "انتخابات پارلمانی و صلح دوحه", "body_norm": "انتخابات پارلمان دوحه مذاکرات صلح"})
        t_rows.append({"article_id": aid, "topic_id": 0})
    for i in range(12):
        aid = f"post_{i}"
        out = "etilaatroz" if i % 2 == 0 else "hashte_subh"
        rows.append({"article_id": aid, "outlet": out, "year": 2023, "published_date_gregorian": "2023-04-10", "era": "post_2021", "title_norm": "ممنوعیت مکاتب دختران و مهاجرین", "body_norm": "مکاتب دختران پوهنتون مهاجرین اخراج"})
        t_rows.append({"article_id": aid, "topic_id": 1})

    df = pd.DataFrame(rows)
    art_topics = pd.DataFrame(t_rows)
    res = build_dynamic_topics(data_dir=tmp_path, df=df, article_topics_df=art_topics, n_macro_themes=2)
    cov_df = pd.read_parquet(tmp_path / "analysis" / "dynamic_topics" / "topic_covariates.parquet")
    t0 = cov_df[cov_df["topic_id"] == 0].iloc[0]
    t1 = cov_df[cov_df["topic_id"] == 1].iloc[0]
    assert float(t0["outlet_controlled_era_shift_pp"]) < -50.0
    assert float(t1["outlet_controlled_era_shift_pp"]) > 50.0
    assert len(res["summary"]["hierarchy"]) >= 1
    _assert_meta_contract(tmp_path / "analysis" / "dynamic_topics" / "meta.json", expected_n=24)


# ==================== A7: Spatial (District Gazetteer + Gap Index) ====================

def test_a7_spatial_synthetic(tmp_path: Path) -> None:
    hits = match_districts("در ولسوالی جاغوری غزنی و گذرگاه سپین‌بولدک و دره اندراب گزارش شد.")
    hit_names = {h[0] for h in hits}
    assert {"Jaghori", "Spin Boldak", "Andarab"}.issubset(hit_names)

    # Kabul gets 8 total articles but only 1 violent event -> over_covered (gap > 0)
    # Helmand gets 2 total articles but 9 violent events -> under_covered (gap < 0)
    rows = [
        {"article_id": f"k{i}", "outlet": "etilaatroz", "year": 2022, "published_date_gregorian": "2022-03-01", "era": "post_2021", "title_norm": "نشست اقتصادی در کابل و پغمان", "body_norm": "نمایشگاه فرهنگی در پغمان کابل"}
        for i in range(8)
    ] + [
        {"article_id": f"h{i}", "outlet": "hashte_subh", "year": 2022, "published_date_gregorian": "2022-03-02", "era": "post_2021", "title_norm": "درگیری در هلمند و سنگین", "body_norm": "حمله و انفجار در ولسوالی سنگین هلمند"}
        for i in range(2)
    ]
    events_df = pd.DataFrame(
        [{"event_id": "e0", "province": "Kabul", "event_type": "explosion_ied", "is_casualty_event": True, "killed_median": 2}]
        + [{"event_id": f"eh{i}", "province": "Helmand", "event_type": "armed_clash", "is_casualty_event": True, "killed_median": 5} for i in range(9)]
    )
    res = build_spatial_analysis(data_dir=tmp_path, df=pd.DataFrame(rows), events_df=events_df)
    gap_df = pd.read_parquet(tmp_path / "analysis" / "spatial" / "province_gap_index.parquet")
    k_row = gap_df[gap_df["province"] == "Kabul"].iloc[0]
    h_row = gap_df[gap_df["province"] == "Helmand"].iloc[0]
    assert float(k_row["coverage_gap_index"]) > 50.0 and k_row["gap_category"] == "over_covered"
    assert float(h_row["coverage_gap_index"]) < -50.0 and h_row["gap_category"] == "under_covered"

    dist_df = pd.read_parquet(tmp_path / "analysis" / "spatial" / "district_hotspots.parquet")
    assert int(dist_df[dist_df["district_en"] == "Paghman"].iloc[0]["article_count"]) == 8
    assert int(dist_df[dist_df["district_en"] == "Sangin"].iloc[0]["article_count"]) == 2
    assert res["summary"]["events_source"] == "a1_events_casualties"
    _assert_meta_contract(tmp_path / "analysis" / "spatial" / "meta.json", expected_n=10)


# ==================== A8: Syndication / Near-Duplicate MinHash LSH ====================

def test_a8_syndication_synthetic(tmp_path: Path) -> None:
    wire_body = (
        "دفتر هماهنگ‌کننده کمک‌های بشردوستانه سازمان ملل متحد در کابل اعلام کرد که میلیون‌ها شهروند افغانستان "
        "در زمستان پیش رو به کمک‌های فوری غذایی و صحی نیاز دارند و نهادهای امدادی باید بودجه اضطراری فراهم کنند "
        "تا از گسترش بحران انسانی در ولایت‌های دورافتاده جلوگیری شود."
    )
    other_body = (
        "تیم ملی کرکت افغانستان در مسابقات بین‌المللی توانست پیروزی درخشانی کسب کند و ورزشکاران کشور "
        "با استقبال گرم تماشاگران در ورزشگاه بین‌المللی روبه‌رو شدند و مدال طلا را به خانه آوردند."
    )
    df = pd.DataFrame(
        [
            {"article_id": "s1", "outlet": "etilaatroz", "year": 2022, "published_date_gregorian": "2022-11-01", "era": "post_2021", "title_norm": "هشدار سازمان ملل درباره بحران بشری در افغانستان", "body_norm": wire_body},
            {"article_id": "s2", "outlet": "hashte_subh", "year": 2022, "published_date_gregorian": "2022-11-03", "era": "post_2021", "title_norm": "هشدار سازمان ملل درباره بحران بشری در افغانستان", "body_norm": wire_body + " گزارش تکمیلی."},
            {"article_id": "s3", "outlet": "bbc_dari", "year": 2022, "published_date_gregorian": "2022-11-02", "era": "post_2021", "title_norm": "پیروزی تیم کرکت افغانستان", "body_norm": other_body},
        ]
    )
    res = build_syndication_clusters(data_dir=tmp_path, df=df, jaccard_threshold=0.45, max_lag_days=14)
    summary = res["summary"]
    assert summary["total_clusters"] == 1
    assert summary["cross_outlet_syndication_clusters"] == 1
    assert summary["verified_copy_pairs"] == 1
    cl_df = pd.read_parquet(tmp_path / "analysis" / "syndication" / "syndication_clusters.parquet")
    assert cl_df.iloc[0]["first_outlet"] == "etilaatroz"
    pairs_df = pd.read_parquet(tmp_path / "analysis" / "syndication" / "copy_pairs.parquet")
    assert pairs_df.iloc[0]["first_outlet"] == "etilaatroz"
    assert pairs_df.iloc[0]["copy_outlet"] == "hashte_subh"
    assert int(pairs_df.iloc[0]["lag_days"]) == 2
    _assert_meta_contract(tmp_path / "analysis" / "syndication" / "meta.json", expected_n=3)


# ==================== A9: Diachronic Embeddings / Procrustes Drift ====================

def test_a9_diachronic_embeddings_synthetic(tmp_path: Path) -> None:
    # Stable Cluster 1: نان گندم آرد قیمت بازار تجارت
    # Stable Cluster 2: مکتب کتاب معلم شاگرد صنف امتحان
    # Target shifted word: پدیده -> lives in Cluster 1 during 2015, switches to Cluster 2 during 2023!
    rows = []
    for i in range(25):
        rows.append(
            {
                "article_id": f"e1_a_{i}",
                "outlet": "etilaatroz",
                "year": 2015,
                "published_date_gregorian": "2015-05-01",
                "title_norm": "نان گندم آرد قیمت بازار تجارت پدیده",
                "body_norm": "قیمت نان گندم آرد بازار تجارت پدیده اقتصاد دالر فروشنده",
            }
        )
        rows.append(
            {
                "article_id": f"e1_b_{i}",
                "outlet": "etilaatroz",
                "year": 2015,
                "published_date_gregorian": "2015-05-02",
                "title_norm": "مکتب کتاب معلم شاگرد صنف امتحان",
                "body_norm": "مکتب کتاب معلم شاگرد صنف امتحان تدریس معارف پوهنتون آموزش",
            }
        )
        rows.append(
            {
                "article_id": f"e2_a_{i}",
                "outlet": "hashte_subh",
                "year": 2023,
                "published_date_gregorian": "2023-05-01",
                "title_norm": "نان گندم آرد قیمت بازار تجارت",
                "body_norm": "قیمت نان گندم آرد بازار تجارت اقتصاد دالر فروشنده",
            }
        )
        rows.append(
            {
                "article_id": f"e2_b_{i}",
                "outlet": "hashte_subh",
                "year": 2023,
                "published_date_gregorian": "2023-05-02",
                "title_norm": "مکتب کتاب معلم شاگرد صنف امتحان پدیده",
                "body_norm": "مکتب کتاب معلم شاگرد صنف امتحان تدریس معارف پوهنتون آموزش پدیده",
            }
        )
    res = build_diachronic_embeddings(data_dir=tmp_path, df=pd.DataFrame(rows), min_count_per_slice=5, dim=6)
    drift_df = pd.read_parquet(tmp_path / "analysis" / "diachronic_embeddings" / "word_drift.parquet")
    drift_map = dict(zip(drift_df["word"], drift_df["semantic_drift_first_to_last"]))
    assert "پدیده" in drift_map
    # The shifted word must exhibit strictly higher drift than stable anchor words
    assert drift_map["پدیده"] > drift_map["گندم"] + 0.25
    assert drift_map["پدیده"] > drift_map["معلم"] + 0.25
    assert len(res["summary"]["slices"]) == 2
    _assert_meta_contract(tmp_path / "analysis" / "diachronic_embeddings" / "meta.json", expected_n=100)


# ==================== A10: Gender-of-Sources (Extraction Only + Redaction) ====================

def test_a10_gender_sources_synthetic(tmp_path: Path) -> None:
    assert classify_speaker_gender("فوزیه کوفی", "political_party_opposition")[0] == "female"
    assert classify_speaker_gender("ذبیح‌الله مجاهد", "taliban_official")[0] == "male"
    assert classify_speaker_gender("وزارت معارف", "republic_government")[0] == "organization_or_role"
    assert classify_speaker_gender("کریمی", "other_or_unspecified")[0] == "unknown"

    df = pd.DataFrame(
        [
            {"article_id": "g1", "outlet": "etilaatroz", "year": 2023, "published_date_gregorian": "2023-06-01", "era": "post_2021", "title_norm": "t", "body_norm": "b"}
        ]
    )
    quotes_df = pd.DataFrame(
        [
            {"article_id": "g1", "outlet": "etilaatroz", "published_date_gregorian": "2023-06-01", "era": "post_2021", "speaker": "فوزیه کوفی", "speaker_role": "political_party_opposition"},
            {"article_id": "g1", "outlet": "etilaatroz", "published_date_gregorian": "2023-06-01", "era": "post_2021", "speaker": "ذبیح‌الله مجاهد", "speaker_role": "taliban_official"},
            {"article_id": "g1", "outlet": "etilaatroz", "published_date_gregorian": "2023-06-01", "era": "post_2021", "speaker": "بانو مریم احمدی", "speaker_role": "civil_society_citizen"},
            {"article_id": "g1", "outlet": "etilaatroz", "published_date_gregorian": "2023-06-01", "era": "post_2021", "speaker": "وزارت معارف", "speaker_role": "republic_government"},
            {"article_id": "g1", "outlet": "etilaatroz", "published_date_gregorian": "2023-06-01", "era": "post_2021", "speaker": "کریمی", "speaker_role": "other_or_unspecified"},
        ]
    )
    res = build_gender_of_sources(
        data_dir=tmp_path,
        df=df,
        quotes_df=quotes_df,
        redact_private=True,
        opt_out_names=["فوزیه کوفی"],
    )
    summary = res["summary"]
    assert summary["female_quotes"] == 2
    assert summary["male_quotes"] == 1
    assert summary["organization_or_role_quotes"] == 1
    assert summary["unknown_quotes"] == 1
    assert summary["opt_out_redacted_quotes"] == 1

    sp_df = pd.read_parquet(tmp_path / "analysis" / "gender_sources" / "speaker_gender.parquet")
    displays = sp_df["speaker_display"].tolist()
    # Private citizen AND opted-out individual must NEVER appear in plaintext!
    assert "بانو مریم احمدی" not in displays
    assert "فوزیه کوفی" not in displays
    assert "ذبیح‌الله مجاهد" in displays

    meta = _assert_meta_contract(tmp_path / "analysis" / "gender_sources" / "meta.json", expected_n=1)
    assert meta["validation_status"] == "none"


# ==================== Real 103K Archive Smoke Test & API Contract ====================

@pytest.mark.skipif(
    not (REAL_DATA_DIR / "analysis" / "events_casualties" / "meta.json").exists(),
    reason="Real 103K archive analysis outputs not yet generated",
)
def test_real_archive_a1_a10_smoke_and_api(tmp_path: Path) -> None:
    import shutil
    from fastapi.testclient import TestClient
    from anaram.web import create_app

    for name in ALL_TEN_ANALYSES:
        out_dir = REAL_DATA_DIR / "analysis" / name
        meta = _assert_meta_contract(out_dir / "meta.json")
        assert meta["n_articles"] >= 100000, f"{name} ran on too few articles: {meta['n_articles']}"
        assert (out_dir / "summary.json").exists(), f"Missing summary.json for {name}"
        pqs = list(out_dir.glob("*.parquet"))
        assert pqs, f"No parquet artifacts written for {name}"
        for pq_file in pqs:
            df_check = pd.read_parquet(pq_file)
            assert len(df_check) > 0, f"Empty parquet artifact: {pq_file}"

    # App startup also runs usage retention. Never open production account or tester databases here.
    shutil.copytree(REAL_DATA_DIR / "analysis", tmp_path / "analysis")
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)
    r_list = client.get("/api/analysis")
    assert r_list.status_code == 200
    payload = r_list.json()
    names_found = {item["name"] for item in payload["analyses"]}
    assert set(ALL_TEN_ANALYSES).issubset(names_found)

    r_one = client.get("/api/analysis/events_casualties?table=events&limit=5")
    assert r_one.status_code == 200
    one_json = r_one.json()
    assert one_json["meta"]["name"] == "events_casualties"
    assert len(one_json["preview_rows"]) == 5
