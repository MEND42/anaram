import duckdb
from fastapi import FastAPI
from fastapi.testclient import TestClient

from anaram.explore_data import add_explore_routes


def client(tmp_path):
    base = tmp_path / "analysis" / "explore"
    base.mkdir(parents=True)
    (base / "charts.json").write_text('{"years": [2021]}')
    duckdb.execute(f"""COPY (SELECT * FROM (VALUES ('p0', true, 'a1', 'etilaatroz', '2021-01-01', 'one', 'u1'), ('g0', true, 'a1', 'etilaatroz', '2021-01-01', 'one', 'u1'),
        ('p0', false, 'a2', 'hashte_subh', '2022-01-01', 'two', 'u2'), ('p0', true, 'a3', 'hashte_subh', '2023-01-01', 'three', 'u3')) t(id, lead, article_id, outlet, d, title, url)) TO '{base / 'mentions.parquet'}' (FORMAT parquet)""")
    app = FastAPI()
    add_explore_routes(app, tmp_path)
    return TestClient(app)


def test_articles_behind_a_chart(tmp_path):
    c = client(tmp_path)
    assert [a["id"] for a in c.get("/api/explore/articles?ids=p0").json()["articles"]] == ["a3", "a1", "a2"]  # headline first, then newest
    assert c.get("/api/explore/articles?ids=p0&lead=true").json()["total"] == 2
    assert [a["id"] for a in c.get("/api/explore/articles?ids=p0,g0").json()["articles"]] == ["a1"]  # both names
    assert c.get("/api/explore/articles?ids=p0&start=2022-01-01&end=2022-12-31").json()["total"] == 1
    assert c.get("/api/explore/articles?ids=g9").json() == {"total": 0, "articles": []}


def test_only_the_prepared_files_are_served(tmp_path):
    c = client(tmp_path)
    assert c.get("/api/explore/charts.json").json() == {"years": [2021]}
    assert c.get("/api/explore/network.json").status_code == 404
    assert c.get("/api/explore/meta.json").status_code == 404
    assert c.get("/api/explore/articles?ids=p0' OR 1=1").status_code == 422
