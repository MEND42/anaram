import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from anaram import capture


@pytest.fixture()
def env(tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "review.html").write_text("<html>ok</html>")
    app = FastAPI()
    app.include_router(capture.capture_router(tmp_path, static))

    @app.get("/")
    def home():
        return {"home": True}

    @app.get("/api/reviews")
    def old():
        return {"secret": 1}

    capture.install_private_mode(app, tmp_path)
    with capture.db(tmp_path) as con:
        for i in range(3):
            con.execute("INSERT INTO label_tasks(kind, ref, payload, machine_label) VALUES ('event_pair', ?, '{}', 'yes')", (f"t{i}",))
    return app, tmp_path


def login(app, data, name, role="expert"):
    c = TestClient(app)
    tok = capture.create_invite(name, role, data)
    assert c.get(f"/invite/{tok}", follow_redirects=False).status_code == 303
    return c


def test_nothing_is_public_without_an_invite(env):
    app, _ = env
    c = TestClient(app)
    for path in ("/", "/review", "/api/capture/me", "/api/reviews", "/api/export/reviews.jsonl", "/docs"):
        assert c.get(path).status_code == 401, path
    assert c.get("/invite/wrong").status_code == 404


def test_token_is_not_stored_and_revoke_works(env):
    app, data = env
    c = login(app, data, "A")
    assert c.get("/").status_code == 200
    raw = (data / "anaram_capture.db").read_bytes()
    assert c.cookies[capture.COOKIE].encode() not in raw
    assert capture.revoke_invite("A", data) == 1
    assert c.get("/").status_code == 401


def test_review_roundtrip_and_privacy_between_testers(env):
    app, data = env
    a, b, adm = login(app, data, "A"), login(app, data, "B"), login(app, data, "Boss", "admin")
    me_a = capture.who(a.cookies[capture.COOKIE], data)
    aid = capture.log_answer({"question": "س", "answer": "ج", "citations": []}, [], me_a["id"], data)
    body = {"answer_id": aid, "verdict": "wrong", "error_type": "invented", "severity": 3, "corrected_answer": "درست"}
    assert a.post("/api/review", json=body).status_code == 200
    assert a.post("/api/review", json={**body, "verdict": "partly"}).status_code == 200  # second save updates
    assert b.post("/api/review", json=body).status_code == 404
    assert b.get(f"/api/answer/{aid}").status_code == 404
    assert a.post("/api/review", json={**body, "verdict": "nonsense"}).status_code == 422
    assert a.get("/api/export/reviews.jsonl").status_code == 403 and a.get("/api/reviews").status_code == 403
    rows = [json.loads(x) for x in adm.get("/api/export/reviews.jsonl").text.splitlines()]
    assert len(rows) == 1 and rows[0]["verdict"] == "partly" and rows[0]["reviewer"] == "A" and rows[0]["prompt_version"]


def test_tasks_go_to_two_people_and_agreement_is_measured(env):
    app, data = env
    cs = [login(app, data, n) for n in "ABC"]
    for c in cs[:2]:
        for _ in range(3):
            t = c.get("/api/label-tasks?kind=event_pair&limit=1").json()["tasks"][0]
            assert c.post(f"/api/label-tasks/{t['id']}", json={"label": "yes"}).status_code == 200
        assert c.get("/api/label-tasks?kind=event_pair").json()["tasks"] == []
    assert cs[2].get("/api/label-tasks?kind=event_pair").json()["tasks"] == []  # already labelled twice
    g = capture.agreement(data)["event_pair"]
    assert g["tasks_double_labelled"] == 3 and g["alpha"] == 1.0 and g["machine_accuracy"]["estimate"] == 1.0


def test_testers_are_not_stopped_by_the_free_plan(tmp_path, monkeypatch):
    """The free plan allows 3 questions a day per address; behind the tunnel every expert has the same address."""
    from anaram import web

    class FakeGraph:
        def invoke(self, s):
            return {**s, "intent": "hybrid_rag", "answer": "پاسخ", "trace": []}

    monkeypatch.setenv("ANARAM_PRIVATE", "true")
    monkeypatch.setattr(web, "HybridDariRetriever", lambda data_dir: None)
    monkeypatch.setattr(web, "build_anaram_graph", lambda **k: FakeGraph())
    c = login(web.create_app(tmp_path), tmp_path, "A")
    out = [c.post("/api/ask", json={"question": f"پرسش {i}"}) for i in range(6)]
    assert [r.status_code for r in out] == [200] * 6 and all(r.json()["answer_id"] for r in out)
    monkeypatch.setattr(web, "TESTER_DAILY_CAP", 6)
    assert c.post("/api/ask", json={"question": "بس"}).status_code == 429


def test_owner_needs_no_link_on_this_mac_but_the_internet_does(env):
    app, _ = env
    mac = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
    assert mac.get("/").status_code == 200 and mac.get("/api/capture/me").json()["role"] == "admin"
    for h in ({"cf-connecting-ip": "1.2.3.4"}, {"x-forwarded-for": "1.2.3.4"}, {"host": "anaram.gandomai.com"}, {"x-real-ip": "1.2.3.4"}):
        assert mac.get("/", headers=h).status_code == 401, h
    assert TestClient(app, base_url="http://127.0.0.1:8000", client=("10.0.0.9", 5000)).get("/").status_code == 401


def test_comparison_is_saved_per_answer(env):
    app, data = env
    a, b = login(app, data, "A"), login(app, data, "B")
    aid = capture.log_answer({"question": "س", "answer": "ج"}, [], capture.who(a.cookies[capture.COOKIE], data)["id"], data)
    body = {"answer_id": aid, "other_name": "chatgpt", "other_answer": "پاسخ دیگر", "better": "anaram"}
    assert a.post("/api/compare", json=body).status_code == 200 and a.post("/api/compare", json={**body, "better": "same", "other_answer": ""}).status_code == 200
    assert b.post("/api/compare", json=body).status_code == 404
    with capture.db(data) as con:
        r = con.execute("SELECT * FROM comparisons").fetchall()
    assert len(r) == 1 and r[0]["better"] == "same" and r[0]["other_answer"] == "پاسخ دیگر"


def test_every_task_kind_explains_itself():
    for k, v in capture.KINDS.items():
        assert all(v[x] for x in ("title", "why", "how", "example", "options")), k


def test_limits_and_headers_for_testers(env):
    app, data = env
    c = login(app, data, "A")
    r = c.get("/")
    assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
    assert c.post("/api/review", content=b"x" * 2_100_000).status_code == 413
    codes = [c.post("/api/compare/plain", json={"answer_id": "none"}).status_code for _ in range(14)]
    assert codes[0] == 404 and codes[-1] == 429
    guess = TestClient(app)
    assert [guess.get(f"/invite/x{i}").status_code for i in range(25)][-1] == 429


def test_unencrypted_visits_are_sent_to_https(env):
    app, _ = env
    r = TestClient(app).get("/review?a=1", headers={"cf-connecting-ip": "203.0.113.9", "x-forwarded-proto": "http", "host": "a.example.com"}, follow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "https://a.example.com/review?a=1"


def test_people_page_invites_renews_and_cancels(env):
    app, data = env
    (data / "static" / "people.html").write_text("<html>people</html>")
    boss, tester = login(app, data, "Boss", "admin"), login(app, data, "T")
    assert boss.get("/people").status_code == 200 and tester.get("/people").status_code == 403 and tester.get("/api/people").status_code == 403
    assert tester.post("/api/people", json={"name": "X"}).status_code == 403
    d = boss.post("/api/people", json={"name": "  Sara   Ahmadi "}).json()
    assert d["name"] == "Sara Ahmadi" and boss.post("/api/people", json={"name": "sara ahmadi"}).status_code == 409
    row = lambda: next(p for p in boss.get("/api/people").json()["people"] if p["id"] == d["id"])
    path = lambda x: "/invite/" + x["link"].rsplit("/", 1)[1]
    sara = TestClient(app)
    assert sara.get(path(d), follow_redirects=False).status_code == 303 and row()["last_seen"] is None  # a link preview is not a visit
    assert sara.get("/").status_code == 200 and row()["last_seen"]
    new = boss.post(f"/api/people/{d['id']}/renew", json={}).json()
    assert sara.get("/").status_code == 401 and TestClient(app).get(path(d), follow_redirects=False).status_code == 404
    assert sara.get(path(new), follow_redirects=False).status_code == 303 and sara.get("/").status_code == 200
    assert boss.post(f"/api/people/{d['id']}/cancel", json={}).status_code == 200 and sara.get("/").status_code == 401


def test_admins_are_only_managed_on_this_computer_and_other_sites_are_blocked(env):
    app, data = env
    boss = login(app, data, "Boss", "admin")
    login(app, data, "Boss2", "admin")
    ids = {p["name"]: p["id"] for p in boss.get("/api/people").json()["people"]}
    assert boss.post("/api/people", json={"name": "New", "role": "admin"}).status_code == 403
    assert boss.post(f"/api/people/{ids['Boss2']}/renew", json={}).status_code == 403 and boss.post(f"/api/people/{ids['Boss']}/cancel", json={}).status_code == 403
    mac = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
    assert mac.post("/api/people", json={"name": "Evil"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert mac.post("/api/people", json={"name": "Evil"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert mac.post("/api/people", json={"name": "New", "role": "admin"}, headers={"Origin": "http://127.0.0.1:8000"}).status_code == 200


def test_site_comments_are_kept_and_only_admins_read_them(env):
    app, data = env
    a, adm = login(app, data, "A"), login(app, data, "Boss", "admin")
    assert a.post("/api/site-comment", json={"liked": "charts", "improve": "نقشه را بزرگ‌تر بسازید"}).json() == {"saved": True}
    assert a.post("/api/site-comment", json={"improve": "only a note"}).status_code == 200
    for empty in ({}, {"improve": "  "}, {"liked": "nonsense"}):
        assert a.post("/api/site-comment", json=empty).status_code == 422
    assert a.get("/api/capture/progress").status_code == 403
    got = adm.get("/api/capture/progress").json()["comments"]
    assert [(c["name"], c["liked"]) for c in got] == [("A", None), ("A", "charts")]
    assert adm.get("/api/export/comments.jsonl").text.count("\n") == 2
