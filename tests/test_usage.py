import datetime as dt

from test_capture import env, login  # noqa: F401

from anaram import capture, usage


def visit(c, detail="charts"):
    return c.post("/api/usage", json={"lang": "fa", "events": [{"kind": "visit"}, {"kind": "section", "detail": detail, "seconds": 40}, {"kind": "made_up", "detail": "x"}]}, headers={"User-Agent": "Mozilla/5.0 (iPhone) Mobile"}).json()["saved"]


def count(data):
    with capture.db(data) as con:
        return con.execute("SELECT COUNT(*) FROM usage_events").fetchone()[0]


def test_nothing_is_saved_without_a_yes_and_a_no_deletes(env):
    app, data = env
    a, b = login(app, data, "A"), login(app, data, "B")
    assert a.get("/api/usage/consent").json()["agreed"] is None and visit(a) == 0 and count(data) == 0
    for c in (a, b):
        c.post("/api/usage/consent", json={"agreed": True})
        assert visit(c) == 2
    a.post("/api/usage/consent", json={"agreed": False})
    assert visit(a) == 0 and count(data) == 2  # only B's are left


def test_records_hold_no_address_or_browser_and_expire(env):
    app, data = env
    a = login(app, data, "A")
    a.post("/api/usage/consent", json={"agreed": True})
    visit(a)
    with capture.db(data) as con:
        row = dict(con.execute("SELECT * FROM usage_events LIMIT 1").fetchone())
        assert set(row) == {"id", "invite_id", "at", "kind", "detail", "seconds", "device", "lang"} and row["device"] == "phone"
        con.execute("UPDATE usage_events SET at=?", ((dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=usage.KEEP_DAYS + 1)).isoformat(timespec="seconds"),))
    visit(a)
    assert count(data) == 2


def test_new_text_means_asking_again(env, monkeypatch):
    app, data = env
    a = login(app, data, "A")
    a.post("/api/usage/consent", json={"agreed": True})
    monkeypatch.setattr(usage, "CONSENT_VERSION", 2)
    assert a.get("/api/usage/consent").json()["agreed"] is None and visit(a) == 0


def test_only_admins_open_the_dashboard(env):
    app, data = env
    (data / "static" / "dashboard.html").write_text("<html>d</html>")
    a, b, adm = login(app, data, "A"), login(app, data, "B"), login(app, data, "Boss", "admin")
    with capture.db(data) as con:
        pid = con.execute("SELECT id FROM invites WHERE name='A'").fetchone()[0]
    aid = capture.log_answer({"question": "secret question", "answer": "x", "citations": [{"title": "t", "wayback_url": "https://x", "date_gregorian": "2020-01-01"}]}, [], pid, data)
    a.post("/api/review", json={"answer_id": aid, "verdict": "wrong", "corrected_answer": "y"})
    for c in (a, b):
        for path in ("/dashboard", "/api/dashboard", "/people", "/api/people", "/api/capture/progress", "/api/export/reviews.jsonl", "/api/export/comments.jsonl", "/api/export/questions.jsonl", "/api/reviews", "/api/reviews/export.jsonl"):
            assert c.get(path).status_code == 403, path
    assert b.get(f"/api/answer/{aid}").status_code == 404
    assert adm.get("/dashboard").status_code == 200
    d = adm.get("/api/dashboard").json()
    assert d["answers"][0]["question"] == "secret question" and d["answers"][0]["reviews"][0]["verdict"] == "wrong" and d["answers"][0]["sources"][0]["date"] == "2020-01-01"
