"""Every invited person has every tool, without an account, and sees only their own lists."""
import pytest
from test_capture import login

from anaram.auth import register_user
from anaram.web import create_app

LISTS = "/api/custom/dictionaries"


@pytest.fixture
def site(monkeypatch, tmp_path):
    monkeypatch.setenv("ANARAM_ENFORCE_PLANS", "false")
    monkeypatch.setenv("ANARAM_PRIVATE", "true")
    return create_app(data_dir=tmp_path), tmp_path


def test_full_access_and_private_lists(site):
    app, data = site
    a, b = login(app, data, "A"), login(app, data, "B")
    me = a.get("/api/auth/me").json()
    assert me["is_pro"] and me["daily_ask_limit"] is None and not me["authenticated"]
    saved = a.post("/api/custom/queries", json={"name": "my search", "filters": {"q": "x"}})
    assert saved.status_code == 200
    assert len(a.get("/api/custom/queries").json()["queries"]) == 1 and b.get("/api/custom/queries").json()["queries"] == []
    for url in (LISTS, "/api/alerts"):
        assert a.get(url).status_code == 200


def test_no_keys_without_an_account_and_no_borrowed_address(site):
    app, data = site
    a = login(app, data, "A")
    assert a.get("/api/auth/keys").status_code == 401
    assert a.post("/api/auth/register", json={"email": "invite-2@anaram.invalid", "password": "abcdef1"}).status_code == 400
    with pytest.raises(ValueError):
        register_user("INVITE-3@anaram.invalid", "abcdef1", data_dir=data)
