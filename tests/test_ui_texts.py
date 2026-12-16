"""Guards for people or tools who edit the wording of the site."""
import re
from pathlib import Path

from anaram import capture

STATIC = Path(capture.__file__).parent / "static"


def test_persian_and_english_texts_match():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    a, b = re.search(r"\n\s+en: \{", page).end(), re.search(r"\n\s+fa: \{", page).end()
    keys = lambda s: re.findall(r"^\s+([a-z_0-9]+):", s, re.M)
    en, fa = keys(page[a:b].rsplit("fa:", 1)[0]), keys(page[b: page.index("\n      }", b)])
    assert set(en) == set(fa) and len(fa) == len(set(fa)) and len(fa) > 100
    used = set(re.findall(r'data-i18n(?:-[a-z-]+)?="([a-z_0-9]+)"', page))
    assert used <= set(fa), f"no text for {used - set(fa)}"


def test_codes_behind_the_texts_are_unchanged():
    assert list(capture.VERDICTS) == ["accurate", "partly", "wrong"]
    assert set(capture.ERROR_TYPES) == {"invented", "missing", "irrelevant_source", "wrong_detail", "not_important", "language", "unsafe", "other"}
    assert set(capture.KINDS) == {"support", "relevant", "event_pair", "quote_speaker"}
    assert set(capture.BETTER) == {"anaram", "other", "same", "neither"}


def test_home_page_asks_for_help_and_shows_no_plans():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    home = page[page.index('id="ws-home"'): page.index('id="explore-subnav"')]
    order = [home.index(x) for x in ("landing-hero", 'class="archive-strip"', 'id="short-tasks"', 'id="tour"', 'id="support-us"', 'id="about-us"')]
    assert order == sorted(order)
    assert "landing-method" not in home and "landing-workflow" not in home
    assert set(re.findall(r"/review\?kind=(\w+)", home)) == set(capture.KINDS)
    assert "mailto:info@gandomai.com" in home
    assert "Community Archive" not in page and "Newsroom Pro" not in page


def test_public_page_has_no_place_for_other_peoples_questions():
    page, js = (STATIC / "index.html").read_text(encoding="utf-8"), (STATIC / "tester.js").read_text(encoding="utf-8")
    for x in ("/api/export/reviews", "/api/capture/progress", "/api/dashboard", "expert-reviews-summary"):
        assert x not in page and x not in js, x
