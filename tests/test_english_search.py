"""English words in the archive search are searched by their Persian forms."""
from anaram.analytics import keyword_groups
from anaram.query_parser import english_search_terms


def test_english_words_become_persian_groups():
    assert any("آموزش دختران" in forms for _, forms in english_search_terms("girls education"))
    assert ["طالبان"] in keyword_groups("taliban")
    groups = keyword_groups("earthquake in Herat")
    assert len(groups) == 2 and ["هرات"] in groups and any("زلزله" in g for g in groups)
    assert keyword_groups("Afghanistan") == [["افغانستان"]]


def test_persian_and_unknown_words_stay_as_they_are():
    assert english_search_terms("آموزش") == [] and "آموزش" in keyword_groups("آموزش")[0]
    assert keyword_groups("blockchain") == [["blockchain"]]
