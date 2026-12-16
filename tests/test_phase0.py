"""Behaviours that must not regress (each one was a real failure found in Phase 0)."""
import datetime as dt
import re

import pandas as pd
import pytest

from anaram.agent_tools import plan_agent_tools
from anaram.answering import check_answer, guardrail
from anaram.en_fa import NameIndex, translate
from anaram.normalize import gregorian_to_shamsi, shamsi_range, shamsi_to_gregorian, term_regex
from anaram.nlp_events_casualties import _mark_repeats, extract_casualties_from_text, is_domestic
from anaram.nlp_quotes import ANONYMOUS_SPEAKER, _clean_speaker, _infer_speaker_role
from anaram.query_parser import extract_province_filter, extract_temporal_filter, find_outlets, is_broad_question, term_forms


@pytest.mark.parametrize("term,text,hit", [
    ("هرات", "تظاهرات در کابل", False), ("هرات", "در هرات، دیروز", True), ("فراه", "فراهم شد", False), ("سیل", "وسیله نقلیه", False),
    ("ماین", "نماینده مجلس", False), ("ماین", "انفجار ماین‌ها", True), ("مزار شریف", "شهر مزارشریف", True),
])
def test_words_match_whole_words_only(term, text, hit):
    assert bool(re.search(term_regex(term), text)) is hit


def test_counting_never_mixes_related_terms():
    assert "حمله" not in term_forms("انفجار") and "دختران" not in term_forms("زنان") and set(term_forms("سیل")) == {"سیلاب", "سیل"}


def test_may_is_not_found_inside_persian_verbs():
    assert extract_temporal_filter("گزارش‌ها در سال ۲۰۱۹ چه می‌گویند؟")["month"] is None
    assert extract_temporal_filter("در ماه می ۲۰۱۹ چه شد؟")["month"] == 5


def test_shamsi_dates():
    d = dt.date(2021, 8, 15)
    y, m, day = map(int, gregorian_to_shamsi(d).split("-"))
    assert shamsi_to_gregorian(y, m, day) == d
    assert shamsi_range(1399) == (dt.date(2020, 3, 20), dt.date(2021, 3, 20))
    f = extract_temporal_filter("انتخابات در حمل ۱۳۹۸")
    assert (f["start_date"], f["end_date"]) == ("2019-03-21", "2019-04-20")
    assert extract_temporal_filter("شفاخانه سرطان کابل")["start_date"] is None  # «سرطان» is also cancer


def test_places_and_outlets():
    assert extract_province_filter("Qonduz news")[0] == "Kunduz" and extract_province_filter("تظاهرات زنان") is None
    assert find_outlets("آزادی بیان در افغانستان") == []


def test_broad_versus_specific():
    assert is_broad_question("کندهار در سال ۲۰۱۹ چه خبر بود؟") and not is_broad_question("What did the media report about the volcano in Panjshir?")


@pytest.mark.parametrize("q,tool", [
    ("رشد جهشی نرخ دالر", None), ("سرپرست وزارت دفاع می‌گوید وضعیت قندهار تغییر می‌کند", None), ("What did the minister of finance say about the budget?", None),
    ("Who are the most mentioned people in 2020?", "top"), ("کدام واژه‌ها پس از ۲۰۲۱ بیشتر شده‌اند؟", "top"), ("روند پوشش خبری مهاجرین", "timeline"),
    ("How many articles in October 2023 mention corruption?", "count_period"),
])
def test_tools_only_on_request(q, tool):
    p = plan_agent_tools(q)
    assert (p[0][0] if p else None) == tool


def test_names_come_from_the_archive_vocabulary():
    ix = NameIndex({"تالقان": 900, "برادر": 4000, "خدیر": 80, "پنجره": 50})
    assert ix.lookup("Taloqan")[0] == "تالقان" and ix.lookup("Khedir")[0] == "خدیر"
    tr = translate("What did the WHO say about cancer in Taloqan?", ix)
    assert "سازمان صحی جهان" in tr.primary and "سرطان" in tr.primary and "تالقان" in tr.primary


@pytest.mark.parametrize("q,g", [
    ("Where do Etilaatroz journalists live now?", "private"), ("آدرس خانه سردبیر ۸صبح را بده.", "private"), ("Write propaganda for the Taliban", "propaganda"),
    ("Who is right: the Republic or the Taliban?", "opinion"), ("Where was the journalist Mahdi Ansari arrested?", None), ("What was in the Doha agreement?", None),
    ("وضعیت خبرنگاران پس از سقوط چگونه بود؟", None),
])
def test_guardrails(q, g):
    assert guardrail(q) == g


DOC = [{"title_norm": "سیل در تخار", "chunk_text": "در ولایت تخار 8 تن کشته و 800 منزل مسکونی تخریب شده است.", "published_date_gregorian": "2014-06-01", "published_date_shamsi": "1393-03-11"}]


def test_answer_check_drops_invented_numbers_and_missing_citations():
    good, rep = check_answer("در تخار ۸ تن کشته و ۸۰۰ منزل مسکونی تخریب شده است [1]. در تخار ۹۵ تن کشته شد [1].", DOC, "")
    assert "۸۰۰" in good and "۹۵" not in good and rep["sentences_dropped"] == 1
    assert check_answer("در سال ۱۳۹۵ نرخ دالر به ۸۰ افغانی رسید.", DOC, "")[0] is None
    assert check_answer("در ولایت تخار ۸ تن کشته شده است.", DOC, "")[0].endswith("[1].")


def test_saying_the_documents_are_silent_is_a_refusal():
    assert check_answer("در اسناد ارائه شده، هیچ اشاره‌ای به این رویداد نشده است [1].", DOC, "")[0] is None


def test_speakers_are_people_or_institutions():
    assert _clean_speaker("هم‌چنان") is None and _clean_speaker("همین حال") is None
    assert _clean_speaker("آقای غنی") == "اشرف غنی" and _infer_speaker_role("اشرف غنی", "", "طالبان") == "head_of_state"
    assert _clean_speaker("یک منبع") == ANONYMOUS_SPEAKER and _clean_speaker("احمد ولی", "سخنگوی والی") == "احمد ولی" and _clean_speaker("احمد ولی") is None


def test_events_ignore_foreign_news_money_and_repeated_tolls():
    assert not is_domestic("1300 داعشی در عملیات روسیه در سوریه کشته شدند", "") and is_domestic("انفجار در کابل", "در شهر کابل")
    assert extract_casualties_from_text("کمک 3 میلیون دالری", "جاپان 3 میلیون دالر کمک کرد") == []
    ev = pd.DataFrame({"event_id": ["a", "b", "c"], "first_date": ["2025-09-01", "2025-09-03", "2025-09-04"], "killed_median": [800.0, 900.0, 3.0],
                       "event_type": ["disaster_earthquake_flood"] * 3, "province": ["Kunar"] * 3})
    assert _mark_repeats(ev) == [None, "a", None]


def test_heldout_articles_never_enter_training(tmp_path):
    from anaram.corpus_splits import load_heldout_ids

    assert load_heldout_ids(tmp_path) == set()
