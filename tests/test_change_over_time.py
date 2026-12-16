"""The question of a first outside reader: "How has X developed over the past five years?" was answered from two articles of 2015 and 2016."""
import datetime as dt

import pytest

from anaram.answering import anchor_time
from anaram.en_fa import translate
from anaram.english import line_problem, with_gregorian
from anaram.graph import change_periods
from anaram.query_parser import asks_about_change, extract_temporal_filter, topic_of_change

TODAY = dt.date.today()
DONOR = "How has access to information and freedom of expression developed in Afghanistan over the past five years?"


@pytest.mark.parametrize("question, years", [
    (DONOR, 5), ("دسترسی به اطلاعات در پنج سال گذشته چگونه تغییر کرده است؟", 5), ("What happened in the last 3 years?", 3), ("در ۳ سال اخیر چه شد؟", 3),
    ("over the last decade", 10), ("در یک دهه گذشته", 10), ("in recent years", 3),
])
def test_periods_in_years(question, years):
    t = extract_temporal_filter(question)
    assert t["start_date"][:4] == str(TODAY.year - years) and t["end_date"] == TODAY.isoformat()


def test_last_year_is_still_the_calendar_year():
    for q in ("What happened last year?", "در سال گذشته چه رخ داد؟"):
        assert extract_temporal_filter(q)["start_date"] == f"{TODAY.year - 1}-01-01"


def test_fall_of_the_republic_and_now():
    for q in ("وضعیت رسانه‌ها پس از سقوط جمهوریت", "media since the fall of the republic", "women under Taliban rule"):
        assert extract_temporal_filter(q)["start_date"] == "2021-08-15"
    assert extract_temporal_filter("Where do people currently have freedom of expression?")["now"]


def test_change_questions():
    assert asks_about_change(DONOR) and asks_about_change("آزادی رسانه‌ها چگونه تغییر کرد؟") and asks_about_change("How did poppy cultivation change over the last decade?")
    assert not asks_about_change("How does climate change affect farmers?") and not asks_about_change("تغییرات اقلیمی چه تاثیری بر زراعت دارد؟")
    assert not asks_about_change("Who was the governor of Herat in 2019?")


def test_topic_without_the_question():
    assert topic_of_change(DONOR) == "access to information and freedom of expression in Afghanistan"
    assert topic_of_change("How did poppy cultivation change over the last decade?") == "poppy cultivation"
    assert topic_of_change("آزادی رسانه‌ها پس از سقوط جمهوریت چگونه تغییر کرد؟") == "آزادی رسانه‌ها"


def test_every_part_of_the_period_is_searched():
    parts = change_periods({"start_date": "2019-01-01", "end_date": "2024-12-31"})
    assert parts[0][0] == "2019-01-01" and parts[-1][1] == "2024-12-31" and "2021-08-15" in [a for a, _ in parts]
    assert all(a <= b for a, b in parts) and all(b < a2 for (_, b), (a2, _) in zip(parts, parts[1:]))
    assert change_periods({"start_date": "2024-01-01", "end_date": "2024-12-31"}) == []


def test_old_articles_do_not_speak_about_today():
    s = "در طول چهارده سال گذشته آزادی بیان گسترش یافته است [1]."
    assert anchor_time(s, ["2015-05-04"]).startswith("به گزارش سال ۲۰۱۵")
    assert anchor_time(s, [TODAY.isoformat()]) == s
    assert anchor_time("خبرنگاران بازداشت شدند [1].", ["2015-05-04"]) == "خبرنگاران بازداشت شدند [1]."


class Names:
    def lookup(self, w):
        return ["عکس"]


def test_ordinary_words_are_not_read_as_names():
    t = translate(DONOR, Names())
    assert "آزادی بیان" in t.primary and "دسترسی به اطلاعات" in t.primary and "عکس" not in t.text


def test_english_people_not_tons_and_names():
    assert "people" in line_problem("کاهش تجارت میلیون‌ها تن را متاثر کرده است [1].", "The fall in trade has affected millions of tons [1].")
    assert line_problem("کشور ۵۰۰ تن گندم وارد کرد [1].", "The country imported 500 tons of wheat [1].") is None
    assert line_problem("عبدالغنی برادر در مراسم بود [1].", "Abdul Ghani Baradar was at the ceremony [1].") is None
    assert line_problem("رییس‌جمهور غنی در مراسم بود [1].", "President Ashraf Ghani was at the ceremony [1].") is None
    assert "Ashraf Ghani" in line_problem("رییس‌جمهور در مراسم بود [1].", "President Ashraf Ghani was at the ceremony [1].")
    assert with_gregorian("۲۶ اسد ۱۴۰۰ (۱۷ اگست ۲۰۲۱)").count("2021") == 1
