"""Questions about a day must be understood however the day is written, and must never be widened to other days."""
import pytest

from anaram.graph import _fa_day
from anaram.query_parser import extract_temporal_filter, is_broad_question

DAY = "2017-11-02"


@pytest.mark.parametrize("q", [
    "در تاریخ ۲ نوامبر ۲۰۱۷ چه اتفاق مهمی در افغانستان رخ داد؟",
    "چه اتفاقی در تاریخ ۲ نوامبر ۲۰۱۷ در افغانستان رخ داد؟",
    "what was the most important news on 2.11.2017",
    "what was the most important news on 2/11/2017",
    "۲-۱۱-۲۰۱۷ چه خبر بود",
    "top headlines 2017-11-02",
    "What happened on November 2nd, 2017?",
    "What were the biggest stories on the 2nd of November 2017?",
    "۱۱/۸/۱۳۹۶ چه واقعه‌ای رخ داده بود؟",
    "اخبار مهم ۱۱ عقرب ۱۳۹۶",
    "در دوم نوامبر ۲۰۱۷ چه شد؟",
    "در روز ۲ نوامبر سال ۲۰۱۷ چی گپ بود؟",
    "در ۲ نوامبر ۲۰۱۷ در کابل چه رویدادی رخ داد؟",
])
def test_the_news_of_a_day(q):
    t = extract_temporal_filter(q)
    assert (t["start_date"], t["end_date"], bool(t.get("day"))) == (DAY, DAY, True)
    assert is_broad_question(q)


@pytest.mark.parametrize("q", [
    "در ۲ نوامبر ۲۰۱۷ طالبان چه گفتند؟",
    "What did Ghani say on 2 November 2017?",
    "در ۲ نوامبر ۲۰۱۷ چند نفر در کابل کشته شد؟",
    "چه اتفاقی برای خبرنگاران در ۲۰۱۷ افتاد؟",
    "حادثه ترافیکی سالنگ چه وقت رخ داد؟",
])
def test_a_question_with_a_topic_keeps_its_topic(q):
    assert not is_broad_question(q)


def test_numeric_order_and_versions():
    assert extract_temporal_filter("news on 11/23/2017")["start_date"] == "2017-11-23"
    assert not extract_temporal_filter("نسخه ۲.۱۱ چیست").get("start_date")


def test_day_is_written_the_afghan_way():
    assert _fa_day(DAY) == "۲ نومبر ۲۰۱۷"
    assert _fa_day(DAY, shamsi=True) == "۱۱ عقرب ۱۳۹۶"
