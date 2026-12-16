"""English questions get English answers; numbers, months, names and sources must match the checked Persian text."""
import re

import pytest

from anaram import english
from anaram.agent_tools import plan_agent_tools
from anaram.answering import GUARD_PRIVATE_FA
from anaram.english import line_problem, question_language, to_english, with_gregorian


@pytest.mark.parametrize("question,lang", [
    ("What happened in Herat?", "en"), ("در هرات چه رخ داد؟", "fa"), ("Who is mentioned with طالبان and how has that changed since 2021?", "en"),
    ("BBC و اطلاعات روز درباره خشکسالی چه نوشته‌اند؟", "fa"), ("مقایسه BBC Persian و VOA", "fa"), ("Timeline of coverage of «مواد مخدر»", "en"), ("گزارش UNAMA درباره تلفات ملکی", "fa"), ("drought Herat", "en"),
])
def test_language_of_the_question(question, lang):
    assert question_language(question) == lang


@pytest.mark.parametrize("fa,en", [
    ("در حمله ۱۱ نفر کشته شدند [1].", "The attack killed 11 people [1]."),
    ("هفت غیرنظامی کشته شدند [1].", "Seven civilians were killed [1]."),
    ("۱۲ هزار و ۵۰۰ خانواده بی‌جا شدند [2].", "12,500 families were displaced [2]."),
    ("۱.۴ میلیون نفر در خطر هستند [1].", "1.4 million people are at risk [1]."),
    ("در ۲ نومبر ۲۰۱۷ نشر شد [1].", "It was published on 2 November 2017 [1]."),
    ("یک‌هزار و ۶۷۷ غیرنظامی کشته شدند [1].", "1,677 civilians were killed [1]."),
    ("۲۵ درصد مردم می‌گویند نه [1].", "25 percent of the people say no [1]."),
])
def test_good_translations_pass(fa, en):
    assert line_problem(with_gregorian(fa), en) is None


@pytest.mark.parametrize("fa,en", [
    ("در حمله ۱۱ نفر کشته شدند [1].", "The attack killed 12 people [1]."),
    ("در حمله ۱۱ نفر کشته شدند [1].", "The attack killed people [1]."),
    ("در حمله ۱۱ نفر کشته شدند [1].", "The attack killed 11 people [2]."),
    ("۱.۴ میلیون نفر در خطر هستند [1].", "1.4 billion people are at risk [1]."),
    ("در ۲ نومبر ۲۰۱۷ نشر شد [1].", "It was published on 2 October 2017 [1]."),
    ("سازمان حفاظت از کودکان گزارش داد [1].", "UNICEF reported this [1]."),
    ("حمله در هرات رخ داد [1].", "The attack took place in Helmand [1]."),
    ("والی هرات استعفا کرد [1].", "The والی of Herat resigned [1]."),
])
def test_wrong_translations_are_caught(fa, en):
    assert line_problem(with_gregorian(fa), en)


def test_solar_dates_get_the_gregorian_date():
    assert with_gregorian("۲۴ اسد ۱۴۰۰") == "15 اگست 2021"
    assert "2021" in with_gregorian("در اسد ۱۴۰۰") and "2021-2022" in with_gregorian("در سال ۱۴۰۰ رخ داد")


def test_wrong_number_is_never_shown():
    calls = []

    def llm(system, user, **kw):
        calls.append(user)
        return "0| The attack killed 99 people [1]."
    text, rep = to_english("در حمله ۱۱ نفر کشته شدند [1].", "q", llm)
    assert "99" not in text and "۱۱" in text and rep["kept_persian"] == 1 and len(calls) == 2


def test_rejected_line_is_asked_again_with_the_reason():
    def llm(system, user, **kw):
        return "0| The attack killed 11 people [1]." if "rejected" in user else "0| The attack killed 12 people [1]."
    assert to_english("در حمله ۱۱ نفر کشته شدند [1].", "q", llm)[0] == "The attack killed 11 people [1]."


def test_fixed_sentences_need_no_model():
    text, rep = to_english(GUARD_PRIVATE_FA, "q", lambda *a, **k: pytest.fail("no model call needed"))
    assert not re.search(r"[؀-ۿ]", text) and rep["lines"] == 0


@pytest.mark.parametrize("question", ["How many articles mention Herat in 2021?", "در سال ۲۰۲۱ چند خبر به هرات اشاره کرده است؟", "چند خبر در ۲۰۲۱ درباره هرات نشر شده است؟"])
def test_a_place_can_be_counted(question):
    (tool, args), = plan_agent_tools(question)
    assert tool == "count_period" and args["term"] == "هرات" and args["province"] is None


def test_place_stays_a_filter_when_something_else_is_counted():
    (tool, args), = plan_agent_tools("How many explosions in Herat in 2021?")
    assert tool == "count_period" and args["term"] != "هرات" and args["province"] == "Herat"
