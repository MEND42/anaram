from __future__ import annotations

import datetime as dt

from anaram.config import load_outlets
from anaram.finetune_prep import make_dialect_dpo_pair
from anaram.graph import check_afghan_dari_dialect, detect_query_intent
from anaram.normalize import (
    gregorian_to_shamsi,
    is_clean_dari,
    normalize_dari,
    pashto_char_ratio,
    persian_script_ratio,
)
from anaram.rag import chunk_dari_article


def test_normalize_dari_script_and_digits():
    raw = "كابل در سال ۱۳۹۶ شاهد تحولات زيادي بود\u200c\u200c."
    norm = normalize_dari(raw)
    assert "کابل" in norm
    assert "زیادی" in norm
    assert "1396" in norm
    assert "\u200c\u200c" not in norm


def test_pashto_filter_rejects_pashto_and_accepts_dari():
    dari = (
        "ولایت بامیان یکی از ولایت‌های مرکزی و تاریخی افغانستان است که در بخش گردشگری، زراعت و "
        "فرهنگ جایگاه ویژه دارد. باشندگان این ولایت همواره بر حفظ میراث‌های فرهنگی و توسعه معارف تاکید می‌کنند "
        "و خواهان توجه بیشتر نهادهای ملی و بین‌المللی به زیرساخت‌ها و سرک‌های این منطقه هستند."
    )
    pashto = (
        "د افغانستان په پلازمېنه کابل کې نن سهار د ښوونې او روزنې په برخه کې یوه لویه غونډه وشوه. "
        "په دې غونډه کې ګډونوالو د نجونو او هلکانو د زده کړو پر ارزښت ټینګار وکړ او ویې ویل چې "
        "ټول باید د هېواد د پرمختګ لپاره په ګډه کار وکړي ترڅو سوله او ثبات ټینګ شي."
    )
    assert is_clean_dari(dari, min_words=25) is True
    assert pashto_char_ratio(pashto) > 0.03
    assert is_clean_dari(pashto, min_words=25) is False
    assert persian_script_ratio("Hello world this is English only") == 0.0


def test_gregorian_to_shamsi_conversion():
    # 2017-05-31 == 1396-03-10 (10 Jawza 1396)
    assert gregorian_to_shamsi(dt.date(2017, 5, 31)) == "1396-03-10"
    # 2021-08-15 == 1400-05-24 (24 Asad 1400)
    assert gregorian_to_shamsi(dt.date(2021, 8, 15)) == "1400-05-24"


def test_outlets_config_loads_all_seven_outlets():
    outlets = load_outlets()
    expected = {
        "etilaatroz",
        "hashte_subh",
        "tolonews_dari",
        "pajhwok_dari",
        "bbc_dari",
        "azadi_radio",
        "afghanistan_intl",
    }
    assert expected.issubset(set(outlets.keys()))
    assert outlets["etilaatroz"].matches_article_url("https://www.etilaatroz.com/52341/kabul-news/")
    assert not outlets["etilaatroz"].matches_article_url("https://www.etilaatroz.com/category/news/")
    assert outlets["tolonews_dari"].matches_article_url("https://tolonews.com/fa/afghanistan/kabul-report")
    assert not outlets["tolonews_dari"].matches_article_url("https://tolonews.com/afghanistan/english-report")
    assert outlets["afghanistan_intl"].matches_article_url("https://www.afintl.com/202305121234")


def test_dialect_critic_flags_iranian_persian_drift():
    # corpus-confirmed Iranian markers (see data/analysis/lexicon_evidence): calendar month, استان, بیمارستان
    iranian_text = "دانشجویان این دانشگاه در ماه فروردین در استان کابل به بیمارستان رفتند."
    warnings = check_afghan_dari_dialect(iranian_text)
    assert len(warnings) >= 3
    # words Afghan newspapers themselves use constantly are not flagged
    assert not any("دانشگاه" in w or "دانشجو" in w for w in warnings)

    afghan_text = "محصلان این پوهنتون در ماه حمل به سرک آمدند."
    assert check_afghan_dari_dialect(afghan_text) == []


def test_chunk_dari_article_overlap():
    body = " ".join([f"کلمه{i}" for i in range(420)])
    chunks = chunk_dari_article("عنوان نمونه", body, max_words=180, overlap_words=35)
    assert len(chunks) >= 3
    assert chunks[0].startswith("عنوان نمونه\n")


def test_make_dialect_dpo_pair():
    chosen, rejected, n = make_dialect_dpo_pair(
        "خبر",
        "محصلان پوهنتون کابل در ولایت کابل در ماه حمل گردهمایی برگزار کردند.",
    )
    assert n == 2  # «ولایت» and «حمل»; «پوهنتون» is no longer taught as the only correct form
    assert "پوهنتون" in chosen and "پوهنتون" in rejected
    assert "حمل" in chosen and "فروردین" in rejected


def test_langgraph_intent_router():
    assert detect_query_intent("What are the top 5 topics across all articles?") == "topics_analytics"
    assert detect_query_intent("پنج موضوع برتر رسانه‌های افغانستان کدام‌ها هستند؟") == "topics_analytics"
    assert detect_query_intent("کدام ولایت‌های افغانستان بیشتر گزارش شده‌اند؟") == "provinces_analytics"
    assert detect_query_intent("Show trend chart for انفجار over time") == "keyword_trend"
    assert detect_query_intent("وضعیت بانک مرکزی و بانکنوت‌های افغانی چگونه بوده است؟") == "hybrid_rag"

