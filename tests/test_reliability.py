"""Offline regressions from the December audit. No live model or tester databases."""
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from pydantic import ValidationError

from anaram import graph
from anaram.agent_tools import plan_agent_tools, _run_top_tool
from anaram.alerts import evaluate_alert_rule
from anaram.answering import anchor_time, check_answer
from anaram.custom_analysis import compare_custom_cohorts, evaluate_custom_dictionary
from anaram.english import _glossary, line_problem, name_problem
from anaram.rag import HybridDariRetriever, RetrievedChunk, build_rag_index
from anaram.web import AskRequest
from test_analytics_and_rag import _seed_synthetic_corpus, _DeterministicHashEmbedder


@pytest.mark.parametrize("fa,en", [
    ("مزار شریف", "Mazar-e-Sharif"), ("جلال‌آباد", "Jalalabad"), ("لشکرگاه", "Lashkargah"),
    ("فیروزکوه", "Firozkoh"), ("تالقان", "Taloqan"), ("میمنه", "Maymana"),
    ("کابل", "Kabul"), ("هرات", "Herat"), ("کندهار", "Kandahar"), ("غزنی", "Ghazni"),
    ("کندز", "Kunduz"), ("فیض‌آباد", "Faizabad"), ("پلخمری", "Pul-e-Khumri"),
    ("بامیان", "Bamyan"), ("فراه", "Farah"), ("گردیز", "Gardez"), ("خوست", "Khost"),
    ("چاریکار", "Charikar"), ("پل علم", "Pul-e-Alam"), ("بازارک", "Bazarak"),
    ("نیلی", "Nili"), ("شبرغان", "Sheberghan"), ("شرنه", "Sharana"),
    ("میدان شهر", "Maidan Shahr"), ("اسدآباد", "Asadabad"), ("مهترلام", "Mehtarlam"),
    ("قلعه‌نو", "Qala-e-Naw"), ("زرنج", "Zaranj"), ("ترینکوت", "Tarin Kot"),
    ("قلات", "Qalat"), ("ایبک", "Aybak"), ("سرپل", "Sar-e Pol"),
    ("محمود راقی", "Mahmud-e-Raqi"), ("پارون", "Parun"), ("قندهار", "Kandahar"),
])
def test_city(fa, en):
    assert name_problem(fa, en) is None
    assert en in _glossary(fa, "")


@pytest.mark.parametrize("fa,good,bad", [
    ("۲۵ تن داروی ضد سرطانی کمک شد [1].", "25 tonnes of cancer medicine were donated [1].",
     "25 people received cancer medicine [1]."),
    ("میلیون‌ها تن به کمک ضرورت دارند.", "Millions of people need help.", "Millions of tons need help."),
    ("منابع محلی گفتند باران بارید.", "Local sources reported rain.", "It rained yesterday."),
    ("در شهر مزار شریف", "in Mazar-e-Sharif", "in the city of Balkh"),
    ("منیراحمد", "Munir Ahmad", "Munira Ahmad"),
    ("در ۹ سنبله", "on 9 Sonbola", "on 9 Sanbali"),
    ("مکتب باز نشد.", "The school did not open.", "The school opened."),
])
def test_translation(fa, good, bad):
    assert line_problem(fa, good) is None
    assert line_problem(fa, bad)


@pytest.mark.parametrize("claim,sources", [
    ("در کابل ۵ مکتب افتتاح شد [1][9].", ["در کابل ۵ مکتب افتتاح شد."]),
    ("در کابل ۵۰ مکتب افتتاح شد [1].", ["در کابل ۵ مکتب افتتاح شد."]),
    ("در کابل ۵ مکتب افتتاح شد [1][2].", ["در کابل مکتب افتتاح شد.", "در هرات ۵ مکتب افتتاح شد."]),
    ("وزارت معارف اعلام کرد که مکاتب دختران باز شد [1].", ["وزارت معارف اعلام کرد که مکاتب دختران باز نشد."]),
    ("احمد علی را کشت [1].", ["علی احمد را کشت."]),
    ("جبهه یک عضو خود را کشته است [1].", ["جبهه یک عضو این گروه را کشته است."]),
])
def test_wrong_evidence(claim, sources):
    answer, rep = check_answer(claim, [{"chunk_text": t} for t in sources], "آیا ۵۰ مکتب افتتاح شد؟")
    assert answer is None and not rep["grounded"]


def test_anchor():
    assert "2026-03-02" in anchor_time("در ۲۴ ساعت گذشته", ["2026-03-02"])


def test_refusal(monkeypatch):
    monkeypatch.setenv("ANARAM_BASE_URL", "http://localhost")
    with patch.object(graph.httpx, "Client") as client:
        client.return_value.__enter__.return_value.post.return_value.json.return_value = {
            "choices": [{"message": {"content": "PRIVATE"}}]}
        assert graph._call_openai_compatible_llm("a", "b") == "PRIVATE"
    with pytest.raises(ValidationError):
        AskRequest(question="x", mode="verify")


def test_entity_scope(tmp_path):
    root = _seed_synthetic_corpus(tmp_path)
    (root / "nlp").mkdir(exist_ok=True)
    pd.DataFrame([
        {"article_id": "etilaatroz_001", "entity": name, "entity_type": kind}
        for name, kind in [("کابل", "LOC"), ("اشرف غنی", "PERSON"), ("اشرف غنی", "PERSON"), ("صحت عامه", "PERSON"), ("ناتو", "ORG")]
    ]).to_parquet(root / "nlp/entity_mentions.parquet")
    for q in ["Who are the most mentioned people in 2020?", "Who were the most mentioned organizations?",
              "Who is mentioned with the senator?", "Who is mentioned with voice?"]:
        assert plan_agent_tools(q)[0][1]["entity"] is None
    assert plan_agent_tools("Who is mentioned with WHO?")[0][1]["entity"] == "سازمان جهانی صحت"
    args = plan_agent_tools("Who are the most mentioned people in 2020?")[0][1]
    assert args["start_year"] == args["end_year"] == 2020 and args["entity_type"] == "PERSON"
    assert not _run_top_tool(args, root)["charts"]
    args.update(start_year=2018, end_year=2018)
    chart = _run_top_tool(args, root)["charts"][0]
    assert chart["labels"] == ["اشرف غنی"] and chart["datasets"][0]["data"] == [1]
    assert not _run_top_tool(dict(args, outlet="hashte_subh"), root)["charts"]


def test_unlabeled_and_dates(tmp_path):
    root = _seed_synthetic_corpus(tmp_path)
    a = {"start_date": "2018-05-01", "end_date": "2018-05-01"}
    result = compare_custom_cohorts(a, {"end_date": "2018-04-30"}, root)
    first = result["cohort_a"]
    assert first["articles"] == first["framing_unlabeled"] == first["tone_unlabeled"] == 1
    assert first["tone_pct"]["neutral_wire"] is None
    assert result["cohort_b"]["articles"] == 0
    d = evaluate_custom_dictionary("education", ["پوهنتون"], 2018, 2019, data_dir=root)
    assert d["era_rate_shift_pct"] is None
    alert = evaluate_alert_rule({"keyword": "دانشگاه"}, root, False)
    assert set(alert["terms"]) == {"دانشگاه", "پوهنتون"}
    assert not alert["spiked"] and alert["spike_ratio"] is None


def test_stale_fallback(tmp_path, monkeypatch):
    root = _seed_synthetic_corpus(tmp_path)
    encoder = _DeterministicHashEmbedder(dim=64)
    build_rag_index(data_dir=root, model_name=encoder.model_name, embedder=encoder)
    with patch("anaram.rag.faiss.read_index", return_value=Mock(ntotal=1)):
        retriever = HybridDariRetriever(root, embedder=encoder)
    monkeypatch.setattr(encoder, "embed_query", lambda *a: pytest.fail("stale index used"))
    hits = retriever.search("بامیان")
    assert hits and hits[0].dense_backend == "lexical_only_stale_minilm"


def test_second_search_and_unavailable(tmp_path, monkeypatch):
    root = _seed_synthetic_corpus(tmp_path)
    def hit(year):
        return RetrievedChunk(str(year), str(year), "etilaatroz", year, f"{year}-08-01", "", "گزارش",
                              "در سال 2023 در هرات 342 کودک ثبت شدند.", "", 1, 1, 1, 3)
    retriever = Mock()
    retriever.search.side_effect = [[hit(2023)], [hit(2025)]]
    model = Mock(side_effect=["NOT_IN_SOURCES", "در سال 2023 در هرات 342 کودک ثبت شدند [1]."])
    monkeypatch.setattr(graph, "_call_openai_compatible_llm", model)
    app = graph.build_anaram_graph(data_dir=root, retriever=retriever)
    state = {"question": "چه تعداد کودک در هرات در سال 2023 ثبت شدند؟", "lang": "fa",
             "province_filter": "Herat", "outlet_filter": "etilaatroz", "trace": []}
    answer = app.invoke(state)
    assert "342" in answer["answer"] and answer["citations"][0]["article_id"] == "2025"
    assert all(c.kwargs["province_fa"] == "هرات" and c.kwargs["outlet"] == "etilaatroz"
               for c in retriever.search.call_args_list)
    retriever.search.side_effect = None
    retriever.search.return_value = [hit(2023)]
    model.side_effect = None
    for signal in [None, "PRIVATE", "NOT_IN_SOURCES"]:
        model.return_value = signal
        retriever.search.reset_mock()
        out = app.invoke(dict(state, year_filter=2023))
        assert out["abstained"] and "342" not in out["answer"]
        assert retriever.search.call_count == 1
        assert retriever.search.call_args.kwargs["end_date"] == "2023-12-31"


def test_previous_gregorian_year():
    source = [{"published_date_gregorian": "2018-03-24",
               "chunk_text": "در سال گذشته‌ی میلادی حدود 47406 رویداد توبرکلوز ثبت شد. در سال 2016 تعداد 43046 رویداد توبرکلوز ثبت شد."}]
    question = "How many tuberculosis cases were registered in Afghanistan in 2017?"
    assert check_answer("در سال 2017 حدود 47406 رویداد توبرکلوز ثبت شد [1].", source, question)[0]
    assert not check_answer("در سال 2016 تعداد 43046 رویداد توبرکلوز ثبت شد [1].", source, question)[0]


def test_unsupported_filter_never_shows_global_chart(tmp_path):
    app = graph.build_anaram_graph(data_dir=tmp_path, retriever=Mock())
    result = app.invoke({"question": "Top topics in the archive", "trace": [], "province_filter": "Herat"})
    assert result["abstained"] and result["abstain_reason"] == "unsupported_filters"
    assert not result["charts"] and "filters" in result["answer"]


def test_repeated_citations_and_mixed_units():
    assert line_problem("خبر اول [1]. خبر دوم [1].", "First news [1].")
    assert line_problem("میلیون‌ها تن نیز به کمک ضرورت دارند.", "Millions of people also need aid.") is None
    assert line_problem("۵ تن دارو برای ۲۰ تن به کابل رسید.", "5 people received 20 tonnes of medicine in Kabul.")


def test_partial_label_coverage(tmp_path):
    root = _seed_synthetic_corpus(tmp_path)
    (root / "nlp").mkdir(exist_ok=True)
    pd.DataFrame([{"article_id": "etilaatroz_001", "framing": "rights", "tone": "neutral_wire"}]).to_parquet(
        root / "nlp/article_framing.parquet")
    first = compare_custom_cohorts({}, {}, root)["cohort_a"]
    assert first["articles"] == 3 and first["framing_unlabeled"] == 2
    assert first["framing_pct"]["rights"] == 100
    assert first["framing_pct"]["diplomacy_governance"] == 0


def _check(sources, answer, question="چه رخ داد؟"):
    docs = [{"title_norm": "", "chunk_text": s, "published_date_gregorian": "2024-01-01"} for s in sources]
    return check_answer(answer, docs, question)


def test_missing_speaker_is_restored_instead_of_refusing():
    text, _ = _check(["منابع محلی در هلمند می‌گویند که دو تن زیر شکنجه طالبان جان باخته‌اند."], "دو تن زیر شکنجه طالبان در هلمند جان باخته‌اند [1].")
    assert text == "به نقل از منابع محلی، دو تن زیر شکنجه طالبان در هلمند جان باخته‌اند [1]."


def test_unsupporting_citation_is_removed_and_the_sentence_kept():
    sources = ["استرالیا ۹ میلیون دالر به صندوق بشردوستانه افغانستان کمک کرد.", "استرالیا ۵ میلیون دالر به صندوق بشردوستانه افغانستان کمک کرد."]
    text, _ = _check(sources, "استرالیا ۹ میلیون دالر به صندوق بشردوستانه افغانستان کمک کرد [1][2].")
    assert text == "استرالیا ۹ میلیون دالر به صندوق بشردوستانه افغانستان کمک کرد [1]."


def test_facts_of_two_articles_are_not_joined():
    assert _check(["در هرات ۱۲ تن در زلزله کشته شدند.", "در کابل ۴۰ خانه در زلزله ویران شد."], "در هرات ۴۰ تن و ۱۲ خانه در زلزله کشته شدند [1][2].")[0] is None


def test_only_a_reversed_verb_is_a_negation_error():
    assert _check(["مکاتب دختران باز نشد."], "مکاتب دختران باز شد [1].")[0] is None
    assert _check(["مکاتب دختران باز شد."], "مکاتب دختران باز نشد [1].")[0] is None
    assert _check(["طالبان انصاری را در کابل بازداشت کرده‌اند. دلیل بازداشت انصاری در کابل مشخص نشده است."], "انصاری در کابل بازداشت شده است [1].")[0]


def test_english_lines_with_headline_labels_and_lack_are_accepted():
    assert line_problem("• [روزنامه | 2022-12-28] زلزله در کابل", "• [Newspaper | 2022-12-28] Earthquake in Kabul") is None
    assert line_problem("از نبود دستگاه تشخیص در کابل [1]", "From the lack of diagnostic machines in Kabul [1]") is None
    assert line_problem("حادثه منجر به مرگ سه تن و زخمی شدن هفت نفر شد [1].", "The accident killed three people and injured seven [1].") is None


def test_the_number_in_a_newspaper_name_is_not_a_fact():
    fa = "• [روزنامه ۸صبح | 2022-12-16] وقوع زمین‌لرزه در کابل"
    assert line_problem(fa, "• [Hasht-e Subh | 2022-12-16] Earthquake in Kabul") is None
    assert line_problem(fa, "• [Hasht-e Subh | 2022-12-16] An 8.0 earthquake in Kabul")
    assert line_problem("مقایسه «Hasht-e Subh (8am)» (168 مقاله)", "Comparison of Hasht-e Subh (168 articles)") is None


def test_an_english_question_is_also_searched_in_full_persian(monkeypatch):
    from anaram import graph
    said = []
    monkeypatch.setattr(graph, "_call_openai_compatible_llm", lambda s, u, **k: said.append(u) or "چه کسی در حکومت وحدت ملی در سال ۲۰۱۴ رییس اجرایی تعیین شد؟")
    assert "رییس اجرایی" in graph.persian_question("Who was appointed CEO under the NUG in 2014?")
    assert graph.persian_question("Who was appointed CEO under the NUG in 2015?") == ""  # a changed year is not accepted
    assert graph.persian_question("چه کسی رییس اجرایی شد؟") == "" and len(said) == 2


def test_a_year_in_a_name_is_not_a_news_period():
    from anaram.query_parser import extract_temporal_filter as f
    assert f("What is the status of the 2004 Afghan constitution under the Taliban?")["start_date"] is None
    assert f("وضعیت قانون اساسی ۲۰۰۴ افغانستان زیر حاکمیت طالبان چیست؟")["start_date"] is None
    assert f("What happened in Kabul in 2004?")["start_date"] == "2004-01-01"
    assert f("Who won the 2014 presidential election?")["year"] == 2014


def test_correct_english_is_not_thrown_away():
    ok = [("ناتوانی در ارائه خدمات", "Inability to provide services"),
          ("عضو دور پانزدهم مجلس نماینده‌گان", "A member of the 15th term of the House of Representatives"),
          ("باید تا اول می خروج نیروها تکمیل می‌شد", "The withdrawal had to be completed by May 1"),
          ("ملا هبت‌الله آخوندزاده، رهبر طالبان", "Mullah Hibatullah Akhundzada, the leader of the Taliban"),
          ("زلمی خلیل‌زاد گفته است", "Zalmay Khalilzad has said")]
    for fa, en in ok:
        assert line_problem(fa, en) is None, (en, line_problem(fa, en))
    assert line_problem("ناتو سربازان خود را فرستاد", "The army sent its soldiers")
    assert line_problem("او به کابل رفت", "Hibatullah Akhundzada went to Kabul")


def test_a_withdrawal_timeline_is_not_a_news_chart():
    from anaram.agent_tools import plan_agent_tools
    assert "timeline" not in str(plan_agent_tools("What was the withdrawal timeline specified in the Doha Agreement?"))
    assert "timeline" in str(plan_agent_tools("Timeline of earthquake coverage"))


def test_status_questions_ask_about_today():
    from anaram.graph import _STATUS_NOW as s
    for q in ("What is the status of India’s embassy in Kabul?", "وضعیت سفارت هند در کابل چیست؟", "What is China’s diplomatic posture toward the Taliban?"):
        assert s.search(q), q
    for q in ("How many people died in the Herat earthquake?", "در زلزله هرات چند نفر جان باختند؟"):
        assert not s.search(q), q


def _src(text, day="2024-05-12"):
    return {"article_id": text[:9], "outlet": "etilaatroz", "title_norm": "", "chunk_text": text, "published_date_gregorian": day, "published_date_shamsi": ""}


def test_a_list_of_events_is_checked_part_by_part():
    from anaram.answering import check_answer
    docs = [_src("یک مرد ۴۵ ساله در روستای نیقل راباط خودکشی کرده است."), _src("یک زن ۲۵ ساله در روستای پشت میرامور خودکشی کرده است.")]
    both = "یک مرد ۴۵ ساله در روستای نیقل راباط خودکشی کرده است [1]، و یک زن ۲۵ ساله در روستای پشت میرامور خودکشی کرده است [2]."
    assert check_answer(both, docs, "خودکشی در میرامور")[0]
    assert not check_answer(both.replace("۲۵", "۲۷"), docs, "خودکشی در میرامور")[0]
    assert not check_answer(both.replace("[1]", "[3]"), docs, "خودکشی در میرامور")[0]


def test_the_publication_day_is_not_an_unknown_number():
    from anaram.answering import check_answer
    docs = [_src("تنها ۲۶ درصد از بودجه طرح پاسخ بشردوستانه افغانستان تامین شده است.", "2026-08-05")]
    good = "تا ۵ اگست ۲۰۲۶ تنها ۲۶ درصد از بودجه طرح پاسخ بشردوستانه افغانستان تامین شده است [1]."
    assert check_answer(good, docs, "بودجه طرح")[0]
    assert not check_answer(good.replace("۵ اگست", "۹ اگست"), docs, "بودجه طرح")[0]


def test_no_information_is_a_refusal():
    from anaram.answering import check_answer
    docs = [_src("طالبان پسران را در صفوف نیروهای خود جذب می‌کنند.")]
    assert not check_answer("در اسناد ارائه‌شده، اطلاعاتی در مورد تعداد پسران جذب‌شده توسط نیروهای طالبان در سال ۲۰۲۴ وجود ندارد [1].", docs, "چند پسر؟")[0]


def test_more_correct_english_passes():
    for fa, en in [("معادل 700 مرکز از مجموع هزار و 900 مرکز", "700 of a total of 1,900 centers"), ("به صفر درصد رسیده است", "has reached 0 percent"),
                   ("تا اواخر ماه می به 65 درصد رسید", "It reached 65 percent by late May"), ("مشروط به تن دادن طالبان به صلح بود", "was conditional on the Taliban accepting peace"),
                   ("معادل ۵ میلیون و ۱۱۵ هزار و ۸۷۵ دالر", "equivalent to 5,115,875 dollars"), ("در ماه جوزای سال ۲۰۱۸ گماشته شد", "He was appointed in June 2018"),
                   ("۴۹ تن ناپدید شده‌اند", "49 people have disappeared")]:
        assert line_problem(fa, en) is None, (en, line_problem(fa, en))
    assert line_problem("۲۵ تن دارو", "25 people")
    assert line_problem("در ماه جوزای سال ۲۰۱۸ گماشته شد", "He was appointed in March 2018")
    assert line_problem("معادل ۵ میلیون و ۱۱۵ هزار و ۸۷۵ دالر", "equivalent to 5,115,000 dollars")


def test_the_publication_day_in_the_solar_calendar():
    from anaram.answering import _without_issue_date as f
    assert "26" not in f("در ۲۶ اسد ۱۴۰۰ (17-08-2021) رسید", "2021-08-17", "1400-05-26")
    assert "27" in f("در ۲۷ اسد ۱۴۰۰ رسید", "2021-08-17", "1400-05-26")
