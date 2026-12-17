"""The second look and partial answers. No live model."""
from unittest.mock import Mock

import pytest

from anaram import graph, second_check
from anaram.english import _fixed
from anaram.rag import RetrievedChunk
from test_analytics_and_rag import _seed_synthetic_corpus

YES, NO = {"A": 0.99, "B": 0.01, "C": 0.0}, {"A": 0.0, "B": 0.99, "C": 0.01}
OTHER = {"A": 0.0, "B": 0.02, "C": 0.98}
TEXT = "در سال 2023 در هرات 342 کودک ثبت شدند."
QUESTION = "چه تعداد کودک در هرات در سال 2023 ثبت شدند؟"


def verdicts(monkeypatch, says, fits):
    asked = []
    def letter(system, user):
        asked.append(system)
        v = says if system == second_check.SAYS else fits
        return v(user) if callable(v) else v
    monkeypatch.setattr(second_check, "letter", letter)
    return asked


def test_review(monkeypatch):
    docs = [{"chunk_text": "الف"}, {"chunk_text": "ب"}]
    answer = "جمله درست [1]. جمله نادرست [2].\nجمله نادرست [1]."
    verdicts(monkeypatch, lambda u: NO if "نادرست" in u else YES, YES)
    text, verdict, rep = second_check.review("؟", answer, docs)
    assert (text, verdict, len(rep["removed"])) == ("جمله درست [1].", "ok", 2)
    for fit, want in [(YES, "ok"), (NO, "partial"), (OTHER, "refuse"), (None, "ok")]:
        verdicts(monkeypatch, YES, fit)
        assert second_check.review("؟", answer, docs)[:2] == (answer, want)
    verdicts(monkeypatch, NO, YES)
    assert second_check.review("؟", answer, docs)[:2] == ("", "refuse")
    asked = verdicts(monkeypatch, YES, OTHER)
    assert second_check.review("؟", answer, docs, fit=False)[1] == "ok" and second_check.REPLY not in asked


def test_off_or_unavailable_keeps_the_answer(monkeypatch):
    docs = [{"chunk_text": "الف"}]
    monkeypatch.setenv("ANARAM_SECOND_CHECK", "0")
    asked = verdicts(monkeypatch, NO, OTHER)
    assert second_check.review("؟", "جمله [1].", docs)[:2] == ("جمله [1].", "ok") and not asked
    monkeypatch.undo()
    monkeypatch.setenv("ANARAM_BASE_URL", "https://example.org/v1")
    assert second_check.letter("a", "b") is None
    assert second_check.review("؟", "جمله [1].", docs)[:2] == ("جمله [1].", "ok")


@pytest.fixture
def ask(tmp_path, monkeypatch):
    root = _seed_synthetic_corpus(tmp_path)
    retriever = Mock()
    retriever.search.return_value = [RetrievedChunk("1", "1", "etilaatroz", 2023, "2023-08-01", "", "گزارش", TEXT, "", 1, 1, 1, 3)]
    def run(replies, says=YES, fits=YES):
        model = Mock(side_effect=replies)
        monkeypatch.setattr(graph, "_call_openai_compatible_llm", model)
        verdicts(monkeypatch, says, fits)
        out = graph.build_anaram_graph(data_dir=root, retriever=retriever).invoke({"question": QUESTION, "lang": "fa", "year_filter": 2023, "trace": []})
        return out, model.call_count
    return run


def test_whole_pipeline(ask):
    said = f"{TEXT[:-1]} [1]."
    out, calls = ask([said])
    assert not out["abstained"] and "342" in out["answer"] and calls == 1
    out, _ = ask([said], fits=NO)
    assert out["abstained"] and out["abstain_reason"] == "partial"
    assert out["answer"].startswith(second_check.PARTIAL_FA) and "342" in out["answer"] and len(out["citations"]) == 1
    out, _ = ask([said], fits=OTHER)
    assert out["abstained"] and out["abstain_reason"] == "off_question" and "342" not in out["answer"]
    out, _ = ask([said, "NOT_IN_SOURCES", "NOT_IN_SOURCES", "NOT_IN_SOURCES"], says=NO)
    assert out["abstained"] and out["abstain_reason"] == "not_in_cited_article" and "342" not in out["answer"]


def test_refusal_becomes_partial_only_for_the_same_subject(ask, monkeypatch):
    said = f"{TEXT[:-1]} [1]."
    assert ask(["NOT_IN_SOURCES", said], fits=NO)[0]["abstain_reason"] == "partial"
    for replies, fits in [(["NOT_IN_SOURCES", said], OTHER), (["NOT_IN_SOURCES", said], None), (["NOT_IN_SOURCES", "NOT_IN_SOURCES"], NO), (["NOT_IN_SOURCES", "در هرات 999 کودک ثبت شدند [1]."], NO)]:
        out, _ = ask(replies, fits=fits)
        assert out["abstained"] and out["abstain_reason"] == "model_not_in_sources" and "999" not in out["answer"]
    monkeypatch.setenv("ANARAM_SECOND_CHECK", "0")
    assert ask(["NOT_IN_SOURCES"])[1] == 1


def test_english_wording():
    assert _fixed(second_check.PARTIAL_FA).startswith("The archive has no direct answer")


def test_repair_and_persian_question(monkeypatch):
    docs = [{"chunk_text": "الف"}]
    verdicts(monkeypatch, lambda u: NO if "نادرست" in u else YES, lambda u: OTHER if "What" in u else YES)
    text, verdict, rep = second_check.review("What?", "نادرست است [1].", docs, repair=lambda p, s, c: "درست است [1].", persian=lambda q: "چه؟")
    assert (text, verdict, len(rep["repaired"]), rep["removed"]) == ("درست است [1].", "ok", 1, [])
    assert second_check.review("؟", "نادرست است [1].", docs, repair=lambda p, s, c: "هنوز نادرست [1].")[:2] == ("", "refuse")
    assert second_check.review("What?", "درست است [1].", docs, persian=lambda q: "")[1] == "refuse"


def test_wrong_source_number_and_cut_speaker(monkeypatch):
    docs = [{"chunk_text": "الف"}, {"chunk_text": "در هرات 5 مکتب باز شد."}]
    verdicts(monkeypatch, lambda u: YES if "5 مکتب باز شد.\n\n" in u else NO, YES)
    assert second_check.review("؟", "در هرات 5 مکتب باز شد [1].", docs, repair=lambda p, s, c: None)[:2] == ("در هرات 5 مکتب باز شد [2].", "ok")
    chunk = {"chunk_id": "x_2", "title_norm": "گزارش", "chunk_text": "گزارش\nرشته‌تویتی گفته است که توافق شد."}
    assert second_check._cut_speaker("رشته‌تویتی گفته است که توافق شد [1].", chunk)
    assert not second_check._cut_speaker("آقای اندر گفته است که توافق شد [1].", chunk)
