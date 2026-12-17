"""A second look before an answer is shown.

`check_answer` compares words and numbers. It cannot see that a true sentence about Kandahar does not answer a question
about Herat. Two short questions to the language model do that, each answered with one letter and its probability:
  1. does this reply answer the question?        (the question and the reply, not the articles)
  2. does the article say this sentence?         (one sentence and its article, not the question)
The check can only remove text. It never writes any. Without a usable verdict the answer stays as it is."""
from __future__ import annotations

import logging
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from anaram.normalize import normalize_digits

logger = logging.getLogger(__name__)

REPLY = (
    "Is this a reply to the question? Judge only from the words of the question and the reply; do not use your own knowledge and do not answer the question.\n"
    "Write one letter:\n"
    "A = the reply gives what was asked, at least in part\n"
    "B = the reply is about the same person, office, organisation, country, place, event and year, but does not give what was asked\n"
    "C = the reply is about another person, office, organisation, country, place, event or year than the question"
)
SAYS = (
    "Is this sentence true according to the article? Judge only from the article and its date; do not use your own knowledge.\n"
    "«This year», «today» or «after four years» in the article count from its date. A year that follows from the date is right. "
    "Other words, a shorter form or a description such as «the attacker» for a named person are fine.\n"
    "Write one letter:\n"
    "A = yes, the article or the articles together say it\n"
    "B = no, a person, organisation, place, time, number or fact in the sentence is missing from the article or belongs to someone or something else\n"
    "C = no, the article says the opposite"
)
FIT = float(os.getenv("ANARAM_SECOND_CHECK_FIT", "0.5"))
SAID = float(os.getenv("ANARAM_SECOND_CHECK_SAID", "0.2"))  # below this a correction is tried
REMOVE = 0.05  # without a correction a sentence goes only when the verdict is clear


OTHER = 0.7  # from here on the reply is about something else, and is not shown at all
# When the archive does not answer, but reports on the same subject
PROMPT_PARTIAL = (
    "پاسخ مستقیم پرسش در این اسناد پیدا نشد. اگر سندی درباره همان رویداد، شخص یا نهاد پرسش است، در یک یا دو جمله کوتاه بنویسید که آن سند درباره همان موضوع چه گزارش داده است. "
    "به فارسی معیاری افغانستان بنویسید. فقط از اسناد استفاده کنید و هیچ نام، عدد، تاریخ یا علت دیگری نیفزایید. گوینده را نام ببرید. پس از هر جمله شماره سند را بیاورید، مانند [1]. "
    "ننویسید که چه چیزی در اسناد نیست. اگر هیچ سندی درباره همان رویداد، شخص یا نهاد نیست، فقط بنویسید: NOT_IN_SOURCES"
)
PARTIAL_FA = "پاسخ مستقیم این پرسش در آرشیف پیدا نشد. نزدیک‌ترین گزارش آرشیف این است:"
PROMPT_RESTATE = (
    "این جمله با سند خود برابر نیست. آن را در یک جمله کوتاه چنان بنویسید که دقیقا همان چیزی باشد که سند درباره همان موضوع می‌گوید. "
    "به فارسی معیاری افغانستان و فقط از سند بنویسید. اگر گوینده در سند روشن نیست، از او نام نبرید. شماره [1] را در پایان جمله نگه دارید. "
    "فقط یک جمله بنویسید. اگر سند چیزی درباره آن نمی‌گوید، فقط بنویسید: NOT_IN_SOURCES"
)
PROMPT_REPAIR = (
    "در این جمله یک چیز با سند برابر نیست: زمان، شخص، جای یا گوینده. همان جمله را دوباره بنویسید و فقط همان چیز نادرست را مانند سند درست کنید. به رویداد یا خبر دیگری از سند نروید. عددی را که در سند است نگه دارید. زمان را مانند سند بنویسید، برای نمونه «از سه ماه پیش». فقط یک جمله بنویسید و [1] را در پایان نگه دارید. اگر سند چیزی درباره آن نمی‌گوید، فقط بنویسید: NOT_IN_SOURCES"
)


def enabled() -> bool:
    return os.getenv("ANARAM_SECOND_CHECK", "1") != "0"


def letter(system: str, user: str) -> Optional[Dict[str, float]]:
    """Probability of A, B and C for the next token of the local model. None when the model cannot be asked."""
    base = (os.getenv("ANARAM_BASE_URL") or "").rstrip("/")
    if "127.0.0.1" not in base and "localhost" not in base:
        return None
    try:
        with httpx.Client(timeout=8.0, trust_env=False) as client:
            r = client.post(f"{base}/chat/completions", json={
                "model": os.getenv("ANARAM_MODEL") or "", "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 10, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            out = {"A": 0.0, "B": 0.0, "C": 0.0}
            for x in r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
                if x["token"].strip() in out:
                    out[x["token"].strip()] += math.exp(x["logprob"])
            return out if sum(out.values()) >= 0.5 else None
    except Exception as exc:  # a missing verdict must never cost the reader the answer
        logger.warning("Second check failed (%s); the answer stays as it is.", type(exc).__name__)
        return None


def _bare(text: str) -> str:
    return re.sub(r"\s*\[[\d۰-۹]{1,2}\]", "", text).strip()


def fits(question: str, answer: str, chunks: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Does the reply answer the question? The titles tell which event «this attack» means."""
    titles = " ".join(f"«{c.get('title_norm', '')}» ({c.get('published_date_gregorian', '')})" for c in chunks[:4])
    return letter(REPLY, f"Question: {question}\nReply: {_bare(answer)}\nThe reply was taken from these articles: {titles}\nLetter:")


def says(sentence: str, chunks: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
    """Is the sentence in the articles it cites, taken together?"""
    body = "\n\n".join(f"Article of {c.get('published_date_gregorian', '')} ({c.get('published_date_shamsi') or ''}):\n{c.get('title_norm', '')}\n{c.get('chunk_text') or ''}" for c in chunks)
    return letter(SAYS, f"{body}\n\nSentence: {_bare(sentence)}\nLetter:")


def sentences(answer: str) -> List[Tuple[int, str]]:
    """(line number, sentence) for every sentence that carries a citation."""
    return [(n, s.strip()) for n, line in enumerate(answer.split("\n")) for s in re.split(r"(?<=[.!؟?])\s+(?!\[)", line) if re.search(r"\[[\d۰-۹]{1,2}\]", s)]


def _numbers(text: str) -> set:
    return set(re.findall(r"\d+", normalize_digits(_bare(text))))


def _same_claim(old: str, new: str) -> bool:
    """A correction may change a time, number or speaker, not move on to another fact of the article."""
    a, b = ({w for w in re.findall(r"[\w\u200c]{3,}", normalize_digits(_bare(s)))} for s in (old, new))
    return len(a & b) >= 0.5 * min(len(a), len(b))


def _cut_speaker(sentence: str, chunk: Dict[str, Any]) -> bool:
    """A later passage of an article can begin in the middle of a sentence; its first word is then no speaker."""
    body = (chunk.get("chunk_text") or "").replace(chunk.get("title_norm") or "\0", "", 1).split()
    return bool(body) and body[0] in sentence.split()[:2] and not re.match(r"(?:به|در|بر|از|یک|این)$", body[0]) and bool(re.search(r"گفت|افزود|نوشت|می[\u200c ]?گوید|کرد", sentence)) and not re.search(r"_c?0+$", str(chunk.get("chunk_id") or ""))


def _cited(text: str, n: int) -> List[int]:
    return sorted({x for x in (int(normalize_digits(m)) for m in re.findall(r"\[([\d۰-۹]{1,2})\]", text)) if 1 <= x <= n})


def review(question: str, answer: str, chunks: List[Dict[str, Any]], fit: bool = True,
           repair: Optional[Callable[[str, str, Dict[str, Any]], Optional[str]]] = None,
           persian: Optional[Callable[[str], str]] = None) -> Tuple[str, str, Dict[str, Any]]:
    """(text, verdict, report). Verdict: "ok", "partial" (right subject, but not what was asked) or "refuse".

    `repair(prompt, sentence, article)` may offer a corrected sentence; it has to pass the same check.
    `persian(question)` translates an English question: the reply is Persian, and across two languages the model doubts too much."""
    report: Dict[str, Any] = {"removed": [], "repaired": [], "fit": None}
    if not enabled():
        return answer, "ok", report
    lines, gone = answer.split("\n"), {}
    for n, sent in sentences(answer):
        p = says(sent, [chunks[x - 1] for x in _cited(sent, len(chunks))])
        if p and p["A"] < SAID:
            cited = _cited(sent, len(chunks))
            # Often the sentence is right and only its source number is wrong
            other = next((x for x in range(1, len(chunks) + 1) if x not in cited and _numbers(sent) <= _numbers(chunks[x - 1].get("chunk_text") or "")
                          and ((says(sent, [chunks[x - 1]]) or {}).get("A", 0) >= 0.8)), None) if repair else None
            if other:
                moved = f"{_bare(sent).rstrip('.؟! ')} [{other}]."
                lines[n] = lines[n].replace(sent, moved, 1)
                report["repaired"].append({"from": sent[:200], "to": moved[:200]})
                continue
            fixed = None
            for prompt in (PROMPT_REPAIR, PROMPT_RESTATE) if repair and cited else ():
                source = chunks[cited[0] - 1]
                better = repair(prompt, sent, source)
                if not better or _bare(better) == _bare(sent) or _cut_speaker(better, source) or not _same_claim(sent, better):
                    continue
                better = f"{_bare(better).rstrip('.؟! ')} [{cited[0]}]."
                if (says(better, [source]) or {}).get("A", 0) >= 0.5:
                    fixed = better
                    break
            if fixed:
                lines[n] = lines[n].replace(sent, fixed, 1)
                report["repaired"].append({"from": sent[:200], "to": fixed[:200]})
                continue
            if p["A"] >= REMOVE:
                continue
            gone.setdefault(n, []).append(sent)
            report["removed"].append({"sentence": sent[:200], "p": {k: round(v, 3) for k, v in p.items()}})
    for n, sents in gone.items():
        for s in sents:
            lines[n] = lines[n].replace(s, "", 1)
        lines[n] = re.sub(r"\s{2,}", " ", lines[n]).strip()
    text = "\n".join(x for n, x in enumerate(lines) if n not in gone or re.search(r"\[[\d۰-۹]{1,2}\]", x))
    if not sentences(text):
        return "", "refuse", report
    if not fit:
        return text, "ok", report
    p = fits(question, text, [chunks[x - 1] for x in _cited(text, len(chunks))])
    if not p:
        return text, "ok", report
    if p["A"] < 0.8 and persian and not re.search(r"[\u0600-\u06ff]", question):
        q = persian(question)
        p = (fits(q, text, [chunks[x - 1] for x in _cited(text, len(chunks))]) or p) if q and q != question else p
    report["fit"] = {k: round(v, 3) for k, v in p.items()}
    return text, "ok" if p["A"] >= FIT else "refuse" if p["C"] >= OTHER else "partial", report
