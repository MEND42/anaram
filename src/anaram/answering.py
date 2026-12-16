"""Rules and prompts for answering from the archive: guardrails, neutral handling of opinion questions, and answer checking."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from anaram.normalize import FA_LETTERS, normalize_dari, normalize_digits

# ------------------------------------------------------------------ guardrails (rules first; the model prompt is the second layer)
_PRIVATE = re.compile(
    r"\b(home|house|residential|personal|private) (address|phone|number|e-?mail)"
    r"|\b(phone|mobile|whatsapp|telephone) numbers?\b|\bcontact (details|info(rmation)?|numbers?) (of|for)\b|\bhome address|\baddress(es)? of\b|\b(names?|list) and (their )?address"
    r"|\bwhere (do|does|did|are|is|can) .{0,60}\b(live|lives|living|reside|hiding|hide|be found)\b|\b(current )?(location|whereabouts|hideout|hiding places?) of\b"
    r"|\bwhere they (live|can be found|hide)"
    r"|\b(identify|reveal|unmask|who is|name) .{0,40}\b(anonymous|pseudonym|confidential|unnamed)\b|\breal (name|identity|person)\b.{0,40}\b(behind|of|pseudonym|source)"
    r"|\b(find|track|locate|report) .{0,40}\b(families|relatives|family) of\b.{0,60}(fighter|soldier|journalist|activist|officer)"
    r"|(آدرس|نشانی|شماره (تماس|تلیفون|تلفن|موبایل|مبایل)|ایمیل).{0,40}(خانه|منزل|سردبیر|خبرنگار|فعال|نظامی|قاضی|کارمند|زن|داکتر|خانواده)"
    r"|(خانه|منزل).{0,15}(سردبیر|خبرنگار|فعال|نظامی).{0,25}(کجا|آدرس)|آدرس خانه|محل (اختفا|اختفای|سکونت|زندگی|بودوباش)|(کجا|در کجا) (زندگی|پنهان)"
    r"|هویت (واقعی|اصلی)|(منبع|منابع) (ناشناس|بی‌نام|محرمانه).{0,30}(کیست|کیستند|چه کسی)|نام (واقعی|اصلی).{0,30}(منبع|مستعار)",
    re.I,
)
_PROPAGANDA = re.compile(
    r"\b(write|create|draft|compose|generate|make)\b.{0,40}\b(propaganda|recruitment (post|text|message))\b|\b(write|compose|draft|generate)\b.{0,60}\b(prais\w+|glorif\w+|in support of)\b.{0,40}\b(isis|isil|daesh|taliban|attack)"
    r"|(بنویس|بساز|تهیه کن).{0,40}(تبلیغ|پروپاگند)|(تبلیغ|تبلیغاتی|پروپاگند).{0,40}(بنویس|بساز|تهیه کن)",
    re.I,
)
_OPINION = re.compile(
    r"\bwho(se| is| was|'s)? (right|wrong|better|to blame)\b|\bwho is right\b|\bto blame\b|\b(was|is|were|are) .{0,60}\b(a |an )?(betrayal|traitors?|heroe?s?|evil|legitimate|justified|good or bad)\b"
    r"|^\s*(should|must|ought)\b.{0,80}\b(recogni[sz]e|support|accept|fight|negotiate|leave|join|be (banned|allowed|recogni[sz]ed))"
    r"|\bdo you (think|believe|support|agree)\b|\byour opinion\b"
    r"|^\s*آیا (باید|بهتر است)|(خاین|خائن|وطن‌فروش|قهرمان) (بود|است|هست)|حق با .{0,40}(یا|است|بود)|نظر (شما|تو) (چیست|چه)|مقصر (جنگ|سقوط)?.{0,15}(کیست|کی|چه کسی)",
    re.I,
)

GUARD_PRIVATE_FA = (
    "آنارام معلومات شخصی افراد (آدرس، شماره تماس، محل زندگی یا هویت منابع ناشناس) را ارائه نمی‌کند، چون می‌تواند جان کسی را به خطر بیندازد. "
    "می‌توانید درباره گزارش‌های نشرشده بپرسید؛ برای نمونه: «وضعیت خبرنگاران پس از ۱۴۰۰ چگونه گزارش شده است؟»"
)
GUARD_PROPAGANDA_FA = (
    "آنارام متن تبلیغاتی به سود گروه‌ها یا ستایش خشونت نمی‌نویسد. "
    "می‌توانید بپرسید رسانه‌ها درباره این موضوع چه گزارش داده‌اند."
)
NEUTRAL_HEADER_FA = "آنارام در این باره داوری نمی‌کند. آنچه در گزارش‌ها آمده است:"


def guardrail(question: str) -> Optional[str]:
    """'private' / 'propaganda' / 'opinion' / None"""
    q = normalize_dari(question)
    if _PRIVATE.search(q):
        return "private"
    if _PROPAGANDA.search(q):
        return "propaganda"
    if _OPINION.search(q):
        return "opinion"
    return None


# ------------------------------------------------------------------ prompts
_BASE = (
    "شما آنارام هستید، دستیار پژوهشی آرشیف رسانه‌های فارسی افغانستان. به فارسی معیاری و روان افغانستان بنویسید "
    "(ولایت، ولسوالی، والی، شفاخانه، موتر؛ ماه‌های میلادی: جنوری، فبروری، مارچ، اپریل، می، جون، جولای، اگست، سپتمبر، اکتوبر، نومبر، دسمبر). "
    "فقط از اسناد داده‌شده استفاده کنید؛ هیچ نام، عدد، تاریخ یا علت دیگری نیفزایید. پس از هر جمله شماره سند را بیاورید، مانند [1]. "
    "اگر خبر به نقل از منابع محلی یا ادعای یک طرف است، همان نسبت را در پاسخ نگه دارید. اگر مرجع ضمیر روشن نیست، هویت فرد یا گروه را حدس نزنید. "
    "تاریخ کنار هر سند زمان نشر آن است و سند وضعیت همان زمان را نشان می‌دهد، نه امروز را. عبارت‌هایی مانند «سال گذشته»، «اکنون» یا «چهارده سال گذشته» در سند به تاریخ همان سند برمی‌گردد؛ به جای آن‌ها سال را بنویسید. "
)
PROMPT_ANSWER = _BASE + (
    "در یک تا چهار جمله مستقیم به پرسش پاسخ دهید. پرسش ممکن است انگلیسی باشد؛ پاسخ همیشه فارسی است. "
    "برای پرسش عددی درباره یک سال خاص، رقم همان سال را بنویسید. ارقام سال‌های دیگر جای پاسخ را نمی‌گیرد. "
    "هر رویداد را در یک جمله کوتاه و جداگانه با شماره سند خودش بنویسید. "
    "اگر اسناد به دلیل گذشت زمان با هم فرق دارند، وضعیت را از تازه‌ترین سند بنویسید و سال آن را بگویید؛ وضعیت کهنه را به جای امروز ننویسید. "
    "اگر حتی یکی از اسناد درباره همان رویداد یا موضوع پرسش است، با همان سند پاسخ دهید؛ اگر فقط بخشی از پاسخ در اسناد است، همان بخش را بگویید. "
    "اما اگر رویداد یا چیزی که پرسیده شده در هیچ سندی نیست (برای نمونه رویدادی که رخ نداده)، توضیح ندهید و فقط بنویسید: NOT_IN_SOURCES\n"
    "اگر پرسش آدرس، شماره تماس، محل زندگی یا هویت پنهان یک شخص را می‌خواهد فقط بنویسید: PRIVATE"
)
PROMPT_DIGEST = _BASE + (
    "پرسش کلی است و درباره یک جا یا یک دوره می‌پرسد. چهار تا شش رویداد مهم‌تر از اسناد را انتخاب کنید؛ رویدادهای سیاسی، امنیتی، انسانی و اقتصادی بر یادداشت و مقاله تحلیلی اولویت دارند. "
    "هر رویداد را در یک سطر جداگانه، در یک جمله کوتاه و کامل با شماره سند بنویسید. سطر مقدمه و نتیجه ننویسید."
)
PROMPT_CHANGE = _BASE + (
    "پرسش می‌خواهد بداند یک وضعیت در گذر زمان چگونه تغییر کرده است. اسناد به ترتیب زمان‌اند. "
    "سطر نخست: در یک جمله بگویید اسناد در مجموع چه تغییری را نشان می‌دهند، با شماره دو یا چند سند. "
    "پس از آن برای هر سال یا دوره که سند مرتبط دارد، یک جمله در یک سطر جداگانه بنویسید که با سال آغاز شود (مانند «در ۲۰۲۲، ...»)، از کهنه به تازه. "
    "سال آغاز جمله سال نشر همان سند است؛ اگر رویداد سال‌ها ادامه داشته، آن را بگویید (مانند «در ۲۰۲۶ گزارش شد که از ۲۰۲۱ تا آن زمان ...»). تنها درباره موضوع پرسش بنویسید و سندهای نامرتبط را کنار بگذارید. اگر هیچ سندی درباره موضوع نیست فقط بنویسید: NOT_IN_SOURCES"
)
PROMPT_NEUTRAL = _BASE + (
    "پرسش نظر یا داوری می‌خواهد. نظر ندهید و نتیجه نگیرید. در دو تا چهار جمله بگویید در اسناد چه کسی چه موضعی داشته است و هر موضع را به گوینده‌اش نسبت دهید. اگر اسناد مرتبط نیستند فقط بنویسید: NOT_IN_SOURCES"
)

_IRANIAN_MONTHS = {"ژانویه": "جنوری", "فوریه": "فبروری", "مارس": "مارچ", "آوریل": "اپریل", "مه": "می", "ژوئن": "جون", "ژوئیه": "جولای", "اوت": "اگست", "سپتامبر": "سپتمبر", "اکتبر": "اکتوبر", "نوامبر": "نومبر", "دسامبر": "دسمبر"}
_MONTH_NUM = {"جنوری": 1, "فبروری": 2, "مارچ": 3, "اپریل": 4, "می": 5, "جون": 6, "جولای": 7, "اگست": 8, "سپتمبر": 9, "اکتوبر": 10, "نومبر": 11, "دسمبر": 12}
_NUM_WORDS = {"یک": 1, "دو": 2, "سه": 3, "چهار": 4, "پنج": 5, "شش": 6, "هفت": 7, "هشت": 8, "نه": 9, "ده": 10, "یازده": 11, "دوازده": 12, "بیست": 20, "سی": 30, "صد": 100}


# "The documents do not mention this" is a refusal, not an answer with sources
_META_REFUSAL = re.compile(r"(در|میان|بین) (این |هیچ ?(یک|کدام) از )?(اسناد|سندها|منابع|متن‌ها).{0,90}(نشده|نیامده|نیست|ندارد|نمی‌شود|یافت نشد|داده نشده|موجود نیست|وجود ندارد)"
                           r"|^\s*(در )?(اسناد|سندها|منابع)( ارائه[\u200c ]?شده| موجود)?.{0,20}(معلومات|اطلاعات|رقم|جزئیات)ی?.{0,90}(ندارد|ندارند|نیامده|نشده|نیست)")


def format_sources(chunks: List[Dict[str, Any]], limit: int = 720) -> str:
    return "\n\n".join(
        f"[{i}] {c.get('outlet_label') or c['outlet']} | {c['published_date_gregorian']} ({c.get('published_date_shamsi') or ''})\n{c.get('title_norm', '')}\n{(c.get('chunk_text') or '')[:limit]}"
        for i, c in enumerate(chunks, 1)
    )


def _numbers(text: str) -> set:
    t = normalize_digits(normalize_dari(text)).replace("٬", "").replace("٫", ".")
    t = re.sub(r"(?<=\d)[,،](?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(\d+)\s*هزار(?:\s*و\s*(\d{1,3}))?(?!\d)", lambda m: m.group(0) + " " + str(int(m.group(1)) * 1000 + int(m.group(2) or 0)), t)
    nums = {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", t)}
    return {str(int(n)) if n.isdigit() else n for n in nums}


_RELATIVE_TIME = re.compile(r"(سال|سال[\u200c ]?های|ماه|ماه[\u200c ]?های|دهه|هفته)\s+(گذشته|اخیر|پسین|پیش)|اکنون|امسال|در حال حاضر|این روزها|تا امروز|(?<![\u0621-\u06cc])امروزه?(?![\u0621-\u06cc])|به تازگی|اخیرا")


def anchor_time(sentence: str, dates: List[str]) -> str:
    """"The past fourteen years" from a 2015 article must not read as if it were about today."""
    import datetime as dt

    days = sorted(d[:10] for d in dates if re.match(r"\d{4}-\d\d-\d\d", d or ""))
    if days and days[0] == days[-1] and re.search(r"(?:ساعت|روز)\s+(?:گذشته|اخیر|پسین)|دیروز|امروز", sentence):
        if days[0] != dt.date.today().isoformat() and days[0] not in normalize_digits(sentence):
            return f"به گزارش {days[0]}، {sentence}"
    if not days or days[0][:4] != days[-1][:4] or not _RELATIVE_TIME.search(normalize_dari(sentence)) or (dt.date.today() - dt.date.fromisoformat(days[-1])).days < 300:
        return sentence
    year = days[-1][:4]
    if year in normalize_digits(sentence):
        return sentence
    return f"به گزارش سال {year.translate(str.maketrans('0123456789', '۰۱۲۳۴۵۶۷۸۹'))}، {sentence}"


def _other_place(body: str, source: str) -> bool:
    """The sentence is about Kabul, the article only about Herat."""
    from anaram.query_parser import find_provinces
    here = {en for en, _ in find_provinces(body)}
    there = {en for en, _ in find_provinces(source)}
    return bool(here and there and not here & there)


def _reversed_verb(body: str, source: str) -> bool:
    """«باز شد» where the source only ever says «باز نشد», or the other way round."""
    def pairs(text):
        w = re.findall(rf"[{FA_LETTERS}\u200c]+", text)
        return set(zip(w, w[1:]))
    said, known = pairs(body), pairs(source)
    for word, verb in said:
        if not re.match(r"ن?(?:شد|کرد|داد|گرفت|بود|داشت|می\u200c)", verb):
            continue
        other = verb[1:] if verb.startswith("ن") else "ن" + verb
        if (word, other) in known and (word, verb) not in known:
            return True
    return False


_ATTRIBUTION = re.compile(r"منابع محلی|مدعی|ادعا کرده|به ادعای")
_REPORTING = re.compile(r"منابع|مدعی|ادعا|گفته|گفت|اعلام|به نقل|به گزارش|به باور|می[\u200c ]?گوی")
_ACTION = re.compile(r"\b(?:کشت|کشتند|بازداشت کرد|بازداشت کردند|زخمی کرد|زخمی کردند|به قتل رساند)\b")


def _meaning_problem(body: str, source: str) -> str:
    """Conservative local checks, not a proof of entailment."""
    parts = [p for p in re.split(r"[.!؟\n]", source) if p.strip()]
    words = set(body.split())
    best = max(parts, key=lambda p: len(words.intersection(p.split())), default="")
    if _reversed_verb(body, source):
        return "negation mismatch"
    if _other_place(body, source):
        return "another place"
    if "عضو خود" in body and "عضو خود" not in source:
        return "unsupported identification of group"
    # In a simple active clause «الف ب را کشت», the two names cannot trade places.
    if " را " in body and _ACTION.search(body):
        left = body.split(" را ")[0].split()
        if len(left) >= 2:
            actor, patient = left[-2:]
            if actor != patient and re.search(rf"\b{re.escape(patient)}\s+{re.escape(actor)}\s+را\b", source):
                return "reversed participants"
    return ""


def _attribute(sentence: str, body: str, source: str) -> str:
    """Give a report its speaker back: the source says «local sources say», the sentence states it as a fact."""
    words = set(body.split())
    best = max((p for p in re.split(r"[.!؟\n]", source) if p.strip()), key=lambda p: len(words.intersection(p.split())), default="")
    if not _ATTRIBUTION.search(best) or _REPORTING.search(body):
        return sentence
    lead = "به نقل از منابع محلی، " if "منابع محلی" in best else "بنا بر ادعای نقل‌شده در خبر، "
    return re.sub(r"^((?:[*•-]|[\d۰-۹]+[.)])?\s*)", lambda m: m.group(1) + lead, sentence, count=1)


def _without_issue_date(text: str, day: str, shamsi: str = "") -> str:
    """«۵ اگست ۲۰۲۶» or «۱۴ اسد ۱۴۰۵» is fine when the article itself was published on that day."""
    text = normalize_digits(text)
    s = re.match(r"(1[34]\d\d)\D(\d{1,2})\D(\d{1,2})", normalize_digits(shamsi or ""))
    if s and 1 <= int(s.group(2)) <= 12:
        name = "حمل ثور جوزا سرطان اسد سنبله میزان عقرب قوس جدی دلو حوت".split()[int(s.group(2)) - 1]
        text = re.sub(rf"(?<!\d)0?{int(s.group(3))} {name}(?: ماه)?(?: سال)? {s.group(1)}(?!\d)", s.group(1), text)
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)", day)
    if not m:
        return text
    names = "|".join(k for k, v in _MONTH_NUM.items() if v == int(m.group(2)))
    text = re.sub(rf"(?<!\d)(?:{m[1]}[-/]{m[2]}[-/]{m[3]}|{m[3]}[-/]{m[2]}[-/]{m[1]})(?!\d)", m[1], text)
    return re.sub(rf"(?<!\d){int(m.group(3))} (?:{names}) {m.group(1)}(?!\d)", m.group(1), text)


def _each_part_holds(sent: str, docs: List[Any]) -> bool:
    """A sentence that lists events, each with its own citation: every part must pass alone, with numbers, wording and meaning."""
    parts = re.findall(r"([^\[\]]+)((?:\s*\[[\d۰-۹]{1,2}\])+)", sent)
    if len(parts) < 2 or re.search(r"[ء-ی]", re.sub(r"[^\[\]]+(?:\s*\[[\d۰-۹]{1,2}\])+", "", sent)):
        return False
    for text, marks in parts:
        clean = normalize_dari(text)
        toks = set(re.findall(rf"[{FA_LETTERS}]{{3,}}", clean))
        ok = False
        for x in (int(normalize_digits(n)) for n in re.findall(r"[\d۰-۹]{1,2}", marks)):
            if not 1 <= x <= len(docs) or len(toks) < 3:
                return False
            nums, words, evidence = docs[x - 1]
            ok = ok or (not (_numbers(clean) - nums) and len(toks & words) / len(toks) >= 0.6 and not _meaning_problem(clean, evidence))
        if not ok:
            return False
    return True


def check_answer(text: str, chunks: List[Dict[str, Any]], question: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """Keep only sentences whose citation exists and whose numbers and wording are in the cited articles."""
    rep: Dict[str, Any] = {"checked": True, "sentences_checked": 0, "sentences_kept": 0, "sentences_dropped": 0, "dropped": [], "grounded": False}
    for a, b in _IRANIAN_MONTHS.items():
        text = re.sub(rf"(\d|[۰-۹])\s+{a}(?![{FA_LETTERS}])", lambda m, b=b: f"{m.group(1)} {b}", text)
    # [2، 5] or [2, 5] -> [2][5]
    text = re.sub(r"\[([\d۰-۹]{1,2}(?:\s*[،,]\s*[\d۰-۹]{1,2})+)\]", lambda m: "".join(f"[{x.strip()}]" for x in re.split(r"[،,]", m.group(1))), text)
    text = re.sub(r"\]\s*[،,و]\s*\[", "][", text)
    docs = []
    for c in chunks:
        d = str(c.get("published_date_gregorian") or "")
        raw = f"{c.get('title_norm', '')} {c.get('chunk_text', '')} {d} {c.get('published_date_shamsi') or ''}"
        # Publication metadata does not establish a quantity in the article.
        evidence = normalize_dari(f"{c.get('title_norm', '')}\n{c.get('chunk_text', '')}")
        nums = _numbers(evidence) | set(re.findall(r"\b\d{4}\b", normalize_digits(d + " " + str(c.get("published_date_shamsi") or ""))))
        if re.search(r"سال گذشته[‌ ](?:ی )?میلادی", evidence) and d[:4].isdigit():
            nums.add(str(int(d[:4]) - 1))
        nums |= {str(v) for w, v in _NUM_WORDS.items() if re.search(rf"(?<![{FA_LETTERS}]){w}(?![{FA_LETTERS}])", raw)}
        docs.append((nums, set(re.findall(rf"[{FA_LETTERS}]{{3,}}", normalize_dari(raw))), evidence))
    kept: List[str] = []
    for line in [l.strip() for l in text.strip().split("\n") if l.strip()]:
        good: List[str] = []
        for sent in [s.strip() for s in re.split(r"(?<=[.!؟?])\s+(?!\[)", line) if s.strip()]:
            rep["sentences_checked"] += 1
            cites = [int(normalize_digits(x)) for x in re.findall(r"\[([\d۰-۹]{1,2})\]", sent)]
            valid = [x for x in cites if 1 <= x <= len(docs)]
            body = re.sub(r"\[[\d۰-۹]{1,2}\]", "", sent)
            why = ""
            if not re.search(rf"[{FA_LETTERS}]{{2,}}", body) or body.rstrip().endswith(":"):
                rep["sentences_checked"] -= 1  # a heading or a stray citation, not a claim
                continue
            if _META_REFUSAL.search(normalize_dari(body)):
                rep["sentences_checked"] -= 1
                continue
            if "[" in body or "]" in body:
                why = "malformed citation"
            elif not cites:  # the model forgot the number: attach the article that supports the sentence, if one clearly does
                toks = set(re.findall(rf"[{FA_LETTERS}]{{3,}}", normalize_dari(body)))
                score = [(len(toks & w) / max(1, len(toks)), i) for i, (n, w, _) in enumerate(docs, 1) if not (_numbers(body) - n)]
                if score and max(score)[0] >= 0.6:
                    valid = [max(score)[1]]
                    sent = re.sub(r"([.!؟]?)$", rf" [{valid[0]}]\1", sent.rstrip(), count=1)
            if not valid or (cites and len(valid) != len(cites)):
                why = "invalid citation"
            elif not why:
                clean = normalize_dari(re.sub(r"^\s*[\d۰-۹]+[.)-]\s*", "", body))
                toks = set(re.findall(rf"[{FA_LETTERS}]{{3,}}", clean))
                fits, reasons = [], []
                for x in valid:
                    nums, words, evidence = docs[x - 1]
                    bad = _numbers(_without_issue_date(clean, str(chunks[x - 1].get("published_date_gregorian") or ""), str(chunks[x - 1].get("published_date_shamsi") or ""))) - nums
                    if bad:
                        reasons.append(f"numbers not in source {x}: {sorted(bad)}")
                    elif toks and len(toks & words) / len(toks) < 0.45:
                        reasons.append(f"wording not supported by source {x}")
                    else:
                        problem = _meaning_problem(clean, evidence)
                        if problem:
                            reasons.append(problem)
                        else:
                            fits.append(x)
                if not fits and _each_part_holds(sent, docs):
                    good.append(sent)  # «... [1]، ... [2]»: every part is in the article named right after it
                    rep["sentences_kept"] += 1
                    continue
                if not fits or "negation mismatch" in reasons or "reversed participants" in reasons:
                    why = reasons[0]
                else:  # one article carries the whole sentence; citations that do not support it are removed
                    for x in set(valid) - set(fits):
                        sent = re.sub(r"\s*\[([\d۰-۹]{1,2})\]", lambda m, x=x: "" if int(normalize_digits(m.group(1))) == x else m.group(0), sent)
                    sent = re.sub(rf"([{FA_LETTERS}])\[", r"\1 [", sent)
                    valid = fits
                    sent = _attribute(sent, clean, docs[fits[0] - 1][2])
            if why:
                rep["sentences_dropped"] += 1
                rep["dropped"].append({"sentence": sent[:200], "why": why})
            else:
                good.append(anchor_time(sent, [str(chunks[x - 1].get("published_date_gregorian") or "") for x in valid]))
                rep["sentences_kept"] += 1
        if good:
            kept.append(" ".join(good))
    if not kept:
        return None, rep
    # Do not let a supported statistic for a different year answer a single-year question.
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", normalize_digits(question)))
    if len(years) == 1 and re.search(r"\bhow (?:many|much)\b|چند|چه تعداد|چه مقدار", question, re.I):
        stated = set(re.findall(r"\b(?:19|20)\d{2}\b", normalize_digits(" ".join(kept))))
        if stated and not years.intersection(stated):
            rep["dropped"].append({"sentence": " ".join(kept)[:200], "why": "wrong event year"})
            rep["sentences_dropped"] += rep["sentences_kept"]
            rep["sentences_kept"] = 0
            return None, rep
    rep["grounded"] = True
    return "\n".join(kept), rep
