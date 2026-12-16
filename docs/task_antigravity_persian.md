# Task: Persian wording and instructions

Improve the Persian that people see in Anaram. The readers are Afghan journalists, editors and researchers, many of them on a phone.
Change words only. Do not change how anything works.

## Files you may edit
| File | What to edit |
|---|---|
| `src/anaram/static/index.html` | The `fa: { … }` texts. Also the text that has no translation yet (about 165 places in the page and about 50 in its script): give each a `data-i18n` key with an `en` and an `fa` text, like the ones already there |
| `src/anaram/static/tester.js` | The `fa` texts: the welcome guide, the review buttons, the example questions |
| `src/anaram/static/review.html` | The short-task page |
| `src/anaram/static/people.html` | The `fa` texts and the Persian invitation message |
| `src/anaram/capture.py` | Only the Persian text inside `VERDICTS`, `ERROR_TYPES`, `OTHER_AI`, `BETTER`, `KINDS` and `_LOCKED_PAGE` |

## Do not touch
- `answering.py`, `graph.py`, `rag.py`, `query_parser.py`, `agent_tools.py`, `normalize.py`, `en_fa.py`, `nlp_*.py`. Their Persian words are search rules and model instructions, not screen text. Changing one word can lower accuracy.
- Anything in `data/`. Do not restart, stop or publish the app, and do not run `scripts/online.sh`.
- Keys and codes: `accurate`, `partly`, `wrong`, `invented`, `support`, `yes`, `no`, every `value="…"`, every `id`, every `data-i18n` name. Saved reviews depend on them.
- Parts in `${…}`, links and numbers inside a sentence.
- Layout, colours and the logo.

## How it should read
- Persian as written in Etilaatroz and Hasht-e Subh, not Iranian Persian and not word-for-word English. To choose between two words, search the archive and use the one these two newspapers use more.
- Short sentences, polite «شما», one idea per sentence. No technical words: no «مدل», «بازیابی», «پایپ‌لاین», «ان‌ال‌پی».
- Use one word for one thing everywhere. Starting list: پرسش، پاسخ، خبر، آرشیف، رسانه، ولایت، داوری، کار کوتاه، لینک، دعوت. Record any change to this list.
- Correct half-spaces (می‌شود، خبرها، گزارش‌های), «ی» and «ک» in Persian form, «؟» and «،», and Persian digits in Persian sentences.
- Buttons say what happens: «ساختن لینک», not «تأیید».

## Instructions for testers (most important)
A journalist who has never seen Anaram must understand within 30 seconds: what Anaram is, what to ask, how to judge an answer, and what happens to their review.
- Explain the difference between «درست است», «ناقص است» and «غلط است» with one short news example each.
- Each short task needs: what to do, one example, and what to choose when unsure.
- Say clearly that questions and reviews are saved under the person's name.
- Do not promise anything Anaram does not do.

## Work in this order, and stop after step 1
1. Write `docs/persian_wording.md`: a table with place, current text, new text, reason. Change no code yet. **Stop and let Gandom read it.**
2. After approval, put the approved texts into the files.
3. Run `.venv/bin/python -m pytest -q`. Every test must pass, including `test_persian_and_english_texts_match`.
4. Look at every page in Persian and in English, at desktop and 375 px width. Report anything cut off or still in the wrong language.

A copy of the code from before this task is in `data/backups/code_2026-12-15_before_persian.tgz`.
