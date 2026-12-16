# Task for Codex: redesign the Home tab of Anaram

Anaram (آنارام) is an Afghan Persian news archive with an AI that answers questions from it. Its users are journalists, researchers, policy makers and NGOs. The owner is not happy with the current look of the Home tab. You are free to change its layout, colours, type, images and motion. The content and the working parts listed below must stay.

## Before you start

- **Work in this local folder, not from GitHub.** The current Home tab has not been committed, so the GitHub copy is older and lacks several sections.
- **The site is live while you work.** Files in `src/anaram/static/` are served straight from disk, and invited testers use the site. Every save to `index.html` is public at once. Design in a separate draft file first and replace the Home tab only when the owner approves.
- **Do not run** `git checkout`, `git restore`, `git reset`, `git stash` or `git clean`. A great deal of uncommitted work would be lost. Do not commit or push; the GitHub repository is public.
- The site runs at `http://127.0.0.1:8000`. HTML, CSS and JS changes need only a page reload, not a restart.

## Files

| File | What is in it |
|---|---|
| `src/anaram/static/index.html` | The whole app, about 4,900 lines. Home is `<section id="ws-home">`, around lines 1082–1239. The texts are in `I18N`, with an `en` and an `fa` part. |
| `src/anaram/static/home.css` | Styles for the short tasks' spacing, moving cards and About us. **It also holds site-wide heading and word spacing, and the styles of the privacy question (`.usage-ask`). Do not delete the file.** |
| `src/anaram/static/home.js` | Moves the cards. |
| `src/anaram/static/tester.js` | Comment form, task counter, privacy question and extra menu buttons. |
| `anaram-design.css`, `anaram-editorial.css`, `tester.css` (same folder) | Shared styles. They affect every tab, and some Home styles are in them too. |

Plain HTML, CSS and JavaScript: no framework and no build step. Please limit style changes to `#ws-home`, so the other tabs stay as they are.

## Order of the sections (decided by the owner)

1. Opening section with the question box
2. The archive at a glance
3. Short tasks
4. A research desk for Afghan media, as moving cards
5. Support us, with three ways: questions and comments, short tasks, funding
6. About us, always last, with the Gandom AI logo

The owner's rules:

- The cards move on their own, and each one has its own animation. **No pause button and no arrows.** They may wait while someone points at them or uses the keyboard.
- Do not bring back "Inside the Anaram model" or "From a lead to a citable source".
- No prices and no "Free", "Pro" or plan wording.
- Headings need clear space between words, and between a heading and the line below it. Tight letter spacing made whole sub-headings look like one word.
- Do not show testers' questions, judgements or comments anywhere public. They belong only on `/dashboard`.
- Do not invent facts about Gandom AI. The owner will send the text.

## Parts that must keep working

Keep these `id`s, because scripts use them:

`ws-home`, `landing-question-form`, `landing-question-input`, `archive-metrics`, `kpi-articles-wrap`, `kpi-articles`, `kpi-articles-accessible`, `year-readout`, `annual-bars`, `short-tasks`, `tasks-done`, `tour` (with `.tour-card` inside), `comment-toggle`, `comment-box`, `support-email`, `privacy-open`

Also keep `support-us`, `about-us`, and the classes `landing-hero` and `archive-strip`; the tests check the section order with them.

- The question box opens Ask with the typed question.
- Cards open `openExploreSub('atlas' | 'charts' | 'network' | 'archive' | 'events')` and `switchWorkspace('prolab')`.
- Task cards link to `/review?kind=support`, `relevant`, `event_pair` and `quote_speaker`. "Write a hard question" links to `/review?write=1`.
- "Your data and privacy" must stay on Home. Testers use it to change their choice about usage tracking.
- The funding contact is `info@gandomai.com`.

## Two languages

- Every text needs a `data-i18n` key that exists in both `en` and `fa`. A test fails if one is missing.
- Persian runs right to left. Check the layout, the direction of movement and the arrows in both languages.
- Never use letter spacing on Persian text; it breaks the joined letters.
- Use Afghan Persian wording from `docs/persian_wording.md`: پرسش، پاسخ، خبر، آرشیف، ولایت، داوری، لینک، کاپی.

## Design material already here

- Images in `src/anaram/static/`: `gandom-ai.webp` (dark background), `anaram-logo-home.webp`, `anaram-archive-studio.webp`, `anaram-aperture.webp`.
- Fonts now in use: Plus Jakarta Sans for English and Vazirmatn for Persian.
- Colour names are defined at the top of `index.html`, such as `--paper`, `--midnight`, `--sage-deep` and `--rosewood`.

## Finished means

- It looks right at 1280 px and 375 px wide, in both languages, with no sideways scrolling.
- Everything works by keyboard, text is easy to read against its background, and motion stops for people who have chosen reduced motion.
- Every button and link listed above has been clicked and works, with no errors in the browser console.
- `.venv/bin/python -m pytest -q` passes (134 tests at the time of writing).
