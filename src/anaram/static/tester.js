/* Testers judge answers right where they read them. Needs: lastAskResult, currentLang, applyLanguage, openAskWithQuestion. */
(() => {
  const T = {
    fa: {
      ask: 'این پاسخ چگونه بود؟', hint: 'با یک کلیک ثبت می‌شود. داوری شما به نام شما نزد تیم آنارام ثبت می‌گردد.', why: 'مشکل اصلی چه بود؟', more: 'اگر پاسخ درست یا آدرس خبر را می‌دانید، اینجا بنویسید (اختیاری)', save: 'ثبت توضیح',
      saved: 'داوری شما ثبت شد. سپاس!', savedMore: 'توضیح شما ثبت شد. سپاس!', cmp: 'مقایسه با چت‌بات دیگر (اختیاری)',
      cmpHint: 'می‌توانید همین پرسش را از یک چت‌بات بدون آرشیف بپرسید یا پاسخ ChatGPT و Gemini را اینجا بگذارید و بگویید کدام پاسخ بهتر بود.',
      plain: 'پرسیدن از چت‌بات بدون آرشیف', wait: 'در حال گرفتن پاسخ…', anaram: 'آنارام', plainName: 'چت‌بات بدون آرشیف', copy: (n) => `کاپی پرسش و باز کردن ${n}`, paste: (n) => `پاسخ ${n} را اینجا بگذارید`,
      better: 'کدام پاسخ بهتر بود؟', guide: 'راهنمای آزمایش', people: 'دعوت‌ها', tasks: 'کارهای کوتاه', next: 'پرسش دیگری بپرسید، یا', tasksLink: 'یک کار کوتاه انجام دهید',
      g: { h: 'به آزمایش آنارام خوش آمدید', p: 'آنارام به پرسش‌های شما از روی بیش از ۱۰۰ هزار خبر آرشیف اطلاعات روز و ۸صبح (۲۰۱۴ تا امروز) پاسخ می‌دهد و لینک خبر منبع را نشان می‌دهد. هدف این آزمایش پیدا کردن اشتباه‌های آنارام با کمک شماست.',
        s: [
          'پرسش خود را به فارسی افغانستان یا انگلیسی بپرسید، همان‌گونه که در کار روزانه خبری می‌پرسید.',
          'پاسخ و لینک خبرهای منبع را ببینید و زیر پاسخ با یک کلیک داوری کنید.',
          'اگر پاسخ ناقص یا غلط بود، در یک جمله دلیل آن را بنویسید تا خطاها در نسخه بعدی برطرف شود.'
        ],
        vh: 'تفاوت «درست است»، «ناقص است» و «غلط است» چیست؟',
        v: [
          'درست است: نکته اصلی درست است و با خبر منبع می‌خواند. نمونه: شمار کشته‌ها و تاریخ انفجار دقیقاً مطابق خبر منبع است.',
          'ناقص است: آنچه گفته درست است، ولی بخش مهمی از پرسش یا خبر جا افتاده است. نمونه: محل و تاریخ درست است، ولی شمار زخمی‌ها یا واکنش طرف دیگر نیامده است.',
          'غلط است: نام، عدد، تاریخ یا علت نادرست است یا مطلبی از خود ساخته است. نمونه: نوشته «۱۵ تن کشته شدند» در حالی که در خبر «۸ تن» آمده است.'
        ],
        kh: 'چه پرسش‌هایی بیشتر کمک می‌کند؟', kp: 'پرسش‌های سخت و مشخص بیشتر خطاها را آشکار می‌کند. می‌توانید با یکی از این نمونه‌ها شروع کنید:',
        priv: 'ثبت نام و حریم خصوصی',
        w: 'پرسش‌ها و داوری‌های شما به نام شما نزد تیم آنارام ثبت می‌شود تا خطاها اصلاح گردد. لطفاً نام منبع محرمانه یا معلومات شخصی کسی را ننویسید.', go: 'شروع آزمایش', later: 'این راهنما همیشه از دکمه «راهنمای آزمایش» در بالا باز می‌شود.' },
      tries: [['رویدادی که خودتان پوشش داده‌اید', 'حمله بر شفاخانه نسایی ولادی در دشت برچی چه وقت رخ داد و چند قربانی گرفت؟'], ['یک روز مشخص', 'در ۲۴ اسد ۱۴۰۰ در کابل چه رخ داد؟'], ['یک شمار دقیق در یک سال', 'در سال ۱۳۹۹ چند خبر درباره انفجار در آرشیف نشر شده است؟'], ['سخن یک شخص در گذر زمان', 'ذبیح‌الله مجاهد درباره مکاتب دختران چه گفته است؟'],
        ['مقایسه دو دوره', 'پوشش خبری مهاجران پیش و پس از ۲۰۲۱ را مقایسه کنید'], ['رویدادی که هرگز رخ نداده (آزمون خطای ساختگی)', 'قطار سریع‌السیر کابل به هرات چه وقت افتتاح شد؟']],
    },
    en: {
      ask: 'Was this answer right?', hint: 'One click is enough. It saves by itself.', why: 'What was the problem?', more: 'If you know it, add the right answer or where it was reported (optional)', save: 'Save details',
      saved: 'Saved. Thank you!', savedMore: 'Your note is saved. Thank you!', cmp: 'Compare with another AI',
      cmpHint: 'Ask the same question to an ordinary AI that does not have the news archive, or bring an answer from ChatGPT or Gemini. Then tell us which is better.',
      plain: 'Ask an AI without the archive', wait: 'Asking…', anaram: 'Anaram', plainName: 'AI without the archive', copy: (n) => `Copy question and open ${n}`, paste: (n) => `Paste the answer from ${n}`,
      better: 'Which was better?', guide: 'Guide', people: 'Invitations', tasks: 'Short tasks', next: 'Ask your next question, or', tasksLink: 'do a short task',
      g: { h: 'Welcome. Your part is simple.', p: 'Anaram answers from more than 100,000 articles by Etilaatroz and Hasht-e Subh, from 2014 to today. We want to know where it gets things wrong, and you know this better than anyone.',
        s: ['Ask a question the way you would in your daily work, in Afghan Persian or English.', 'Read the answer, then say below it whether it was right, incomplete or wrong.', 'If it was wrong, say why in one sentence. These notes are what improve Anaram.'],
        vh: 'How to choose Right, Incomplete or Wrong',
        v: [
          'Right: The main point matches the cited news report (e.g., exact casualty figure and date).',
          'Incomplete: What it says is accurate, but an important part of the question or report is missing.',
          'Wrong: A name, number, date or cause is wrong, or something is invented outside the news.'
        ],
        kh: 'Which questions help most?', kp: 'Easy questions teach us little. Try these:', priv: 'Privacy', w: 'Your questions and notes are stored with your name for the Anaram team. Please do not write the names of confidential sources or anyone’s personal details.', go: 'Start', later: 'You can reopen this from “Guide” at any time.' },
      tries: [['An event you covered yourself', 'The attack on the maternity hospital in Dasht-e-Barchi'], ['One exact day', 'What happened on 15 August 2021?'], ['An exact number', 'How many articles in 2020 mention explosions?'], ['What one person said over time', 'What has Zabihullah Mujahid said about girls’ schools?'],
        ['Two periods compared', 'Compare coverage of refugees before and after 2021'], ['Something that never happened, to see if it is fooled', 'When did the Kabul to Herat high-speed train open?']],
    },
  };
  const EN_LABELS = { accurate: 'Right', partly: 'Incomplete', wrong: 'Wrong', invented: 'It made something up', missing: 'It was reported, but not found', irrelevant_source: 'Sources are unrelated', wrong_detail: 'Wrong name, number or date', not_important: 'Missed the more important news', language: 'Language is not natural', unsafe: 'It could endanger someone', other: 'Something else' };
  const BETTER = { fa: { anaram: 'آنارام', other: 'پاسخ دیگر', same: 'هر دو یکسان‌اند', neither: 'هیچ‌کدام خوب نبود' }, en: { anaram: 'Anaram', other: 'The other one', same: 'No difference', neither: 'Neither' } };
  const SITES = { chatgpt: ['ChatGPT', 'https://chatgpt.com/'], gemini: ['Gemini', 'https://gemini.google.com/app'] };
  const lang = () => (currentLang === 'fa' ? 'fa' : 'en'), t = () => T[lang()], dir = () => (lang() === 'fa' ? 'rtl' : 'ltr');
  const el = (tag, txt, cls) => { const e = document.createElement(tag); if (txt != null) e.textContent = txt; if (cls) e.className = cls; return e; };
  const btn = (txt, fn, cls = '') => { const b = el('button', txt, 'tr-btn ' + cls); b.type = 'button'; b.onclick = () => fn(b); return b; };
  const row = (...x) => { const r = el('div', null, 'tr-row'); r.append(...x); return r; };
  const pick = (b) => { for (const x of b.parentNode.children) if (x.hasAttribute?.('aria-pressed')) x.setAttribute('aria-pressed', x === b); };
  const choice = (items, fn, bad = () => false) => row(...items.map(([v, l]) => { const b = btn(l, (b) => { pick(b); fn(v); }, bad(v) ? 'no' : ''); b.setAttribute('aria-pressed', 'false'); return b; }));
  async function api(url, body) {
    const r = await fetch(url, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
    let d = {}; try { d = await r.json(); } catch {}
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'خطا رخ داد. لطفاً دوباره تلاش کنید.');
    return d;
  }
  let me = null;

  function render() {
    const box = document.getElementById('tester-review'), res = lastAskResult;
    if (!box) return;
    box.replaceChildren();
    if (!me || !res?.answer_id) return;
    const s = t(), w = el('section', null, 'tr'); w.dir = dir();
    const state = { answer_id: res.answer_id, verdict: null, error_type: null, severity: 2, corrected_answer: '' };
    const label = (k, fa) => (lang() === 'fa' ? fa : EN_LABELS[k] || fa);
    const msg = el('span', '', 'tr-ok'); msg.setAttribute('role', 'status');
    const say = (txt, err) => { msg.textContent = txt; msg.className = err ? 'tr-err' : 'tr-ok'; };
    const send = async (ok) => { try { await api('/api/review', state); say(ok); } catch (e) { say(e.message, true); } };
    const why = el('div'); why.hidden = true;
    const ta = el('textarea'); ta.dir = 'auto'; ta.id = 'tr-fix';
    const lb = el('label', s.more); lb.htmlFor = 'tr-fix';
    why.append(el('label', s.why), choice(Object.entries(me.error_types).map(([k, v]) => [k, label(k, v)]), (v) => { state.error_type = v; send(s.saved); }), lb, ta, row(btn(s.save, () => { state.corrected_answer = ta.value; send(s.savedMore); }, 'main')));
    w.append(el('h3', s.ask), el('p', s.hint), choice(Object.entries(me.verdicts).map(([k, v]) => [k, label(k, v)]), (v) => { state.verdict = v; if (v === 'accurate') state.error_type = null; why.hidden = v === 'accurate'; send(s.saved); }, (v) => v === 'wrong'), msg, why);

    // comparison
    const cmp = el('div'), area = el('div');
    const judge = (name, getText) => {
      const m = el('span', '', 'tr-ok'); m.setAttribute('role', 'status');
      return [el('label', s.better), choice(Object.entries(BETTER[lang()]), async (v) => { try { await api('/api/compare', { answer_id: res.answer_id, other_name: name, better: v, other_answer: getText() }); m.textContent = s.saved; m.className = 'tr-ok'; } catch (e) { m.textContent = e.message; m.className = 'tr-err'; } }), m];
    };
    const plain = btn(s.plain, async (b) => {
      b.disabled = true; b.textContent = s.wait;
      try {
        const d = await api('/api/compare/plain', { answer_id: res.answer_id });
        const two = el('div', null, 'tr-two');
        for (const [n, x] of [[s.anaram, res.answer], [s.plainName, d.answer]]) { const c = el('div'); c.append(el('strong', n)); const body = el('div', x); body.dir = 'auto'; c.append(body); two.append(c); }
        area.replaceChildren(two, ...judge('plain', () => ''));
      } catch (e) { area.replaceChildren(el('p', e.message, 'tr-err')); }
      b.disabled = false; b.textContent = s.plain;
    });
    const outside = Object.entries(SITES).map(([k, [n, url]]) => btn(s.copy(n), async () => {
      const tab = window.open(url, '_blank', 'noopener'); void tab;
      try { await navigator.clipboard.writeText(res.question); } catch {}
      const x = el('textarea'); x.dir = 'auto'; x.id = 'tr-paste'; const l = el('label', s.paste(n)); l.htmlFor = 'tr-paste';
      area.replaceChildren(l, x, ...judge(k, () => x.value));
    }));
    cmp.append(el('hr', null, 'tr-sep'), el('h3', s.cmp), el('p', s.cmpHint), row(plain, ...outside), area);
    const foot = el('p'); const a = el('a', s.tasksLink); a.href = '/review'; foot.append(s.next + ' ', a, ' · ');
    const g = el('button', s.guide, 'tr-link'); g.type = 'button'; g.onclick = guide; foot.append(g);
    w.append(cmp, el('hr', null, 'tr-sep'), foot);
    box.append(w);
  }

  function guide() {
    document.querySelector('dialog.tr-guide')?.remove();
    const s = t(), d = el('dialog', null, 'tr-guide'); d.dir = dir(); d.setAttribute('aria-labelledby', 'tr-gh');
    const i = el('div'), h = el('h2', s.g.h); h.id = 'tr-gh';
    const ol = el('ol'); s.g.s.forEach((x) => ol.append(el('li', x)));
    const ul = el('ul'); (s.g.v || []).forEach((x) => ul.append(el('li', x)));
    const tries = el('div', null, 'tr-try');
    s.tries.forEach(([k, q]) => { const b = el('button', k); b.type = 'button'; b.append(el('small', q)); b.onclick = () => { d.close(); openAskWithQuestion(q); }; tries.append(b); });
    i.append(h, el('p', s.g.p), ol, el('h3', s.g.vh), ul, el('h3', s.g.kh), el('p', s.g.kp), tries, el('h3', s.g.priv), el('p', s.g.w), row(btn(s.g.go, () => { d.close(); openAskWithQuestion(''); }, 'main'), el('span', s.g.later)));
    d.append(i); document.body.append(d); d.onclose = () => { localStorage.setItem('anaram_guide_seen', '1'); d.remove(); };
    d.showModal(); d.scrollTop = 0;
  }

  async function progress() { // admins: what testers have said so far, on the Methods page
    const box = document.getElementById('expert-reviews-summary');
    if (!box || me?.role !== 'admin') return;
    const d = await api('/api/capture/progress'), n = (k) => d.verdicts[k] || 0;
    const isFa = lang() === 'fa';
    const num = (v) => (isFa ? Number(v).toLocaleString('fa-IR') : String(v));
    const lbl = (map, k) => (isFa ? (map?.[k] || k) : (EN_LABELS[k] || k));
    const summary = isFa
      ? `${num(d.asked)} پرسش پرسیده‌شده · ${num(n('accurate'))} درست · ${num(n('partly'))} ناقص · ${num(n('wrong'))} غلط`
      : `${d.asked} questions asked · ${n('accurate')} right · ${n('partly')} incomplete · ${n('wrong')} wrong`;
    box.replaceChildren(el('p', summary));
    d.recent.slice(0, 12).forEach((r) => {
      const c = el('div', null, 'article-card'); c.style.cssText = 'cursor:default;margin-top:8px'; const q = el('strong', r.question); q.dir = 'auto'; const p = el('div', [r.corrected_answer, r.note].filter(Boolean).join(' — ')); p.dir = 'auto';
      c.append(el('small', `${r.name} · ${lbl(me.verdicts, r.verdict)}${r.error_type ? ' · ' + lbl(me.error_types, r.error_type) : ''}`), el('br'), q, p); box.append(c);
    });
  }

  window.resetExpertReviewUI = render; // called by the Ask page after every answer
  const base = window.applyLanguage;
  window.applyLanguage = (l) => { base(l); localStorage.setItem('anaram_lang', l); nav(); render(); progress().catch(() => {}); };
  function nav() {
    if (!me) return;
    let g = document.getElementById('tr-nav');
    if (!g) { g = el('button', null, 'nav-btn'); g.id = 'tr-nav'; g.type = 'button'; g.onclick = guide; document.querySelector('.nav-pills').append(g); }
    g.textContent = t().guide;
    if (me.role !== 'admin') return;
    let p = document.getElementById('tr-people');
    if (!p) { p = el('button', null, 'nav-btn'); p.id = 'tr-people'; p.type = 'button'; p.onclick = () => { location.href = '/people'; }; g.before(p); }
    p.textContent = t().people;
  }
  (async () => {
    try { me = await api('/api/capture/me'); } catch { return; } // ordinary visitors see nothing of this
    const welcome = new URLSearchParams(location.search).has('welcome');
    const saved = localStorage.getItem('anaram_lang') || (welcome ? 'fa' : null);
    if (saved && saved !== currentLang) window.applyLanguage(saved); else nav();
    if (welcome) history.replaceState(null, '', location.pathname);
    if (welcome || !localStorage.getItem('anaram_guide_seen')) guide();
    render(); progress().catch(() => {});
  })();
})();
