/* Testers judge answers right where they read them. Needs: lastAskResult, currentLang, applyLanguage, openAskWithQuestion. */
(() => {
  const T = {
    fa: {
      ask: 'این پاسخ چگونه بود؟', hint: 'با یک کلیک ثبت می‌شود. داوری شما به نام شما نزد تیم آنارام ثبت می‌گردد.', why: 'مشکل اصلی چه بود؟', more: 'اگر پاسخ درست یا آدرس خبر را می‌دانید، اینجا بنویسید (اختیاری)', save: 'ثبت توضیح',
      saved: 'داوری شما ثبت شد. سپاس!', savedMore: 'توضیح شما ثبت شد. سپاس!', cmp: 'مقایسه با چت‌بات دیگر (اختیاری)',
      cmpHint: 'می‌توانید همین پرسش را از یک چت‌بات بدون آرشیف بپرسید یا پاسخ ChatGPT و Gemini را اینجا بگذارید و بگویید کدام پاسخ بهتر بود.',
      plain: 'پرسیدن از چت‌بات بدون آرشیف', wait: 'در حال گرفتن پاسخ…', anaram: 'آنارام', plainName: 'چت‌بات بدون آرشیف', copy: (n) => `کاپی پرسش و باز کردن ${n}`, paste: (n) => `پاسخ ${n} را اینجا بگذارید`,
      better: 'کدام پاسخ بهتر بود؟', done: (n) => `شما تا اکنون ${Number(n).toLocaleString('fa-IR')} کار کوتاه انجام داده‌اید. سپاس!`,
      cLiked: 'کدام بخش را بیشتر پسندیدید؟', cText: 'کدام بخش باید بهتر شود و چرا؟', cSend: 'فرستادن نظر', cEmpty: 'یک بخش را انتخاب کنید یا چند واژه بنویسید.', cSaved: 'نظر شما ثبت شد. سپاس!', dash: 'داشبورد',
      use: { h: 'آیا اجازه می‌دهید ببینیم از کدام بخش‌ها استفاده می‌کنید؟', p: 'این کار به ما کمک می‌کند آنارام را بهتر بسازیم. نام شما کنار این معلومات می‌آید و تنها تیم آنارام آن را می‌بیند.', more: 'چه چیزهایی ثبت می‌شود؟', yes: 'اجازه می‌دهم', no: 'اجازه نمی‌دهم', fail: 'ثبت نشد. لطفاً دوباره تلاش کنید.', close: 'بستن', title: 'داده‌ها و حریم خصوصی شما', choice: 'انتخاب شما',
        on: 'شما اجازه داده‌اید.', off: 'شما اجازه نداده‌اید. چیزی از استفاده شما ثبت نمی‌شود و آنچه پیش‌تر ثبت شده بود، پاک شده است.', unset: 'هنوز انتخاب نکرده‌اید. تا آن زمان چیزی از استفاده شما ثبت نمی‌شود.', admin: 'استفاده مدیران ثبت نمی‌شود.',
        parts: [['آنچه برای آزمایش ثبت می‌شود', 'نام شما در دعوت و زمان آخرین بازدید', 'پرسش‌های شما و پاسخ‌های آنارام', 'داوری‌ها، نظرها و کارهای کوتاه شما'],
          ['آنچه تنها با اجازه شما ثبت می‌شود', 'بخش‌هایی که باز می‌کنید و زمانی که در هر بخش می‌مانید', 'جست‌وجوها، خبرها و لینک‌های منبعی که باز می‌کنید و فایل‌هایی که بارگیری می‌کنید', 'زبان سایت و نوع دستگاه: تلفن، تبلت یا کمپیوتر'],
          ['آنچه در این معلومات ثبت نمی‌کنیم', 'آدرس IP، محل شما و آنچه در سایت‌های دیگر انجام می‌دهید'],
          ['چه کسی می‌بیند و تا چه وقت', 'تنها تیم آنارام این معلومات را می‌بیند. معلومات استفاده از سایت پس از ۱۸۰ روز پاک می‌شود. اگر اجازه خود را پس بگیرید، فوراً پاک می‌شود.'],
          ['حق شما', 'هر وقت خواستید می‌توانید نسخه‌ای از معلومات خود را بخواهید، یا بخواهید آن را اصلاح یا پاک کنیم. به info@gandomai.com بنویسید.']] }, guide: 'راهنمای آزمایش', people: 'دعوت‌ها', tasks: 'کارهای کوتاه', next: 'پرسش دیگری بپرسید، یا', tasksLink: 'یک کار کوتاه انجام دهید',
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
      better: 'Which was better?', done: (n) => `You have done ${n} short ${n === 1 ? 'task' : 'tasks'} so far. Thank you!`,
      cLiked: 'Which section did you like most?', cText: 'Which section needs more work, and why?', cSend: 'Send comment', cEmpty: 'Choose a section or write a few words.', cSaved: 'Your comment is saved. Thank you!', dash: 'Dashboard',
      use: { h: 'May we see which sections you use?', p: 'It helps us make Anaram better. The records carry your name, and only the Anaram team sees them.', more: 'What is saved?', yes: 'Allow', no: 'Do not allow', fail: 'That was not saved. Please try again.', close: 'Close', title: 'Your data and privacy', choice: 'Your choice',
        on: 'You have allowed this.', off: 'You have not allowed this. Nothing about your use is saved, and earlier records have been deleted.', unset: 'You have not chosen yet. Until you do, nothing about your use is saved.', admin: 'Admins’ use is not saved.',
        parts: [['Saved for the test', 'The name on your invitation and the time of your last visit', 'Your questions and Anaram’s answers', 'Your judgements, comments and short tasks'],
          ['Saved only if you allow it', 'The sections you open and how long you stay in each', 'Your searches, the articles and source links you open, and the files you download', 'The site language and the type of device: phone, tablet or computer'],
          ['Not saved in these records', 'Your IP address, your location and anything you do on other websites'],
          ['Who sees it, and for how long', 'Only the Anaram team. Usage records are deleted after 180 days, or at once if you withdraw your permission.'],
          ['Your rights', 'You can ask for a copy of your data, or ask us to correct or delete it, at any time. Write to info@gandomai.com.']] }, guide: 'Guide', people: 'Invitations', tasks: 'Short tasks', next: 'Ask your next question, or', tasksLink: 'do a short task',
      g: { h: 'Welcome. Your part is simple.', p: 'Anaram answers from more than 100,000 articles by Etilaatroz and Hasht-e Subh, from 2014 to today. We want to know where it gets things wrong, and you know this better than anyone.',
        s: ['Ask a question the way you would in your daily work, in Persian (Afghanistan) or English.', 'Read the answer, then say below it whether it was right, incomplete or wrong.', 'If it was wrong, say why in one sentence. These notes are what improve Anaram.'],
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
  const PARTS = { fa: { ask: 'پرسش', tasks: 'کارهای کوتاه', atlas: 'نقشه ولایت‌ها', charts: 'نمودارها', network: 'شبکه نام‌ها', archive: 'جست‌وجو در آرشیف', workspace: 'میز کار' }, en: { ask: 'Ask', tasks: 'Short tasks', atlas: 'Province map', charts: 'Charts', network: '3D network', archive: 'Archive search', workspace: 'Workspace' } };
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

  function homePage() { // the short tasks and "Support us" on the home page
    document.getElementById('tasks-done').textContent = me.labels ? ' ' + t().done(me.labels) : '';
    const s = t(), box = document.getElementById('comment-box'), toggle = document.getElementById('comment-toggle');
    const old = box.querySelector('textarea')?.value || '', x = { liked: null, improve: '' };
    const ta = el('textarea', null, 'input'); ta.id = 'comment-text'; ta.dir = 'auto'; ta.maxLength = 3000; ta.value = old;
    const lb = el('label', s.cText); lb.htmlFor = 'comment-text';
    const msg = el('span', '', 'tr-ok'); msg.setAttribute('role', 'status');
    const say = (txt, err) => { msg.textContent = txt; msg.className = err ? 'tr-err' : 'tr-ok'; };
    const parts = choice(Object.entries(PARTS[lang()]), (v) => { x.liked = v; }); parts.setAttribute('role', 'group'); parts.setAttribute('aria-label', s.cLiked);
    const send = btn(s.cSend, async () => {
      x.improve = ta.value.trim();
      if (!x.liked && !x.improve) return say(s.cEmpty, true);
      send.disabled = true;
      try { await api('/api/site-comment', x); ta.value = ''; x.liked = null; parts.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', 'false')); say(s.cSaved); } catch (e) { say(e.message, true); }
      send.disabled = false;
    }, 'main');
    box.replaceChildren(el('strong', s.cLiked), parts, lb, ta, row(send, msg));
    toggle.onclick = () => { box.hidden = !box.hidden; toggle.setAttribute('aria-expanded', String(!box.hidden)); if (!box.hidden) parts.querySelector('button').focus(); };
  }

  // ---- usage, only after a yes (see anaram/usage.py for what is saved)
  let agreed = null, queue = [], now = null, since = 0, touched = Date.now();
  function track(kind, detail = '', seconds = 0) {
    if (!agreed) return;
    queue.push({ kind, detail: String(detail).slice(0, 200), seconds });
    if (queue.length > 15) flush();
  }
  function flush() {
    if (!agreed || !queue.length) return;
    navigator.sendBeacon('/api/usage', new Blob([JSON.stringify({ events: queue.splice(0, 40), lang: lang() })], { type: 'application/json' }));
  }
  const leave = () => { if (now && since >= 2) track('section', now, Math.min(since, 7200)); since = 0; };
  const enter = (name) => { if (name !== now) { leave(); now = name; } };
  const section = () => document.querySelector('.workspace.active')?.id.replace('ws-', '');
  ['pointerdown', 'keydown', 'scroll', 'pointermove'].forEach((e) => addEventListener(e, () => { touched = Date.now(); }, { passive: true }));
  setInterval(() => { if (!document.hidden && Date.now() - touched < 60000) since += 1; }, 1000); // reading time, not an open tab
  document.addEventListener('visibilitychange', () => { if (document.hidden) { leave(); flush(); } });
  const after = (name, fn) => { const f = window[name]; window[name] = function (...x) { const r = f.apply(this, x); fn(...x); return r; }; };
  after('showWorkspace', (id) => enter(id));
  const searched = () => { const q = document.getElementById('arc-q').value.trim(); if (q) track('search', q); }; // only what the person searched, not the page's own first search
  document.getElementById('arc-search-btn').addEventListener('click', searched);
  document.getElementById('arc-q').addEventListener('keydown', (e) => { if (e.key === 'Enter') searched(); });
  after('openReader', () => setTimeout(() => track('article', document.getElementById('reader-title').textContent), 1500));
  document.getElementById('reader-wayback').addEventListener('click', () => track('source', document.getElementById('reader-title').textContent));
  for (const k of ['csv', 'jsonl']) document.getElementById('arc-export-' + k).addEventListener('click', () => track('download', k.toUpperCase()));
  async function choose(yes) {
    if (!yes) queue = [];
    await api('/api/usage/consent', { agreed: yes });
    const before = agreed; agreed = yes;
    document.getElementById('usage-ask')?.remove();
    if (yes && !before) { now = section(); since = 0; track('visit'); flush(); }
  }
  function askUsage() { // a question, not a wall: the site works the same either way
    if (document.getElementById('usage-ask')) return;
    const s = t().use, b = el('aside', null, 'usage-ask'); b.id = 'usage-ask'; b.dir = dir(); b.setAttribute('aria-label', s.h);
    const more = el('button', s.more, 'tr-link'); more.type = 'button'; more.onclick = privacy;
    const p = el('p', s.p + ' '); p.append(more);
    const text = el('div'); text.append(el('strong', s.h), p);
    const err = () => p.append(el('span', ' ' + s.fail, 'tr-err'));
    b.append(text, row(btn(s.yes, () => choose(true).catch(err)), btn(s.no, () => choose(false).catch(err))));
    document.body.append(b);
  }
  function privacy() {
    document.querySelector('dialog.tr-guide')?.remove();
    const s = t().use, d = el('dialog', null, 'tr-guide'); d.dir = dir(); d.setAttribute('aria-labelledby', 'pv-h');
    const i = el('div'), h = el('h2', s.title); h.id = 'pv-h'; i.append(h);
    s.parts.forEach(([x, ...lines]) => { i.append(el('h3', x)); if (lines.length === 1) i.append(el('p', lines[0])); else { const u = el('ul'); lines.forEach((l) => u.append(el('li', l))); i.append(u); } });
    const state = el('p', me?.role === 'admin' ? s.admin : agreed === null ? s.unset : agreed ? s.on : s.off); state.setAttribute('role', 'status');
    i.append(el('h3', s.choice), state);
    const pickOne = (yes) => choose(yes).then(() => { state.textContent = yes ? s.on : s.off; }).catch(() => { state.textContent = s.fail; });
    const buttons = me && me.role !== 'admin' ? [btn(s.yes, () => pickOne(true)), btn(s.no, () => pickOne(false))] : [];
    i.append(row(...buttons, btn(s.close, () => d.close())));
    d.append(i); document.body.append(d); d.onclose = () => d.remove(); d.showModal(); d.scrollTop = 0;
  }
  document.getElementById('privacy-open').onclick = privacy;

  window.resetExpertReviewUI = render; // called by the Ask page after every answer
  const base = window.applyLanguage;
  window.applyLanguage = (l) => { base(l); localStorage.setItem('anaram_lang', l); nav(); if (me) homePage(); render(); if (document.getElementById('usage-ask')) { document.getElementById('usage-ask').remove(); askUsage(); } };
  function nav() {
    if (!me) return;
    let g = document.getElementById('tr-nav');
    if (!g) { g = el('button', null, 'nav-btn'); g.id = 'tr-nav'; g.type = 'button'; g.onclick = guide; document.querySelector('.nav-pills').append(g); }
    g.textContent = t().guide;
    if (me.role !== 'admin') return;
    let p = document.getElementById('tr-people');
    if (!p) { p = el('button', null, 'nav-btn'); p.id = 'tr-people'; p.type = 'button'; p.onclick = () => { location.href = '/people'; }; g.before(p); }
    p.textContent = t().people;
    let b = document.getElementById('tr-dash');
    if (!b) { b = el('button', null, 'nav-btn'); b.id = 'tr-dash'; b.type = 'button'; b.onclick = () => { location.href = '/dashboard'; }; p.before(b); }
    b.textContent = t().dash;
  }
  (async () => {
    try { me = await api('/api/capture/me'); } catch { // ordinary visitors see nothing of this
      document.getElementById('short-tasks').hidden = true; return;
    }
    homePage();
    const welcome = new URLSearchParams(location.search).has('welcome');
    const saved = localStorage.getItem('anaram_lang') || (welcome ? 'fa' : null);
    if (saved && saved !== currentLang) window.applyLanguage(saved); else nav();
    if (welcome) history.replaceState(null, '', location.pathname);
    if (welcome || !localStorage.getItem('anaram_guide_seen')) guide();
    render();
    const c = await api('/api/usage/consent').catch(() => null);
    if (!c || !c.ask) return;
    if (c.agreed) { agreed = true; now = section(); track('visit'); flush(); } else if (c.agreed === false) agreed = false;
    else { const open = document.querySelector('dialog.tr-guide'); if (open) open.addEventListener('close', askUsage); else askUsage(); }
  })();
})();
