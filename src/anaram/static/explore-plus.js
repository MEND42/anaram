/* Explore > Charts and Explore > 3D network. Data: /api/explore/*.json (scripts/build_explore.py). Every mark opens the articles behind it. */
(() => {
  const T = {
    fa: {
      ch: 'آرشیف در چند نمودار', chp: 'ببینید خبرهای افغانستان از ۲۰۱۴ تا امروز چه تغییری کرده است. روی هر نام، خط یا خانه کلیک کنید تا خبرهای آن را بخوانید.',
      before: 'پیش از آگست ۲۰۲۱', after: 'پس از آگست ۲۰۲۱', aug: 'آگست ۲۰۲۱', of100: 'در هر ۱۰۰ خبر',
      race: 'کدام نام‌ها هر سال بیشتر در خبرها بودند؟', racep: 'شمار خبرهایی که هر نام در آن آمده است، در هر ۱۰۰ خبر همان سال.', play: 'پخش', pause: 'توقف', year: 'سال',
      cmp: 'نام‌ها و واژه‌ها را مقایسه کنید', cmpp: 'تا چهار نام یا واژه را انتخاب کنید و ببینید هر سال در چند خبر از هر ۱۰۰ خبر آمده‌اند.', add: 'نام یا واژه بنویسید', addb: 'افزودن', full: 'تنها چهار خط جا دارد. نخست یکی را بردارید.', none: 'این واژه در آرشیف پیدا نشد.', remove: 'برداشتن', table: 'دیدن عددها در جدول',
      th: 'موضوع‌ها از ۲۰۱۴ تا امروز', thp: 'هر خانه نشان می‌دهد از هر ۱۰۰ خبر، چند خبر درباره آن موضوع بوده است. بلندی هر نمودار بر اساس همان موضوع است.', peak: 'بیشترین',
      db: 'چه چیزی پس از آگست ۲۰۲۱ تغییر کرد؟', dbp: 'بیشترین تغییرها در هر ۱۰۰ خبر.', k: { theme: 'موضوع‌ها', person: 'افراد', group: 'نهادها و گروه‌ها', country: 'کشورها', province: 'ولایت‌ها' },
      ht: 'نام هر ولایت، سال به سال', htp: 'هر خانه نشان می‌دهد نام ولایت در چند خبر از هر ۱۰۰ خبر آن سال آمده است.', more: 'یا بیشتر',
      arts: (n) => `${n} خبر`, newest: (n, m) => `${n} خبر پیدا شد. ${m} خبر از آن‌ها:`, ask: 'از آنارام درباره این بپرسید', close: 'بستن', load: 'در حال آوردن…', fail: 'این بخش باز نشد. لطفاً صفحه را دوباره باز کنید.', noart: 'خبری پیدا نشد.', and: 'و',
      q1: (a, y) => (y ? `در سال ${y} درباره ${a} چه خبرهای مهمی منتشر شد؟` : `مهم‌ترین خبرها درباره ${a} چیست؟`), q2: (a, b) => `در خبرها درباره ${a} و ${b} چه آمده است؟`,
      net: 'شبکه سه‌بعدی نام‌ها', netp: 'هر دایره یک نام است و هر خط نشان می‌دهد دو نام در تیتر یا آغاز یک خبر با هم آمده‌اند. شبکه را بچرخانید و روی یک نام کلیک کنید.',
      per: { all: 'همه سال‌ها', a: '۲۰۱۴ تا ۲۰۱۷', b: '۲۰۱۸ تا آگست ۲۰۲۱', c: 'پس از آگست ۲۰۲۱' }, find: 'نامی را پیدا کنید', top: 'نزدیک‌ترین پیوندها', ties: (a) => `نام‌هایی که بیشتر با ${a} آمده‌اند`, netn: (n) => `در تیتر یا آغاز ${n} خبر در این دوره آمده است.`,
      tie: 'روی هر ردیف کلیک کنید تا خبرهای مشترک را ببینید.', rot: 'چرخش', stop: 'ایستادن', reset: 'نمای نخست', zin: 'نزدیک‌تر', zout: 'دورتر', all: 'همه نام‌ها', read: 'خواندن خبرها', noties: 'در این دوره پیوندی دیده نشد.', canvas: 'شبکه سه‌بعدی نام‌ها. برای جست‌وجوی نام از خانه کنار آن استفاده کنید.',
    },
    en: {
      ch: 'The archive in charts', chp: 'See how news coverage in Afghanistan has changed from 2014 to today. Click any name, line or cell to read the articles behind it.',
      before: 'Before August 2021', after: 'After August 2021', aug: 'August 2021', of100: 'in every 100 articles',
      race: 'Which names were in the news most each year?', racep: 'Articles that mention each name, in every 100 articles of that year.', play: 'Play', pause: 'Pause', year: 'Year',
      cmp: 'Compare names and words', cmpp: 'Choose up to four names or words and see how many of every 100 articles mention them each year.', add: 'Type a name or a Persian word', addb: 'Add', full: 'There is room for four lines. Remove one first.', none: 'This word was not found in the archive.', remove: 'Remove', table: 'See the numbers in a table',
      th: 'Topics from 2014 to today', thp: 'Each tile shows how many of every 100 articles were about that topic. Each tile has its own height scale.', peak: 'Highest',
      db: 'What changed after August 2021?', dbp: 'The largest changes, in every 100 articles.', k: { theme: 'Topics', person: 'People', group: 'Institutions and groups', country: 'Countries', province: 'Provinces' },
      ht: 'Each province, year by year', htp: 'Each cell shows how many of every 100 articles that year mention the province.', more: 'or more',
      arts: (n) => `${n} articles`, newest: (n, m) => `${n} articles found. Showing ${m}:`, ask: 'Ask Anaram about this', close: 'Close', load: 'Loading…', fail: 'This section did not open. Please reload the page.', noart: 'No articles found.', and: 'and',
      q1: (a, y) => (y ? `What were the main stories about ${a} in ${y}?` : `What are the main stories about ${a}?`), q2: (a, b) => `What does the archive report about ${a} and ${b}?`,
      net: '3D network of names', netp: 'Each circle is a name. A line means two names appear together in the headline or opening of an article. Turn the network and click a name.',
      per: { all: 'All years', a: '2014 to 2017', b: '2018 to August 2021', c: 'After August 2021' }, find: 'Find a name', top: 'Closest links', ties: (a) => `Names most often seen with ${a}`, netn: (n) => `In the headline or opening of ${n} articles in this period.`,
      tie: 'Click a row to see the articles they share.', rot: 'Rotate', stop: 'Stop', reset: 'Reset view', zin: 'Zoom in', zout: 'Zoom out', all: 'All names', read: 'Read the articles', noties: 'No links in this period.', canvas: '3D network of names. Use the search box beside it to find a name.',
    },
  };
  const t = () => T[currentLang], fa = () => currentLang === 'fa';
  const num = (v) => new Intl.NumberFormat(fa() ? 'fa-AF' : 'en', { maximumFractionDigits: v < 10 ? 1 : 0 }).format(v);
  const int = (v) => new Intl.NumberFormat(fa() ? 'fa-AF' : 'en', { maximumFractionDigits: 0 }).format(v);
  const yr = (y) => new Intl.NumberFormat(fa() ? 'fa-AF' : 'en', { useGrouping: false }).format(y);
  const pct = (v) => (fa() ? `${num(v)}٪` : `${num(v)}%`);
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const SERIES = ['#2a9d6f', '#8a3f52', '#4a7fd0', '#c9880f'];
  const KIND = { person: '#c98f22', group: '#b04a68', country: '#5f90ea', province: '#2fae80' };
  const outlets = { etilaatroz: ['Etilaatroz', 'اطلاعات روز'], hashte_subh: ['Hasht-e Subh', '۸صبح'] };
  let C = null, N = null, items = {}, net = null;

  const h = (tag, props = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (v == null) continue;
      if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else if (k === 'style') e.style.cssText = v;
      else if (k in e && typeof v !== 'string') e[k] = v;
      else e.setAttribute(k === 'cls' ? 'class' : k, v);
    }
    e.append(...kids.flat().filter((x) => x != null));
    return e;
  };
  const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(r.status); return r.json(); };
  const name = (x) => (fa() ? x.fa : x.en);
  const share = (x, i) => (C.totals[i] ? 100 * x.n[i] / C.totals[i] : 0);

  // ---------- shared: tooltip and article list ----------
  const tip = h('div', { cls: 'xp-tip', role: 'status' });
  document.body.append(tip);
  function showTip(ev, ...content) {
    tip.replaceChildren(...content); tip.dir = fa() ? 'rtl' : 'ltr'; tip.classList.add('on');
    const b = tip.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(innerWidth - b.width - 8, ev.clientX + 14))}px`;
    tip.style.top = `${ev.clientY + 18 + b.height > innerHeight ? ev.clientY - b.height - 12 : ev.clientY + 18}px`;
  }
  const hideTip = () => tip.classList.remove('on');
  addEventListener('scroll', hideTip, { passive: true });

  const dlg = h('dialog', { cls: 'xp-dialog xp', onclick: (e) => { if (e.target === dlg) dlg.close(); } });
  document.body.append(dlg);
  let turn = 0;
  async function articles(title, ids, range = {}, question = '', lead = false) {
    hideTip();
    const mine = ++turn, sub = h('p', {}, t().load), list = h('div', { cls: 'xp-list' });
    dlg.dir = fa() ? 'rtl' : 'ltr';
    dlg.replaceChildren(h('header', {}, h('div', { style: 'flex:1;min-width:0' }, h('h2', {}, title), sub), h('button', { cls: 'xp-x', type: 'button', 'aria-label': t().close, onclick: () => dlg.close() }, '×')), list);
    if (!dlg.open) dlg.showModal();
    try {
      const d = await get(`/api/explore/articles?${new URLSearchParams({ ids: ids.join(','), ...range, lead })}`);
      if (mine !== turn) return;
      sub.textContent = d.total ? (d.total > d.articles.length ? t().newest(int(d.total), int(d.articles.length)) : t().arts(int(d.total))) : t().noart;
      if (question) list.append(h('button', { cls: 'xp-ask', type: 'button', onclick: () => { dlg.close(); openAskWithQuestion(question); scrollTo(0, 0); } }, t().ask));
      d.articles.forEach((a) => list.append(h('button', { cls: 'xp-art', type: 'button', dir: 'rtl', onclick: () => { dlg.close(); openReader(a.id); } }, a.title, h('small', {}, `${(outlets[a.outlet] || [a.outlet, a.outlet])[fa() ? 1 : 0]} · `, h('bdi', { dir: 'ltr' }, a.date)))));
    } catch { sub.textContent = t().fail; }
  }
  const ofYear = (y) => ({ start: `${y}-01-01`, end: `${y}-12-31` });
  const openName = (x, y) => articles(y ? `${name(x)} · ${yr(y)}` : name(x), [x.id], y ? ofYear(y) : {}, t().q1(name(x), y && yr(y)));
  const openEra = (x, after) => articles(`${name(x)} · ${after ? t().after : t().before}`, [x.id], after ? { start: C.split } : { end: '2021-08-14' }, t().q1(name(x)));

  // ---------- charts ----------
  const card = (title, text, ...kids) => h('section', { cls: 'xp-card' }, h('h2', {}, title), h('p', {}, text), ...kids);
  const intro = (title, text) => h('header', { cls: 'workspace-intro' }, h('h1', {}, title), h('p', {}, text));

  function movers() {
    const th = C.items.filter((x) => x.type === 'theme').sort((a, b) => (b.after - b.before) - (a.after - a.before));
    return h('div', { cls: 'xp-movers' }, [th[0], th[1], th.at(-1), th.at(-2)].map((x) => h('button', { cls: 'xp-mover', type: 'button', onclick: () => openEra(x, x.after > x.before) },
      h('span', {}, name(x)), h('strong', {}, `${pct(x.before)} ${fa() ? '←' : '→'} ${pct(x.after)}`), h('span', {}, fa() ? 'سهم از خبرها، پیش و پس از آگست ۲۰۲۱' : 'share of articles before and after August 2021'))));
  }

  function race() {
    const ppl = C.items.filter((x) => x.type === 'person'), rows = innerWidth < 560 ? 8 : 10, step = 37, Y = C.years;
    const box = h('div', { cls: 'xp-race', style: `height:${rows * step}px` }), big = h('div', { cls: 'xp-year', 'aria-hidden': 'true' });
    let at = 0, on = false, last = 0, raf = 0;
    const bars = ppl.map((x) => { const i = h('i'), em = h('em'); const b = h('button', { cls: 'xp-bar', type: 'button', onclick: () => openName(x, Y[Math.round(at)]) }, h('b', {}, name(x)), h('span', {}, i, em)); b.style.visibility = 'hidden'; box.append(b); return { x, b, i, em, y: rows }; });
    box.append(big);
    const slider = h('input', { cls: 'xp-range', type: 'range', min: '0', max: String(Y.length - 1), step: '0.01', 'aria-label': t().year, oninput: () => { set(false); at = +slider.value; kick(); } });
    const btn = h('button', { cls: 'xp-chip', type: 'button', onclick: () => { if (!on && at >= Y.length - 1.01) at = 0; set(!on); kick(); } });
    const set = (v) => { on = v; btn.textContent = v ? `❚❚ ${t().pause}` : `▶ ${t().play}`; };
    const val = (x) => { const a = Math.floor(at), b = Math.min(a + 1, Y.length - 1); return share(x, a) + (share(x, b) - share(x, a)) * (at - a); };
    function frame(now) {
      const dt = Math.min(0.05, (now - last) / 1000); last = now; raf = 0;
      if (!box.isConnected) return;
      if (on) { at = Math.min(Y.length - 1, at + dt * 0.62); if (at >= Y.length - 1) set(false); slider.value = at; }
      const v = bars.map((r) => ({ r, v: val(r.x) })).sort((a, b) => b.v - a.v), max = Math.max(v[0].v, 5);
      let moving = false;
      v.forEach(({ r, v: s }, k) => {
        const goal = Math.min(k, rows); r.y += (goal - r.y) * (calm.matches ? 1 : Math.min(1, dt * 9));
        if (Math.abs(goal - r.y) > 0.01) moving = true; else r.y = goal;
        r.b.style.transform = `translateY(${r.y * step}px)`; r.b.style.opacity = Math.max(0, Math.min(1, rows - r.y)); r.b.style.visibility = r.y >= rows - 0.02 ? 'hidden' : 'visible';
        r.i.style.width = `${100 * s / max}%`; r.em.textContent = num(s);
      });
      big.textContent = yr(Y[Math.round(at)]); slider.setAttribute('aria-valuetext', yr(Y[Math.round(at)]));
      if (on || moving) kick();
    }
    const kick = () => { if (!raf) { if (!on) last = performance.now() - 16; raf = requestAnimationFrame(frame); } };
    set(false); [...bars].sort((a, b) => val(b.x) - val(a.x)).forEach((r, k) => { r.y = Math.min(k, rows); }); kick();
    if (calm.matches) { at = Y.length - 1; slider.value = at; } else {
      new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { o.disconnect(); last = performance.now(); set(true); kick(); } }, { threshold: 0.5 }).observe(box);
    }
    return card(t().race, t().racep, h('div', { cls: 'xp-row' }, btn, slider), box);
  }

  // A chosen line keeps its colour until it is removed
  let chosen = null;
  function compare() {
    chosen ||= ['t1', 't3', 't6'].map((id, k) => ({ ...items[id], slot: k }));
    const chips = h('div', { cls: 'xp-row', style: 'margin-top:12px' }), plot = h('div'), msg = h('p', { cls: 'xp-note', role: 'status', style: 'margin:8px 0 0;min-height:1.6em' }), table = h('div', { style: 'overflow:auto' });
    const input = h('input', { cls: 'xp-input', list: 'xp-names', 'aria-label': t().add, placeholder: t().add, maxlength: '40' });
    const form = h('form', { cls: 'xp-row', onsubmit: async (e) => {
      e.preventDefault(); const w = input.value.trim(); if (!w) return;
      if (chosen.length >= 4) { msg.textContent = t().full; return; }
      let x = C.items.find((i) => [i.fa, i.en.toLowerCase()].includes(w.toLowerCase()));
      if (!x) {
        msg.textContent = t().load;
        try { const d = await get(`/api/analytics/keyword?q=${encodeURIComponent(w)}`); if (!d.total_matches) { msg.textContent = t().none; return; } const by = Object.fromEntries(d.by_year.map((r) => [r.year, r])); x = { id: `w:${w}`, word: w, fa: w, en: w, n: C.years.map((y) => by[y]?.articles || 0), shares: C.years.map((y) => by[y]?.share_pct || 0) }; } catch { msg.textContent = t().none; return; }
      }
      msg.textContent = ''; input.value = '';
      if (!chosen.some((c) => c.id === x.id)) { chosen.push({ ...x, slot: [0, 1, 2, 3].find((s) => !chosen.some((c) => c.slot === s)) }); draw(); }
    } }, input, h('button', { cls: 'xp-chip', type: 'submit' }, t().addb), h('datalist', { id: 'xp-names' }, C.items.map((x) => h('option', { value: name(x) }))));
    const sh = (x, i) => (x.shares ? x.shares[i] : share(x, i));
    const open = (x, y) => (x.word ? openInExploreWithFilters({ q: x.word, start_year: y, end_year: y }) : openName(x, y));
    function draw() {
      chips.replaceChildren(...chosen.map((x) => h('button', { cls: 'xp-chip', type: 'button', 'aria-label': `${t().remove}: ${name(x)}`, onclick: () => { chosen = chosen.filter((c) => c !== x); msg.textContent = ''; draw(); } }, h('i', { style: `background:${SERIES[x.slot]}` }), name(x), h('span', { 'aria-hidden': 'true' }, '×'))));
      const W = Math.max(290, plot.clientWidth || 700), H = W < 520 ? 240 : 320, m = { t: 22, r: 14, b: 26, l: 38 }, Y = C.years;
      const X = d3.scaleLinear([Y[0], Y.at(-1)], [m.l, W - m.r]), top = d3.max(chosen, (x) => d3.max(Y, (_, i) => sh(x, i))) || 1, V = d3.scaleLinear([0, top], [H - m.b, m.t]).nice(4);
      const s = d3.create('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('height', H).attr('role', 'img').attr('aria-label', t().cmp);
      V.ticks(4).forEach((v) => { s.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', V(v)).attr('y2', V(v)).attr('stroke', '#ece8df'); s.append('text').attr('x', m.l - 7).attr('y', V(v) + 4).attr('text-anchor', 'end').text(pct(v)); });
      Y.forEach((y, i) => { if (W > 520 || i % 3 === 0) s.append('text').attr('x', X(y)).attr('y', H - 6).attr('text-anchor', 'middle').text(yr(y)); });
      s.append('line').attr('x1', X(2021.12)).attr('x2', X(2021.12)).attr('y1', m.t - 4).attr('y2', H - m.b).attr('stroke', '#a59c8b').attr('stroke-dasharray', '3 4');
      s.append('text').attr('x', X(2021.12)).attr('y', 11).attr('text-anchor', 'middle').text(t().aug);
      const line = d3.line((_, i) => X(Y[i]), (v) => V(v)).curve(d3.curveMonotoneX);
      chosen.forEach((x) => { const v = Y.map((_, i) => sh(x, i)); s.append('path').attr('d', line(v)).attr('fill', 'none').attr('stroke', SERIES[x.slot]).attr('stroke-width', 2.2).attr('stroke-linecap', 'round'); s.append('circle').attr('cx', X(Y.at(-1))).attr('cy', V(v.at(-1))).attr('r', 4).attr('fill', SERIES[x.slot]).attr('stroke', '#fffefb').attr('stroke-width', 2); });
      const cross = s.append('g').style('display', 'none'); cross.append('line').attr('y1', m.t).attr('y2', H - m.b).attr('stroke', '#8b9690');
      const dots = chosen.map((x) => cross.append('circle').attr('r', 4.5).attr('fill', SERIES[x.slot]).attr('stroke', '#fffefb').attr('stroke-width', 2));
      const node = s.node(), idx = (e) => { const b = node.getBoundingClientRect(); return Math.max(0, Math.min(Y.length - 1, Math.round(X.invert((e.clientX - b.left) * W / b.width) - Y[0]))); };
      node.style.cursor = 'pointer';
      node.addEventListener('pointermove', (e) => { const i = idx(e); cross.style('display', null).select('line').attr('x1', X(Y[i])).attr('x2', X(Y[i])); dots.forEach((d, k) => d.attr('cx', X(Y[i])).attr('cy', V(sh(chosen[k], i)))); showTip(e, h('b', {}, yr(Y[i])), ...[...chosen].sort((a, b) => sh(b, i) - sh(a, i)).map((x) => h('div', {}, h('i', { style: `background:${SERIES[x.slot]}` }), `${name(x)}: ${pct(sh(x, i))} (${t().arts(int(x.n[i]))})`))); });
      node.addEventListener('pointerleave', () => { cross.style('display', 'none'); hideTip(); });
      node.addEventListener('click', (e) => { if (!chosen.length) return; const i = idx(e), b = node.getBoundingClientRect(), py = (e.clientY - b.top) * H / b.height; open(chosen.reduce((a, x) => (Math.abs(V(sh(x, i)) - py) < Math.abs(V(sh(a, i)) - py) ? x : a)), Y[i]); });
      plot.replaceChildren(node);
      table.replaceChildren(h('table', { cls: 'xp-heat', style: 'table-layout:auto' }, h('thead', {}, h('tr', {}, h('th', {}), Y.map((y) => h('th', { scope: 'col' }, yr(y))))), h('tbody', {}, chosen.map((x) => h('tr', {}, h('th', { scope: 'row' }, name(x)), Y.map((_, i) => h('td', { style: 'cursor:default;text-align:center' }, pct(sh(x, i)))))))));
    }
    compare.draw = draw;
    return card(t().cmp, t().cmpp, form, chips, msg, plot, h('details', { style: 'margin-top:10px;font-size:.85rem' }, h('summary', { style: 'cursor:pointer' }, t().table), table));
  }

  function themes() {
    const Y = C.years;
    return card(t().th, t().thp, h('div', { cls: 'xp-tiles' }, C.items.filter((x) => x.type === 'theme').map((x) => {
      const W = 200, H = 78, v = Y.map((_, i) => share(x, i)), top = Math.max(...v), k = v.indexOf(top);
      const X = d3.scaleLinear([0, Y.length - 1], [3, W - 3]), V = d3.scaleLinear([0, top], [H - 3, 6]);
      const s = d3.create('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img').attr('aria-label', `${name(x)}: ${t().peak} ${pct(top)}, ${yr(Y[k])}`).style('cursor', 'pointer');
      s.append('path').attr('d', d3.area((_, i) => X(i), H - 3, (q) => V(q)).curve(d3.curveMonotoneX)(v)).attr('fill', '#2a9d6f22');
      s.append('path').attr('d', d3.line((_, i) => X(i), (q) => V(q)).curve(d3.curveMonotoneX)(v)).attr('fill', 'none').attr('stroke', '#2a9d6f').attr('stroke-width', 2);
      s.append('line').attr('x1', X(7.12)).attr('x2', X(7.12)).attr('y1', 2).attr('y2', H - 3).attr('stroke', '#a59c8b').attr('stroke-dasharray', '2 3');
      const dot = s.append('circle').attr('r', 4).attr('fill', '#2a9d6f').attr('stroke', '#fff').attr('stroke-width', 2).attr('cx', X(k)).attr('cy', V(top)), n = s.node();
      const idx = (e) => { const b = n.getBoundingClientRect(); return Math.max(0, Math.min(Y.length - 1, Math.round(X.invert((e.clientX - b.left) * W / b.width)))); };
      n.addEventListener('pointermove', (e) => { const i = idx(e); dot.attr('cx', X(i)).attr('cy', V(v[i])); showTip(e, h('b', {}, yr(Y[i])), h('div', {}, `${pct(v[i])} (${t().arts(int(x.n[i]))})`)); });
      n.addEventListener('pointerleave', () => { dot.attr('cx', X(k)).attr('cy', V(top)); hideTip(); });
      n.addEventListener('click', (e) => openName(x, Y[idx(e)]));
      return h('div', { cls: 'xp-tile' }, h('strong', {}, name(x)), n, h('small', { style: 'color:var(--xp-mute);font-size:.76rem' }, `${t().peak}: ${pct(top)}، ${yr(Y[k])}`.replace('،', fa() ? '،' : ',')));
    })));
  }

  let kind = 'theme';
  function shift() {
    const list = h('div', { cls: 'xp-dumb' }), tabs = h('div', { cls: 'xp-row', style: 'margin-bottom:12px' });
    const legend = h('div', { cls: 'xp-row xp-note' }, h('span', { cls: 'xp-scale' }, h('i', { style: 'width:12px;height:12px;border-radius:50%;background:var(--xp-before)' }), t().before), h('span', { cls: 'xp-scale' }, h('i', { style: 'width:12px;height:12px;border-radius:50%;background:var(--xp-main)' }), t().after));
    function draw() {
      tabs.replaceChildren(...Object.keys(t().k).map((k) => h('button', { cls: 'xp-chip', type: 'button', 'aria-pressed': String(k === kind), onclick: () => { kind = k; draw(); } }, t().k[k])));
      const top = C.items.filter((x) => x.type === kind).sort((a, b) => Math.abs(b.after - b.before) - Math.abs(a.after - a.before)).slice(0, 12).sort((a, b) => (b.after - b.before) - (a.after - a.before));
      const max = Math.max(...top.flatMap((x) => [x.before, x.after])) * 1.04, at = (v) => `${(100 * v / max).toFixed(2)}%`;
      list.replaceChildren(...top.map((x) => h('button', { type: 'button', onclick: () => openEra(x, x.after > x.before), onpointermove: (e) => showTip(e, h('b', {}, name(x)), h('div', {}, `${t().before}: ${pct(x.before)}`), h('div', {}, `${t().after}: ${pct(x.after)}`)), onpointerleave: hideTip },
        h('b', {}, name(x)), h('u', {}, h('s', { style: `left:${at(Math.min(x.before, x.after))};width:${at(Math.abs(x.after - x.before))}` }), h('i', { style: `left:${at(x.before)};background:var(--xp-before)` }), h('i', { style: `left:${at(x.after)};background:var(--xp-main)` })), h('em', {}, `${pct(x.before)} ${fa() ? '←' : '→'} ${pct(x.after)}`))));
    }
    draw();
    return card(t().db, t().dbp, tabs, legend, list);
  }

  function heat() {
    const pr = C.items.filter((x) => x.type === 'province').sort((a, b) => d3.sum(b.n) - d3.sum(a.n)), cap = 10, col = d3.scaleLinear([0, cap * 0.35, cap], ['#eef3ea', '#86bfa0', '#17573d']).clamp(true), Y = C.years;
    const side = (head, cells) => (fa() ? [...cells, head] : [head, ...cells]); // years run left to right, as in the other charts; names stay on the reading side
    const body = h('tbody', {}, pr.map((x, r) => h('tr', {}, side(h('th', { scope: 'row', dir: 'auto' }, name(x)), Y.map((y, i) => h('td', { style: `background:${col(share(x, i))}`, 'data-r': String(r), 'data-i': String(i), 'aria-label': pct(share(x, i)) }))))));
    const at = (e) => { const c = e.target.closest('td'); return c && [pr[+c.dataset.r], +c.dataset.i]; };
    body.addEventListener('pointermove', (e) => { const c = at(e); if (c) showTip(e, h('b', {}, `${name(c[0])} · ${yr(Y[c[1]])}`), h('div', {}, `${pct(share(...c))} (${t().arts(int(c[0].n[c[1]]))})`)); else hideTip(); });
    body.addEventListener('pointerleave', hideTip);
    body.addEventListener('click', (e) => { const c = at(e); if (c) openName(c[0], Y[c[1]]); });
    return card(t().ht, t().htp, h('div', { cls: 'xp-scale', style: 'margin-bottom:10px' }, pct(0), h('i', { style: `background:linear-gradient(to ${fa() ? 'left' : 'right'},#eef3ea,#86bfa0 35%,#17573d)` }), `${pct(cap)} ${t().more}`),
      h('table', { cls: 'xp-heat', dir: 'ltr' }, h('colgroup', {}, side(h('col', { cls: 'xp-names' }), Y.map(() => h('col')))), h('thead', {}, h('tr', {}, side(h('th', {}), Y.map((y) => h('th', { scope: 'col' }, innerWidth < 560 ? yr(y).slice(-2) : yr(y)))))), body));
  }

  async function charts() {
    const box = document.getElementById('ws-charts'); box.classList.add('xp');
    if (!C) { box.replaceChildren(intro(t().ch, t().load)); C = await get('/api/explore/charts.json'); items = Object.fromEntries(C.items.map((x) => [x.id, x])); }
    box.replaceChildren(intro(t().ch, t().chp), movers(), race(), compare(), themes(), shift(), heat());
    compare.draw();
  }

  // ---------- 3D network, drawn on a plain canvas ----------
  async function network() {
    const box = document.getElementById('ws-network'); box.classList.add('xp');
    if (!N) { box.replaceChildren(intro(t().net, t().load)); N = await get('/api/explore/network.json'); }
    net?.stop();
    const by = Object.fromEntries(N.nodes.map((n) => [n.id, n])), show = new Set(Object.keys(KIND));
    let period = 'all', sel = null, over = null, yaw = 0.5, pitch = -0.22, zoom = 1, spin = !calm.matches, goalZoom = 1, raf = 0, last = 0, W = 0, H = 0, gone = false;
    const eye = [0, 0, 0], V = new Map(N.nodes.map((n) => [n.id, { n, r: 0, x: 0, y: 0, z: 0, s: 1 }])), E = new Map();
    for (const [p, list] of Object.entries(N.links)) for (const [a, b, n, c] of list) { const k = `${a}|${b}`; if (!E.has(k)) E.set(k, { a: V.get(a), b: V.get(b), c: 0, per: {} }); E.get(k).per[p] = { n, c }; }
    const maxN = {}; Object.keys(N.periods).forEach((p) => { maxN[p] = Math.max(...N.nodes.map((n) => n.n[p])); });
    const visible = (n) => show.has(n.type) && n.n[period] > 0;
    const ties = (id) => [...E.values()].filter((e) => e.per[period] && (!id || e.a.n.id === id || e.b.n.id === id) && visible(e.a.n) && visible(e.b.n)).sort((x, y) => y.per[period].c - x.per[period].c);

    const cv = h('canvas', { tabindex: '0', role: 'img', 'aria-label': t().canvas }), g = cv.getContext('2d'), side = h('aside', { cls: 'xp-side', 'aria-live': 'polite' });
    const rot = h('button', { type: 'button', onclick: () => { spin = !spin; rot.textContent = spin ? t().stop : t().rot; kick(); } }, spin ? t().stop : t().rot);
    const stage = h('div', { cls: 'xp-stage' }, cv, h('div', { cls: 'xp-tools' }, h('button', { type: 'button', 'aria-label': t().zin, onclick: () => { goalZoom = Math.min(4, goalZoom * 1.3); kick(); } }, '+'), h('button', { type: 'button', 'aria-label': t().zout, onclick: () => { goalZoom = Math.max(0.6, goalZoom / 1.3); kick(); } }, '−'), rot, h('button', { type: 'button', onclick: () => { goalZoom = 1; pitch = -0.22; pick(null); } }, t().reset)));
    const periods = h('div', { cls: 'xp-row' }), kinds = h('div', { cls: 'xp-row' });
    const bars = () => {
      periods.replaceChildren(...Object.keys(N.periods).map((p) => h('button', { cls: 'xp-chip', type: 'button', 'aria-pressed': String(p === period), onclick: () => { period = p; bars(); panel(); kick(); } }, t().per[p])));
      kinds.replaceChildren(...Object.keys(KIND).map((k) => h('button', { cls: 'xp-chip', type: 'button', 'aria-pressed': String(show.has(k)), onclick: () => { if (show.has(k) && show.size > 1) show.delete(k); else show.add(k); if (sel && !show.has(by[sel].type)) sel = null; bars(); panel(); kick(); } }, h('i', { style: `background:${KIND[k]}` }), t().k[k])));
    };
    const range = () => ({ start: N.periods[period][0], end: N.periods[period][1] });
    function panel() {
      const find = h('input', { cls: 'xp-input', list: 'xp-net-names', placeholder: t().find, 'aria-label': t().find, onchange: () => { const w = find.value.trim().toLowerCase(), n = N.nodes.find((x) => x.fa === w || x.en.toLowerCase() === w) || N.nodes.find((x) => w && (x.fa.includes(w) || x.en.toLowerCase().includes(w))); if (n) { show.add(n.type); bars(); pick(n.id); } } });
      const list = ties(sel), n = sel && by[sel], top = list.slice(0, 12), max = top[0]?.per[period].c || 1;
      const rows = top.map((e) => { const o = n ? (e.a.n.id === sel ? e.b.n : e.a.n) : null, p = e.per[period], label = o ? name(o) : `${name(e.a.n)} ${t().and} ${name(e.b.n)}`;
        return h('button', { cls: 'xp-tie', type: 'button', onpointerenter: () => { over = o ? o.id : null; kick(); }, onpointerleave: () => { over = null; kick(); }, onclick: () => articles(`${name(e.a.n)} ${t().and} ${name(e.b.n)}`, [e.a.n.id, e.b.n.id], range(), t().q2(name(e.a.n), name(e.b.n)), true) }, h('span', {}, label, h('em', {}, t().arts(int(p.n)))), h('i', { style: `width:${100 * p.c / max}%;background:${KIND[(o || e.a.n).type]}` })); });
      side.replaceChildren(find, h('datalist', { id: 'xp-net-names' }, N.nodes.map((x) => h('option', { value: name(x) }))),
        ...(n ? [h('h2', {}, name(n)), h('p', {}, t().netn(int(n.n[period]))), h('div', { cls: 'xp-row', style: 'margin-bottom:14px' }, h('button', { cls: 'xp-chip', type: 'button', onclick: () => articles(name(n), [n.id], range(), t().q1(name(n)), true) }, t().read), h('button', { cls: 'xp-chip', type: 'button', onclick: () => pick(null) }, t().all)), h('p', { style: 'margin:0' }, t().ties(name(n)))] : [h('h2', {}, t().top)]),
        h('p', {}, rows.length ? t().tie : t().noties), ...rows);
    }
    function pick(id) { sel = id; if (id) goalZoom = Math.max(goalZoom, 1.5); else goalZoom = 1; panel(); kick(); }

    function frame(now) {
      raf = 0; if (gone || !box.classList.contains('active')) return;
      const dt = Math.min(0.05, (now - last) / 1000 || 0.016); last = now;
      const w = stage.clientWidth, hh = stage.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
      if (w !== W || hh !== H || cv.width !== Math.round(w * dpr)) { W = w; H = hh; cv.width = Math.round(w * dpr); cv.height = Math.round(hh * dpr); }
      g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      const ease = calm.matches ? 1 : Math.min(1, dt * 6); let busy = false;
      if (spin && !drag && !over) yaw += dt * (sel ? 0.07 : 0.13);
      zoom += (goalZoom - zoom) * ease; if (Math.abs(goalZoom - zoom) > 0.004) busy = true;
      const aim = sel ? by[sel].pos : [0, 0, 0];
      for (let i = 0; i < 3; i++) { eye[i] += (aim[i] - eye[i]) * ease; if (Math.abs(aim[i] - eye[i]) > 0.004) busy = true; }
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), unit = Math.min(W, H * 1.15) * 0.43 * zoom, D = 3.1;
      for (const v of V.values()) {
        const [a, b, c] = v.n.pos.map((q, i) => q - eye[i]), x = a * cy + c * sy, z1 = c * cy - a * sy, y = b * cp - z1 * sp, z = b * sp + z1 * cp, s = D / Math.max(0.6, D - z);
        v.x = W / 2 + x * unit * s; v.y = H / 2 + y * unit * s; v.z = z; v.s = s;
        const goal = visible(v.n) ? 4 + 17 * Math.sqrt(v.n.n[period] / maxN[period]) : 0; v.r += (goal - v.r) * ease; if (Math.abs(goal - v.r) > 0.05) busy = true;
      }
      const near = new Set(sel ? [sel] : []); if (sel) ties(sel).forEach((e) => { near.add(e.a.n.id); near.add(e.b.n.id); });
      for (const e of E.values()) {
        const goal = e.per[period] && visible(e.a.n) && visible(e.b.n) ? e.per[period].c : 0; e.c += (goal - e.c) * ease; if (Math.abs(goal - e.c) > 0.002) busy = true;
        if (e.c < 0.004) continue;
        const mine = sel && (e.a.n.id === sel || e.b.n.id === sel), hot = over && (e.a.n.id === over || e.b.n.id === over) && (!sel || mine), depth = Math.max(0.25, Math.min(1, 0.62 + (e.a.z + e.b.z) * 0.3));
        g.globalAlpha = Math.min(0.95, hot ? 0.95 : mine ? 0.35 + e.c : sel ? 0.035 : (0.1 + e.c * 0.95) * depth);
        g.strokeStyle = hot ? '#fff' : mine ? KIND[(e.a.n.id === sel ? e.b.n : e.a.n).type] : '#9dbdb0'; g.lineWidth = (0.5 + e.c * 4.2) * (hot || mine ? 1.5 : 1);
        g.beginPath(); g.moveTo(e.a.x, e.a.y); g.lineTo(e.b.x, e.b.y); g.stroke();
      }
      const order = [...V.values()].filter((v) => v.r > 0.4).sort((a, b) => a.z - b.z);
      for (const v of order) {
        const r = v.r * v.s * (0.7 + 0.3 * Math.min(1.6, zoom)) * (W < 520 ? 0.72 : 1), dim = sel && !near.has(v.n.id), col = KIND[v.n.type]; v.R = r;
        g.globalAlpha = dim ? 0.13 : Math.max(0.5, Math.min(1, 0.82 + v.z * 0.35));
        const c = d3.color(col), f = g.createRadialGradient(v.x - r * 0.35, v.y - r * 0.4, r * 0.1, v.x, v.y, r); f.addColorStop(0, c.brighter(1.5)); f.addColorStop(0.55, col); f.addColorStop(1, c.darker(1.1));
        g.fillStyle = f; g.beginPath(); g.arc(v.x, v.y, r, 0, 7); g.fill();
        if (v.n.id === sel || v.n.id === over) { g.globalAlpha = 1; g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(v.x, v.y, r + 3, 0, 7); g.stroke(); }
      }
      const placed = []; g.textAlign = 'center'; g.textBaseline = 'top'; g.direction = fa() ? 'rtl' : 'ltr'; g.lineJoin = 'round';
      const rank = (v) => (v.n.id === sel || v.n.id === over ? 1e4 : 0) + (near.has(v.n.id) ? 1e3 : 0) + v.r * 3 + v.z * 12;
      for (const v of order.sort((a, b) => rank(b) - rank(a))) {
        if (sel && !near.has(v.n.id) && v.n.id !== over) continue;
        const px = Math.round(Math.max(11, Math.min(16, 10.5 + v.r * 0.22 * v.s))); g.font = `${v.n.id === sel ? 700 : 500} ${px}px Vazirmatn, "Plus Jakarta Sans", sans-serif`;
        const s = name(v.n), tw = g.measureText(s).width, b = [v.x - tw / 2 - 3, v.y + v.R + 2, v.x + tw / 2 + 3, v.y + v.R + px + 6];
        if (b[2] < 0 || b[0] > W || b[3] < 0 || b[1] > H) continue;
        if (rank(v) < 1e4 && placed.some((q) => b[0] < q[2] && b[2] > q[0] && b[1] < q[3] && b[3] > q[1])) continue;
        placed.push(b); g.globalAlpha = Math.max(0.6, Math.min(1, 0.9 + v.z * 0.3)); g.lineWidth = 3.5; g.strokeStyle = '#14231f'; g.strokeText(s, v.x, b[1]); g.fillStyle = '#f1f5f0'; g.fillText(s, v.x, b[1]);
      }
      g.globalAlpha = 1;
      if (spin || busy || drag) kick();
    }
    const kick = () => { if (!raf) raf = requestAnimationFrame(frame); };
    const hit = (e) => { const b = cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top; let best = null, bd = 1e9; for (const v of V.values()) { if (v.r < 1) continue; const d = Math.hypot(v.x - x, v.y - y) - (v.R || 0); if (d < (e.pointerType === 'touch' ? 14 : 7) && d - v.z * 4 < bd) { bd = d - v.z * 4; best = v.n; } } return best; };
    let drag = null;
    cv.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, moved: 0 }; cv.setPointerCapture(e.pointerId); cv.classList.add('grab'); });
    cv.addEventListener('pointermove', (e) => {
      if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved += Math.abs(dx) + Math.abs(dy); yaw += dx * 0.006; pitch = Math.max(-1.3, Math.min(1.3, pitch - dy * 0.006)); drag.x = e.clientX; drag.y = e.clientY; hideTip(); kick(); return; }
      const n = hit(e); cv.classList.toggle('hit', !!n); if ((n?.id || null) !== over) { over = n?.id || null; kick(); }
      if (n) showTip(e, h('b', {}, name(n)), h('div', {}, t().arts(int(n.n[period])))); else hideTip();
    });
    const up = (e) => { const d = drag; drag = null; cv.classList.remove('grab'); if (d && d.moved < 6 && e.type === 'pointerup') { const n = hit(e); if (n || sel) pick(n ? n.id : null); } kick(); };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up); cv.addEventListener('pointerleave', () => { over = null; hideTip(); kick(); });
    cv.addEventListener('wheel', (e) => { if (!e.ctrlKey && document.activeElement !== cv) return; e.preventDefault(); goalZoom = Math.max(0.6, Math.min(4, goalZoom * Math.exp(-e.deltaY * 0.002))); kick(); }, { passive: false });
    cv.addEventListener('keydown', (e) => { const k = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12] }[e.key]; if (e.key === 'Escape') pick(null); if (!k) return; e.preventDefault(); yaw += k[0]; pitch = Math.max(-1.3, Math.min(1.3, pitch + k[1])); kick(); });
    const ro = new ResizeObserver(kick); ro.observe(stage);
    net = { stop: () => { gone = true; ro.disconnect(); }, kick, pick };
    bars(); panel();
    box.replaceChildren(intro(t().net, t().netp), h('div', { cls: 'xp-net' }, h('div', { cls: 'xp-row xp-bar-top' }, periods, kinds), stage, side));
    kick();
  }

  const made = {};
  async function open(sub) {
    hideTip();
    const fn = { charts, network }[sub]; if (!fn) return;
    if (made[sub] === currentLang) { if (sub === 'network') net?.kick(); return; }
    made[sub] = currentLang;
    try { await fn(); } catch (err) { made[sub] = null; console.error(err); document.getElementById(`ws-${sub}`).replaceChildren(intro(sub === 'charts' ? t().ch : t().net, t().fail)); }
  }
  window.explorePlus = { open, pick: (id) => net?.pick(id) };
  const base = window.applyLanguage;
  window.applyLanguage = (l) => { base(l); if (['charts', 'network'].includes(currentExploreSub) && document.querySelector('.workspace.active')?.id === `ws-${currentExploreSub}`) open(currentExploreSub); };
  let width = innerWidth; addEventListener('resize', () => { if (Math.abs(innerWidth - width) < 60) return; width = innerWidth; made.charts = null; if (document.getElementById('ws-charts').classList.contains('active')) open('charts'); });
})();
