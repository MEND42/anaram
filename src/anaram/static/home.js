/* The moving cards on the home page. Each card plays in turn; pointing at one, touching it or tabbing to it holds it still. */
(() => {
  const box = document.getElementById('tour'), cards = [...box.querySelectorAll('.tour-card')], n = cards.length;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { box.classList.add('still'); return; }
  let at = 0, hold = false, seen = false, from = null, swiped = false;
  const way = () => (document.documentElement.dir === 'rtl' ? -1 : 1);
  const show = (i) => {
    at = (i + n) % n;
    cards.forEach((c, k) => { let d = (k - at + n) % n; if (d > n / 2) d -= n; c.dataset.at = Math.abs(d) < 3 ? d : 'far'; c.tabIndex = d ? -1 : 0; c.setAttribute('aria-hidden', String(d !== 0)); });
  };
  cards.forEach((c, k) => c.addEventListener('click', (e) => { if (swiped || k !== at) { e.preventDefault(); e.stopImmediatePropagation(); if (!swiped) show(k); } swiped = false; }, true));
  box.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') hold = true; });
  box.addEventListener('pointerleave', () => { hold = false; from = null; });
  box.addEventListener('focusin', (e) => { if (e.target.matches(':focus-visible')) hold = true; });
  box.addEventListener('focusout', () => { hold = false; });
  box.addEventListener('pointerdown', (e) => { from = e.clientX; swiped = false; });
  box.addEventListener('pointerup', (e) => {
    const d = from === null ? 0 : e.clientX - from; from = null;
    if (Math.abs(d) > 40) { swiped = true; show(at + (d < 0 ? 1 : -1) * way()); setTimeout(() => { swiped = false; }, 50); }
  });
  box.addEventListener('keydown', (e) => { const s = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (s) { show(at + s * way()); cards[at].focus(); } });
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; }, { threshold: 0.35 }).observe(box);
  show(0);
  setInterval(() => { if (seen && !hold && !document.hidden) show(at + 1); }, 4200);
})();
