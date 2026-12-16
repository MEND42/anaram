/* One automatic advance per reading interval. Keep the active control in focus. */
(() => {
  const box = document.getElementById('tour');
  // Three cards are in view at a time. With "map, network, another card" repeated, the map and the 3D network are always two of them.
  const card = name => box.querySelector('.tour-' + name);
  const again = name => { const c = card(name).cloneNode(true); c.classList.add('again'); return c; };
  const cards = ['charts', 'archive', 'events'].flatMap((name, i) => [i ? again('atlas') : card('atlas'), i ? again('network') : card('network'), card(name)]);
  box.replaceChildren(...cards);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let at = 0, visible = false, hover = false, start = null, swiped = false, timer;
  const direction = () => document.documentElement.dir === 'rtl' ? -1 : 1;

  function schedule() {
    clearTimeout(timer);
    const playing = visible && !document.hidden && !motion.matches;
    box.classList.toggle('playing', playing);
    if (playing && !hover && !box.querySelector(':focus-visible') && start === null)
      timer = setTimeout(() => show(at + 1), 5600);
  }
  function show(index) {
    at = (index + cards.length) % cards.length;
    box.classList.toggle('still', motion.matches);
    cards.forEach((card, i) => {
      if (motion.matches) {
        delete card.dataset.at;
        card.removeAttribute('aria-hidden');
        card.tabIndex = 0;
        card.style.display = card.classList.contains('again') ? 'none' : '';
        return;
      }
      if (i !== at && document.activeElement === card && !card.matches(':focus-visible')) card.blur();
      card.style.display = '';
      let offset = (i - at + cards.length) % cards.length;
      if (offset > cards.length / 2) offset -= cards.length;
      card.dataset.at = Math.abs(offset) < 3 ? offset : 'far';
      card.tabIndex = offset ? -1 : 0;
      if (!offset) card.removeAttribute('aria-hidden');
    });
    if (box.querySelector(':focus-visible') && !motion.matches)
      cards[at].focus({preventScroll:true});
    if (!motion.matches) cards.forEach((card, i) => {
      if (i !== at) card.setAttribute('aria-hidden','true');
    });
    schedule();
  }
  cards.forEach((card, i) => card.addEventListener('click', event => {
    if (motion.matches) return;
    if (swiped || i !== at) {
      event.preventDefault();
      event.stopImmediatePropagation();
      if (!swiped) show(i);
      swiped = false;
    }
  }, true));
  box.addEventListener('pointerenter', e => { hover = e.pointerType === 'mouse'; schedule(); });
  box.addEventListener('pointerleave', () => { hover = false; schedule(); });
  box.addEventListener('focusin', schedule);
  box.addEventListener('focusout', () => queueMicrotask(schedule));
  box.addEventListener('pointerdown', e => {
    if (motion.matches) return;
    start = e.clientX;
    swiped = false;
    e.target.closest('.tour-card')?.setPointerCapture(e.pointerId);
    schedule();
  });
  box.addEventListener('pointercancel', () => {start = null; schedule();});
  box.addEventListener('pointerup', e => {
    if (start === null) return;
    const dx = e.clientX - start;
    start = null;
    if (Math.abs(dx) > 40) {
      swiped = true;
      show(at + (dx < 0 ? 1 : -1) * direction());
      setTimeout(() => { swiped = false; }, 250);
    } else schedule();
  });
  box.addEventListener('keydown', e => {
    const step = {ArrowRight: 1, ArrowLeft: -1}[e.key];
    if (!step || motion.matches) return;
    e.preventDefault();
    swiped = false;
    show(at + step * direction());
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.intersectionRatio >= .25;
    schedule();
  }, {threshold:[0,.25]}).observe(box);
  document.addEventListener('visibilitychange', schedule);
  motion.addEventListener('change', () => show(at));
  show(0);
})();
