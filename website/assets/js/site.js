{
  const OUT = {ok: 'handled it', hit: 'drove into the hazard', disobeyed: 'disobeyed the oracle',
    collided: 'collided with another actor', unfinished: 'did not finish', expert: 'privileged expert'};
  const LEG = [['ok', 'handled'], ['hit', 'drove into the hazard'], ['disobeyed', 'disobeyed the oracle'], ['collided', 'other collision'], ['unfinished', 'did not finish']];
  const $ = (s, r) => (r || document).querySelector(s);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const tip = $('#tip');
  const showTip = (e, html) => { tip.innerHTML = html; tip.hidden = false; const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(e.clientX + 14, innerWidth - w - 8)) + 'px'; tip.style.top = (e.clientY + 16 + h > innerHeight - 8 ? Math.max(8, e.clientY - h - 12) : e.clientY + 16) + 'px'; };
  const hideTip = () => { tip.hidden = true; };
  const legend = keys => LEG.filter(l => keys.includes(l[0])).map(l => '<span><i class="o ' + l[0] + '"></i>' + l[1] + '</span>').join('');
  const hoverNone = () => matchMedia('(hover: none)').matches;
  // Data saver or reduced motion: nothing plays by itself
  const LITE = !!((navigator.connection && navigator.connection.saveData) || matchMedia('(prefers-reduced-motion: reduce)').matches);
  const teaser = $('.teaser-video');
  if (teaser && LITE) { teaser.removeAttribute('autoplay'); teaser.preload = 'none'; teaser.pause(); teaser.controls = true; }
  if (teaser && !LITE) new IntersectionObserver(e => e.forEach(x => { if (x.isIntersecting) teaser.play().catch(() => {}); else teaser.pause(); })).observe(teaser);
  pipeline();

  fetch('assets/data/site.json').then(r => r.json()).then(D => {
    waffle(D);
    gallery(D);

  });

  function waffle(D) {
    const S = D.scenarios;
    const dsOf = n => ((D.results || []).find(x => x.policy === n) || {}).ds || 0;
    const rows = D.policies.map(p => ({key: p.key, name: p.name, url: p.url, n: S.filter(s => s.outcomes[p.key] === 'ok').length})).sort((a, b) => (b.n - a.n) || ((b.key === 'mcl-vla') - (a.key === 'mcl-vla')) || (dsOf(b.name) - dsOf(a.name)));
    $('#bars').innerHTML = rows.map(r => '<div class="bar"><span class="nm">' + (r.url ? '<a href="' + r.url + '" target="_blank" rel="noopener">' + esc(r.name) + '</a>' : esc(r.name)) + '</span><span class="track"><i style="width:' + (100 * r.n / S.length) + '%"></i></span>' +
      '<span class="v">' + (100 * r.n / S.length).toFixed(1) + '%</span></div>').join('') +
      '<div class="bar axis"><span></span><span class="track">' + [0, 25, 50, 75, 100].map(x => '<b style="left:' + x + '%">' + x + '%</b>').join('') + '</span><span></span></div>';
  }

  function gallery(D) {
    const S = D.scenarios, POL = D.policies, NAME = Object.fromEntries(POL.map(p => [p.key, p.name]));
    const grid = $('#grid'), filters = $('#filters');
    let current = 'All', visible = S;
    const cats = ['All'];
    S.forEach(s => { if (!cats.includes(s.cat)) cats.push(s.cat); });
    filters.innerHTML = cats.map(c => '<button class="chip" aria-pressed="' + (c === 'All') + '" data-c="' + esc(c) + '">' + esc(c) +
      '<b>' + (c === 'All' ? S.length : S.filter(s => s.cat === c).length) + '</b></button>').join('');
    filters.addEventListener('click', e => {
      const b = e.target.closest('.chip'); if (!b) return;
      current = b.dataset.c;
      filters.querySelectorAll('.chip').forEach(x => x.setAttribute('aria-pressed', x === b));
      render();
    });
    $('#g-legend').innerHTML = '<span class="lead">The six dots on each card are the six policies (' + POL.map(p => esc(p.name)).join(', ') + '), colored by outcome:</span>' + legend(LEG.map(l => l[0]));
    const play = v => { if (!v.getAttribute('src')) v.src = v.dataset.src; const p = v.play(); if (p && p.then) p.then(() => v.classList.add('on'), () => {}); };
    const stop = v => { v.pause(); v.classList.remove('on'); };
    const unload = v => { stop(v); if (v.getAttribute('src')) { v.removeAttribute('src'); v.load(); } };
    // Touch screens: only the cards well inside the screen play, at most MAXP at once; clips far off screen are unloaded
    const MAXP = 4, shown = new Set();
    const pick = () => {
      if (!hoverNone() || LITE) return;
      const mid = innerHeight / 2;
      const order = [...shown].sort((a, b) => Math.abs(a.getBoundingClientRect().top + a.offsetHeight / 2 - mid) - Math.abs(b.getBoundingClientRect().top + b.offsetHeight / 2 - mid));
      order.forEach((c, k) => { const v = c.querySelector('video'); if (k < MAXP) play(v); else stop(v); });
    };
    const io = new IntersectionObserver(ents => { ents.forEach(en => {
      if (en.intersectionRatio >= 0.6) shown.add(en.target); else { shown.delete(en.target); if (hoverNone()) stop(en.target.querySelector('video')); }
    }); pick(); }, {threshold: [0, 0.6]});
    const far = new IntersectionObserver(ents => ents.forEach(en => { if (!en.isIntersecting) unload(en.target.querySelector('video')); }), {rootMargin: '1200px 0px'});
    let tick = 0; addEventListener('scroll', () => { if (!tick) tick = requestAnimationFrame(() => { tick = 0; pick(); }); }, {passive: true});
    function render() {
      io.disconnect(); far.disconnect(); shown.clear();
      visible = S.filter(s => current === 'All' || s.cat === current);
      grid.innerHTML = visible.map((s, i) => {
        const nok = POL.filter(p => s.outcomes[p.key] === 'ok').length;
        return '<article class="card" tabindex="0" data-i="' + i + '"><div class="media"><img loading="lazy" decoding="async" width="480" height="270" src="g/' + s.id + '.jpg" alt="">' +
          '<video muted loop playsinline preload="none" data-src="g/' + s.id + '.mp4"></video></div>' +
          '<div class="body"><span class="cat">' + esc(s.cat) + '</span><h3>' + esc(s.title) + '</h3><p>' + esc(s.what) + '</p>' +
          '<div class="foot"><span class="dots">' + POL.map(p => '<i class="o ' + s.outcomes[p.key] + '" data-tip="' + esc(p.name + ': ' + OUT[s.outcomes[p.key]]) + '"></i>').join('') +
          '</span><span>' + nok + ' of 6 succeed</span></div></div></article>';
      }).join('');
      grid.querySelectorAll('.card').forEach(c => {
        const v = c.querySelector('video');
        let wait = 0;  // hover intent: a mouse that only sweeps across the grid loads nothing
        c.addEventListener('mouseenter', () => { if (!hoverNone()) wait = setTimeout(() => play(v), 140); });
        c.addEventListener('mouseleave', () => { clearTimeout(wait); if (!hoverNone()) stop(v); });
        c.addEventListener('click', () => go(+c.dataset.i));
        c.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(+c.dataset.i); } });
        io.observe(c); far.observe(c);
      });
    }
    grid.addEventListener('mousemove', e => { const t = e.target.closest('[data-tip]'); if (t) showTip(e, esc(t.dataset.tip)); else hideTip(); });
    grid.addEventListener('mouseleave', hideTip);
    render();

    const modal = $('#modal'), mv = $('#m-video');
    let cur = null;
    const go = i => { location.hash = 's-' + visible[i].id; };
    function open(s) {
      cur = s;
      $('#m-cat').textContent = s.cat;
      $('#m-title').textContent = s.title;
      $('#m-what').textContent = s.what;
      $('#m-film').innerHTML = 'Film: <b>' + esc(NAME[s.featured.policy]) + '</b>, seed 1. It ' + esc(OUT[s.featured.outcome]) + '.';
      $('#m-out').innerHTML = POL.map(p => '<tr' + (p.key === s.featured.policy ? ' class="featured"' : '') + '><td><i class="o ' + s.outcomes[p.key] + '"></i> ' +
        esc(p.name) + '</td><td>' + esc(OUT[s.outcomes[p.key]]) + '</td></tr>').join('');
      const views = [['Chase view', s.id + '-large.mp4']];
      if (s.hazardView) views.push(['Roadside view', s.id + '-hazard.mp4']);
      const vs = $('#m-views');
      vs.innerHTML = views.map((v, k) => '<button aria-pressed="' + (k === 0) + '" data-f="' + v[1] + '">' + v[0] + '</button>').join('');
      vs.onclick = e => { const b = e.target.closest('button'); if (!b) return; vs.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); mv.src = 'g/' + b.dataset.f; mv.play().catch(() => {}); };
      mv.src = 'g/' + views[0][1];
      mv.play().catch(() => {});
      if (modal.hidden) { modal.hidden = false; document.body.style.overflow = 'hidden'; $('#m-close').focus(); }
    }
    function shut() {
      if (modal.hidden) return;
      modal.hidden = true; mv.pause(); mv.removeAttribute('src'); document.body.style.overflow = '';
      const c = cur && grid.querySelector('.card[data-i="' + visible.indexOf(cur) + '"]');
      if (c) { c.focus({preventScroll: true}); c.scrollIntoView({block: 'center'}); }
    }
    function route() {
      const m = location.hash.match(/^#s-(.+)$/);
      const s = m && S.find(x => x.id === m[1]);
      if (!s) return shut();
      if (!visible.includes(s)) { current = 'All'; filters.querySelectorAll('.chip').forEach(x => x.setAttribute('aria-pressed', x.dataset.c === 'All')); render(); }
      open(s);
    }
    const step = d => { const i = visible.indexOf(cur); go((i + d + visible.length) % visible.length); };
    const close = () => { history.replaceState(null, '', '#gallery'); shut(); };
    $('#m-close').onclick = close;
    $('#m-prev').onclick = () => step(-1);
    $('#m-next').onclick = () => step(1);
    modal.addEventListener('click', e => { if (e.target === modal) close(); });
    document.addEventListener('keydown', e => {
      if (modal.hidden) return;
      if (e.key === 'Escape') close();
      if (e.key === 'ArrowRight') step(1);
      if (e.key === 'ArrowLeft') step(-1);
    });
    addEventListener('hashchange', route);
    route();
  }

  function pipeline() {
    const f = $('#pipe'); if (!f) return;
    f.classList.add('js');
    const v = f.querySelector('video');
    new IntersectionObserver((e, o) => e.forEach(x => { if (x.isIntersecting) { f.classList.add('in'); o.disconnect(); } }), {threshold: 0.25}).observe(f);
    new IntersectionObserver(e => e.forEach(x => {
      if (x.isIntersecting && !LITE) { if (!v.getAttribute('src')) v.src = v.dataset.src; v.play().catch(() => {}); } else v.pause();
    }), {threshold: 0.3}).observe(v);
    if (LITE) { v.controls = true; v.preload = 'none'; v.src = v.dataset.src; }
    const tipOf = li => li && li.dataset.tip ? '<b>' + esc(li.textContent.trim().replace(/^stuck$/, 'stuck (unfinished)')) + '</b><br>' + esc(li.dataset.tip) : '';
    f.addEventListener('mousemove', e => { const t = e.target.closest('[data-tip]'); if (t) showTip(e, tipOf(t)); else hideTip(); });
    f.addEventListener('mouseleave', hideTip);
    f.addEventListener('click', e => { const t = e.target.closest('[data-tip]'); if (t) { showTip(e, tipOf(t)); e.stopPropagation(); } });
    f.addEventListener('focusin', e => { const t = e.target.closest('[data-tip]'); if (t) { const r = t.getBoundingClientRect(); showTip({clientX: r.left, clientY: r.bottom}, tipOf(t)); } });
    f.addEventListener('focusout', hideTip);
    document.addEventListener('click', e => { if (!e.target.closest('#pipe [data-tip]') && !e.target.closest('#grid')) hideTip(); });
  }

  function compare(C) {
    const tabs = $('#compare-tabs'), grid = $('#compare-grid');
    const show = c => {
      grid.innerHTML = c.clips.map(k => '<figure class="' + (k.outcome === 'expert' ? 'expert' : '') + '"><video muted loop playsinline autoplay preload="auto" src="c/' + k.file + '"></video>' +
        '<figcaption>' + esc(k.policy) + '<span><i class="o ' + (k.outcome === 'expert' ? 'ok' : k.outcome) + '"></i>' + esc(k.outcome === 'expert' ? 'expert demonstration' : OUT[k.outcome]) + '</span></figcaption></figure>').join('');
    };
    tabs.innerHTML = C.map((c, i) => '<button class="tab" aria-pressed="' + (i === 0) + '" data-i="' + i + '">' + esc(c.scene) + '</button>').join('');
    tabs.addEventListener('click', e => { const b = e.target.closest('.tab'); if (!b) return; tabs.querySelectorAll('.tab').forEach(x => x.setAttribute('aria-pressed', x === b)); show(C[+b.dataset.i]); });
    show(C[0]);
    $('#compare-sync').onclick = () => grid.querySelectorAll('video').forEach(v => { v.currentTime = 0; v.play().catch(() => {}); });
  }

  document.querySelectorAll('.copy').forEach(b => {
    b.onclick = () => {
      const t = $(b.dataset.copyFrom).textContent;
      navigator.clipboard.writeText(t).then(() => { const o = b.textContent; b.textContent = 'Copied'; setTimeout(() => { b.textContent = o; }, 1400); }, () => {});
    };
  });
}
