'use strict';
/* global Sim */

const C = {
  ink: '#1F2A37', dim: '#55524A', line: '#CDC4AC', card: '#E9E1CC', paper: '#FBF8F0',
  a: '#1F5C99', b: '#B83227', gold: '#8F5B12', teal: '#2F7A5B',
};
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const pow10 = (k) => '10' + String(k).split('').map((c) => SUP[c]).join('');

function sci(v, digits = 2) {
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 0.01 && a < 1e4) return v.toFixed(a < 1 ? 3 : digits);
  const e = Math.floor(Math.log10(a));
  return (v / 10 ** e).toFixed(1) + '·' + pow10(e);
}

// Canvas з урахуванням щільності пікселів; повертає функцію підготовки кадру.
function hiDPI(canvas) {
  const ctx = canvas.getContext('2d');
  let w = 0, h = 0;
  return () => {
    const dpr = window.devicePixelRatio || 1;
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (cw !== w || ch !== h || canvas.width !== Math.round(cw * dpr)) {
      w = cw; h = ch;
      canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  };
}

function segmented(id, onChange) {
  const el = document.getElementById(id);
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    el.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
    onChange(b.dataset.v, b);
  });
  return {
    set(v) { el.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x.dataset.v === String(v))); },
  };
}

// Невелика бібліотека для графіків: осі, підписи, лінії.
function axes(ctx, box, xr, yr, opt = {}) {
  const { x, y, w, h } = box;
  const X = (v) => x + (v - xr[0]) / (xr[1] - xr[0]) * w;
  const Y = (v) => y + h - (v - yr[0]) / (yr[1] - yr[0]) * h;
  ctx.save();
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = C.dim; ctx.strokeStyle = C.line; ctx.lineWidth = 1;
  for (const v of opt.yticks || []) {
    ctx.beginPath(); ctx.moveTo(x, Y(v)); ctx.lineTo(x + w, Y(v)); ctx.stroke();
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.fillText(opt.yfmt ? opt.yfmt(v) : v, x - 5, Y(v));
  }
  for (const v of opt.xticks || []) {
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ctx.fillText(v, X(v), y + h + 4);
  }
  ctx.strokeStyle = C.dim;
  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + h); ctx.lineTo(x + w, y + h); ctx.stroke();
  ctx.fillStyle = C.ink; ctx.font = '12px system-ui, sans-serif';
  if (opt.title) { ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'; ctx.fillText(opt.title, x, y - 4); }
  if (opt.xlabel) { ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillStyle = C.dim; ctx.fillText(opt.xlabel, x + w, y + h - 3); }
  ctx.restore();
  return { X, Y };
}

function polyline(ctx, pts, X, Y, color, width, dash, clip) {
  if (pts.length < 2) return;
  ctx.save();
  if (clip) { ctx.beginPath(); ctx.rect(clip.x, clip.y, clip.w, clip.h); ctx.clip(); }
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = 'round';
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(X(pts[0][0]), Y(pts[0][1]));
  for (let i = 1; i < pts.length; i++) ctx.lineTo(X(pts[i][0]), Y(pts[i][1]));
  ctx.stroke();
  ctx.restore();
}

/* ====================================================================== ВКЛАДКИ */
const tabs = document.querySelectorAll('.tabs button');
function showTab(name) {
  if (!document.getElementById('tab-' + name)) name = 'suitcase';
  tabs.forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  document.querySelectorAll('.tab').forEach((s) => s.classList.toggle('active', s.id === 'tab-' + name));
  activeTab = name;
  if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
}
let activeTab = 'suitcase';
tabs.forEach((b) => b.addEventListener('click', () => showTab(b.dataset.tab)));
window.addEventListener('hashchange', () => showTab(location.hash.slice(1)));

/* ====================================================================== ВАЛІЗА */
const suit = (() => {
  const DELTAS = {
    push: { values: [0, 0.01, 0.0001, 1e-8], labels: ['0', '0.01°', '0.0001°', '10⁻⁸°'], def: 0.0001 },
    lorenz: { values: [0, 0.01, 0.001, 1e-6], labels: ['0', '0.01', '0.001', '10⁻⁶'], def: 0.001 },
  };
  const T_MAX = 30;           // секунд симуляції
  const st = {
    mode: 'push', delta: 0.0001, action: 'push', speed: 3, running: false,
    A: null, B: null, hist: [], trails: null, lor: null, cam: null, crossT: null,
  };

  const $ = (id) => document.getElementById(id);
  const wheelInputs = [...document.querySelectorAll('.wheel')];
  const floorFrame = hiDPI($('floor'));
  const chartFrame = hiDPI($('chart'));
  const insetFrame = hiDPI($('inset'));

  function renderDeltaButtons() {
    const d = DELTAS[st.mode];
    $('delta').innerHTML = d.values.map((v, i) =>
      `<button data-v="${v}" class="${v === st.delta ? 'on' : ''}">${d.labels[i]}</button>`).join('');
    $('delta-legend').textContent = st.mode === 'push'
      ? 'Відмінність B від A: кут колеса 1' : 'Відмінність B від A: старт x₀ Лоренца';
    $('delta-hint').textContent = st.delta === 0
      ? 'δ = 0: B — точна копія A. Детермінізм: шляхи мають збігтися до останнього знака.'
      : (st.mode === 'push'
        ? `Колесо 1 валізи B повернуте на ${d.labels[d.values.indexOf(st.delta)]} інакше.`
        : `У B атрактор Лоренца стартує з x₀ = 1 + ${d.labels[d.values.indexOf(st.delta)]}.`);
    $('mode-hint').textContent = st.mode === 'push'
      ? 'Сила постійна за величиною й напрямом. Хаос створюють лише коліщата, що вільно повертаються.'
      : 'Напрям сили задає атрактор Лоренца: x штовхає вбік, z вперед. Як вітер, що змінюється за рівняннями погоди.';
  }
  segmented('delta', (v) => { st.delta = Number(v); renderDeltaButtons(); reset(); });
  segmented('mode', (v) => {
    st.mode = v; st.delta = DELTAS[v].def;
    const w = v === 'push' ? [0.1, 0, 0, 0] : [0, 0, 0, 0];
    wheelInputs.forEach((el, i) => { el.value = w[i]; });
    renderDeltaButtons(); reset();
  });
  segmented('action', (v) => { st.action = v; reset(); });
  segmented('speed', (v) => { st.speed = Number(v); });
  $('angle').addEventListener('change', reset);
  wheelInputs.forEach((el) => el.addEventListener('change', reset));
  $('tracks').addEventListener('change', draw);

  function config(isB) {
    const wheels = wheelInputs.map((el) => Number(el.value) || 0);
    let x0 = 1;
    if (isB) { if (st.mode === 'push') wheels[0] += st.delta; else x0 += st.delta; }
    return {
      wheelsDeg: wheels, lorenz: st.mode === 'lorenz', x0, action: st.action,
      angleDeg: Number($('angle').value) || 0, vertical: true,
    };
  }

  function reset() {
    st.running = false;
    st.A = Sim.create(config(false));
    st.B = Sim.create(config(true));
    st.hist = [[0, st.A.th, st.B.th]];
    st.trails = { A: [[st.A.x, st.A.y]], B: [[st.B.x, st.B.y]],
      wA: Sim.wheelContacts(st.A).map((p) => [p]), wB: Sim.wheelContacts(st.B).map((p) => [p]) };
    st.lor = { A: [], B: [] };
    st.cam = { x: st.A.x, y: st.A.y, ppm: null };
    st.crossT = null;
    $('inset').style.display = st.mode === 'lorenz' ? 'block' : 'none';
    draw();
  }

  function step() {
    if (!st.running) return;
    for (let k = 0; k < st.speed && st.A.t < T_MAX - 1e-9; k++) {
      Sim.frame(st.A, (p) => st.lor.A.push([p[0], p[2]]));
      Sim.frame(st.B, (p) => st.lor.B.push([p[0], p[2]]));
      st.trails.A.push([st.A.x, st.A.y]); st.trails.B.push([st.B.x, st.B.y]);
      Sim.wheelContacts(st.A).forEach((p, i) => st.trails.wA[i].push(p));
      Sim.wheelContacts(st.B).forEach((p, i) => st.trails.wB[i].push(p));
      st.hist.push([st.A.t, st.A.th, st.B.th]);
      if (st.crossT === null && Math.abs(st.A.th - st.B.th) * 180 / Math.PI > 1) st.crossT = st.A.t;
    }
    if (st.A.t >= T_MAX - 1e-9) st.running = false;
  }

  function niceStep(ppm) {
    for (const s of [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]) if (s * ppm >= 45) return s;
    return 200;
  }

  function drawSuitcase(ctx, s, color, X, Y, ppm) {
    const c = Math.cos(s.th), sn = Math.sin(s.th);
    const L = Sim.P.length, W = Sim.P.width;
    const corners = [[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]
      .map(([u, v]) => [s.x + u * c - v * sn, s.y + u * sn + v * c]);
    ctx.save();
    ctx.beginPath();
    corners.forEach(([px, py], i) => (i ? ctx.lineTo(X(px), Y(py)) : ctx.moveTo(X(px), Y(py))));
    ctx.closePath();
    ctx.fillStyle = color + '33'; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = color; ctx.stroke();
    // ручка (лицьовий бік, локальна вісь +x)
    ctx.beginPath(); ctx.moveTo(X(s.x), Y(s.y));
    ctx.lineTo(X(s.x + 0.24 * c), Y(s.y + 0.24 * sn)); ctx.stroke();
    // колеса
    Sim.wheelContacts(s).forEach(([px, py], i) => {
      const a = s.wa[i], ca = Math.cos(a), sa = Math.sin(a);
      const pts = [[-0.06, -0.025], [0.06, -0.025], [0.06, 0.025], [-0.06, 0.025]]
        .map(([u, v]) => [px + u * ca - v * sa, py + u * sa + v * ca]);
      ctx.beginPath();
      pts.forEach(([qx, qy], j) => (j ? ctx.lineTo(X(qx), Y(qy)) : ctx.moveTo(X(qx), Y(qy))));
      ctx.closePath(); ctx.fillStyle = C.ink; ctx.fill();
    });
    // стрілка сили
    const [lx, ly] = Sim.contactLocal(s);
    const cx = s.x + lx * c - ly * sn, cy = s.y + lx * sn + ly * c;
    const ang = Math.atan2(s.fdir[1], s.fdir[0]);
    const len = 0.35, dx = len * Math.cos(ang), dy = len * Math.sin(ang);
    const [sx, sy] = s.action === 'push' ? [cx - dx, cy - dy] : [cx, cy];
    const ex = sx + dx, ey = sy + dy;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = Math.max(1.5, 0.012 * ppm);
    ctx.beginPath(); ctx.moveTo(X(sx), Y(sy)); ctx.lineTo(X(ex), Y(ey)); ctx.stroke();
    const hl = 0.08, hw = 0.05, ux = Math.cos(ang), uy = Math.sin(ang);
    ctx.beginPath(); ctx.moveTo(X(ex), Y(ey));
    ctx.lineTo(X(ex - hl * ux - hw * uy), Y(ey - hl * uy + hw * ux));
    ctx.lineTo(X(ex - hl * ux + hw * uy), Y(ey - hl * uy - hw * ux));
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  function drawFloor() {
    const { ctx, w, h } = floorFrame();
    const A = st.A, B = st.B;
    // камера стежить за серединою між валізами й віддаляється, коли вони розходяться
    const mx = (A.x + B.x) / 2, my = (A.y + B.y) / 2;
    const hx = Math.abs(A.x - B.x) * 0.6 + 0.9, hy = Math.abs(A.y - B.y) * 0.6 + 0.9;
    const target = Math.min(w / (2 * hx), h / (2 * hy), h / 2.4);
    const cam = st.cam;
    if (cam.ppm === null) cam.ppm = target;
    cam.ppm = target < cam.ppm ? target : cam.ppm + (target - cam.ppm) * 0.15;  // віддаляємось одразу
    cam.x = mx; cam.y = my;            // валізи їдуть до 40 м/с, тож камера тримається точно на них
    const ppm = cam.ppm;
    const X = (v) => w / 2 + (v - cam.x) * ppm;
    const Y = (v) => h / 2 - (v - cam.y) * ppm;

    // сітка
    const g = niceStep(ppm);
    ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
    const x0 = cam.x - w / 2 / ppm, x1 = cam.x + w / 2 / ppm, y0 = cam.y - h / 2 / ppm, y1 = cam.y + h / 2 / ppm;
    for (let v = Math.floor(x0 / g) * g; v <= x1; v += g) { ctx.beginPath(); ctx.moveTo(X(v), 0); ctx.lineTo(X(v), h); ctx.stroke(); }
    for (let v = Math.floor(y0 / g) * g; v <= y1; v += g) { ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(w, Y(v)); ctx.stroke(); }
    ctx.setLineDash([]);
    ctx.fillStyle = C.dim; ctx.font = '12px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    ctx.fillText(`клітинка = ${g} м`, 10, h - 8);

    // сліди: B під A, щоб при δ = 0 було видно, що вони збігаються
    const tr = st.trails;
    if ($('tracks').checked) {
      tr.wB.forEach((p) => polyline(ctx, p, X, Y, C.b + 'AA', 1.2));
      tr.wA.forEach((p) => polyline(ctx, p, X, Y, C.a + 'AA', 1.2));
    }
    polyline(ctx, tr.B, X, Y, C.b, 2.4, [7, 5]);
    polyline(ctx, tr.A, X, Y, C.a, 2.4, [7, 5]);
    drawSuitcase(ctx, B, C.b, X, Y, ppm);
    drawSuitcase(ctx, A, C.a, X, Y, ppm);
  }

  function drawInset() {
    if (st.mode !== 'lorenz') return;
    const { ctx, w, h } = insetFrame();
    const box = { x: 30, y: 22, w: w - 40, h: h - 44 };
    const { X, Y } = axes(ctx, box, [-25, 25], [0, 55],
      { title: 'Лоренц, проєкція x–z', xticks: [-20, 0, 20], yticks: [0, 25, 50] });
    const thin = (a) => a.filter((_, i) => i % 2 === 0 || i === a.length - 1);
    const clip = box;
    polyline(ctx, thin(st.lor.A), X, Y, C.a + 'CC', 0.8, null, clip);
    polyline(ctx, thin(st.lor.B), X, Y, C.b + 'CC', 0.8, null, clip);
    for (const [arr, col] of [[st.lor.A, C.a], [st.lor.B, C.b]]) {
      const p = arr[arr.length - 1];
      if (p) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 3.5, 0, 7); ctx.fill(); }
    }
  }

  function drawChart() {
    const { ctx, w, h } = chartFrame();
    const half = w / 2;
    const deg = 180 / Math.PI;
    const tmax = T_MAX;
    // ліворуч: кути повороту
    const hs = st.hist;
    let lo = Infinity, hi = -Infinity;
    for (const [, a, b] of hs) { lo = Math.min(lo, a * deg, b * deg); hi = Math.max(hi, a * deg, b * deg); }
    if (hi - lo < 20) { const m = (hi + lo) / 2; lo = m - 10; hi = m + 10; }
    const span = hi - lo, stp = [10, 20, 45, 90, 180, 360, 720, 1440, 3600].find((s) => span / s <= 5) || 7200;
    const yt = []; for (let v = Math.ceil(lo / stp) * stp; v <= hi; v += stp) yt.push(v);
    const L = axes(ctx, { x: 52, y: 24, w: half - 74, h: h - 50 }, [0, tmax], [lo, hi],
      { title: 'Поворот валізи θ(t), °', xticks: [0, 10, 20, 30], yticks: yt, xlabel: 'час, с', yfmt: (v) => v + '°' });
    polyline(ctx, hs.map(([t, a]) => [t, a * deg]), L.X, L.Y, C.a, 2.4);
    polyline(ctx, hs.map(([t, , b]) => [t, b * deg]), L.X, L.Y, C.b, 1.5, [5, 4]);

    // праворуч: |Δθ| у логарифмічному масштабі
    const box = { x: half + 52, y: 24, w: half - 70, h: h - 50 };
    const R = axes(ctx, box, [0, tmax], [-16, 5],
      { title: 'Різниця |θA − θB|, °  (log₁₀)', xticks: [0, 10, 20, 30], yticks: [-15, -10, -5, 0],
        xlabel: 'час, с', yfmt: (v) => (v === 0 ? '1' : pow10(v)) });
    const pts = hs.filter(([, a, b]) => a !== b).map(([t, a, b]) => [t, Math.log10(Math.abs(a - b) * deg)]);
    polyline(ctx, pts, R.X, R.Y, C.ink, 1.8, null, box);
    ctx.save(); ctx.strokeStyle = C.gold; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(box.x, R.Y(0)); ctx.lineTo(box.x + box.w, R.Y(0)); ctx.stroke();
    ctx.fillStyle = C.gold; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
    ctx.fillText('1° — різницю видно оком', box.x + box.w, R.Y(0) - 2);
    if (st.crossT !== null) {
      ctx.beginPath(); ctx.moveTo(R.X(st.crossT), box.y); ctx.lineTo(R.X(st.crossT), box.y + box.h); ctx.stroke();
      ctx.textAlign = 'left'; ctx.fillText(`t = ${st.crossT.toFixed(1)} с`, R.X(st.crossT) + 4, box.y + 12);
    }
    ctx.restore();
    if (!pts.length && hs.length > 1) {
      ctx.fillStyle = C.teal; ctx.font = '600 13px system-ui, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText('A і B збігаються точно: різниця = 0', box.x + box.w / 2, box.y + box.h / 2);
    }
  }

  function readouts() {
    const deg = 180 / Math.PI;
    const d = Math.abs(st.A.th - st.B.th) * deg;
    $('r-t').textContent = st.A.t.toFixed(2) + ' с';
    $('r-a').textContent = (st.A.th * deg).toFixed(1) + '°';
    $('r-b').textContent = (st.B.th * deg).toFixed(1) + '°';
    $('r-d').textContent = sci(d) + '°';
    $('r-s').textContent = sci(Math.hypot(st.A.x - st.B.x, st.A.y - st.B.y)) + ' м';
  }

  function draw() { drawFloor(); drawInset(); drawChart(); readouts(); }

  $('start').addEventListener('click', () => {
    if (st.A.t >= T_MAX - 1e-9) reset();
    st.running = true;
  });
  $('pause').addEventListener('click', () => { st.running = false; });
  $('reset').addEventListener('click', reset);

  renderDeltaButtons();
  reset();
  const qs = new URLSearchParams(location.search);
  if (qs.get('mode') === 'lorenz') document.querySelector('#mode button[data-v="lorenz"]').click();
  if (qs.has('autoplay')) st.running = true;
  if (qs.get('ff')) {                       // ?ff=20 — перемотати на 20 с (для перевірки)
    st.running = true; const sp = st.speed; st.speed = Math.round(Number(qs.get('ff')) / Sim.P.dt);
    step(); st.speed = sp; st.running = qs.has('autoplay');
  }
  return { tick() { step(); draw(); } };
})();

/* ====================================================================== АТРАКТОР */
const lor = (() => {
  const $ = (id) => document.getElementById(id);
  const attrFrame = hiDPI($('attr'));
  const chartFrame = hiDPI($('lchart'));
  const DT = 0.005, LAM = 0.9056, TRAIL = 9000;
  const st = { running: true, yaw: 0.6, pitch: 0.35, drag: null, auto: true };

  const regimes = [
    [1, 'r < 1: рідина нерухома, усе прямує в точку O = (0, 0, 0). Похибка згасає.'],
    [13.926, '1 < r < 13.93: рівні вали. Траєкторія по спіралі прямує в C±. Похибка згасає.'],
    [24.06, '13.93 < r < 24.06: гомоклінічний вибух дав перехідний хаос, але врешті траєкторія сідає на вали C±.'],
    [470 / 19, '24.06 < r < 24.74: дивний атрактор і стійкі вали співіснують. Результат залежить від старту.'],
    [Infinity, 'r > 470/19 ≈ 24.74: вали нестійкі (субкритичний Хопф), рух хаотичний.'],
  ];

  function reset() {
    const r = Number($('l-r').value), k = Number($('l-delta').value);
    st.r = r; st.d0 = 10 ** -k; st.k = k;
    let p = [1, 1, 1];
    if (r >= 24.06) for (let i = 0; i < 3000; i++) p = Sim.rk4(p, DT, 10, r, 8 / 3); // вийти на атрактор
    st.p1 = p; st.p2 = [p[0] + st.d0, p[1], p[2]];
    st.t = 0; st.tr1 = [p]; st.tr2 = [st.p2]; st.hist = [[0, Math.log10(st.d0)]]; st.tp = null;
    $('l-delta-v').textContent = pow10(-k);
    $('l-r-v').textContent = r.toFixed(1);
    let txt = regimes.find(([lim]) => r < lim)[1];
    if (r > 1) {
      const q = Math.sqrt(8 / 3 * (r - 1));
      txt += ` Рівноваги C± = (±${q.toFixed(2)}, ±${q.toFixed(2)}, ${(r - 1).toFixed(1)}).`;
    }
    $('l-r-regime').textContent = txt;
    $('l-tpth').textContent = Math.abs(r - 28) < 0.05 ? (Math.log(1 / st.d0) / LAM).toFixed(1) : 'лише для r = 28';
    $('l-tp').textContent = '—';
  }

  function step() {
    const n = Number($('l-speed').value);
    for (let i = 0; i < n; i++) {
      st.p1 = Sim.rk4(st.p1, DT, 10, st.r, 8 / 3);
      st.p2 = Sim.rk4(st.p2, DT, 10, st.r, 8 / 3);
      st.t += DT;
      st.tr1.push(st.p1); st.tr2.push(st.p2);
    }
    if (st.tr1.length > TRAIL) { st.tr1.splice(0, st.tr1.length - TRAIL); st.tr2.splice(0, st.tr2.length - TRAIL); }
    const d = Math.hypot(st.p1[0] - st.p2[0], st.p1[1] - st.p2[1], st.p1[2] - st.p2[2]);
    st.hist.push([st.t, Math.log10(Math.max(d, 1e-300))]);
    if (st.tp === null && d > 1) { st.tp = st.t; $('l-tp').textContent = st.t.toFixed(1); }
    $('l-t').textContent = st.t.toFixed(1);
    $('l-d').textContent = sci(d);
    if (st.auto && !st.drag) st.yaw += 0.003;
  }

  function project(w, h) {
    const zc = st.r > 1 ? Math.max(st.r - 1, 3) : 1;
    const ext = Math.max(8, 2.1 * st.r + 12);
    const s = Math.min(w, h) / ext * 0.95;
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw), cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    return (p) => {
      const X = p[0] * cy - p[1] * sy, Yd = p[0] * sy + p[1] * cy, Z = p[2] - zc;
      return [w / 2 + X * s, h / 2 - (Z * cp - Yd * sp) * s];
    };
  }

  function drawTrail(ctx, tr, P, color, width) {
    if (tr.length < 2) return;
    const seg = 600;
    for (let start = 0; start < tr.length - 1; start += seg) {
      const end = Math.min(tr.length - 1, start + seg);
      const age = 1 - (tr.length - end) / tr.length;
      ctx.globalAlpha = 0.12 + 0.78 * age ** 2;
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath();
      let q = P(tr[start]); ctx.moveTo(q[0], q[1]);
      for (let i = start + 1; i <= end; i++) { q = P(tr[i]); ctx.lineTo(q[0], q[1]); }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const q = P(tr[tr.length - 1]);
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(q[0], q[1], 5, 0, 7); ctx.fill();
  }

  function drawAttr() {
    const { ctx, w, h } = attrFrame();
    const P = project(w, h);
    // осі координат
    ctx.strokeStyle = C.line; ctx.lineWidth = 1;
    const o = P([0, 0, 0]);
    for (const [v, lab] of [[[15, 0, 0], 'x'], [[0, 15, 0], 'y'], [[0, 0, 15], 'z']]) {
      const q = P(v);
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      ctx.fillStyle = C.dim; ctx.font = '12px system-ui, sans-serif'; ctx.fillText(lab, q[0] + 4, q[1]);
    }
    if (st.r > 1) {
      const q = Math.sqrt(8 / 3 * (st.r - 1));
      for (const sg of [1, -1]) {
        const c = P([sg * q, sg * q, st.r - 1]);
        ctx.strokeStyle = C.gold; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(c[0] - 5, c[1] - 5); ctx.lineTo(c[0] + 5, c[1] + 5);
        ctx.moveTo(c[0] + 5, c[1] - 5); ctx.lineTo(c[0] - 5, c[1] + 5); ctx.stroke();
        ctx.fillStyle = C.gold; ctx.font = '12px system-ui, sans-serif';
        ctx.fillText(sg > 0 ? 'C+' : 'C−', c[0] + 7, c[1] - 6);
      }
    }
    drawTrail(ctx, st.tr1, P, C.a, 1.6);
    drawTrail(ctx, st.tr2, P, C.b, 1.1);
  }

  function drawChart() {
    const { ctx, w, h } = chartFrame();
    const tmax = Math.max(40, Math.ceil(st.t / 10) * 10);
    const xt = []; for (let v = 0; v <= tmax; v += tmax > 80 ? 20 : 10) xt.push(v);
    const box = { x: 52, y: 24, w: w - 70, h: h - 50 };
    const { X, Y } = axes(ctx, box, [0, tmax], [-15, 3],
      { title: 'Відстань між прогнозами δ(t)  (log₁₀)', xticks: xt, yticks: [-15, -10, -5, 0],
        xlabel: 'модельний час', yfmt: (v) => (v === 0 ? '1' : pow10(v)) });
    if (Math.abs(st.r - 28) < 0.05) {
      const y0 = Math.log10(st.d0);
      polyline(ctx, [[0, y0], [tmax, y0 + LAM * tmax / Math.LN10]], X, Y, C.gold, 1.5, [6, 5], box);
      ctx.fillStyle = C.gold; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText('теорія: δ₀·e^(0.906·t)', box.x + box.w - 4, box.y + 12);
    }
    polyline(ctx, st.hist.filter((_, i) => i % 2 === 0 || i === st.hist.length - 1), X, Y, C.ink, 1.6, null, box);
    if (st.tp !== null) {
      ctx.save(); ctx.strokeStyle = C.b; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(X(st.tp), box.y); ctx.lineTo(X(st.tp), box.y + box.h); ctx.stroke();
      ctx.fillStyle = C.b; ctx.font = '11px system-ui, sans-serif';
      ctx.fillText(`T_p = ${st.tp.toFixed(1)}`, X(st.tp) + 4, box.y + 12);
      ctx.restore();
    }
  }

  const cv = $('attr');
  cv.addEventListener('pointerdown', (e) => { st.drag = [e.clientX, e.clientY]; st.auto = false; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', (e) => {
    if (!st.drag) return;
    st.yaw += (e.clientX - st.drag[0]) * 0.008;
    st.pitch = Math.max(-1.4, Math.min(1.4, st.pitch + (e.clientY - st.drag[1]) * 0.008));
    st.drag = [e.clientX, e.clientY];
  });
  cv.addEventListener('pointerup', () => { st.drag = null; });
  cv.addEventListener('dblclick', () => { st.auto = true; });

  $('l-delta').addEventListener('input', reset);
  const presets = segmented('r-presets', (v) => { $('l-r').value = v; reset(); });
  $('l-r').addEventListener('input', () => { presets.set($('l-r').value); reset(); });
  $('l-start').addEventListener('click', () => { reset(); st.running = true; });
  $('l-pause').addEventListener('click', () => {
    st.running = !st.running;
    $('l-pause').textContent = st.running ? '❚❚ Пауза' : '▶ Далі';
  });

  reset();
  const ff = Number(new URLSearchParams(location.search).get('ff'));
  if (ff) { const n = Math.round(ff / DT / Number($('l-speed').value)); for (let i = 0; i < n; i++) step(); }
  return { tick() { if (st.running) step(); drawAttr(); drawChart(); } };
})();

/* ====================================================================== ЦИКЛ */
showTab(location.hash.slice(1) || 'suitcase');
(function loop() {
  if (activeTab === 'suitcase') suit.tick();
  else if (activeTab === 'lorenz') lor.tick();
  requestAnimationFrame(loop);
})();
