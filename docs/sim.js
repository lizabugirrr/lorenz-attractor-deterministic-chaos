// Фізика валізи й система Лоренца без DOM.
// Пряме перенесення suitcase_lorenz_attractor.py: ті самі параметри, підкроки
// і напівнеявний метод Ейлера, тож поведінка збігається з Python-версією.
(function (root) {
  'use strict';

  const P = {
    length: 0.70, width: 0.45, mass: 15.0, g: 9.81,
    trail: 0.03,      // винос поворотного колеса (м)
    Isw: 2e-3,        // момент інерції поворотного вузла
    bsw: 2e-3,        // тертя в підшипнику повороту
    mu: 0.6,          // тертя колеса об підлогу
    crr: 0.02,        // опір коченню
    cair: 1.0,        // в'язкий опір (Н·с/м)
    vs: 0.05,         // згладжування tanh (м/с)
    substeps: 20, dt: 0.02, force: 40.0,
    lspeed: 2.0,      // одиниць часу Лоренца на секунду
    llat: 0.7, llon: 0.3,
    sigma: 10.0, rho: 28.0, beta: 8.0 / 3.0,
  };
  P.inertia = P.mass * (P.length ** 2 + P.width ** 2) / 12;

  const L = P.length, W = P.width;
  const MOUNTS = [
    [L / 2 - 0.08, W / 2], [L / 2 - 0.08, -W / 2],
    [-L / 2 + 0.08, W / 2], [-L / 2 + 0.08, -W / 2],
  ];
  const FACES = [[-L / 2, 0], [L / 2, 0], [0, -W / 2], [0, W / 2]];
  const RAD = Math.PI / 180;

  function create(o) {
    return {
      x: -0.3, y: 0, th: o.vertical === false ? 0 : Math.PI / 2,
      vx: 0, vy: 0, om: 0,
      wa: o.wheelsDeg.map((d) => d * RAD), wr: [0, 0, 0, 0],
      lz: [o.x0 ?? 1, o.y0 ?? 1, o.z0 ?? 1],
      lorenz: !!o.lorenz, action: o.action || 'push',
      base: (o.angleDeg || 0) * RAD,
      t: 0, fdir: [Math.cos((o.angleDeg || 0) * RAD), Math.sin((o.angleDeg || 0) * RAD)],
    };
  }

  // Грань, до якої прикладено силу: найзадніша для «штовхати», найпередніша для «тягнути».
  function contactLocal(s) {
    const c = Math.cos(s.th), sn = Math.sin(s.th);
    let idx = 0, best = null;
    for (let i = 0; i < 4; i++) {
      const gx = FACES[i][0] * c - FACES[i][1] * sn;
      if (best === null || (s.action === 'push' ? gx < best : gx > best)) { best = gx; idx = i; }
    }
    return FACES[idx];
  }

  function lorenzRHS(p, sigma, rho, beta) {
    return [sigma * (p[1] - p[0]), p[0] * (rho - p[2]) - p[1], p[0] * p[1] - beta * p[2]];
  }

  function rk4(p, d, sigma = P.sigma, rho = P.rho, beta = P.beta) {
    const k1 = lorenzRHS(p, sigma, rho, beta);
    const k2 = lorenzRHS([p[0] + d / 2 * k1[0], p[1] + d / 2 * k1[1], p[2] + d / 2 * k1[2]], sigma, rho, beta);
    const k3 = lorenzRHS([p[0] + d / 2 * k2[0], p[1] + d / 2 * k2[1], p[2] + d / 2 * k2[2]], sigma, rho, beta);
    const k4 = lorenzRHS([p[0] + d * k3[0], p[1] + d * k3[1], p[2] + d * k3[2]], sigma, rho, beta);
    return [0, 1, 2].map((i) => p[i] + d / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  }

  function physicsStep(s, Fx, Fy, h) {
    const c = Math.cos(s.th), sn = Math.sin(s.th);
    const N = P.mass * P.g / 4;
    let Fsx = 0, Fsy = 0, tauW = 0;
    const Fn = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const rx = MOUNTS[i][0] * c - MOUNTS[i][1] * sn;
      const ry = MOUNTS[i][0] * sn + MOUNTS[i][1] * c;
      const vAx = s.vx - s.om * ry, vAy = s.vy + s.om * rx;
      const tx = Math.cos(s.wa[i]), ty = Math.sin(s.wa[i]);
      const nx = -ty, ny = tx;
      const u = vAx * tx + vAy * ty;              // швидкість кочення
      const w = vAx * nx + vAy * ny;              // бічна швидкість осі
      const slip = w - P.trail * s.wr[i];         // бічне ковзання в точці контакту
      Fn[i] = -P.mu * N * Math.tanh(slip / P.vs);
      const Fr = -P.crr * N * Math.tanh(u / P.vs);
      const fx = Fn[i] * nx + Fr * tx, fy = Fn[i] * ny + Fr * ty;
      Fsx += fx; Fsy += fy;
      tauW += rx * fy - ry * fx;
    }
    const [lx, ly] = contactLocal(s);
    const hx = lx * c - ly * sn, hy = lx * sn + ly * c;
    const tau = hx * Fy - hy * Fx + tauW;
    const Ftx = Fx + Fsx - P.cair * s.vx, Fty = Fy + Fsy - P.cair * s.vy;

    s.vx += Ftx / P.mass * h;
    s.vy += Fty / P.mass * h;
    s.om += tau / P.inertia * h;
    for (let i = 0; i < 4; i++) s.wr[i] += (-P.trail * Fn[i] - P.bsw * s.wr[i]) / P.Isw * h;
    s.x += s.vx * h; s.y += s.vy * h; s.th += s.om * h;
    for (let i = 0; i < 4; i++) s.wa[i] += s.wr[i] * h;
  }

  // Один кадр (dt = 0.02 с) = 20 підкроків. onLorenz(p) отримує стан Лоренца.
  function frame(s, onLorenz) {
    const h = P.dt / P.substeps;
    const ex = Math.cos(s.base), ey = Math.sin(s.base);
    const nx = -ey, ny = ex;
    let dx = ex, dy = ey;
    for (let k = 0; k < P.substeps; k++) {
      dx = ex; dy = ey;
      if (s.lorenz) {
        s.lz = rk4(s.lz, h * P.lspeed);
        if (onLorenz && k % 5 === 0) onLorenz(s.lz);
        const lat = Math.max(-1, Math.min(1, s.lz[0] / 20));
        const lon = Math.max(-1, Math.min(1, (s.lz[2] - 24) / 25));
        dx = ex * (1 + P.llon * lon) + nx * P.llat * lat;
        dy = ey * (1 + P.llon * lon) + ny * P.llat * lat;
      }
      physicsStep(s, P.force * dx, P.force * dy, h);
    }
    s.fdir = [dx, dy];
    s.t += P.dt;
  }

  function wheelContacts(s) {
    const c = Math.cos(s.th), sn = Math.sin(s.th);
    return MOUNTS.map(([mx, my], i) => [
      s.x + mx * c - my * sn - P.trail * Math.cos(s.wa[i]),
      s.y + mx * sn + my * c - P.trail * Math.sin(s.wa[i]),
    ]);
  }

  const api = { P, MOUNTS, create, frame, rk4, contactLocal, wheelContacts };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Sim = api;
})(this);
