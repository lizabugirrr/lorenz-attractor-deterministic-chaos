"""
Додаткові дослідження для звіту (report/study.tex, розділи про Хопфа,
відображення Лоренца і Лоренц-96):

  1. Перший ляпуновський коефіцієнт l1 у точці біфуркації Хопфа (r = 470/19):
     знак l1 > 0 доводить, що біфуркація субкритична.
  2. Чисельна перевірка: радіус нестійкого циклу навколо C+ при r < r_H
     (бісекцією) росте як (r_H - r)^{1/2}.
  3. Відображення Лоренца z_n -> z_{n+1}: |f'| > 1 скрізь, отже всі цикли
     нестійкі -> рух неперіодичний (аргумент Лоренца 1963 р.).
  4. Лоренц-96: як ростуть хаос і межа прогнозу з кількістю змінних N
     та з «нагріванням» F.

Запуск:  python experiments/extra_study.py   (~2-4 хв)
Результат: results/numbers_extra.tex, results/extra.json, figures/ext_*.png
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import linregress

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lorenzlab import style  # noqa: E402
from lorenzlab.style import NAVY, ORANGE, TEAL, GOLD, GREY, save  # noqa: E402
from lorenzlab.core import SIGMA, BETA, RHO, jacobian, fixed_points, hopf_rho, integrate  # noqa: E402
from lorenzlab.analysis import z_maxima  # noqa: E402
from lorenzlab.lyapunov import kaplan_yorke  # noqa: E402
from lorenzlab.weather import l96_integrate, l96_lyapunov  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
style.setup()
R = {}


# ---------------------------------------------------------------------------
# 1. Перший ляпуновський коефіцієнт (формула Кузнєцова для квадратичного поля)
# ---------------------------------------------------------------------------
def B(u, v):
    """Симетрична білінійна форма другого порядку: f(C+u) = A u + B(u,u)/2.
    Для Лоренца f2 = -xz, f3 = xy (усі другі похідні сталі, C = 0)."""
    return np.array([0.0 * u[0],
                     -(u[0] * v[2] + u[2] * v[0]),
                     u[0] * v[1] + u[1] * v[0]], dtype=complex)


def first_lyapunov_coefficient(sigma=SIGMA, beta=BETA):
    rH = hopf_rho(sigma, beta)
    A = jacobian(fixed_points(sigma, rH, beta)[1], sigma, rH, beta)
    ev, V = np.linalg.eig(A)
    i = np.argmax(ev.imag)
    omega = ev[i].imag
    q = V[:, i]
    evT, W = np.linalg.eig(A.T)
    j = np.argmin(np.abs(evT - (-1j * omega)))
    p = W[:, j]
    p = p / np.conj(np.vdot(p, q))          # нормування <p, q> = conj(p)·q = 1
    I = np.eye(3)
    h11 = np.linalg.solve(A, B(q, np.conj(q)))            # A^{-1} B(q, q̄)
    h20 = np.linalg.solve(2j * omega * I - A, B(q, q))   # (2iω - A)^{-1} B(q, q)
    g = -2 * np.vdot(p, B(q, h11)) + np.vdot(p, B(np.conj(q), h20))
    l1 = g.real / (2 * omega)
    # швидкість перетину: d Re λ / d r у точці r_H
    eps = 1e-6
    def re_lam(r):
        e = np.linalg.eigvals(jacobian(fixed_points(sigma, r, beta)[1], sigma, r, beta))
        return e[np.argmax(e.imag)].real
    dmu = (re_lam(rH + eps) - re_lam(rH - eps)) / (2 * eps)
    return rH, omega, l1, dmu


# ---------------------------------------------------------------------------
# 2. Радіус нестійкого циклу при r < r_H (бісекція)
# ---------------------------------------------------------------------------
def escapes(a, r, e_dir, T, dt=0.004):
    """Старт у C+ + a·e. Повертає True, якщо траєкторія перескочила на інше
    крило (x < 0), тобто стартувала ззовні нестійкого циклу."""
    c = fixed_points(SIGMA, r, BETA)[1]
    tr = integrate(c + a * e_dir, dt, int(T / dt), SIGMA, r, BETA, 10)
    return bool((tr[:, 0] < 0).any())


def unstable_cycle_radius(r, dmu, tol=1e-3):
    A = jacobian(fixed_points(SIGMA, r, BETA)[1], SIGMA, r, BETA)
    ev, V = np.linalg.eig(A)
    v = V[:, np.argmax(ev.imag)]
    e_dir = v.real / np.linalg.norm(v.real)
    # біля r_H усе відбувається повільно (Re λ ≈ -dmu·(r_H-r)), тому час
    # спостереження масштабуємо: T ~ 40 характерних часів
    T = min(40.0 / (dmu * (hopf_rho() - r)), 6000.0)
    esc = lambda a: escapes(a, r, e_dir, T)
    lo, hi = 1e-2, 15.0
    if esc(lo) or not esc(hi):
        return np.nan
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if esc(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    rH, omega, l1, dmu = first_lyapunov_coefficient()
    print(f"r_H={rH:.6f}  omega={omega:.5f}  l1={l1:.6e}  dRe(lambda)/dr={dmu:.6f}")
    R.update(r_H=rH, omega_H=omega, l1=l1, dmu_dr=dmu)
    # перевірка: l1 > 0 для кількох інших σ (загальна картина)
    R["l1_other_sigma"] = {str(s): first_lyapunov_coefficient(s, BETA)[2] for s in [5.0, 10.0, 16.0, 20.0]}
    print("  l1 for other sigma:", R["l1_other_sigma"])

    # 2. радіус нестійкого циклу
    dr = np.array([0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    rad = np.array([unstable_cycle_radius(rH - d, dmu) for d in dr])
    ok = np.isfinite(rad)
    small = ok & (dr <= 0.4)
    fit = linregress(np.log(dr[small]), np.log(rad[small]))
    # теорія нормальної форми: амплітуда ρ = sqrt(dmu·(r_H-r)/l1) у координатах q
    R["cycle_theory_amp"] = np.sqrt(dmu * dr / l1).tolist()
    print("  radii:", dict(zip(dr.round(3), rad.round(4))), " slope", fit.slope)
    R["cycle_dr"] = dr.tolist(); R["cycle_rad"] = rad.tolist()
    R["cycle_slope"] = fit.slope; R["cycle_slope_err"] = fit.stderr

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axs[0]
    # приклад: дві траєкторії з обох боків циклу при r = r_H - 0.4
    r = rH - 0.4
    a_star = rad[list(dr).index(0.4)]
    c = fixed_points(SIGMA, r, BETA)[1]
    A = jacobian(c, SIGMA, r, BETA); ev, V = np.linalg.eig(A)
    v = V[:, np.argmax(ev.imag)]; e_dir = v.real / np.linalg.norm(v.real)
    for k, col, lab in [(0.97, TEAL, "всередині: згасає до $C_+$"), (1.03, ORANGE, "ззовні: тікає")]:
        tr = integrate(c + k * a_star * e_dir, 0.002, 15000, SIGMA, r, BETA, 2)
        ax.plot(tr[:, 0], tr[:, 2], color=col, lw=0.7, label=lab)
    ax.plot(c[0], c[2], "o", color=NAVY, ms=5)
    ax.set_xlabel("$x$"); ax.set_ylabel("$z$")
    ax.set_title(f"$r = r_H - 0.4$: нестійкий цикл розділяє долі")
    ax.legend(fontsize=9, loc="upper left")
    ax = axs[1]
    ax.loglog(dr[ok], rad[ok], "o", color=NAVY, label="бісекція")
    xx = np.logspace(np.log10(dr[ok].min()), np.log10(dr[ok].max()), 50)
    ax.loglog(xx, np.exp(fit.intercept) * xx ** fit.slope, "--", color=ORANGE,
              label=f"нахил {fit.slope:.3f} (теорія 0.5)")
    ax.set_xlabel("$r_H - r$"); ax.set_ylabel("радіус нестійкого циклу")
    ax.set_title("Субкритичний Хопф: радіус $\\propto\\sqrt{r_H-r}$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, "ext_hopf", png=True)

    # 3. відображення Лоренца
    zm = z_maxima(np.array([1.0, 1.0, 1.0]), 0.002, 50000, 4_000_000)
    zn, zn1 = zm[:-1], zm[1:]
    order = np.argsort(zn)
    xs, ys = zn[order], zn1[order]
    bins = np.linspace(xs.min(), xs.max(), 50)
    slopes, centers = [], []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (xs >= a) & (xs < b)
        if m.sum() > 30:
            slopes.append(linregress(xs[m], ys[m]).slope); centers.append(0.5 * (a + b))
    slopes = np.abs(np.array(slopes))
    # нерухома точка відображення (z* = f(z*)) і нахил у ній
    d = ys - xs
    k = np.where(np.diff(np.sign(d)) != 0)[0]
    zstar = xs[k[0]] if len(k) else np.nan
    R.update(map_n=int(len(zm)), map_min_slope=float(slopes.min()), map_zstar=float(zstar),
             map_zmin=float(zm.min()), map_zmax=float(zm.max()))
    print(f"  Lorenz map: {len(zm)} maxima, min|f'|={slopes.min():.3f}, z*={zstar:.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax = axs[0]
    ax.plot(zn, zn1, ".", ms=1.0, color=NAVY)
    lo, hi = zm.min() - 1, zm.max() + 1
    ax.plot([lo, hi], [lo, hi], "--", color=ORANGE, lw=1, label="$z_{n+1}=z_n$")
    # павутинна діаграма кількох кроків
    w = zm[200:212]
    for a_, b_ in zip(w[:-1], w[1:]):
        ax.plot([a_, a_], [a_, b_], color=GOLD, lw=0.8); ax.plot([a_, b_], [b_, b_], color=GOLD, lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("$z_n$"); ax.set_ylabel("$z_{n+1}$"); ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Відображення Лоренца (максимуми $z$)")
    ax = axs[1]
    ax.plot(centers, slopes, "o-", color=TEAL, ms=3)
    ax.axhline(1, color=ORANGE, ls="--")
    ax.set_xlabel("$z_n$"); ax.set_ylabel("$|f'(z_n)|$")
    ax.set_title(f"Розтяг скрізь: $\\min|f'|\\approx{slopes.min():.2f}>1$")
    fig.tight_layout()
    save(fig, "ext_lorenz_map", png=True)

    # 4. Лоренц-96: N і F
    def l96_spec(N, F, k, n_steps=60000, seed=0):
        rng = np.random.default_rng(seed)
        x0 = F * np.ones(N) + 0.01 * rng.normal(size=N)
        x0 = l96_integrate(x0, 0.01, 3000, F)[-1]
        return l96_lyapunov(x0, 0.01, 2000, n_steps, F, k, 5)

    Ns = [10, 20, 40, 80]
    l96N = []
    for N in Ns:
        lam = l96_spec(N, 8.0, N)
        l96N.append(dict(N=N, lam1=float(lam[0]), npos=int((lam > 1e-3).sum()), DKY=float(kaplan_yorke(lam))))
        print("  L96 N", l96N[-1])
    Fs = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    l96F = []
    for F in Fs:
        lam = l96_spec(40, F, 1)
        l96F.append(dict(F=F, lam1=float(lam[0]), days=float(5 * np.log(2) / lam[0]) if lam[0] > 0.01 else None))
        print("  L96 F", l96F[-1])
    R["l96_N"] = l96N; R["l96_F"] = l96F

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    ax.plot(Ns, [d_["npos"] for d_ in l96N], "o-", color=ORANGE, label="к-сть додатних $\\lambda_i$")
    ax.plot(Ns, [d_["DKY"] for d_ in l96N], "s-", color=NAVY, label="$D_{KY}$")
    ax2 = ax.twinx()
    ax2.plot(Ns, [d_["lam1"] for d_ in l96N], "^--", color=TEAL, label="$\\lambda_1$")
    ax2.set_ylim(0, 3); ax2.set_ylabel("$\\lambda_1$", color=TEAL)
    ax.set_xlabel("кількість змінних $N$"); ax.set_xscale("log", base=2); ax.set_xticks(Ns, [str(n) for n in Ns])
    ax.set_title("Більше змінних $\\Rightarrow$ більше нестійких напрямків")
    h1, l1_ = ax.get_legend_handles_labels(); h2, l2_ = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1_ + l2_, fontsize=9, loc="upper left")
    ax = axs[1]
    days = [d_["days"] if d_["days"] else np.nan for d_ in l96F]
    ax.plot(Fs, days, "o-", color=NAVY)
    ax.axvspan(3.6, 4.5, color=GREY, alpha=0.2)
    ax.text(4.05, np.nanmax(days) * 0.5, "$F=4$:\nне хаос\n($\\lambda_1\\approx 0$)", ha="center", fontsize=9, color=GREY)

    ax.set_xlabel("вимушувальна сила $F$ («нагрівання»)"); ax.set_ylabel("час подвоєння похибки, діб")
    ax.set_title("Сильніше «гріємо» $\\Rightarrow$ швидше втрачаємо прогноз")
    fig.tight_layout()
    save(fig, "ext_l96", png=True)

    json.dump(R, open(os.path.join(ROOT, "results", "extra.json"), "w"), indent=1, ensure_ascii=False)
    d40 = [d_ for d_ in l96N if d_["N"] == 40][0]
    d8 = [d_ for d_ in l96F if d_["F"] == 8.0][0]
    macros = {
        "lOne": "{:.2f}\\cdot 10^{{-4}}".format(l1 * 1e4), "omegaH": f"{omega:.3f}", "dmuDr": f"{dmu:.4f}",
        "cycSlope": f"{fit.slope:.3f}", "cycSlopeErr": f"{fit.stderr:.3f}",
        "mapN": f"{len(zm)}", "mapMin": f"{slopes.min():.2f}", "mapZstar": f"{zstar:.2f}",
        "lNtenNpos": str(l96N[0]["npos"]), "lNeightyNpos": str(l96N[-1]["npos"]),
        "lNtenDKY": f"{l96N[0]['DKY']:.1f}", "lNeightyDKY": f"{l96N[-1]['DKY']:.1f}",
        "lNfortyNpos": str(d40["npos"]), "lNfortyDKY": f"{d40['DKY']:.1f}", "lNfortyLam": f"{d40['lam1']:.2f}",
        "lFeightDays": f"{d8['days']:.1f}",
        "lFlowDays": f"{l96F[1]['days']:.1f}", "lFhighDays": f"{l96F[-1]['days']:.1f}",
    }
    with open(os.path.join(ROOT, "results", "numbers_extra.tex"), "w") as f:
        f.write("% автоматично згенеровано experiments/extra_study.py\n")
        for k_, v_ in macros.items():
            f.write(f"\\newcommand{{\\{k_}}}{{{v_}}}\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
