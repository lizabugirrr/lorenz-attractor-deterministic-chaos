"""
Картинки для слайдів про валізу (suitcase_lorenz_attractor.py) без вікна Tk:
симулятор запускається «наосліп», а з його траєкторій малюються графіки
у стилі презентації.

  pop_suitcase_det.png     — та сама валіза двічі з тим самим стартом (збіг)
                             і втретє з колесом, повернутим на 0.0001°
  pop_suitcase_lorenz.png  — валізу штовхає атрактор Лоренца, x0 = 1 і 1.001

Запуск:  python experiments/suitcase_figs.py   (~10 с)
"""
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# --- заглушки tkinter: клас симулятора можна створити без вікна ---------------
class _Var:
    def __init__(self, value=None):
        self.v = value

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


_tk = types.ModuleType("tkinter")
_ttk = types.ModuleType("tkinter.ttk")
_fd = types.ModuleType("tkinter.filedialog")
_tk.StringVar = _tk.BooleanVar = _Var
_tk.ttk, _tk.filedialog = _ttk, _fd
_bk = types.ModuleType("matplotlib.backends.backend_tkagg")
_bk.FigureCanvasTkAgg = object
for _name, _mod in {"tkinter": _tk, "tkinter.ttk": _ttk, "tkinter.filedialog": _fd,
                    "matplotlib.backends.backend_tkagg": _bk}.items():
    sys.modules.setdefault(_name, _mod)

import suitcase_lorenz_attractor as S  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "experiments"))
import popfigs as P  # noqa: E402  (стиль і кольори презентації)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402


class _Root:
    def __init__(self):
        self.cb = None

    def title(self, *a): pass
    def geometry(self, *a): pass
    def protocol(self, *a): pass

    def after(self, delay, f):
        self.cb = f
        return 1

    def after_cancel(self, i):
        self.cb = None


class Headless(S.SuitcaseSimulation):
    """Той самий симулятор, але без інтерфейсу; записує стан після кожного кадру."""

    def setup_ui(self):
        self.action_var, self.angle_var = _Var("Push"), _Var("0")
        self.x0_var, self.y0_var, self.z0_var = _Var("1"), _Var("1"), _Var("1")
        self.lorenz_var, self.orient_var = _Var(False), _Var("Vertical")
        self.wheel_angle_vars = [_Var("0") for _ in range(4)]
        self.follow_var, self.wheels_var = _Var(True), _Var(True)
        self.log = []

    def plot_scene(self):
        pass

    def wheel_contact_points(self):
        self.log.append((self.x, self.y, self.theta, *self.lorenz_state))
        return super().wheel_contact_points()


def ride(wheels=(0, 0, 0, 0), lorenz=False, x0=1.0):
    app = Headless(_Root())
    app.on_orient_change(None)
    app.lorenz_var.set(lorenz)
    app.x0_var.set(repr(x0))
    for var, a in zip(app.wheel_angle_vars, wheels):
        var.set(repr(a))
    app.start_simulation()
    while app.root.cb is not None:
        f, app.root.cb = app.root.cb, None
        f()
    return np.array(app.log), app


FRAME_DT = 0.02  # секунд на кадр (dt симулятора)


def suitcase_glyph(ax, cx, cy, theta, color, scale):
    L, W = 0.70 * scale, 0.45 * scale
    c, s = np.cos(theta), np.sin(theta)
    pts = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]])
    pts = pts @ np.array([[c, -s], [s, c]]).T + [cx, cy]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, alpha=0.25, edgecolor=color, lw=1.6))
    hx, hy = np.array([L / 2, 0]) @ np.array([[c, -s], [s, c]]).T + [cx, cy]
    ax.plot([cx, hx], [cy, hy], color=color, lw=1.6)


def fig_det():
    a, _ = ride((0.1, 0, 0, 0))
    b, _ = ride((0.1, 0, 0, 0))
    c, _ = ride((0.1001, 0, 0, 0))
    same = float(np.abs(a - b).max())
    t = np.arange(len(a)) * FRAME_DT
    th = lambda L: np.degrees(np.unwrap(L[:, 2]))  # noqa: E731

    fig, axs = plt.subplots(2, 1, figsize=(10, 6.0), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axs[0]
    ax.plot(t, th(a), color=P.SKY, lw=3.2, label="старт A")
    ax.plot(t, th(b), color=P.GOLD, lw=1.6, ls=(0, (5, 4)), label="старт A ще раз")
    ax.plot(t, th(c), color=P.ORANGE, lw=2.2, label="колесо на 0.0001° інакше")
    ax.set_xlabel("час, с")
    ax.set_ylabel("поворот валізи, °")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=12)
    ax.set_xlim(0, t[-1])

    ax = axs[1]
    times = [0, 4, 8, 12, 16, 20]
    for i, tt in enumerate(times):
        k = int(round(tt / FRAME_DT))
        suitcase_glyph(ax, i * 1.4, 0.55, a[k, 2], P.SKY, 0.8)
        suitcase_glyph(ax, i * 1.4, -0.55, c[k, 2], P.ORANGE, 0.8)
        ax.text(i * 1.4, -1.25, f"{tt} с", ha="center", va="top", fontsize=13, color=P.DIM)
    ax.set_xlim(-0.8, (len(times) - 1) * 1.4 + 0.8)
    ax.set_ylim(-1.6, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    P.save(fig, "suitcase_det")
    print(f"  rerun max diff = {same}, final angles: A {th(a)[-1]:.1f}°, A' {th(c)[-1]:.1f}°")


def fig_lorenz():
    a, app_a = ride(lorenz=True, x0=1.0)
    b, app_b = ride(lorenz=True, x0=1.001)
    la, lb = np.array(app_a.lorenz_trail[::5]), np.array(app_b.lorenz_trail[::5])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axs[0]
    ax.plot(a[:, 0], a[:, 1], color=P.SKY, lw=2.6, label="$x_0 = 1$")
    ax.plot(b[:, 0], b[:, 1], color=P.ORANGE, lw=2.0, label="$x_0 = 1.001$")
    ax.plot(a[-1, 0], a[-1, 1], "o", color=P.SKY, ms=9)
    ax.plot(b[-1, 0], b[-1, 1], "o", color=P.ORANGE, ms=9)
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_title("шлях валізи (вигляд згори)")
    ax.legend(loc="lower left", frameon=False)
    ax = axs[1]
    ax.plot(la[:, 0], la[:, 1], color=P.SKY, lw=0.7, alpha=0.85)
    ax.plot(lb[:, 0], lb[:, 1], color=P.ORANGE, lw=0.7, alpha=0.85)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$z$")
    ax.set_title("хто штовхає: атрактор Лоренца")
    fig.tight_layout()
    P.save(fig, "suitcase_lorenz")
    d = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
    k = int(np.argmax(d > 1.0))
    print(f"  ends: {a[-1, :2].round(1)} vs {b[-1, :2].round(1)}; paths >1 m apart after {k * FRAME_DT:.1f} s")


if __name__ == "__main__":
    P.setup()
    fig_det()
    fig_lorenz()
