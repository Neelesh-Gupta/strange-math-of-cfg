"""ode-vs-sde: same scores, same w = 6, same initial noise; deterministic paths overshoot the
tilted target, noisy SDE paths keep getting pulled back. KL values are cell 6's outputs.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_ode_vs_sde_sampler.py OdeVsSde
(this makes a video; the GIF in results/ was converted from it)
"""
from pathlib import Path

import numpy as np
from manim import *

exec((Path(__file__).parent / "cfg_animation_helpers.py").read_text(encoding="utf-8"))

W_, N_SHOW = 6, 140
METHODS = {"ODE (Heun, 40 steps)": ("ode", 40, "KL 2.77"), "SDE (Euler-Maruyama, 250 steps)": ("sde", 250, "KL 0.40")}
RUNS = {name: run(cfg(W_), 8000, steps, m, keep=N_SHOW) for name, (m, steps, _) in METHODS.items()}  # same calls as cell 6
GX, GY = np.linspace(-2.2, 2.2, 140), np.linspace(-1.8, 3.6, 170)
LINES, Q, G = tilted_lines(W_, GX, GY, levels=(0.1, 0.35, 0.7))
TARGET_MEAN = (Q.ravel() / Q.sum()) @ G


def at_sigma(path, sig, s):
    """Position of each kept particle at noise level s (interpolated in log sigma)."""
    ls = np.log(sig + 1e-3)
    j = np.clip(np.searchsorted(-ls, -np.log(s + 1e-3)), 1, len(sig) - 1)
    a = (ls[j - 1] - np.log(s + 1e-3)) / (ls[j - 1] - ls[j])
    return (1 - a) * path[j - 1] + a * path[j]


class OdeVsSde(Scene):
    def construct(self):
        self.camera.background_color = BG
        tau = ValueTracker(0.0)
        sigma_of = lambda t: float(np.exp(np.log(80) + t * (np.log(1e-3) - np.log(80))))
        axes = []
        for i, name in enumerate(METHODS):
            ax = Axes(x_range=[-2.2, 2.2, 1], y_range=[-1.8, 3.6, 1], x_length=4.6, y_length=5.65,
                      axis_config={"stroke_opacity": 0.0, "include_ticks": False}).move_to([-3.3 + 6.6 * i, -0.45, 0])
            axes.append(ax)

        def poly(ax, pts, **kw):
            m = VMobject(**kw); m.set_points_as_corners([ax.c2p(*p) for p in pts]); return m

        statics, finals = VGroup(), VGroup()
        for ax, (name, (_, _, kl)) in zip(axes, METHODS.items()):
            statics.add(*[poly(ax, ln, stroke_color=GREEN_T, stroke_width=2, fill_color=GREEN_T, fill_opacity=0.14) for ln in LINES])
            statics.add(*[poly(ax, ln, stroke_color=GREY_U, stroke_width=1, stroke_opacity=0.55) for ln in density_lines(GX, GY)])
            statics.add(Text(name, font_size=24).next_to(ax, UP, buff=0.05))
            mean = RUNS[name][0].mean(0)
            finals.add(Cross(scale_factor=0.16, stroke_color=GREEN_T, stroke_width=6).move_to(ax.c2p(*TARGET_MEAN)))
            finals.add(Cross(scale_factor=0.16, stroke_color=ORANGE_C, stroke_width=6).move_to(ax.c2p(*mean)))
            finals.add(Text(f"{kl}   sample mean {mean @ MEANS[0]:.2f} vs target {TARGET_MEAN @ MEANS[0]:.2f}",
                            font_size=19, color=ORANGE_C).next_to(ax, DOWN, buff=0.08))
        finals.set_opacity(0.0)

        def particles():
            t = tau.get_value()
            g = VGroup()
            for ax, name in zip(axes, METHODS):
                final, sig, path = RUNS[name]
                trail = []
                for j in range(4):
                    s = sigma_of(max(t - 0.006 * j, 0.0))
                    trail.append(at_sigma(path, sig, s) / np.sqrt(1 + s**2))
                for p in range(N_SHOW):
                    g.add(poly(ax, [tr[p] for tr in trail], stroke_color=ORANGE_C, stroke_width=1.4, stroke_opacity=0.35))
                    g.add(Dot(ax.c2p(*trail[0][p]), radius=0.03, color=ORANGE_C))
            return g

        sigma_label = always_redraw(lambda: MathTex(rf"w = 6,\quad \sigma = {sigma_of(tau.get_value()):.2f}", font_size=34)
                                    .to_edge(UP, buff=0.15))
        legend = Text("green = tilted target p^(1-w) p(.|c)^w;  crosses = means (green target, orange samples)",
                      font_size=17, color=GREY_U).to_edge(DOWN, buff=0.1)
        self.add(statics, always_redraw(particles), sigma_label, finals, legend)
        self.wait(0.4)
        self.play(tau.animate.set_value(1), run_time=6, rate_func=linear)
        self.play(finals.animate.set_opacity(1), run_time=0.6)
        self.wait(2)
