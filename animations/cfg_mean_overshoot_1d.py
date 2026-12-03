"""mean-overshoot-1d: Case A. With equal variances CFG samples N(w*mu, s0^2): the width stays,
the mean runs away from the conditional mean mu linearly in w.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_mean_overshoot_1d.py MeanOvershoot1d
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from manim import *

BG, GREY_U, BLUE_C_, ORANGE_C = "#0f1117", "#8f8e88", "#3987e5", "#eb6834"
S0, MU = 0.5, 1.0
Z = np.random.default_rng(0).standard_normal(200)
JITTER = np.random.default_rng(1).uniform(-1, 1, 200)


def pdf(x: float, m: float) -> float:
    return np.exp(-(x - m) ** 2 / (2 * S0**2)) / np.sqrt(2 * np.pi * S0**2)


class MeanOvershoot1d(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(1.0)
        ax = Axes(x_range=[-2, 8, 1], y_range=[0, 0.9, 0.3], x_length=12, y_length=3.7,
                  axis_config={"stroke_color": GREY_U, "include_tip": False},
                  x_axis_config={"numbers_to_include": range(-2, 9), "font_size": 22},
                  y_axis_config={"include_ticks": False}).shift(DOWN * 0.75)
        uncond = ax.plot(lambda x: pdf(x, 0.0), x_range=[-2, 8, 0.02], color=GREY_U, stroke_width=3)
        cond = ax.plot(lambda x: pdf(x, MU), x_range=[-2, 8, 0.02], color=BLUE_C_, stroke_width=4)
        mu_tick = VGroup(Line(ax.c2p(MU, 0), ax.c2p(MU, 0.85), color=BLUE_C_, stroke_width=2).set_opacity(0.6),
                         MathTex(r"\mu", font_size=34, color=BLUE_C_).move_to(ax.c2p(MU - 0.25, 0.88)))
        cfg = always_redraw(lambda: ax.plot(lambda x: pdf(x, w.get_value() * MU), x_range=[-2, 8, 0.02],
                                            color=ORANGE_C, stroke_width=5))
        wmu_tick = always_redraw(lambda: VGroup(
            Line(ax.c2p(w.get_value() * MU, 0), ax.c2p(w.get_value() * MU, 0.85), color=ORANGE_C, stroke_width=2),
            MathTex(r"w\mu", font_size=34, color=ORANGE_C).move_to(ax.c2p(w.get_value() * MU + 0.35, 0.88))))
        dots = VGroup(*[Dot(radius=0.035, color=ORANGE_C, fill_opacity=0.7) for _ in Z])

        def place(group):
            for d, z, j in zip(group, Z, JITTER):
                d.move_to(ax.c2p(w.get_value() * MU + S0 * z, 0) + DOWN * (0.95 + 0.15 * j))

        dots.add_updater(place); place(dots)
        formula = MathTex(r"\tilde s_w(x,\sigma) = -\frac{x - ", r"w\mu", r"}{s_0^2 + \sigma^2}", font_size=40)
        formula[1].set_color(ORANGE_C)
        formula.to_corner(UL, buff=0.4)
        readout = always_redraw(lambda: MathTex(rf"w = {w.get_value():.1f},\quad \text{{mean}} = {w.get_value() * MU:.2f}",
                                                font_size=36, color=ORANGE_C).to_corner(UR, buff=0.5))
        legend = VGroup(*[Text(t, font_size=20, color=c) for t, c in [
            ("unconditional N(0, 0.5^2)", GREY_U), ("conditional N(mu, 0.5^2)", BLUE_C_),
            ("CFG samples N(w mu, 0.5^2)  (= tilted target here)", ORANGE_C)]]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend.next_to(readout, DOWN, buff=0.35).align_to(readout, RIGHT)

        self.add(uncond, cond, mu_tick, cfg, wmu_tick, dots, ax, formula, readout, legend)
        self.wait(0.5)
        self.play(w.animate.set_value(6), run_time=5, rate_func=smooth)
        self.wait(1)
        self.play(w.animate.set_value(1), run_time=2, rate_func=smooth)
        self.wait(0.5)
