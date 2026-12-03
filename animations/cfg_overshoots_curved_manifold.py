"""manifold-overshoot: CFG as a straight-line extrapolation in x0-hat space meets the curved
data manifold (unit circle) once, then leaves it. Exact Tweedie denoisers, sigma = 1.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_overshoots_curved_manifold.py ManifoldOvershoot
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from manim import *

BG, GREY_U, BLUE_C_, ORANGE_C, GREEN_T, YELLOW_T = "#0f1117", "#8f8e88", "#3987e5", "#eb6834", "#1baf7a", "#eda100"
K, RING_STD, SIGMA = 128, 0.03, 1.0
THETA = (np.arange(K) + 0.5) * 2 * np.pi / K
RING = np.stack([np.cos(THETA), np.sin(THETA)], 1)
UPPER = RING[:, 1] > 0
X_SIGMA = np.array([1.3, 0.3])


def denoiser(x: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """Tweedie: E[x0 | x_sigma] for an equal-weight mixture of narrow Gaussians on the circle."""
    v = RING_STD**2 + SIGMA**2
    d = x - comps
    a = -(d**2).sum(1) / (2 * v)
    r = np.exp(a - a.max()); r /= r.sum()
    return x - SIGMA**2 * (r[:, None] * d).sum(0) / v


X0_U, X0_C = denoiser(X_SIGMA, RING), denoiser(X_SIGMA, RING[UPPER])
STEP = X0_C - X0_U


class ManifoldOvershoot(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(1.0)
        ax = Axes(x_range=[-1.6, 2.2, 1], y_range=[-1.3, 3.4, 1], x_length=5.7, y_length=7.05,
                  axis_config={"stroke_opacity": 0.0, "include_ticks": False}).to_edge(LEFT, buff=0.8)
        unit = ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0]
        circle = Circle(radius=unit, color=GREY_U, stroke_width=3).move_to(ax.c2p(0, 0))
        upper = Arc(radius=unit, start_angle=0, angle=PI, color=BLUE_C_, stroke_width=8).move_arc_center_to(ax.c2p(0, 0))
        ray = DashedLine(ax.c2p(*X0_U), ax.c2p(*(X0_U + 6.4 * STEP)), color=GREY_U, stroke_width=2, dash_length=0.08)
        denoise_lines = VGroup(*[DashedLine(ax.c2p(*X_SIGMA), ax.c2p(*p), color=GREY_U, stroke_width=1.5, dash_length=0.05).set_opacity(0.5)
                                 for p in (X0_U, X0_C)])
        xs = VGroup(Dot(ax.c2p(*X_SIGMA), color=WHITE, radius=0.07),
                    MathTex(r"x_\sigma", font_size=34).next_to(ax.c2p(*X_SIGMA), RIGHT, buff=0.12))
        xu = VGroup(Dot(ax.c2p(*X0_U), color=GREY_U, radius=0.07),
                    MathTex(r"\hat x_0(x_\sigma)", font_size=28, color=GREY_U).next_to(ax.c2p(*X0_U), DOWN + LEFT, buff=0.1))
        xc = VGroup(Dot(ax.c2p(*X0_C), color=BLUE_C_, radius=0.07),
                    MathTex(r"\hat x_0(x_\sigma, c)", font_size=28, color=BLUE_C_).next_to(ax.c2p(*X0_C), LEFT, buff=0.15))

        def guided():
            p = X0_U + w.get_value() * STEP
            r = p / np.linalg.norm(p)
            d = STEP / np.linalg.norm(STEP) * 0.9
            normal, tangent = (d @ r) * r, d - (d @ r) * r
            kw = dict(buff=0, stroke_width=6, max_tip_length_to_length_ratio=0.3)
            return VGroup(Arrow(ax.c2p(*p), ax.c2p(*(p + normal)), color=GREEN_T, **kw),
                          Arrow(ax.c2p(*p), ax.c2p(*(p + tangent)), color=YELLOW_T, **kw),
                          Dot(ax.c2p(*p), color=ORANGE_C, radius=0.1),
                          MathTex(r"\tilde x_0", font_size=34, color=ORANGE_C).next_to(ax.c2p(*p), RIGHT, buff=0.18))

        formula = MathTex(r"\tilde x_0", "=", r"\hat x_0(x_\sigma)", "+", "w", r"\,[\hat x_0(x_\sigma, c) - \hat x_0(x_\sigma)]", font_size=32)
        formula[0].set_color(ORANGE_C); formula[2].set_color(GREY_U); formula[4].set_color(ORANGE_C)
        formula.to_corner(UR, buff=0.45)

        def readouts():
            p = X0_U + w.get_value() * STEP
            off = abs(np.linalg.norm(p) - 1)
            return VGroup(MathTex(rf"w = {w.get_value():.1f}", font_size=42, color=ORANGE_C),
                          MathTex(rf"\text{{distance off manifold}} = {off:.2f}", font_size=32)
                          ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).next_to(formula, DOWN, buff=0.55).align_to(formula, LEFT)

        legend = VGroup(*[VGroup(Line(ORIGIN, RIGHT * 0.5, color=c, stroke_width=6), Text(t, font_size=20, color=c)).arrange(RIGHT, buff=0.2)
                          for c, t in [(GREY_U, "data manifold (unit circle)"), (BLUE_C_, "prompt's half"),
                                       (GREEN_T, "normal part of the step"), (YELLOW_T, "tangent part of the step")]])
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.2).to_corner(DR, buff=0.6).align_to(formula, LEFT)

        self.add(circle, upper, denoise_lines, ray, xs, xu, xc, always_redraw(guided), formula, always_redraw(readouts), legend)
        self.wait(0.5)
        self.play(w.animate.set_value(6), run_time=6, rate_func=smooth)
        self.wait(1)
        self.play(w.animate.set_value(1), run_time=2, rate_func=smooth)
        self.wait(0.5)
