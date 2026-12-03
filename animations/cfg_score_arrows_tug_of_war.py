"""tug-of-war-field: the CFG score field of the 3-class toy at sigma = 0.7 as w sweeps 0 -> 6 -> 0.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_score_arrows_tug_of_war.py TugOfWarField
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from contourpy import contour_generator
from manim import *

BG, GREY_U, BLUE_C_, ORANGE_C, GREEN_T = "#0f1117", "#8f8e88", "#3987e5", "#eb6834", "#1baf7a"
MEANS = np.stack([np.cos(np.deg2rad([90, 210, 330])), np.sin(np.deg2rad([90, 210, 330]))], 1)
VAR, SIGMA, POINT, ARROW_SCALE = 0.25, 0.7, np.array([1.6, 0.4]), 0.2


def score(x: np.ndarray, idx) -> np.ndarray:
    """Exact score of the equal-weight mixture over components idx, noised to SIGMA."""
    v = VAR + SIGMA**2
    d = x[:, None, :] - MEANS[idx][None]
    a = -0.5 * (d**2).sum(-1) / v
    r = np.exp(a - a.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return -(r[..., None] * d).sum(1) / v


ALL, PROMPT = [0, 1, 2], [0]
g = np.linspace(-2.2, 2.2, 15)
GRID = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
S_U, S_C = score(GRID, ALL), score(GRID, PROMPT)
P_U, P_C = score(POINT[None], ALL)[0], score(POINT[None], PROMPT)[0]
cx = np.linspace(-2.5, 2.5, 160)
CX, CY = np.meshgrid(cx, cx)
CG = np.stack([CX.ravel(), CY.ravel()], 1)
DENS = np.exp(-0.5 * ((CG[:, None] - MEANS[None]) ** 2).sum(-1) / (VAR + SIGMA**2)).sum(1).reshape(CX.shape)


def field_color(w: float) -> ManimColor:
    if w <= 1:
        return interpolate_color(ManimColor(GREY_U), ManimColor(BLUE_C_), w)
    return interpolate_color(ManimColor(BLUE_C_), ManimColor(ORANGE_C), min(w - 1, 1.0))


class TugOfWarField(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(0.0)
        ax = Axes(x_range=[-2.5, 2.5, 1], y_range=[-2.5, 2.5, 1], x_length=6.3, y_length=6.3,
                  axis_config={"stroke_opacity": 0.0, "include_ticks": False}).to_edge(LEFT, buff=0.35).shift(DOWN * 0.1)

        contours = VGroup()
        for lv in np.array([0.25, 0.5, 0.75, 0.92]) * DENS.max():
            for ln in contour_generator(x=CX, y=CY, z=DENS).lines(lv):
                m = VMobject(stroke_color=GREY_U, stroke_width=1.2, stroke_opacity=0.55)
                m.set_points_as_corners([ax.c2p(*p) for p in ln]); contours.add(m)
        modes = VGroup(*[Cross(scale_factor=0.09, stroke_color=WHITE, stroke_width=3).move_to(ax.c2p(*m)) for m in MEANS])

        def field():
            s = S_U + w.get_value() * (S_C - S_U)
            n = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-9) * 0.17
            col = field_color(w.get_value())
            return VGroup(*[Arrow(ax.c2p(*p), ax.c2p(*(p + d)), buff=0, stroke_width=2.2, color=col,
                                  max_tip_length_to_length_ratio=0.4, max_stroke_width_to_length_ratio=8)
                            for p, d in zip(GRID, n)]).set_opacity(0.55)

        def triangle():
            wv = w.get_value()
            tip_u = POINT + ARROW_SCALE * P_U
            tip_c = tip_u + ARROW_SCALE * wv * (P_C - P_U)
            kw = dict(buff=0, stroke_width=6, max_tip_length_to_length_ratio=0.18, max_stroke_width_to_length_ratio=12)
            parts = VGroup(Arrow(ax.c2p(*POINT), ax.c2p(*tip_u), color=GREY_U, **kw))
            if wv > 0.05:
                parts.add(Arrow(ax.c2p(*tip_u), ax.c2p(*tip_c), color=GREEN_T, **kw))
                parts.add(Arrow(ax.c2p(*POINT), ax.c2p(*tip_c), color=ORANGE_C, **kw))
            parts.add(Dot(ax.c2p(*POINT), radius=0.07, color=WHITE))
            return parts

        formula = MathTex(r"\tilde s_w", "=", r"\nabla\log p_\sigma(x)", "+", "w",
                          r"\,[\nabla\log p_\sigma(x\mid c) - \nabla\log p_\sigma(x)]", font_size=27)
        formula[0].set_color(ORANGE_C); formula[2].set_color(GREY_U); formula[4].set_color(ORANGE_C); formula[5].set_color(GREEN_T)
        formula.to_corner(UR, buff=0.35)
        readout = always_redraw(lambda: MathTex(rf"w = {w.get_value():.1f}", font_size=44, color=ORANGE_C)
                                .next_to(formula, DOWN, buff=0.5).align_to(formula, LEFT))
        legend = VGroup(*[VGroup(Line(ORIGIN, RIGHT * 0.5, color=c, stroke_width=6), Text(t, font_size=20, color=c)).arrange(RIGHT, buff=0.2)
                          for c, t in [(GREY_U, "unconditional score"), (GREEN_T, "w x implicit classifier"), (ORANGE_C, "CFG score (their sum)")]])
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(readout, DOWN, buff=0.6).align_to(formula, LEFT)
        note = Text("field arrows: direction of the CFG score\nprompt c = top mode,  sigma = 0.7", font_size=18,
                    color=GREY_U, line_spacing=0.8).next_to(legend, DOWN, buff=0.6).align_to(formula, LEFT)

        self.add(contours, always_redraw(field), modes, always_redraw(triangle), formula, readout, legend, note)
        self.wait(0.5)
        self.play(w.animate.set_value(1), run_time=2, rate_func=smooth)
        self.play(w.animate.set_value(3), run_time=2.5, rate_func=smooth)
        self.play(w.animate.set_value(6), run_time=2.5, rate_func=smooth)
        self.wait(0.5)
        self.play(w.animate.set_value(0), run_time=2, rate_func=smooth)
        self.wait(0.5)
