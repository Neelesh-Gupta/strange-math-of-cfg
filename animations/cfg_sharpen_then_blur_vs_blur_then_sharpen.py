"""noncommute-paths: sharpen-then-blur vs blur-then-sharpen give different densities.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_sharpen_then_blur_vs_blur_then_sharpen.py NoncommutePaths
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from manim import *

BG, GREY_U, BLUE_C_, ORANGE_C, GREEN_T = "#0f1117", "#8f8e88", "#3987e5", "#eb6834", "#1baf7a"
W, SIG = 4.0, 1.0
X = np.linspace(-6, 7, 2601)
DX = X[1] - X[0]


def gauss(m: float, s: float) -> np.ndarray:
    return np.exp(-(X - m) ** 2 / (2 * s * s)) / np.sqrt(2 * np.pi * s * s)


def normalise(f: np.ndarray) -> np.ndarray:
    return f / (f.sum() * DX)


def blur(f: np.ndarray) -> np.ndarray:
    """Convolution with N(0, SIG^2): what the forward process does to a density."""
    return normalise(np.convolve(f, gauss(0, SIG), "same") * DX)


P0 = 0.5 * gauss(-1, 0.4) + 0.5 * gauss(1, 0.4)
PC = gauss(1, 0.4)
TILT = normalise(P0 ** (1 - W) * PC ** W)
GREEN_CURVE = blur(TILT)                                   # sharpen, then blur (valid target)
P0_B, PC_B = blur(P0), blur(PC)
ORANGE_CURVE = normalise(P0_B ** (1 - W) * PC_B ** W)      # blur, then sharpen (what CFG uses)


class NoncommutePaths(Scene):
    def construct(self):
        self.camera.background_color = BG

        def panel(pos) -> Axes:
            a = Axes(x_range=[-3, 4, 1], y_range=[0, 1.1, 0.5], x_length=4.0, y_length=1.65,
                     axis_config={"stroke_color": GREY_U, "stroke_width": 1.5, "include_ticks": False, "include_tip": False})
            return a.move_to(pos)

        tl, tr, bl, br = (panel(p) for p in ([-4.0, 1.95, 0], [4.0, 1.95, 0], [-4.0, -1.45, 0], [4.0, -1.45, 0]))

        def curve(ax: Axes, y: np.ndarray, color, width=3.5) -> VMobject:
            keep = (X >= -3) & (X <= 4)
            m = VMobject(stroke_color=color, stroke_width=width)
            m.set_points_smoothly([ax.c2p(x, v) for x, v in zip(X[keep][::20], y[keep][::20])])
            return m

        def label(ax: Axes, text: str, color=GREY_U) -> Text:
            return Text(text, font_size=17, color=color).next_to(ax, UP, buff=0.08)

        start = VGroup(tl, curve(tl, P0, GREY_U), curve(tl, PC, BLUE_C_),
                       label(tl, "data p_0 (grey), prompt p_0(x|c) (blue)"))
        caption = MathTex(r"\mathcal N_\sigma * \big(p_0^{1-w}\,p_0(\cdot\mid c)^{w}\big)", r"\;\not\propto\;",
                          r"p_\sigma^{1-w}\,p_\sigma(\cdot\mid c)^{w}", font_size=34)
        caption[0].set_color(GREEN_T); caption[2].set_color(ORANGE_C)
        caption.to_edge(DOWN, buff=0.18)
        title = Text("w = 4,  sigma = 1", font_size=22, color=GREY_U).to_edge(UP, buff=0.15)

        a_right = Arrow(tl.get_right(), tr.get_left(), buff=0.25, color=GREEN_T, stroke_width=4)
        l_right = MathTex(r"p^{1-w}\,p(\cdot\mid c)^{w}", font_size=30, color=GREEN_T).next_to(a_right, UP, buff=0.1)
        a_down_r = Arrow(tr.get_bottom(), br.get_top(), buff=0.12, color=GREEN_T, stroke_width=4)
        l_down_r = MathTex(r"\mathcal N_\sigma *", font_size=30, color=GREEN_T).next_to(a_down_r, RIGHT, buff=0.15)
        a_down_l = Arrow(tl.get_bottom(), bl.get_top(), buff=0.12, color=ORANGE_C, stroke_width=4)
        l_down_l = MathTex(r"\mathcal N_\sigma *", font_size=30, color=ORANGE_C).next_to(a_down_l, LEFT, buff=0.15)
        a_bottom = Arrow(bl.get_right(), br.get_left(), buff=0.25, color=ORANGE_C, stroke_width=4)
        l_bottom = MathTex(r"p_\sigma^{1-w}\,p_\sigma(\cdot\mid c)^{w}", font_size=30, color=ORANGE_C).next_to(a_bottom, UP, buff=0.1)

        tr_group = VGroup(tr, curve(tr, TILT, GREEN_T), label(tr, "sharpened at sigma = 0", GREEN_T))
        bl_group = VGroup(bl, curve(bl, P0_B, GREY_U), curve(bl, PC_B, BLUE_C_), Text("both blurred", font_size=17, color=ORANGE_C).next_to(bl, DOWN, buff=0.08))
        green_br = curve(br, GREEN_CURVE, GREEN_T, 4.5)
        orange_br = curve(br, ORANGE_CURVE, ORANGE_C, 4.5)
        br_frame = VGroup(br)
        tags = VGroup(Text("sharpen, then blur", font_size=20, color=GREEN_T), MathTex(r"\neq", font_size=44),
                      Text("blur, then sharpen", font_size=20, color=ORANGE_C)).arrange(RIGHT, buff=0.2)
        tags.next_to(br, DOWN, buff=0.12)

        self.add(start, caption, title)
        self.wait(0.4)
        # route 1: sharpen, then blur
        self.play(GrowArrow(a_right), FadeIn(l_right), run_time=0.6)
        self.play(FadeIn(tr_group), run_time=0.8)
        self.play(GrowArrow(a_down_r), FadeIn(l_down_r), FadeIn(br_frame), run_time=0.6)
        self.play(Create(green_br), run_time=0.9)
        # route 2: blur, then sharpen
        self.play(GrowArrow(a_down_l), FadeIn(l_down_l), run_time=0.6)
        self.play(FadeIn(bl_group), run_time=0.8)
        self.play(GrowArrow(a_bottom), FadeIn(l_bottom), run_time=0.6)
        self.play(Create(orange_br), run_time=0.9)
        self.play(FadeIn(tags), run_time=0.7)
        self.wait(1.6)
        self.play(FadeOut(VGroup(a_right, l_right, tr_group, a_down_r, l_down_r, br_frame, green_br,
                                 a_down_l, l_down_l, bl_group, a_bottom, l_bottom, orange_br, tags)), run_time=0.9)
        self.wait(0.4)
