"""cfg-line-primer: the guided prediction always lies on the line through the unconditional and
conditional predictions; w > 1 extrapolates past the conditional model.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_prediction_on_a_line.py CfgLinePrimer
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from manim import *

BG, GREY_U, BLUE_C_, ORANGE_C = "#0f1117", "#8f8e88", "#3987e5", "#eb6834"
U = np.array([-5.6, -2.2, 0.0])          # unconditional prediction (scene coords)
C = np.array([-4.2, -1.45, 0.0])         # conditional prediction
D = C - U
W_MAX = 7.5


def at(w: float) -> np.ndarray:
    return U + w * D


class CfgLinePrimer(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(0.0)
        interp = Line(U, C, color=GREY_U, stroke_width=7).set_opacity(0.9)
        extrap = DashedLine(C, at(W_MAX + 0.4), color=ORANGE_C, stroke_width=4, dash_length=0.12)
        ticks = VGroup()
        for wv in (0, 1, 3, 7.5):
            p = at(wv)
            normal = np.array([-D[1], D[0], 0]) / np.linalg.norm(D[:2])
            ticks.add(Line(p - 0.12 * normal, p + 0.12 * normal, color=WHITE, stroke_width=3))
            ticks.add(MathTex(rf"w={wv:g}", font_size=26, color=GREY_U).move_to(p - 0.45 * normal))
        u_dot = Dot(U, color=GREY_U, radius=0.12)
        c_dot = Dot(C, color=BLUE_C_, radius=0.12)
        u_lab = MathTex(r"\epsilon_\text{uncond}", font_size=36, color=GREY_U).next_to(U, LEFT, buff=0.25)
        c_lab = MathTex(r"\epsilon_\text{cond}", font_size=36, color=BLUE_C_).next_to(C, UP + LEFT, buff=0.15)
        guided = always_redraw(lambda: Dot(at(w.get_value()), color=ORANGE_C, radius=0.14))
        g_lab = always_redraw(lambda: MathTex(r"\tilde\epsilon", font_size=40, color=ORANGE_C)
                              .next_to(at(w.get_value()), UP + LEFT, buff=0.12))

        formula = MathTex(r"\tilde\epsilon", "=", r"\epsilon_\text{uncond}", "+", "w",
                          r"\,(\epsilon_\text{cond} - \epsilon_\text{uncond})", font_size=40)
        formula[0].set_color(ORANGE_C); formula[2].set_color(GREY_U); formula[4].set_color(ORANGE_C)
        formula.to_corner(UL, buff=0.5)
        readout = always_redraw(lambda: MathTex(rf"w = {w.get_value():.1f}", font_size=46, color=ORANGE_C)
                                .to_corner(DR, buff=0.9).shift(UP * 0.9))

        def tag():
            if w.get_value() <= 1.0001:
                t = Text("interpolating between\nthe two models", font_size=26, color=GREY_U, line_spacing=0.85)
            else:
                t = Text("extrapolating past the\nconditional model", font_size=26, color=ORANGE_C, line_spacing=0.85)
            return t.next_to(readout, DOWN, buff=0.35).align_to(readout, RIGHT)

        self.add(interp, extrap, ticks, u_dot, c_dot, u_lab, c_lab, guided, g_lab, formula, readout, always_redraw(tag))
        self.wait(0.5)
        self.play(w.animate.set_value(1), run_time=1.6, rate_func=smooth)
        self.wait(0.4)
        self.play(w.animate.set_value(3), run_time=1.8, rate_func=smooth)
        self.wait(0.4)
        self.play(w.animate.set_value(W_MAX), run_time=2.6, rate_func=smooth)
        self.wait(0.6)
        self.play(w.animate.set_value(0), run_time=2.0, rate_func=smooth)
        self.wait(0.4)
