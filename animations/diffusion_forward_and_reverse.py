"""diffusion-primer: forward noising destroys all three classes; the reverse process,
conditioned on the prompt, rebuilds only the prompt's class. Exact scores, same toy as the post.

Render:
    python -m manim render -r 960,540 --fps 20 animations/diffusion_forward_and_reverse.py DiffusionPrimer
(this makes a video; the GIF in results/ was converted from it)
"""
from pathlib import Path

import numpy as np
from manim import *

exec((Path(__file__).parent / "cfg_animation_helpers.py").read_text(encoding="utf-8"))

N, SIG_MAX, STEPS = 450, 1.6, 30
rng = np.random.default_rng(0)
LABELS = rng.integers(0, 3, N)
X0 = MEANS[LABELS] + 0.5 * rng.standard_normal((N, 2))
EPS = rng.standard_normal((N, 2))
SIGS = np.append(np.geomspace(SIG_MAX, 0.002, STEPS), 0.0)


def reverse_path(x: np.ndarray) -> np.ndarray:
    """Probability-flow ODE (Heun) with the exact conditional score of the prompt's mode."""
    f = lambda z, s: score(z, s, PROMPT)
    path = [x.copy()]
    for s, sn in zip(SIGS[:-1], SIGS[1:]):
        d = -s * f(x, s); xn = x + (sn - s) * d
        if sn > 0:
            xn = x + (sn - s) * 0.5 * (d - sn * f(xn, sn))
        x = xn
        path.append(x.copy())
    return np.stack(path)


PATH = reverse_path(X0 + SIG_MAX * EPS)


class DiffusionPrimer(Scene):
    def construct(self):
        self.camera.background_color = BG
        sigma = ValueTracker(0.0)
        tau = ValueTracker(0.0)          # reverse progress 0 -> 1
        phase = {"reverse": False}
        ax = Axes(x_range=[-3.5, 3.5, 1], y_range=[-3.5, 3.5, 1], x_length=6.9, y_length=6.9,
                  axis_config={"stroke_opacity": 0.0, "include_ticks": False}).to_edge(LEFT, buff=0.4)
        colours = [BLUE_C_ if l == 0 else GREY_U for l in LABELS]
        dots = VGroup(*[Dot(radius=0.035, color=c, fill_opacity=0.85) for c in colours])

        def place(group):
            if phase["reverse"]:
                k = tau.get_value() * STEPS
                i = min(int(np.floor(k)), STEPS - 1); a = k - i
                pts = (1 - a) * PATH[i] + a * PATH[i + 1]
            else:
                pts = X0 + sigma.get_value() * EPS
            for d, p in zip(group, pts):
                d.move_to(ax.c2p(*p))

        dots.add_updater(place); place(dots)

        def current_sigma():
            if not phase["reverse"]:
                return sigma.get_value()
            k = tau.get_value() * STEPS
            i = min(int(np.floor(k)), STEPS - 1); a = k - i
            return (1 - a) * SIGS[i] + a * SIGS[i + 1]

        eq = MathTex(r"x_\sigma = x_0 + \sigma\,\epsilon", font_size=40)
        eq.move_to([2.4, 2.8, 0], aligned_edge=LEFT)
        readout = always_redraw(lambda: MathTex(rf"\sigma = {current_sigma():.2f}", font_size=40, color=ORANGE_C)
                                .next_to(eq, DOWN, buff=0.4).align_to(eq, LEFT))
        cap_fwd = Text("forward:\nadd noise", font_size=26, color=GREY_U, line_spacing=0.9)
        cap_rev = Text("reverse: denoise,\nconditioned on c", font_size=26, color=BLUE_C_, line_spacing=0.9)
        cap_fwd.move_to([2.4, 0.9, 0], aligned_edge=UL)
        cap_rev.move_to([2.4, 0.9, 0], aligned_edge=UL)
        legend = VGroup(VGroup(Dot(color=BLUE_C_), Text("prompt's class c", font_size=22, color=BLUE_C_)).arrange(RIGHT, buff=0.15),
                        VGroup(Dot(color=GREY_U), Text("other classes", font_size=22, color=GREY_U)).arrange(RIGHT, buff=0.15))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([2.4, -2.6, 0], aligned_edge=LEFT)

        self.add(dots, eq, readout, cap_fwd, legend)
        self.wait(0.6)
        self.play(sigma.animate.set_value(SIG_MAX), run_time=3.5, rate_func=smooth)
        self.wait(0.5)
        phase["reverse"] = True
        self.play(*[d.animate.set_color(BLUE_C_) for d in dots], FadeOut(cap_fwd), FadeIn(cap_rev), run_time=0.5)
        self.play(tau.animate.set_value(1.0), run_time=4, rate_func=lambda r: 1 - (1 - r) ** 1.6)
        self.wait(1.2)
