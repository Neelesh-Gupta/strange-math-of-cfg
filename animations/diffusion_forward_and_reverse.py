"""diffusion-primer: forward noising destroys all three classes; the reverse process,
conditioned on the prompt, rebuilds only the prompt's class. Exact scores, same toy and same
noise range (sigma up to 80) as the post. The view zooms out as noise is added: it shows x / sqrt(1 + sigma^2).

Render:
    python -m manim render -r 960,540 --fps 20 animations/diffusion_forward_and_reverse.py DiffusionPrimer
(this makes a video; the GIF in results/ was converted from it)
"""
from pathlib import Path

import numpy as np
from manim import *

exec((Path(__file__).parent / "cfg_animation_helpers.py").read_text(encoding="utf-8"))

N, STEPS = 450, 60
SIGS = karras(STEPS)                     # 80 -> 0.002, then 0: the post's own noise schedule
SIG_MAX = SIGS[0]
rng = np.random.default_rng(0)
LABELS = rng.integers(0, 3, N)
X0 = MEANS[LABELS] + 0.5 * rng.standard_normal((N, 2))
EPS = rng.standard_normal((N, 2))


def zoom(s: float) -> float:
    """How much wider the view is than at sigma = 0."""
    return float(np.sqrt(1 + s**2))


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
VIEW = PATH / np.array([zoom(s) for s in SIGS])[:, None, None]      # what the screen shows


class DiffusionPrimer(Scene):
    def construct(self):
        self.camera.background_color = BG
        u = ValueTracker(0.0)            # forward progress 0 -> 1
        tau = ValueTracker(0.0)          # reverse progress 0 -> 1
        phase = {"reverse": False}
        ax = Axes(x_range=[-3.2, 3.2, 1], y_range=[-3.2, 3.2, 1], x_length=6.9, y_length=6.9,
                  axis_config={"stroke_opacity": 0.0, "include_ticks": False}).to_edge(LEFT, buff=0.4)
        unit = 6.9 / 6.4
        colours = [BLUE_C_ if l == 0 else GREY_U for l in LABELS]
        dots = VGroup(*[Dot(radius=0.035, color=c, fill_opacity=0.85) for c in colours])

        def step():
            k = tau.get_value() * STEPS
            i = min(int(np.floor(k)), STEPS - 1)
            return i, k - i

        def current_sigma():
            if not phase["reverse"]:
                return SIG_MAX * u.get_value() ** 5
            i, a = step()
            return (1 - a) * SIGS[i] + a * SIGS[i + 1]

        def place(group):
            if phase["reverse"]:
                i, a = step()
                pts = (1 - a) * VIEW[i] + a * VIEW[i + 1]
            else:
                s = current_sigma()
                pts = (X0 + s * EPS) / zoom(s)
            for d, q in zip(group, pts):
                d.move_to(ax.c2p(*q))

        dots.add_updater(place); place(dots)

        # 2-std circle of each class, drawn in the same zoomed view
        def rings():
            z = zoom(current_sigma())
            return VGroup(*[Circle(radius=unit * 1.0 / z, color=BLUE_C_ if j == 0 else GREY_U, stroke_width=2.5 if j == 0 else 1.5,
                                   stroke_opacity=0.9 if j == 0 else 0.5).move_to(ax.c2p(*(m / z))) for j, m in enumerate(MEANS)])

        circ = always_redraw(rings)
        eq = MathTex(r"x_\sigma = x_0 + \sigma\,\epsilon", font_size=40)
        eq.move_to([2.4, 2.8, 0], aligned_edge=LEFT)
        readout = always_redraw(lambda: MathTex(rf"\sigma = {current_sigma():.2f}", font_size=40, color=ORANGE_C)
                                .next_to(eq, DOWN, buff=0.4).align_to(eq, LEFT))
        view = always_redraw(lambda: Text(f"view zoomed out {zoom(current_sigma()):.0f}\u00d7", font_size=22, color=GREY_A)
                             .next_to(eq, DOWN, buff=1.15).align_to(eq, LEFT))
        cap_fwd = Text("forward:\nadd noise", font_size=26, color=GREY_U, line_spacing=0.9)
        cap_rev = Text("reverse: denoise,\nconditioned on c", font_size=26, color=BLUE_C_, line_spacing=0.9)
        cap_fwd.move_to([2.4, 0.3, 0], aligned_edge=UL)
        cap_rev.move_to([2.4, 0.3, 0], aligned_edge=UL)
        legend = VGroup(VGroup(Dot(color=BLUE_C_), Text("prompt's class c", font_size=22, color=BLUE_C_)).arrange(RIGHT, buff=0.15),
                        VGroup(Dot(color=GREY_U), Text("other classes", font_size=22, color=GREY_U)).arrange(RIGHT, buff=0.15),
                        VGroup(Circle(radius=0.09, color=GREY_A, stroke_width=2), Text("where each class lives", font_size=22, color=GREY_A)).arrange(RIGHT, buff=0.15))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([2.4, -2.5, 0], aligned_edge=LEFT)

        self.add(circ, dots, eq, readout, view, cap_fwd, legend)
        self.wait(0.6)
        self.play(u.animate.set_value(1.0), run_time=4, rate_func=linear)
        self.wait(0.5)
        phase["reverse"] = True
        self.play(*[d.animate.set_color(BLUE_C_) for d in dots], FadeOut(cap_fwd), FadeIn(cap_rev), run_time=0.5)
        self.play(tau.animate.set_value(1.0), run_time=4.5, rate_func=linear)
        self.wait(1.2)
