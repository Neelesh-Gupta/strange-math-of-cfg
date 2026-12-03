"""gmm-tilt-hero: CFG samples (orange) leave the tilted target (green) behind as w grows.

Square 1:1 frame (doubles as the LinkedIn image). Render:
    python -m manim render -r 720,720 --fps 20 animations/cfg_samples_overshoot_target.py GmmTiltHero
(this makes a video; the GIF in results/ was converted from it)
"""
import numpy as np
from contourpy import contour_generator
from manim import *

config.frame_width = 8.0
config.frame_height = 8.0

BG, GREY_U, BLUE_C_, ORANGE_C, GREEN_T = "#0f1117", "#8f8e88", "#3987e5", "#eb6834", "#1baf7a"
MEANS = np.stack([np.cos(np.deg2rad([90, 210, 330])), np.sin(np.deg2rad([90, 210, 330]))], 1)
VAR = 0.25


def log_mix(x: np.ndarray, sigma: float, idx) -> np.ndarray:
    """log of an equal-weight isotropic Gaussian mixture over components idx, noised to sigma."""
    v = VAR + sigma**2
    d2 = ((x[:, None, :] - MEANS[idx][None]) ** 2).sum(-1)
    a = -0.5 * d2 / v - np.log(2 * np.pi * v)
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a - m).mean(1, keepdims=True)))[:, 0]


def score(x: np.ndarray, sigma: float, idx) -> np.ndarray:
    v = VAR + sigma**2
    d = x[:, None, :] - MEANS[idx][None]
    a = -0.5 * (d**2).sum(-1) / v
    r = np.exp(a - a.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return -(r[..., None] * d).sum(1) / v


def cfg_samples(w: float, n: int = 600, steps: int = 40) -> np.ndarray:
    """Reverse probability-flow ODE (Heun, Karras schedule) with the CFG score, fixed seed."""
    ramp = np.linspace(0, 1, steps)
    sig = np.append((80 ** (1 / 7) + ramp * (0.002 ** (1 / 7) - 80 ** (1 / 7))) ** 7, 0.0)
    f = lambda x, s: score(x, s, [0, 1, 2]) + w * (score(x, s, [0]) - score(x, s, [0, 1, 2]))
    x = sig[0] * np.random.default_rng(0).standard_normal((n, 2))
    for s, sn in zip(sig[:-1], sig[1:]):
        d = -s * f(x, s); xn = x + (sn - s) * d
        if sn > 0:
            xn = x + (sn - s) * 0.5 * (d - sn * f(xn, sn))
        x = xn
    return x


W_GRID = np.array([1, 1.5, 2, 3, 4, 6, 8, 10, 12, 15.0])
SAMPLES = np.stack([cfg_samples(w) for w in W_GRID])          # (len(W_GRID), n, 2)
gx, gy = np.linspace(-2.4, 2.4, 150), np.linspace(-1.7, 4.0, 175)
GX, GY = np.meshgrid(gx, gy)
GRID = np.stack([GX.ravel(), GY.ravel()], 1)
LOG_U, LOG_C = log_mix(GRID, 0, [0, 1, 2]), log_mix(GRID, 0, [0])
POST = np.exp(LOG_C + np.log(1 / 3) - LOG_U).reshape(GX.shape)


def contour_lines(z: np.ndarray, level: float) -> list[np.ndarray]:
    return [ln for ln in contour_generator(x=GX, y=GY, z=z).lines(level) if len(ln) > 3]


class GmmTiltHero(Scene):
    def construct(self):
        self.camera.background_color = BG
        w = ValueTracker(1.0)
        ax = Axes(x_range=[-2.4, 2.4, 1], y_range=[-1.7, 4.0, 1], x_length=5.2, y_length=6.175,
                  axis_config={"stroke_opacity": 0.0, "include_ticks": False}).shift(DOWN * 0.35 + LEFT * 0.9)

        def poly(pts, **kw) -> VMobject:
            m = VMobject(**kw); m.set_points_as_corners([ax.c2p(p[0], p[1]) for p in pts]); return m

        dens = np.exp(LOG_U).reshape(GX.shape)
        data = VGroup(*[poly(ln, stroke_color=GREY_U, stroke_width=1.2, stroke_opacity=0.7)
                        for lv in np.array([0.08, 0.3, 0.6]) * dens.max() for ln in contour_lines(dens, lv)])
        boundary = VGroup(*[DashedVMobject(poly(ln, stroke_color=WHITE, stroke_width=2), num_dashes=40)
                            for ln in contour_lines(POST, 0.5)])

        def target():
            lq = (1 - w.get_value()) * LOG_U + w.get_value() * LOG_C
            q = np.exp(lq - lq.max()).reshape(GX.shape)
            g = VGroup()
            for lv in (0.08, 0.3, 0.55, 0.8):
                for ln in contour_lines(q, lv):
                    g.add(poly(ln, stroke_color=GREEN_T, stroke_width=2, fill_color=GREEN_T, fill_opacity=0.16))
            return g

        tgt = always_redraw(target)
        dots = VGroup(*[Dot(radius=0.028, color=ORANGE_C, fill_opacity=0.75) for _ in range(SAMPLES.shape[1])])

        def place(group):
            wv = w.get_value()
            xs = np.stack([np.interp(wv, W_GRID, SAMPLES[:, i, 0]) for i in range(SAMPLES.shape[1])])
            ys = np.stack([np.interp(wv, W_GRID, SAMPLES[:, i, 1]) for i in range(SAMPLES.shape[1])])
            for d, x, y in zip(group, xs, ys):
                d.move_to(ax.c2p(x, y))

        dots.add_updater(place); place(dots)
        formula = MathTex(r"\tilde s_w", "=", r"\nabla\log p_\sigma(x)", "+", "w",
                          r"\,[\nabla\log p_\sigma(x\mid c) - \nabla\log p_\sigma(x)]", font_size=27)
        formula[4].set_color(ORANGE_C); formula[0].set_color(ORANGE_C)
        formula.to_edge(UP, buff=0.28)
        readout = always_redraw(lambda: MathTex(rf"w = {w.get_value():.1f}", font_size=34, color=ORANGE_C)
                                .next_to(formula, DOWN, buff=0.35).to_edge(RIGHT, buff=0.6))
        cap1 = Text("Green: what CFG seems to target", font_size=19, color=GREEN_T)
        cap2 = Text("Orange: where CFG samples go", font_size=19, color=ORANGE_C)
        caption = VGroup(cap1, cap2).arrange(DOWN, aligned_edge=LEFT, buff=0.18).to_corner(DR, buff=0.3)
        prompt = Text("prompt c", font_size=18, color=WHITE).move_to(ax.c2p(-1.55, 2.25))

        self.add(data, tgt, boundary, dots, formula, readout, caption, prompt)
        self.wait(0.5)
        self.play(w.animate.set_value(15), run_time=6, rate_func=smooth)
        self.wait(1)
        self.play(w.animate.set_value(1), run_time=3, rate_func=smooth)
        self.wait(0.5)
