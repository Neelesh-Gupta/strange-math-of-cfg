"""trajectories-by-w: particles under the reverse probability-flow ODE with the CFG score,
one panel per guidance weight. Positions are drawn as x_sigma / sqrt(1 + sigma^2) so the
sigma = 80 start fits on screen and the end (sigma = 0) is the true sample.

Render:
    python -m manim render -r 960,540 --fps 20 animations/cfg_sample_paths_by_guidance_weight.py TrajectoriesByW
(this makes a video; the GIF in results/ was converted from it)
"""
from pathlib import Path

import numpy as np
from manim import *

exec((Path(__file__).parent / "cfg_animation_helpers.py").read_text(encoding="utf-8"))

WS, N_SHOW, STEPS = [1, 3, 6, 15], 90, 40
RUNS = {w: run(cfg(w), 8000, STEPS, "ode", keep=N_SHOW) for w in WS}   # same call as cell 5
SIG = karras(STEPS)
GX, GY = np.linspace(-2.2, 2.2, 140), np.linspace(-1.8, 4.4, 190)


class TrajectoriesByW(Scene):
    def construct(self):
        self.camera.background_color = BG
        tau = ValueTracker(0.0)                                          # 0 -> 1 = sigma 80 -> 0
        panels = []
        for i, w in enumerate(WS):
            ax = Axes(x_range=[-2.2, 2.2, 1], y_range=[-1.8, 4.4, 1], x_length=2.95, y_length=4.15,
                      axis_config={"stroke_opacity": 0.0, "include_ticks": False})
            ax.move_to([-5.1 + i * 3.4, -0.25, 0])
            panels.append(ax)

        def poly(ax, pts, **kw):
            m = VMobject(**kw); m.set_points_as_corners([ax.c2p(*p) for p in pts]); return m

        statics, targets, finals = VGroup(), VGroup(), VGroup()
        for ax, w in zip(panels, WS):
            statics.add(*[poly(ax, ln, stroke_color=GREY_U, stroke_width=1, stroke_opacity=0.6) for ln in density_lines(GX, GY)])
            statics.add(*[DashedVMobject(poly(ax, ln, stroke_color=WHITE, stroke_width=1.5), num_dashes=24) for ln in boundary_lines(GX, GY)])
            statics.add(Text(f"w = {w}", font_size=24, color=ORANGE_C if w > 1 else BLUE_C_).next_to(ax, UP, buff=0.05))
            lines, _, _ = tilted_lines(w, GX, GY)
            targets.add(*[poly(ax, ln, stroke_color=GREEN_T, stroke_width=2.5) for ln in lines])
            final_mean = float((RUNS[w][0] @ MEANS[0]).mean())
            finals.add(Text(f"mean {final_mean:.2f}", font_size=20, color=ORANGE_C).next_to(ax, DOWN, buff=0.08))
        targets.set_stroke(opacity=0.0); targets.set_fill(opacity=0.0); finals.set_opacity(0.0)

        def pos(path, t):
            k = t * STEPS
            i = min(int(np.floor(k)), STEPS - 1); a = k - i
            x = (1 - a) * path[i] + a * path[i + 1]
            s = (1 - a) * SIG[i] + a * SIG[i + 1]
            return x / np.sqrt(1 + s**2)

        def particles():
            t = tau.get_value()
            g = VGroup()
            for ax, w in zip(panels, WS):
                path = RUNS[w][2]
                trail = [pos(path, max(t - 0.012 * j, 0)) for j in range(6)]
                for p in range(N_SHOW):
                    g.add(poly(ax, [tr[p] for tr in trail], stroke_color=ORANGE_C, stroke_width=1.6, stroke_opacity=0.45))
                    g.add(Dot(ax.c2p(*trail[0][p]), radius=0.028, color=ORANGE_C))
            return g

        def sigma_label():
            k = tau.get_value() * STEPS
            i = min(int(np.floor(k)), STEPS - 1); a = k - i
            s = (1 - a) * SIG[i] + a * SIG[i + 1]
            return MathTex(rf"\sigma = {s:.2f}", font_size=34).to_edge(UP, buff=0.2)

        note = Text("reverse probability-flow ODE with the CFG score;  green = tilted target;  dashed = p(c|x) = 0.5",
                    font_size=17, color=GREY_U).to_edge(DOWN, buff=0.12)
        self.add(statics, targets, always_redraw(particles), always_redraw(sigma_label), finals, note)
        self.wait(0.4)
        self.play(tau.animate.set_value(1), run_time=6, rate_func=lambda r: smooth(r) * 0.3 + r * 0.7)
        self.play(targets.animate.set_stroke(opacity=1.0), finals.animate.set_opacity(1), run_time=0.8)
        self.wait(1.6)
