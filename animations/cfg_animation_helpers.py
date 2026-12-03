"""Shared exact math for the CFG toy scenes (3-class 2D Gaussian mixture, VE noise).

Each scene file copies what it needs from here at import time via exec, so every scene still
renders on its own from its file path. Mirrors strange_math_of_cfg.py (same schedule, seed and sampler),
so the numbers on screen match the post's printed outputs.
"""
import numpy as np
from contourpy import contour_generator

BG, GREY_U, BLUE_C_, ORANGE_C, GREEN_T = "#0f1117", "#8f8e88", "#3987e5", "#eb6834", "#1baf7a"
MEANS = np.stack([np.cos(np.deg2rad([90, 210, 330])), np.sin(np.deg2rad([90, 210, 330]))], 1)
VAR, ALL, PROMPT = 0.25, [0, 1, 2], [0]


def log_mix(x, sigma, idx):
    v = VAR + sigma**2
    a = -0.5 * ((x[:, None, :] - MEANS[idx][None]) ** 2).sum(-1) / v - np.log(2 * np.pi * v)
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a - m).mean(1, keepdims=True)))[:, 0]


def score(x, sigma, idx):
    v = VAR + sigma**2
    d = x[:, None, :] - MEANS[idx][None]
    a = -0.5 * (d**2).sum(-1) / v
    r = np.exp(a - a.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
    return -(r[..., None] * d).sum(1) / v


def cfg(w):
    return lambda x, s: score(x, s, ALL) + w * (score(x, s, PROMPT) - score(x, s, ALL))


def karras(steps, s_min=0.002, s_max=80.0, rho=7.0):
    ramp = np.linspace(0, 1, steps)
    return np.append((s_max ** (1 / rho) + ramp * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho, 0.0)


def run(f, n, steps, method, keep=0, seed=0):
    """Same sampler as strange_math_of_cfg.py; returns final samples, sigma path, and the first `keep` trajectories."""
    rng = np.random.default_rng(seed)
    sig = karras(steps)
    x = sig[0] * rng.standard_normal((n, 2))
    path = [x[:keep].copy()]
    for s, sn in zip(sig[:-1], sig[1:]):
        if method == "sde":
            g2 = s**2 - sn**2
            x = x + g2 * f(x, s) + np.sqrt(g2) * rng.standard_normal(x.shape)
        else:
            d = -s * f(x, s); xn = x + (sn - s) * d
            if method == "ode" and sn > 0:
                xn = x + (sn - s) * 0.5 * (d - sn * f(xn, sn))
            x = xn
        path.append(x[:keep].copy())
    return x, sig, np.stack(path)


def tilted_lines(w, gx, gy, levels=(0.1, 0.35, 0.7)):
    GX, GY = np.meshgrid(gx, gy)
    G = np.stack([GX.ravel(), GY.ravel()], 1)
    lq = (1 - w) * log_mix(G, 0, ALL) + w * log_mix(G, 0, PROMPT)
    q = np.exp(lq - lq.max()).reshape(GX.shape)
    gen = contour_generator(x=GX, y=GY, z=q)
    return [ln for lv in levels for ln in gen.lines(lv) if len(ln) > 3], q, G


def density_lines(gx, gy, levels=(0.08, 0.3, 0.6)):
    GX, GY = np.meshgrid(gx, gy)
    G = np.stack([GX.ravel(), GY.ravel()], 1)
    p = np.exp(log_mix(G, 0, ALL)).reshape(GX.shape)
    gen = contour_generator(x=GX, y=GY, z=p)
    return [ln for lv in levels for ln in gen.lines(lv * p.max()) if len(ln) > 3]


def boundary_lines(gx, gy):
    GX, GY = np.meshgrid(gx, gy)
    G = np.stack([GX.ravel(), GY.ravel()], 1)
    post = np.exp(log_mix(G, 0, PROMPT) + np.log(1 / 3) - log_mix(G, 0, ALL)).reshape(GX.shape)
    return [ln for ln in contour_generator(x=GX, y=GY, z=post).lines(0.5) if len(ln) > 3]
