# %% Setup: pinned installs, imports, seeds
%pip install -q "numpy==2.3.3" "matplotlib==3.10.8"
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SEED = 0
np.random.seed(SEED)

# One colour per *role*, used the same way in every figure of the post.
COL = {"uncond": "#52514e", "cond": "#2a78d6", "cfg": "#eb6834", "target": "#1baf7a", "auto": "#6250d6"}
TARGET_CMAP = LinearSegmentedColormap.from_list("target", ["#fcfcfb", COL["target"]])
plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e8e7e3",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "font.size": 10,
})
print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__} | seed {SEED}")

# %% Exact 2D Gaussian-mixture scores and the CFG formula
MEANS = np.stack([np.cos(np.deg2rad([90, 210, 330])), np.sin(np.deg2rad([90, 210, 330]))], axis=1)
VARS, UNIFORM, PROMPT = np.full(3, 0.5**2), np.full(3, 1 / 3), 0   # 3 classes; the prompt picks the top one
PROMPT_DIR = MEANS[PROMPT]                                         # unit vector toward the prompt's mode

def logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)

def component_logits(x: np.ndarray, sigma: float, means: np.ndarray, vars_: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """log w_k N(x; m_k, (v_k + sigma^2) I): VE noising just widens every component by sigma^2."""
    v = vars_[None, :] + sigma**2
    return np.log(weights)[None] - 0.5 * ((x[:, None] - means[None]) ** 2).sum(-1) / v - np.log(2 * np.pi * v)

def log_density(x, sigma, means, vars_, weights) -> np.ndarray:
    return logsumexp(component_logits(x, sigma, means, vars_, weights), axis=1)

def mixture_score(x, sigma, means, vars_, weights) -> np.ndarray:
    """Exact grad_x log p_sigma(x): responsibility-weighted pull toward each component mean."""
    logits = component_logits(x, sigma, means, vars_, weights)
    resp = np.exp(logits - logsumexp(logits, axis=1)[:, None])
    return -(resp[..., None] * (x[:, None] - means[None]) / (vars_[None, :, None] + sigma**2)).sum(1)

def score_uncond(x, s): return mixture_score(x, s, MEANS, VARS, UNIFORM)
def score_cond(x, s): return mixture_score(x, s, MEANS[[PROMPT]], VARS[[PROMPT]], np.ones(1))

def cfg_score(w: float, cond=score_cond, uncond=score_uncond):
    """CFG: unconditional score + w * (implicit classifier gradient). w = 1 is the plain conditional model."""
    return lambda x, s: uncond(x, s) + w * (cond(x, s) - uncond(x, s))

x, sigma, w = np.array([[1.6, 0.4]]), 0.7, 3.0
log_clf = lambda z: log_density(z, sigma, MEANS[[PROMPT]], VARS[[PROMPT]], np.ones(1)) + np.log(1 / 3) - log_density(z, sigma, MEANS, VARS, UNIFORM)
fd_grad = np.array([(log_clf(x + 1e-5 * e) - log_clf(x - 1e-5 * e)) / 2e-5 for e in np.eye(2)]).T
implicit = score_cond(x, sigma) - score_uncond(x, sigma)
eps_u, eps_c = -sigma * score_uncond(x, sigma), -sigma * score_cond(x, sigma)   # epsilon-prediction = -sigma * score
print(f"implicit classifier vs finite-diff grad log p(c|x): max |diff| = {np.abs(implicit - fd_grad).max():.1e}")
print(f"CFG eps-form vs score-form (w={w:g}):             max |diff| = {np.abs(eps_u + w * (eps_c - eps_u) + sigma * cfg_score(w)(x, sigma)).max():.1e}")

g = np.linspace(-2.5, 2.5, 120); G2 = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
fig, ax = plt.subplots(figsize=(5, 5))
ax.contour(g, g, np.exp(log_density(G2, sigma, MEANS, VARS, UNIFORM)).reshape(120, 120), levels=8, colors=COL["uncond"], linewidths=0.6)
u, S = score_uncond(x, sigma)[0], 0.3                          # S only shrinks arrows for display
for start, vec, c, lab in [(x[0], u, COL["uncond"], "unconditional score"), (x[0], score_cond(x, sigma)[0], COL["cond"], "conditional score"),
                           (x[0] + S * u, w * implicit[0], COL["target"], f"w x implicit classifier (w={w:g})"),
                           (x[0], cfg_score(w)(x, sigma)[0], COL["cfg"], "CFG score = their sum")]:
    ax.quiver(*start, *(S * vec), color=c, angles="xy", scale_units="xy", scale=1, width=0.012, label=lab)
ax.scatter(*MEANS.T, marker="x", color="#0b0b0b"); ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
ax.set_title(f"Score arrows at one noisy point ($\\sigma$={sigma})"); ax.legend(loc="lower left", fontsize=8)
plt.show()

# %% The tilted target p(x) p(c|x)^w
GRID_LIM, GRID_N = 4.0, 80
EDGES = np.linspace(-GRID_LIM, GRID_LIM, GRID_N + 1)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
GRID = np.stack(np.meshgrid(CENTERS, CENTERS, indexing="ij"), -1).reshape(-1, 2)
LOGP_U = log_density(GRID, 0.0, MEANS, VARS, UNIFORM)
LOGP_C = log_density(GRID, 0.0, MEANS[[PROMPT]], VARS[[PROMPT]], np.ones(1))
POSTERIOR = np.exp(LOGP_C + np.log(UNIFORM[PROMPT]) - LOGP_U)              # p(c | x), the true classifier

def tilted_target(w: float) -> np.ndarray:
    """Grid bin masses of p(x)^(1-w) p(x|c)^w, i.e. p(x|c) p(c|x)^(w-1) up to normalisation."""
    logq = (1 - w) * LOGP_U + w * LOGP_C
    q = np.exp(logq - logq.max())
    return q / q.sum()

as_img = lambda v: v.reshape(GRID_N, GRID_N).T
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, w in zip(axes, [1, 3, 6, 15]):
    q = tilted_target(w)
    mean = q @ GRID
    std = np.sqrt(q @ (GRID - mean) ** 2).mean()
    print(f"w={w:>2}: mean along prompt axis {mean @ PROMPT_DIR:.2f} | std {std:.3f} | mass where p(c|x) < 0.9: {q[POSTERIOR < 0.9].sum():.3f}")
    ax.contourf(CENTERS, CENTERS, as_img(q), levels=np.linspace(0.05, 1, 9) * q.max(), cmap=TARGET_CMAP)
    ax.contour(CENTERS, CENTERS, as_img(np.exp(LOGP_U)), levels=5, colors=COL["uncond"], linewidths=0.5)
    ax.contour(CENTERS, CENTERS, as_img(np.exp(LOGP_C)), levels=[0.05, 0.3], colors=COL["cond"], linestyles=":", linewidths=1.2)
    ax.contour(CENTERS, CENTERS, as_img(POSTERIOR), levels=[0.5], colors="#0b0b0b", linestyles="--", linewidths=1)
    ax.set_title(f"w = {w}"); ax.set_aspect("equal"); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-1.8, 2.8); ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
fig.suptitle("Tilted target $p(x)\\,p(c\\mid x)^{w}$ (green fill) vs true conditional (blue dotted); data density grey, boundary $p(c\\mid x)=0.5$ dashed")
plt.show()

# %% 1D counterexamples: mean overshoot and precision mismatch
def karras_sigmas(steps: int, s_min: float = 0.002, s_max: float = 80.0, rho: float = 7.0) -> np.ndarray:
    ramp = np.linspace(0, 1, steps)
    return np.append((s_max ** (1 / rho) + ramp * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho, 0.0)

def sample(score_fn, n: int, dim: int, steps: int = 40, method: str = "ode", seed: int = SEED) -> np.ndarray:
    """Reverse VE diffusion from N(0, s_max^2 I).
    ode  = Heun on the probability-flow ODE dx/dsigma = -sigma * score
    ddim = Euler on the same ODE (exactly DDIM with eta = 0 in VE form)
    sde  = reverse SDE, Euler-Maruyama: fresh Gaussian noise every step."""
    rng = np.random.default_rng(seed)
    sig = karras_sigmas(steps)
    x = sig[0] * rng.standard_normal((n, dim))
    for s, s_next in zip(sig[:-1], sig[1:]):
        if method == "sde":
            g2 = s**2 - s_next**2
            x = x + g2 * score_fn(x, s) + np.sqrt(g2) * rng.standard_normal(x.shape)
            continue
        d = -s * score_fn(x, s)
        x_next = x + (s_next - s) * d
        if method == "ode" and s_next > 0:                       # Heun correction
            x_next = x + (s_next - s) * 0.5 * (d - s_next * score_fn(x_next, s_next))
        x = x_next
    return x

s0, mu, w = 0.5, 1.0, 3.0                                       # Case A: N(0, s0^2) vs N(mu, s0^2)
case_a = lambda x, s: (1 - w) * (-x / (s0**2 + s**2)) + w * (-(x - mu) / (s0**2 + s**2))
xa = sample(case_a, 20000, 1, steps=60)
print(f"Case A, w={w:g}: sample mean {xa.mean():.3f}, std {xa.std():.3f}   (conditional is N({mu:g}, {s0}^2); CFG gives N(w*mu = {w * mu:g}, {s0}^2))")

sc, su = 0.5, 1.0                                               # Case B: N(0, su^2) vs narrower N(0, sc^2)
cfg_precision = lambda s, w: w / (sc**2 + s**2) - (w - 1) / (su**2 + s**2)
sig_axis = np.logspace(-2, np.log10(80), 200)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for w, c in [(1, COL["cond"]), (3, COL["cfg"]), (6, "#a8401a")]:
    xo = sample(lambda x, s: -cfg_precision(s, w) * x, 20000, 1, steps=200)
    xs = sample(lambda x, s: -cfg_precision(s, w) * x, 20000, 1, steps=400, method="sde")
    print(f"Case B, w={w}: ODE std {xo.std():.4f} (predicted {sc**w / su**(w - 1):.4f}) | SDE std {xs.std():.4f} | tilted target std {cfg_precision(0, w) ** -0.5:.4f}")
    ax.plot(sig_axis, 1 / cfg_precision(sig_axis, w) - sig_axis**2, color=c, label=f"w = {w}")
ax.axhline(0, color="#0b0b0b", linewidth=0.8)
ax.set_xscale("log"); ax.set_xlabel("noise level $\\sigma$"); ax.set_ylabel("implied clean variance $1/\\tilde\\tau_\\sigma - \\sigma^2$")
ax.set_title("A valid diffusion keeps this flat; CFG makes it drift (and go negative)"); ax.legend()
plt.show()

# %% Reverse ODE and DDIM sampling on the 2D mixture across w
N_SAMPLES = 8000

def kl_to_grid(samples: np.ndarray, q: np.ndarray) -> float:
    """Histogram estimate of KL(samples || q) on the shared grid (q holds bin masses)."""
    h, _, _ = np.histogram2d(samples[:, 0], samples[:, 1], bins=[EDGES, EDGES])
    p = h.ravel() / len(samples)
    m = p > 0
    return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())

def draw_from_grid(q: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """Exact samples from the grid distribution q: the estimator's noise floor."""
    rng = np.random.default_rng(seed)
    cell = EDGES[1] - EDGES[0]
    return GRID[rng.choice(len(q), size=n, p=q)] + rng.uniform(-cell / 2, cell / 2, (n, 2))

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, w in zip(axes, [1, 3, 6, 15]):
    q = tilted_target(w)
    x_ode = sample(cfg_score(w), N_SAMPLES, 2, steps=40, method="ode")
    x_ddim = sample(cfg_score(w), N_SAMPLES, 2, steps=25, method="ddim")
    print(f"w={w:>2}: target mean {q @ GRID @ PROMPT_DIR:.2f} | ODE mean {(x_ode @ PROMPT_DIR).mean():.2f}, std {x_ode.std(0).mean():.3f}"
          f" | KL to target: ODE {kl_to_grid(x_ode, q):.2f}, DDIM {kl_to_grid(x_ddim, q):.2f}, exact-sample floor {kl_to_grid(draw_from_grid(q, N_SAMPLES), q):.2f}")
    ax.contour(CENTERS, CENTERS, as_img(q), levels=6, colors=COL["target"], linewidths=1)
    ax.scatter(x_ode[:1500, 0], x_ode[:1500, 1], s=3, color=COL["cfg"], alpha=0.35, linewidths=0)
    ax.contour(CENTERS, CENTERS, as_img(POSTERIOR), levels=[0.5], colors="#0b0b0b", linestyles="--", linewidths=1)
    ax.set_title(f"w = {w}"); ax.set_aspect("equal"); ax.set_xlim(-2.5, 4); ax.set_ylim(-2.5, 4); ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
fig.suptitle("CFG samples from the reverse ODE (orange) vs the tilted target they supposedly follow (green contours)")
plt.show()

# %% ODE vs SDE at fixed guidance
w = 6
q = tilted_target(w)
runs = {
    "ODE  (Heun, 40 steps)": sample(cfg_score(w), N_SAMPLES, 2, steps=40, method="ode"),
    "DDIM (Euler, 25 steps)": sample(cfg_score(w), N_SAMPLES, 2, steps=25, method="ddim"),
    "SDE  (Euler-Maruyama, 250 steps)": sample(cfg_score(w), N_SAMPLES, 2, steps=250, method="sde"),
    "exact draws from the target": draw_from_grid(q, N_SAMPLES),
}
print(f"w = {w}: KL to the tilted target p(x)^(1-w) p(x|c)^w   [target mean along prompt axis {q @ GRID @ PROMPT_DIR:.2f}]")
for name, xs in runs.items():
    print(f"  {name:<34} KL {kl_to_grid(xs, q):5.2f} | mean along prompt axis {(xs @ PROMPT_DIR).mean():.2f}")

# %% Curved-manifold toy: CFG as x0-hat extrapolation
K, RING_STD = 128, 0.03
theta = (np.arange(K) + 0.5) * 2 * np.pi / K
RING = np.stack([np.cos(theta), np.sin(theta)], axis=1)       # data manifold: the unit circle
UPPER = RING[:, 1] > 0                                         # the prompt selects the upper half

def ring_score(x, s, mask): return mixture_score(x, s, RING[mask], np.full(mask.sum(), RING_STD**2), np.full(mask.sum(), 1 / mask.sum()))
def denoiser(x, s, mask): return x + s**2 * ring_score(x, s, mask)   # Tweedie: E[x0 | x_t]

sigma, rng = 1.0, np.random.default_rng(SEED)
xt = RING[UPPER][rng.integers(0, UPPER.sum(), 4000)] + RING_STD * rng.standard_normal((4000, 2)) + sigma * rng.standard_normal((4000, 2))
x0_u, x0_c = denoiser(xt, sigma, np.ones(K, bool)), denoiser(xt, sigma, UPPER)
via_score = xt + sigma**2 * cfg_score(4.0, lambda x, s: ring_score(x, s, UPPER), lambda x, s: ring_score(x, s, np.ones(K, bool)))(xt, sigma)
print(f"Tweedie check, w=4: CFG in score space vs extrapolation in x0-hat space, max |diff| = {np.abs(via_score - (x0_u + 4.0 * (x0_c - x0_u))).max():.1e}")

ws = np.concatenate([np.linspace(1, 3, 9), [4, 5, 6, 7.5, 10, 15, 20]])
extrap = {w: x0_u + w * (x0_c - x0_u) for w in ws}
off = np.array([np.abs(np.linalg.norm(extrap[w], axis=1) - 1).mean() for w in ws])            # harm: distance off the circle
margin = np.array([(extrap[w][:, 1] / np.linalg.norm(extrap[w], axis=1)).mean() for w in ws])  # help: depth into the class (sin of angle)
for w in [1, 1.5, 2, 3, 7.5, 20]:
    i = int(np.argmin(np.abs(ws - w)))
    print(f"  w={w:>4}: off-manifold distance {off[i]:.3f} | class margin {margin[i]:.3f}")
print(f"off-manifold distance is smallest at w = {ws[off.argmin()]:g} (sigma = {sigma})")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
t = np.linspace(0, 2 * np.pi, 400)
axes[0].plot(np.cos(t), np.sin(t), color=COL["uncond"], linewidth=1)
axes[0].plot(np.cos(t[t < np.pi]), np.sin(t[t < np.pi]), color=COL["cond"], linewidth=3, label="prompt's sub-manifold")
for w, c in [(1, "#f5b393"), (1.5, COL["cfg"]), (3, "#a8401a")]:              # light -> dark = more guidance
    axes[0].scatter(*extrap[w][:250].T, s=6, color=c, alpha=0.7, linewidths=0, label=f"$\\tilde x_0$, w = {w:g}")
axes[0].set_aspect("equal"); axes[0].set_xlim(-2.6, 2.6); axes[0].set_ylim(-1.3, 2.8)
axes[0].legend(fontsize=7, loc="upper left", markerscale=2.5); axes[0].set_title(f"Extrapolated $\\tilde x_0$ at $\\sigma$ = {sigma}")
axes[1].plot(ws, margin, color=COL["cond"]); axes[1].set_xlabel("guidance w"); axes[1].set_ylabel("mean sin(angle)")
axes[1].set_title("Help: depth into the class (saturates)")
axes[2].plot(ws, off, color=COL["cfg"]); axes[2].set_xlabel("guidance w"); axes[2].set_ylabel("mean | ||x|| - 1 |")
axes[2].set_title("Harm: distance off the manifold")
axes[2].axvline(ws[off.argmin()], color="#0b0b0b", linestyle="--", linewidth=1)
plt.show()

# %% Score error and autoguidance with an analytic weak model
def weak_model(blur: float, leak: float):
    """An imperfect network, analytically: every component too wide (blur) and part of the
    prompt's mass leaking onto the other classes (imperfect prompt-following)."""
    v = VARS * blur**2
    w_c = np.full(3, leak / 2)
    w_c[PROMPT] = 1 - leak
    return (lambda x, s: mixture_score(x, s, MEANS, v, w_c)), (lambda x, s: mixture_score(x, s, MEANS, v, UNIFORM))

main_cond, main_uncond = weak_model(blur=1.3, leak=0.2)        # the model we ship
bad_cond, _ = weak_model(blur=1.8, leak=0.4)                   # a worse version of it, for autoguidance
q_true = tilted_target(1.0)                                    # w = 1 tilt is the true conditional p(x|c)
ws = [1, 1.5, 2, 2.5, 3, 4, 6, 8]
kl_cfg = [kl_to_grid(sample(cfg_score(w, main_cond, main_uncond), N_SAMPLES, 2), q_true) for w in ws]
kl_auto = [kl_to_grid(sample(cfg_score(w, main_cond, bad_cond), N_SAMPLES, 2), q_true) for w in ws]   # same formula, worse model in the "uncond" slot
kl_exact = kl_to_grid(sample(score_cond, N_SAMPLES, 2), q_true)

print(f"KL to the TRUE conditional p(x|c)   [exact model, w=1: {kl_exact:.2f}]")
for w, a, b in zip(ws, kl_cfg, kl_auto):
    print(f"  w={w:>3}: weak model + CFG {a:5.2f} | weak model + autoguidance {b:5.2f}")
print(f"best CFG: w={ws[int(np.argmin(kl_cfg))]} (KL {min(kl_cfg):.2f}) | best autoguidance: w={ws[int(np.argmin(kl_auto))]} (KL {min(kl_auto):.2f})")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(ws, kl_cfg, marker="o", color=COL["cfg"], label="weak model + CFG")
ax.plot(ws, kl_auto, marker="o", color=COL["auto"], label="weak model + autoguidance")
ax.axhline(kl_exact, color=COL["uncond"], linestyle="--", linewidth=1, label="exact model, w = 1")
ax.set_xlabel("guidance w"); ax.set_ylabel("KL to true $p(x\\mid c)$"); ax.set_yscale("log"); ax.legend()
ax.set_title("Guidance as error correction: help first, then harm")
plt.show()

# %% Optional: real text-to-image guidance sweep (GPU)
# Optional and NOT part of the CPU build. Needs a CUDA GPU and `pip install torch diffusers transformers accelerate`;
# the first run downloads ~2.7 GB of half-precision Stable Diffusion v1.5 weights. Flip RUN_SD to True to render the sweep.
import importlib.util

RUN_SD = False
PROMPT_TEXT = "a golden retriever in a sunlit park"
SD_SCALES = [1.0, 3.0, 7.5, 20.0]          # diffusers' guidance_scale is exactly our w (1 = plain conditional)
stack_ready = all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))

if not (RUN_SD and stack_ready):
    print(f"Skipped (RUN_SD={RUN_SD}, diffusers installed={stack_ready}). On a GPU machine set RUN_SD = True to render w = {SD_SCALES}.")
else:
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16, variant="fp16").to("cuda")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, w in zip(axes, SD_SCALES):
        generator = torch.Generator("cuda").manual_seed(SEED)   # identical starting noise for every w
        image = pipe(PROMPT_TEXT, guidance_scale=w, num_inference_steps=30, generator=generator).images[0]
        ax.imshow(image); ax.set_title(f"w = {w:g}"); ax.axis("off")
    plt.show()
