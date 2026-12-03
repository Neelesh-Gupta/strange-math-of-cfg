"""Two checks on the CFG experiment.

1. Does the gap between the ODE and SDE samplers depend on the number of steps or the random seed?
2. Does diffusion_forward_and_reverse.gif really end on the prompt's group?

Run from the repo folder:  python checks/check_cfg_step_counts_and_animation_end_point.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                          # no plot windows

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 1, 2)
RUNS = [("ode", 40), ("ode", 250), ("ddim", 25), ("ddim", 250), ("sde", 40), ("sde", 100), ("sde", 250), ("sde", 1000)]


def load_experiment() -> dict:
    """Run parts 1-5 of the main code (they define every function needed here)."""
    parts = (ROOT / "strange_math_of_cfg.py").read_text(encoding="utf-8").split("# %% ")[1:6]
    names: dict = {"print": lambda *a, **k: None}
    for part in parts:
        code = "\n".join(line for line in part.split("\n")[1:] if not line.startswith("%pip"))
        exec(code.replace("plt.show()", "plt.close('all')"), names)
    return names


def check_steps_and_seeds() -> None:
    e = load_experiment()
    target = e["tilted_target"](6)
    print(f"1. w = 6, 8000 samples, seeds {SEEDS}: KL to the tilted target, and mean along the prompt axis", flush=True)
    for method, steps in RUNS:
        xs = [e["sample"](e["cfg_score"](6), 8000, 2, steps=steps, method=method, seed=s) for s in SEEDS]
        kl = "  ".join(f"{e['kl_to_grid'](x, target):.2f}" for x in xs)
        mean = "  ".join(f"{float((x @ e['PROMPT_DIR']).mean()):.2f}" for x in xs)
        print(f"   {method:4s} {steps:4d} steps | KL {kl} | mean {mean}", flush=True)


def check_animation_end_point() -> None:
    path = ROOT / "animations" / "diffusion_forward_and_reverse.py"
    code = path.read_text(encoding="utf-8").split("class DiffusionPrimer")[0].replace("from manim import *", "")
    names = {"__file__": str(path)}
    exec(code, names)
    end = names["PATH"][-1]
    print("2. Where the points end in diffusion_forward_and_reverse.gif")
    print(f"   animation: height of the centre {end[:, 1].mean():.2f}, std {end[:, 0].std():.2f} (across) and {end[:, 1].std():.2f} (up)")
    print("   prompt's group: height of the centre 1.00, std 0.50 and 0.50")


if __name__ == "__main__":
    check_steps_and_seeds()
    check_animation_end_point()
