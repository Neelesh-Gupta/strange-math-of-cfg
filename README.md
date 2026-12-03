# The strange math of classifier-free guidance

Image generators have a "guidance" setting that controls how strongly the picture follows the prompt. This experiment asks what that setting really does. It uses tiny 2D datasets instead of images, so every quantity can be worked out exactly and no neural network is trained.

## What the code does

1. Builds a toy dataset with three groups of points. The "prompt" picks one group.
2. Works out the target that guidance seems to aim for.
3. Draws samples with guidance and measures how far they land from that target.
4. Repeats this with three samplers and several guidance strengths.
5. Uses a circle and a deliberately flawed model to show when guidance helps and when it hurts.

## Blog post

[Why the “Correct” Setting Makes Worse Images: The Strange Math of Classifier-Free Guidance](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/strange-math-of-cfg/)

## Words used here

| Word | Meaning |
|---|---|
| CFG | Classifier-free guidance, the method being studied |
| `w` | Guidance strength. `w = 1` means no extra guidance |
| σ (sigma) | How much noise has been added |
| Score | The direction that makes a noisy point look more like real data |
| Prompt's group | The group of points the prompt asks for |
| Tilted target | The sharpened distribution that CFG seems to aim for |
| KL | A measure of how different two distributions are. Lower is closer |
| Floor | The KL a perfect sampler would get with the same number of points |
| ODE, DDIM | Samplers that add no new noise |
| SDE | A sampler that adds a little fresh noise at every step |
| Manifold | The curve or surface that real data lies on. Here it is a circle |
| Autoguidance | Guiding a model with a worse version of itself |

## How it works

A diffusion model learns to remove noise. During training, the prompt is sometimes hidden, so one network learns to work with a prompt and without one.

![One training step: the prompt is sometimes hidden, noise is added, and the network predicts the noise](results/cfg_training_step_diagram.png)

*Illustration. Read it from left to right. The red diamond decides whether to hide the prompt. The network then learns to predict the noise that was added.*

![Points turn into noise, then are pulled back towards the prompt's group](results/diffusion_forward_and_reverse.gif)

*Illustration. Blue points start in the prompt's group and grey points start in the other two groups. The circles show where each group lives. Noise mixes the points, and the view zooms out to keep up, so the circles seem to shrink. Then the reverse process brings all the points back as one cloud in the prompt's group. The cloud's center ends at height 0.96; the group's center is at 1.00.*

When sampling, the network is asked twice: once with the prompt and once without.

![One sampling step: two predictions are combined, then one step is taken](results/cfg_sampling_step_diagram.png)

*Illustration. The orange box combines the two answers using the guidance strength `w`. The blue box lists what helps, and the box with the orange border lists what hurts.*

![The combined prediction moves along a straight line as w grows](results/cfg_prediction_on_a_line.gif)

*Illustration. The grey dot is the answer without the prompt and the blue dot is the answer with it. The orange dot is the CFG answer. Once `w` is above 1, it moves past the blue dot.*

## What each part of the code does

### Part 1: Setup

Loads NumPy and Matplotlib and fixes the random seed.

### Part 2: Exact scores and the CFG formula

Writes down the exact scores for the three groups. It then checks that the CFG formula is coded correctly.

![Four arrows at one noisy point](results/cfg_score_arrows_at_one_point.png)

*Calculated from the exact formulas, at `w = 3` and σ = 0.7. The axes are the two coordinates of the data. Grey plus green gives orange, the direction CFG pushes the point. Blue is the direction with the prompt but no extra guidance. Black crosses mark the group centers, and the thin rings show where noisy data is dense.*

![The arrows change as guidance gets stronger](results/cfg_score_arrows_tug_of_war.gif)

*Calculated from the exact formulas. Small arrows show the direction of the CFG push at each place. They have equal length, so only their direction matters. The large arrows show the same sum as the plot above while `w` goes from 0 to 6 and back.*

**Result:** both checks pass. The largest differences are 5.2e-11 and 4.4e-16, which is tiny numerical error.

### Part 3: The target CFG seems to aim for

Calculates the tilted target for four guidance strengths.

![The tilted target at four guidance strengths](results/cfg_tilted_target_by_guidance_weight.png)

*Calculated from the exact formulas. The axes are the two coordinates of the data. Green is the tilted target, the blue dots outline the true prompt's group, and grey rings show all the data. The dashed line is where the prompt's group and the other groups are equally likely. The green shape changes only a little.*

**Result:**

| `w` | Target center | Target spread |
|---|---|---|
| 1 | 1.00 | 0.500 |
| 3 | 1.12 | 0.447 |
| 6 | 1.18 | 0.429 |
| 15 | 1.25 | 0.409 |

### Part 4: Two 1D examples

Shows why CFG misses the target in general. Sharpening and blurring give different answers when you swap their order.

![Sharpening then blurring gives a different curve from blurring then sharpening](results/cfg_sharpen_then_blur_vs_blur_then_sharpen.gif)

*Calculated from simple 1D curves at `w = 4` and σ = 1. The green route sharpens first and the orange route blurs first. The two final curves at the bottom right do not match.*

![The CFG result slides away from the true center](results/cfg_mean_overshoot_1d.gif)

*Calculated from the exact formula for Case A, where both curves have the same width. Blue is the true result for the prompt. Orange is the CFG result. It keeps its width, but its center moves to `w` times the true center.*

![The implied clean variance drifts below zero](results/cfg_implied_clean_variance_by_noise_level.png)

*Calculated from the exact formula for Case B, where the prompt's curve is narrower. The horizontal axis is the noise level. The vertical axis is the spread (variance) the clean data would need to have. For real data the line is flat, as in blue (`w = 1`). The orange lines (`w = 3` and `w = 6`) fall below zero, which no real data can do.*

**Result:**

| Case B | ODE spread | SDE spread | Target spread |
|---|---|---|---|
| `w = 1` | 0.4982 | 0.5076 | 0.5000 |
| `w = 3` | 0.1247 | 0.2609 | 0.3162 |
| `w = 6` | 0.0157 | 0.1762 | 0.2294 |

In Case A at `w = 3`, the samples have a center of 2.984. The formula predicts 3.

### Part 5: Sampling in 2D

Draws 8,000 samples at each guidance strength and compares them with the target.

![Samples move past the target as guidance grows](results/cfg_samples_vs_tilted_target.png)

*Measured. The axes are the two coordinates of the data. Orange dots are CFG samples, green rings are the target, and the dashed line is the group boundary. The orange cloud moves further past the target as `w` grows.*

![Samples overshoot the target as w changes](results/cfg_samples_overshoot_target.gif)

*Measured, with 600 samples at ten guidance strengths. The dots move smoothly between those strengths. Green is the target, orange is where samples land, grey rings show the data, and the dashed line is the group boundary.*

![Paths of samples at four guidance strengths](results/cfg_sample_paths_by_guidance_weight.gif)

*Measured. The four panels start from the same noise. Positions are scaled down while noise is high so they fit on screen. The green target appears at the end. Only 90 of the 8,000 points are drawn, but the printed centers use all of them.*

**Result:**

| `w` | Target center | ODE center | KL: ODE | KL: DDIM | Floor |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.99 | 0.07 | 0.08 | 0.07 |
| 3 | 1.12 | 1.65 | 0.96 | 1.27 | 0.05 |
| 6 | 1.18 | 2.15 | 2.77 | 3.31 | 0.04 |
| 15 | 1.25 | 3.03 | 8.39 | 9.23 | 0.04 |

### Part 6: Three samplers at the same strength

Runs the ODE, DDIM and SDE samplers at `w = 6`.

![The ODE overshoots and the SDE ends closer to the target](results/cfg_ode_vs_sde_sampler.gif)

*Measured. Green is the target and orange dots are samples. The crosses at the end mark the center of the target (green) and of the samples (orange). The SDE ends closer. Only 140 of the 8,000 points are drawn, and positions are scaled down while noise is high.*

**Result:**

| Sampler | Steps | KL | Center (target is 1.18) |
|---|---|---|---|
| ODE | 40 | 2.77 | 2.15 |
| DDIM | 25 | 3.31 | 2.20 |
| SDE | 250 | 0.40 | 1.52 |
| Floor | | 0.04 | 1.18 |

The samplers use different numbers of steps, so a separate check repeats this with other step counts and three seeds. The gap between ODE and SDE stays. Most of the gap between ODE and DDIM goes away: with 250 steps and the first seed, DDIM gets 2.89 and the ODE gets 2.85.

### Part 7: A circle as the data

Places the data on a circle. The prompt asks for the top half. This part looks at one clean-image guess at σ = 1, not at finished samples.

![Guidance helps at first, then moves the guess off the circle](results/cfg_help_and_harm_on_circle_manifold.png)

*Measured on 4,000 noisy points. Left: guesses at three strengths, from light orange (`w = 1`) to dark orange (`w = 3`), around the circle with the prompt's half in blue. Some dots are hidden by the legend or fall outside the plot. Middle: how deep the guesses sit inside the prompt's half, where 1 is the top. Right: the average distance from the circle. The dashed line marks the smallest distance.*

![One guess follows a straight line off the circle](results/cfg_overshoots_curved_manifold.gif)

*Calculated for one noisy point. The orange dot is the CFG guess and the grey dashed line is its path. Green and yellow arrows split the push into two parts: away from the center of the circle, and along the circle. The guess crosses the circle and then keeps going.*

**Result:**

| `w` | Distance from circle | Depth inside the prompt's half |
|---|---|---|
| 1 | 0.235 | 0.843 |
| 1.5 | 0.087 | 0.901 |
| 2 | 0.180 | 0.931 |
| 3 | 0.538 | 0.961 |
| 7.5 | 2.367 | 0.992 |
| 20 | 7.560 | 0.997 |

### Part 8: Guiding a flawed model

Makes a flawed model on purpose. Its groups are too wide, and some of its points land in the wrong group. CFG and autoguidance then try to repair it.

![CFG and autoguidance help first, then hurt](results/cfg_vs_autoguidance_kl_by_guidance_weight.png)

*Measured. Lower is better. The horizontal axis is the guidance strength and the vertical axis is the distance (KL) from the true prompt's group, on a log scale. Orange is CFG, violet is autoguidance, and the dashed line is a perfect model with no extra guidance.*

**Result:** with no extra guidance, KL is 1.15. The best CFG result is 0.50 at `w = 2`. The best autoguidance result is 0.23 at `w = 2.5`. The perfect model gets 0.07.

### Part 9: Stable Diffusion (optional)

Code for trying four guidance strengths on Stable Diffusion v1.5. **It has not been run.** It needs a GPU and is switched off by default.

## Limits

- The data is 2D and the scores are exact. The numbers show how the effect works. They do not predict what happens in a real image model.
- The best `w` values here (1.5 to 2.5) belong to these toys. They are not advice for Stable Diffusion.
- The main results use one random seed. Only the sampler comparison was repeated with other seeds and step counts.
- KL is estimated by counting points in grid squares, so compare it with the floor.
- The flaws in Part 8 were chosen by hand. A trained network makes different mistakes.
- Nothing here measures the quality of real images.

## Files

| Path | What it is |
|---|---|
| `strange_math_of_cfg.ipynb` | Notebook with all nine parts and their saved output |
| `strange_math_of_cfg.py` | The same code, split into cells |
| `results/strange_math_of_cfg_outputs.txt` | Everything the code printed |
| `results/` | All plots, diagrams and animations |
| `checks/check_cfg_step_counts_and_animation_end_point.py` | Repeats Part 6 with other settings and tests one animation |
| `results/check_cfg_step_counts_and_animation_end_point_outputs.txt` | What that check printed |
| `animations/` | Manim code for the animations and Mermaid text for the diagrams |
| `requirements.txt` | Packages to install |

## Run it

Tested with Python 3.11.9 on Windows, on a CPU. Parts 1 to 8 take about a minute.

```bash
pip install -r requirements.txt
jupyter notebook strange_math_of_cfg.ipynb
```

Open the notebook and run the cells from top to bottom. The `.py` file starts with a notebook command (`%pip`), so open it as cells in VS Code instead of running it with plain `python`.

To repeat the checks:

```bash
python checks/check_cfg_step_counts_and_animation_end_point.py
```

To draw an animation again, install LaTeX and run, for example:

```bash
python -m manim render -r 960,540 --fps 20 animations/cfg_mean_overshoot_1d.py MeanOvershoot1d
```
