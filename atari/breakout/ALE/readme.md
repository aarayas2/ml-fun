# Gemini Neon LLM handwritten RNN Weight Space Neural Network (no training) for `ALE/Breakout-v5`

![Atari Breakout - Weight Space Neural Network](https://github.com/aarayas2/models/blob/main/atari/breakout/ALE/breakout_episode.gif)

A zero-training, gradient-free neural network policy for **Atari Breakout (`ALE/Breakout-v5`)** achieving a **316.61 mean score** (and **428.0 max**) across 100 stochastic evaluation episodes under standard `frameskip=4` and `25%` sticky-action (`repeat_action_probability = 0.25`) dynamics.

All **67,812 parameters** (`2,672` nonzero `float32` weights) of the `1024 -> 64 -> 32 -> 4` multilayer perceptron (`breakout_weights.npz`) are constructed analytically from spatial geometry, control theory, and Atari physics—without backpropagation, reinforcement learning rollouts, or gradient descent.

---

## Performance Progression Across Development Stages

Rather than training weights from scratch, performance was built systematically across eight iterative stages—each testing a specific perceptual, physical, recurrent, or decision-boundary hypothesis:

| Stage | Milestone & Core Breakthrough | 100-Ep Mean Score | Key Highlights |
| :--- | :--- | :---: | :--- |
| **Stage 1** | **Discrete Grid Baseline & Basic Tracking** | `~28.0` | Initial `4 × 16 × 16` spatial tensor encoding and hand-authored `W1/W2/W3` control gates (`FIRE` on missing ball, proportional `LEFT`/`RIGHT` pursuit). |
| **Stage 2** | **Sub-Pixel Bilinear Centroid Splatting** | `148.57` | Replaced coarse `16 × 16` max-pooling with unit-mass bilinear centroid splatting, eliminating cell-quantization jitter on linear `W1` coordinate ramps. |
| **Stage 3** | **Wall-Reflected Trajectory Projection & Upward Shadowing** | `189.32` | Added triangle-wave wall-reflection landing projection (`[0.0, 15.0]`), wall-contact reflection holds, brick-occlusion flicker holds, and center-biased upward shadowing (`0.55 * ball_x + 0.45 * 7.5`). |
| **Stage 4** | **Closed-Form OLS Descent Fit & Brick-Bounce Guard** | `209.56` | Replaced 2-point velocity secants with an 8-point closed-form Ordinary Least Squares (OLS) linear fit $x(y) = \bar{x} + m(y - \bar{y})$ and added partial-cancellation slope caps for `frameskip=4` brick rebounds. |
| **Stage 5** | **Target-Aware Directional Sticky-Action Braking** | `209.56` *(stabilized)* | Added `0.35 * pad_vx` directional braking lookahead strictly when moving *toward* `target_x` (clamped never to cross target), neutralizing `25%` sticky-action overshoots without overshoot ping-pong. |
| **Stage 6** | **Elman RNN Hidden-State Recurrence Ablation (`W_h`)** | `173.25` *(rolled back)* | Tested adding a `64 × 64` recurrent matrix `W_h` feeding `h1_{t-1}` back into `h1_t` (`tanh(x_t W1 + h1_{t-1} W_h + b1)`) to compute paddle velocity and sticky braking internally. Rolled back in favor of Stage 5's clamped lookahead (see *Ablations* below). |
| **Stage 7** | **Paddle-Width Regime Switching (`16 px` vs. `8 px`)** | `208.21` *(30 eps $\ge 300$)* | Encoded paddle width into `CH0` row parity (`row 15` wide vs. `row 14` shrunk) so `W1 -> W2` switches dynamically between wide-paddle and narrow-paddle catch-zone dead-zones. |
| **Stage 8** | **Sharpened `W3` Logit Margins & 2-Stage Outer-Sprint `W2` Units** | **`316.61`** | Eliminated `3.53%/step` unprovoked stationary `softmax` twitching (`0.0091%/step` after sharpening `W3` to `35.0` and `NOOP` margin to `+10.0`) and added `2x`-gain outer-sprint `H2` units (`+136.0` logits beyond `2.2` cells). |

### Final 100-Episode Benchmark Summary (Stage 8 Champion)
* **Mean Score:** `316.61`
* **Peak Score:** `428.0`
* **High-Score Consistency:** `74 / 100` episodes $\ge 300$ points; `12 / 100` episodes $\ge 400$ points; `0` zero-point episodes

---

## Architecture Overview

### 1. Visual Preprocessing & Physics State (`breakout_policy.py`)
Raw `210 × 160 × 3` RGB frames are cropped to the `164 × 144` playfield and encoded into a flattened `(1024,)` `float32` tensor (`4 × 16 × 16`, channel-major):
* **Channel 0 (`Paddle`):** Unit-mass bilinear splat of the paddle's sub-pixel horizontal centroid (with target-aware `0.35 * pad_vx` sticky-action braking lookahead) on `row 15` (wide) or `row 14` (shrunk).
* **Channel 1 (`Bricks`):** `16 × 16` max-pooled active brick map.
* **Channel 2 (`Projected Ball Target`):** Unit-mass bilinear splat of the predicted paddle-row landing coordinate `target_x_f` (via 8-point OLS descent fit + triangle-wave wall reflection) and current ball row `by_f`.
* **Channel 3 (`Ball Trail`):** Previous frame's ball grid (`t - 1`) for velocity and descent-direction gating inside `W1`.

### 2. Hand-Authored MLP (`1024 -> 64 -> 32 -> 4`)
* **Hidden Layer 1 (`W1`, `b1`, `tanh`):** Extracts continuous paddle X (`Unit 0`), target X (`Unit 1`), ball Y (`Unit 2`), ball presence (`Unit 3`), descent direction (`Unit 5`), trail presence (`Unit 8`), catch-zone row threshold (`Unit 9`), left/right wall proximity guards (`Units 10–11`), and paddle-width regime (`Unit 15`).
* **Hidden Layer 2 (`W2`, `b2`, `tanh`):** Combines spatial ramps and boolean gates into mutually exclusive behavioral circuits:
  * `Units 0–1`: Descending far-zone pursuit (`RIGHT` / `LEFT`)
  * `Units 2–3`: No-trail fallback pursuit
  * `Units 4–5`: Center-biased upward shadowing
  * `Unit 6`: Ball-missing launch detector (`FIRE`)
  * `Units 7–10`: Regime-switched near-paddle Catch-Zone controllers (shrunk vs. wide)
  * `Units 11–12`: 2-stage outer-sprint units (`2x` proportional gain beyond `2.2` cells off-target)
* **Output Layer (`W3`, `b3`):** Maps active behavioral units to action logits `[NOOP, FIRE, RIGHT, LEFT]` with a `+10.0` stationary `NOOP` margin (`[+6.0, -24.0, -4.0, -4.0]` when parked) so stochastic `softmax` sampling remains rock-steady during waits and decisive during chases.

---

## Architectural Ablations & Lessons Learned

* **Why Stateless MLP + Clamped Braking (`316.61`) Beat Elman RNN Recurrence (`173.25`):**
  In Stage 6, we added a `64 × 64` recurrent matrix `W_h` feeding `h1_{t-1}` back into `h1_t` so the network could compute `pad_vx = x_t - x_{t-1}` and apply sticky-action braking inside `W2`. While the recurrent memory worked cleanly in unit tests, 100-episode evaluation dropped from `209.56` to `173.25` because a linear recurrent subtraction `x_t - x_{t-1}` applies braking *unconditionally*—even when the paddle is already reversing away from `target_x` or within `0.35 * pad_vx` of bullseye, causing zero-crossing oscillation. Keeping the feedforward `1024 -> 64 -> 32 -> 4` MLP with target-clamped lookahead eliminated overshoot ping-pong and enabled Stage 8's jump to `316.61`.
* **Why `CH1` Offensive Edge-Aiming Underperformed Defensive Centering:**
  Adding `CH1` brick-column density biases in `W1/W2` to deliberately aim for side tunnels (`165.61`–`206.19`) increased miss risk on the 8-pixel shrunk paddle under `25%` sticky actions. Pure defensive centering paired with sharp `W3` logit margins (`0.0091%` stationary twitch rate) yielded substantially higher survival and full-rack clears.

---

## Repository Structure

```text
├── breakout_policy.py      # RGB preprocessing, OLS trajectory physics, and analytical weight builder
├── generate_weights.py     # Builds, verifies, and exports breakout_weights.npz
├── breakout_weights.npz    # Pre-generated 67,812-parameter float32 weight archive
├── evaluate.py             # 100-episode benchmark, step-by-step debugger, and GIF renderer
├── tune_weights.py         # Optional gradient-free subspace calibration over weight scalars
└── requirements.txt        # Python dependencies (numpy, pillow, gymnasium[atari], ale-py)

---

## Quickstart

### 1. Extract Archive & Install Dependencies

```bash
unzip -o ale_breakout_latest-v27b.zip
pip install -r requirements.txt

```

### 2. Generate & Verify Weights

```bash
python generate_weights.py

```

### 3. Run Benchmarks (`evaluate.py`)

```bash
# Standard 100-episode stochastic benchmark (frameskip=4, 25% sticky actions, saves eval_results.json & eval_log.txt)
python evaluate.py --episodes 100

# Quick 20-episode sanity check or deterministic argmax evaluation
python evaluate.py --episodes 20
python evaluate.py --episodes 100 --deterministic

```

### 4. Inspect Step-by-Step Activations & Render Gameplay GIF

```bash
# Print step-by-step ball coordinates, projected target_x, hidden gates, and action logits
python evaluate.py --debug-episode --seed 42

# Render a full episode to GIF
python evaluate.py --render-episode --save-gif breakout_episode.gif --seed 42

```

### 5. Optional: Subspace Weight Calibration (`tune_weights.py`)

```bash
# Coordinate search over structural weight scalars using Common Random Numbers + held-out validation
python tune_weights.py --train-episodes 25 --val-episodes 25 --workers 4

# Evolutionary perturbation search alternative
python tune_weights.py --method es --iters 20 --train-episodes 25 --val-episodes 25 --workers 4

