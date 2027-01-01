# Super Mario Bros. (NES) — Weight-Space Neural Network

A **hybrid Weight-Space Neural Network** (`43 -> 31 -> 5` sparse analytical base MLP with **1,524 `float32` parameters**, **148 nonzero**, `9.7%` density, paired with **World 3, World 4 & World 5 Area-Routed / Windowed Residual Experts** fine-tuned via Evolution Strategies and Windowed Residual PPO) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM. **Worlds 1-1 through 6-4 (24/24 stages)** are supported in a single unified checkpoint (`mario_weights_all.npz`, **Stage 216**), with **World 6 (6-1 through 6-4)** running on the pure analytical base.

| | |
|---|---|
| ![Super Mario Bros. World 1-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_1_1_no_nn.gif) | ![Super Mario Bros. World 1-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_1_2_no_nn.gif) |
| ![Super Mario Bros. World 1-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_1_3_no_nn.gif) | ![Super Mario Bros. World 1-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_1_4_no_nn.gif) |
| ![Super Mario Bros. World 2-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_2_1_no_nn.gif) | ![Super Mario Bros. World 2-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_2_2_no_nn.gif) |
| ![Super Mario Bros. World 2-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_2_3_no_nn.gif) | ![Super Mario Bros. World 2-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_2_4_no_nn.gif) |
| ![Super Mario Bros. World 3-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_3_1_no_nn.gif) | ![Super Mario Bros. World 3-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_3_2_no_nn.gif) |
| ![Super Mario Bros. World 3-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_3_3_no_nn.gif) | ![Super Mario Bros. World 3-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_3_4_no_nn.gif) |
| ![Super Mario Bros. World 4-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_4_1_no_nn.gif) | ![Super Mario Bros. World 4-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_4_2_no_nn.gif) |
| ![Super Mario Bros. World 4-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_4_3_no_nn.gif) | ![Super Mario Bros. World 4-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_4_4_no_nn.gif) |
| ![Super Mario Bros. World 5-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_5_1_no_nn.gif) | ![Super Mario Bros. World 5-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_5_2_no_nn.gif) |
| ![Super Mario Bros. World 5-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_5_3_no_nn.gif) | ![Super Mario Bros. World 5-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_5_4_no_nn.gif) |
| ![Super Mario Bros. World 6-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_6_1_no_nn.gif) | ![Super Mario Bros. World 6-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_6_2_no_nn.gif) |
| ![Super Mario Bros. World 6-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_6_3_no_nn.gif) | ![Super Mario Bros. World 6-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/assets/mario_6_4_no_nn.gif) |

---

## Verified Benchmark Results (`mario_weights_all.npz`)

| Stage | Max X | Castle Clear | Score | Steps | Policy Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **World 1-1** | `3161` | **True (100%)** | `900` | `1253` | Pure Analytical Base |
| **World 1-2** | `3161` | **True (100%)** | `2900` | `1335` | Pure Analytical Base |
| **World 1-3** | `2425` | **True (100%)** | `1100` | `910` | Pure Analytical Base |
| **World 1-4** | `2246` | **True (100%)** | `0` | `1151` | Pure Analytical Base |
| **World 2-1** | `3193` | **True (100%)** | `1900` | `1750` | Pure Analytical Base |
| **World 2-2** | `3161` | **True (100%)** | `600` | `2388` | Pure Analytical Base |
| **World 2-3** | `3593` | **True (100%)** | `2800` | `1221` | Pure Analytical Base |
| **World 2-4** | `2246` | **True (100%)** | — | — | Pure Analytical Base |
| **World 3-1** | `3193` | **True (100%)** | `3100` | `1625` | Base + Overworld Residual (Final-Staircase Koopa Apex Brake) |
| **World 3-2** | `3337` | **True (100%)** | `500` | `1277` | Base + Overworld Residual |
| **World 3-3** | `2409` | **True (100%)** | `1700` | `978` | Base + Athletic Residual |
| **World 3-4** | `2262` | **True (100%)** | `600` | `1499` | Base + Castle Residual |
| **World 4-1** | — | **True (100%)** | — | — | Pure Analytical Base (Lakitu cap) |
| **World 4-2** | — | **True (100%)** | — | — | Base + W4 Underground / Window Residual |
| **World 4-3** | — | **True (100%)** | — | — | Base + W4 Athletic Residual |
| **World 4-4** | `2773` | **True (100%)** | `0` | `2147` | Base + W4 Castle / Maze-2 Analytical Route |
| **World 5-1** | — | **True (100%)** | — | — | Pure Analytical Base (Bullet Bill, Paratroopa & Ledge-Drop Stomp) |
| **World 5-2** | — | **True (100%)** | — | — | Pure Analytical Base (Hammer Bro, Treetop & Pit-Lip Circuits) |
| **World 5-3** | — | **True (100%)** | — | — | Base + W5 Athletic Window Residual (`800 <= X < 1840`) |
| **World 5-4** | — | **True (100%)** | — | — | Base + W5 Castle Window Residual (`1500 <= X < 2080`) |
| **World 6-1** | — | **True (100%)** | — | — | Pure Analytical Base (Stage 216 Staircase-Gap Cap) |
| **World 6-2** | `3449` | **True (100%)** | `600` | `2407` | Pure Analytical Base |
| **World 6-3** | `2665` | **True (100%)** | `1400` | `1407` | Pure Analytical Base (Drop-Lift, Treetop Lip & Bullet Bill Wait) |
| **World 6-4** | `2253` | **True (100%)** | `0` | `1104` | Pure Analytical Base |

> *Note: World 6-1 through 6-4 cleared on the pure analytical Stage 216 base (`mario_weights.npz`). Stale `_w6_*` residual experts should be stripped when merging Stage 216 into `mario_weights_all.npz`.*

---

## Why Fine-Tuning (Hybrid ES Residual Experts & PPO Attempts) Was Added

While the pure zero-training analytical MLP cleared Worlds 1, 2, and later World 6 cleanly, **Worlds 3, 4, and 5 hit reactive threshold walls**:

1. **Momentum vs. Single-Frame Thresholds (World 3-1):** At full sprint (`vx=48`), SMB1's skid distance is ~20–25 px. When a descending Paratroopa (`0x0E`) dropped in front of Mario at `X=2631`, even an immediate `LEFT` brake skidded forward into it (`X=2650`). Tuning `H28` by hand fixed 3-1 timing only by breaking World 3-2.
2. **Moving Platforms & Athletic Timing (Worlds 3-3 & 5-3):** Hand-authoring static pit/wall rules couldn't reliably time jumps onto moving lifts (`0x24..0x2C`), and adding a blind `WAIT` caused sprinting Mario to coast off the ledge (`X=546..591`).
3. **Phase-Locked Firebar Pedestals (Worlds 3-4 & 5-4):** Fixed 56-frame `WAIT` budgets occasionally released into rotating firebar arms (`0x1B`/`0x1D`/`0x1F`), causing Mario to skid into the 40–72 px sweep radius (`X=1241`).
4. **Shared-Weight Interference:** Training a single shared residual adapter across multiple stages caused perturbations that helped one stage (e.g., 3-3 or 3-4) to regress another (3-1 or 3-2). Switching to **World-Isolated Area-Routed & Windowed Residual Experts** gated on `x[42]` kept Worlds 1–2 (and now World 6) on the pure analytical base and isolated each World 3, 4, and 5 specialist.

### How the Hybrid Residual Architecture Works
Instead of replacing the hand-authored `43 -> 31 -> 5` base MLP, each fine-tuned expert is a small **zero-initialized residual MLP** (`43 -> 16 -> 5` for ES, or `43 -> 32 -> 5` for PPO) whose output is added to the frozen analytical base logits:

$$\text{logits}(x) = \text{BaseMLP}(x) + s_{\text{res}} \cdot \Big(\tanh(x W_{1,\text{res}} + b_{1,\text{res}}) W_{2,\text{res}} + b_{2,\text{res}}\Big)$$

Because $W_{2,\text{res}} = 0$ and $b_{2,\text{res}} = 0$ at initialization, **Generation 0 / Update 0 is mathematically identical to the analytical policy**. Training only needs to learn small logit nudges in the exact states where hand-authored thresholds fall short, rather than re-learning how to run, jump over pipes, or clear pits from scratch.

### Evolution Strategies (`train_es.py`) — What It Is & Why It Works Here
**Evolution Strategies (ES)**—specifically **antithetic Natural Evolution Strategies (OpenAI ES)**—is a family of gradient-free, black-box optimization algorithms inspired by natural selection. Instead of computing analytical derivatives through backpropagation, ES maintains a center parameter vector $\theta$ (the mean of a Gaussian search distribution) and estimates an ascent direction by evaluating a population of randomly perturbed parameter vectors in the environment.

* **How the algorithm operates in `train_es.py`:**
  1. **Antithetic (Mirrored) Sampling:** Each generation draws half a population of standard Gaussian noise vectors $\epsilon_i \sim \mathcal{N}(0, I)$ and evaluates both $+\epsilon_i$ and $-\epsilon_i$ ($\theta \pm \sigma \epsilon_i$). Pairing mirrored perturbations dramatically reduces gradient-estimate variance because symmetric noise terms cancel out.
  2. **Full-Episode Rollout & Fitness Shaping:** Every candidate runs deterministically across the target and guard stages in persistent parallel NES worker processes (pinned to single-threaded BLAS/OMP so CPU cores don't thrash). Raw fitness rewards forward progress (`max_x`) plus clear bonuses (`+2000` on flag clear), while enforcing strong negative constraints: `-1500` regression penalty on `--guard-stages`, `-500` Castle Maze loop penalty whenever `x_pos < max_x - 128` (SMB1's silent backward warp in `4-4`, `7-4`, and `8-4`), and `-400` stall penalty.
  3. **Centered Rank Normalization:** Raw episode returns in Mario are heavily skewed (clearing a gap unlocks hundreds of pixels at once). Rather than weighting perturbations by raw score, `train_es.py` transforms population scores into centered ranks in `[-0.5, 0.5]`, preventing a single lucky outlier from destabilizing the update.
  4. **Adam Update, Elite Pull & Sigma Decay:** The rank-weighted perturbation sum forms an estimated gradient:
     $$\hat{g} = \frac{1}{N \sigma} \sum_{i=1}^{N} r_i \epsilon_i$$
     which is fed into **Adam** to update $\theta$. An optional `--elite-pull` blends $\theta$ back toward the best-seen vector $\theta_{\text{best}}$, while `--sigma-decay` gradually anneals exploration noise for finer convergence.
  5. **Breakthrough Snapping (`--snap-delta 50`):** Progress in platformers is a step function rather than a smooth slope. Whenever a candidate jumps `>= +50` fitness ahead of `best_fit`, `train_es.py` immediately snaps $\theta \leftarrow \theta_{\text{best}}$ and resets Adam's first and second moment buffers so the next generation refines the breakthrough instead of drifting back toward the old failure mode.
* **Why ES fits NES *Super Mario Bros.*:**
  * **No value function or backpropagation needed:** Discrete NES physics, frame-exact hitboxes, and sparse multi-step consequences (a jump pressed 2 frames early changing a collision 80 frames later) make TD credit assignment noisy. ES evaluates the entire trajectory directly.
  * **Multi-stage guard constraints:** You can explicitly penalize regressions on previously cleared stages (`--guard-stages`) in the exact same fitness call.
  * **Compact parameter space:** Because each residual adapter only has ~789 parameters (`43 -> 16 -> 5`), isotropic Gaussian search remains sample-efficient on CPU workers.

### Windowed Residual PPO (`train_ppo.py`) — What It Is & Why It Was Added
**Proximal Policy Optimization (PPO)** is an on-policy, gradient-based deep reinforcement learning algorithm that trains both a **policy (actor)** and a **value function (critic)** using data collected by the current policy. While ES only looks at a single scalar score at the end of an episode, PPO assigns credit to *every individual frame* by comparing how much better an action turned out than the critic expected.

* **How the algorithm operates in `train_ppo.py`:**
  1. **Actor-Critic Architecture:** The actor is a `43 -> 32 -> 5` `tanh` residual MLP (zero-initialized output head) added onto the frozen analytical base logits with scale `res_scale = 10.0`. A separate `43 -> 64 -> 64 -> 1` critic estimates the expected future return $V(s_t)$. Once trained, only the actor weights are exported into `mario_weights_all.npz`, keeping inference 100% pure NumPy.
  2. **Deterministic Window Fast-Forwarding (`--window-x`):** Standard PPO wastes millions of steps re-exploring the opening 1,000+ pixels that the analytical base already clears reliably. `WindowedMarioEnv` fast-forwards deterministically using the frozen policy until Mario reaches `window_x` (e.g., `X >= 1200` in 4-4, `X >= 800` in 5-3, `X >= 1500` in 5-4), and only collects PPO rollouts inside the stuck zone.
  3. **Dense Reward Shaping & GAE-Lambda:** Inside the window, each step gives `+0.10 * dx` for new forward progress, `-0.015` time cost to discourage camping, `+50.0` on flag clear, `-5.0` on death or Castle Maze loop, and `-4.0` on stall timeout. **Generalized Advantage Estimation (GAE-Lambda, $\gamma=0.99, \lambda=0.95$)** turns those step rewards and critic predictions into low-variance per-frame advantages $\hat{A}_t$.
  4. **Clipped Surrogate Objective & Entropy Bonus:** Across multiple epochs and shuffled minibatches, PPO maximizes the clipped policy ratio objective ($\epsilon = 0.2$):
     $$L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[\min\big(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\big)\Big]$$
     preventing any single batch from causing a catastrophic policy collapse. A small entropy bonus (`--ent-coef 0.03`) keeps exploration alive while `--vf-coef 0.5` trains the critic via MSE loss.
  5. **Temperature-Scaled Exploration (`--logit-temp 5.0`):** Because the frozen analytical base outputs sharp logits (`+/-10..22`), standard `Categorical(logits)` has near-zero entropy and almost never samples alternative actions. Dividing logits by `logit_temp` during training flattens the distribution just enough for PPO to explore alternate jump timings and actions, while leaving deterministic `argmax` inference completely untouched.
* **Takeaway (ES vs. PPO vs. Analytical):**
  * **PPO** provides dense per-frame credit assignment inside localized stuck windows (`--window-x`).
  * **ES** excels at brittle, timing-sensitive full-trajectory shifts and multi-stage guard constraints without reward engineering.
  * **Analytical circuits** still win on global, counter-intuitive puzzles and clean platforming physics—most notably **World 4-4 Maze-2** (clearing `tx=95 r04`, dropping through `tx=98..99`, reversing `LEFT` into the one-way `tx=95 r08=00` shaft onto `r11..r12`), **World 3-1's final-staircase Koopa**, and **all four stages of World 6 (`6-1` through `6-4`)**.

---

## Architecture (`43 -> 31 -> 5` Sparse Base + `43 -> 16/32 -> 5` Residual Experts)

* **Input Layer (`43`):** Normalized NES RAM features (tilemap distances, enemy/hazard states, elevation/area flags, moving-platform sensors, and Mario's position/velocity).
* **Hidden Layer (`31`, `tanh`):** Hand-authored analytical threshold circuits (`W1`, `b1`) representing physical control rules.
* **Output Layer (`5`, `argmax`):** Action logits (`W2`, `b2`) mapped to `SIMPLE_MOVEMENT`: `RIGHT`, `RUN (R+B)`, `JUMP (R+A+B)`, `LEFT`, `WAIT (NOOP)`.
* **Base Weights:** `mario_weights.npz` (`1,524` total `float32` parameters, `148` nonzero, `9.7%` density).
* **Unified Checkpoint:** `mario_weights_all.npz` combines the frozen `43 -> 31 -> 5` base with world-isolated residual adapters routed by `x[42]`:
  * **Worlds 1 & 2 (`x[42] == 0.0`):** Pure analytical base MLP (zero residual interference).
  * **World 3 (`x[42] == +1.0`):** Routes to `W1_res_castle` (`x[40] == 1`), `W1_res_athletic` (`x[41] == 1`), or `W1_res` (Overworld `3-1`/`3-2`).
  * **World 4 (`x[42] <= -1.0`):** World 4-1 uses the pure base (with Lakitu overhead cap); `4-2`, `4-3`, and `4-4` route to `_w4_ug` / `_w4_ug_win`, `_w4_athletic`, and `_w4_castle` / `_w4_castle_win` (with the Maze-2 corridor `1360 <= X <= 1640` kept on the clean analytical path).
  * **World 5 (`x[42] > 1.5`):** Worlds `5-1` and `5-2` (plus pre/post-window sections of `5-3` and `5-4`) run on the pure analytical base (`x[42] == 0.0`). Inside their active windows, `5-3` (`800 <= X < 1840`, `x[42] in [2.0, 2.4]`) routes to `_w5_athletic`, and `5-4` (`1500 <= X < 2080`, `x[42] in [3.0, 3.4]`) routes to `_w5_castle`.
  * **World 6 (`x[42] >= 4.0`):** Supports optional `_w6_ow` / `_w6_athletic` / `_w6_castle` routing slots, but **all four stages (6-1 through 6-4) now clear on the pure analytical Stage 216 base** with stale `_w6_*` experts removed.

---

## Input Features (`43`)

| Index | Label | Description |
| :---: | :--- | :--- |
| `0` | `Wall Dist` | Normalized distance to nearest solid wall/pipe/stair (`0..1`) |
| `1` | `Wall Hgt` | Normalized obstacle height (`height / 4.0`) |
| `2` | `Pit Dist` | Normalized distance to nearest floor gap (`0..1`) |
| `3` | `Pit Width` | Normalized gap width (`width / 4.0`) |
| `4` | `Enemy dX` | Normalized horizontal distance to nearest threat (with Bowser / Bullet Bill lead) |
| `5` | `Enemy Y` | Binary flag if threat is in Mario's vertical band |
| `6` | `Grounded` | `1.0` when standing on solid ground (`float_state == 0`) |
| `7` | `Rising` | `1.0` when ascending in a jump (`mario_vy < 0`) |
| `8` | `Stall Bck` | Stall/dead-end shelf backstep, Maze-2 reverse-to-shaft, or W5 treetop runway trigger |
| `9` | `Land RelA` | 1-frame A-button release on landing or wall-jump frame 1 |
| `10` | `Bonus Blk` | Safe high-value block, flagpole, or upper-treetop jump trigger (suppressed near Hammer Bros) |
| `11` | `Fire Shot` | Fire Mario fireball pulse trigger |
| `12` | `Pwr Jump` | Powerup above Mario jump trigger |
| `13` | `Pwr Back` | Overshot powerup backstep trigger |
| `14` | `Wall Clip` | Airborne 16 px tile-boundary wall-jump re-trigger |
| `15` | `Tunl Ceil` | Solid ceiling directly above Small Mario |
| `16` | `Haz Wait` | Standoff wait gate for firebars, Piranha pipes, overhead Bullet Bills (including platform left edges), and W5 Podoboos |
| `17` | `Void Blw` | Over void (`rows 11..12` empty ahead) while elevated (suppressed in W6+ Overworld/Athletic when `Y > 48` or near lifts) |
| `18` | `Land Blw` | Landing ledge below Mario within `dx=1..2` |
| `19` | `Reach Tgt` | Reachable upper platform within `dx=1..5` |
| `20` | `Bowser Nr` | Bowser (`0x2D`) nearby ahead |
| `21` | `Scr Top` | Near top of screen (`mario_vp == 0` or `feet_ty == 0, Y <= 8`) |
| `22` | `Land Far` | Landing ledge below Mario within `dx=1..6` |
| `23` | `Area UG` | Underground area flag (`RAM 0x074E == 2`) |
| `24` | `Area W2` | World 2+ Overworld flag (`0x074E == 1, 0x075F >= 1`) |
| `25` | `Mario Y` | Normalized vertical position (`Y / 256.0`) |
| `26` | `UG CapTgt` | Underground Goomba or staircase target ahead |
| `27` | `W2 GmbFar` | World 2+ distant Goomba below ahead |
| `28` | `HiFirebar` | High firebar, W4-1 Lakitu (`0x11`), W5 stair/Piranha/Podoboo cap, or W6-1 staircase-gap cap |
| `29` | `FB Brake` | Phase-1 skid-brake for firebars, Piranha pipes, W5 Podoboos/Paratroopas, and distant lifts (bypassed on `0x29` drop-lifts) |
| `30` | `Air Brake` | Core mid-air descent brake (stomp/elevated/castle/W3-1 Koopa/W5 Bullet Bill & Paratroopa) |
| `31` | `W2 GndBrk` | World 2+ ground-level Goomba descent brake (skips full-sprint `flt=2` ledge drops in W5+) |
| `32` | `Swim Strk` | 1-frame `A` pulse trigger for underwater swimming (`AreaType == 0`) |
| `33` | `FB ArmHit` | 2D rotating firebar arm collision predictor (`RAM 0x00A0+slot`, including 12-ball `0x1F`) |
| `34` | `Wall Bonk` | Rising wall-bonk short-hop cap trigger (`vx <= 16`) |
| `35` | `PostWtCD` | Post-WAIT 1-tile pedestal runway trigger |
| `36` | `FastDropE` | Fast-descending `0x0E` Paratroopa brake trigger |
| `37` | `Lift dX` | Normalized horizontal distance to nearest moving lift (`World 3+`, `4-2 X >= 2650`, `W5+`) |
| `38` | `Lift dY` | Normalized vertical offset to nearest moving lift |
| `39` | `Lift Rch` | `1.0` when moving lift is inside reachable jump window |
| `40` | `Area Cst` | World 3–5 Castle routing flag (`0x075F in (2, 3, 4), 0x074E == 3`) |
| `41` | `Athl Zone` | World 3–5 Athletic routing flag (`0x075F in (2, 3, 4), 0x074E == 1, 0x075C >= 2`) |
| `42` | `World 3+` | Isolation & routing gate (`0`=W1–2 & W5 base, `+1`=W3, `-1..-3`=W4, `+2..+2.4`=W5-3 win, `+3..+3.4`=W5-4 win, `4..6.4`=W6) |

---

## Hidden Layer Circuits (`31`)

| Neuron | Label | Role |
| :---: | :--- | :--- |
| `H0` | `Wall Jump` | Jump before solid walls, pipes, and stairs |
| `H1` | `Pit Jump` | Jump before gaps (elevation-relative on treetops) |
| `H2` | `Enemy Jump` | Jump over approaching enemies (early leap vs. Bowser & Bullet Bills) |
| `H3` | `Air Hold A` | Hold `A` while rising for full jump arc |
| `H4` | `Bonus Jump` | Jump for safe blocks, flagpole, and upper treetops |
| `H5` | `Land Reset` | Force 1-frame `A` release on landing / wall-jump prep |
| `H6` | `Cruise Run` | Default `RUN (R+B)` forward drive |
| `H7` | `Stall Bck` | Backstep `LEFT` on wall stall, dead-end upper shelf, Maze-2 shaft, or W5 treetop runway |
| `H8` | `Fire Pulse` | Tap `RIGHT` (release `B`) to fire as Fire Mario |
| `H9` | `Stuck Hop` | Emergency flush wall hop |
| `H10` | `Pwr Jump` | Jump to collect powerups above |
| `H11` | `Pwr Back` | Backstep to collect overshot powerups |
| `H12` | `Wall Clip` | Airborne 16 px boundary wall-jump re-trigger |
| `H13` | `Tunl Cap` | Suppress jump under 1-tile tunnels |
| `H14` | `Haz Wait` | Hold `WAIT (NOOP)` for firebars, Piranha pipes, overhead Bullet Bills, and Podoboos |
| `H15` | `Tree Cap` | Release `A` over elevated void to avoid overshooting ledges (suppressed in W6+ `Y > 48`) |
| `H16` | `Top Cap` | Release `A` near screen top (`Y <= 8`, World 1-3) |
| `H17` | `UG Cap` | Release `A` in World 1-2 underground before Goombas/stairs |
| `H18` | `W2 CapLo` | World 2-1 Goomba jump-cap lower bound (`Y >= 80`) |
| `H19` | `W2 CapHi` | World 2-1 Goomba jump-cap upper cancel (`Y > 95`) |
| `H20` | `HiFB Cap` | Release `A` under high firebars, W4-1 Lakitu, W5 stair/Piranha/Podoboo hazards, or W6-1 staircase-gap |
| `H21` | `FB Brake` | Skid-brake `LEFT` before firebars, Piranha pipes, Podoboos, and distant lifts |
| `H22` | `Air Brake` | Mid-air `LEFT` brake for stomp/elevated/castle/W3-1 Koopa/W5 threats |
| `H23` | `W2 GndBrk` | Mid-air `LEFT` brake for World 2+ ground Goombas |
| `H24` | `Swim Strk` | Underwater swim stroke pulse (World 2-2) |
| `H25` | `FB ArmWt` | Hold `WAIT (NOOP)` when 2D firebar arm sweeps Mario's path |
| `H26` | `Bonk Cap` | Short-hop arc cap after flush wall bonk before a pit |
| `H27` | `PostWtCap` | Runway hold on 1-tile pedestals right after `WAIT` release |
| `H28` | `DropBrk` | Skid-brake `LEFT` for fast-descending `0x0E` Paratroopas |
| `H29` | `LiftWait` | Hold `WAIT (NOOP)` at pit edge while lift is out of reach (bypassed on `0x29` drop-lifts) |
| `H30` | `LiftJump` | Jump onto moving lift once it enters the reachable window |

---

## Development Stages

* **Stage 1–4:** Core `17 -> 16 -> 5` sparse MLP clearing World 1-1 (`3161`), World 1-2 (`3161`), and World 1-4 (`2246`) using tunnel clearance, shelf escape, firebar standoff/wait, Bowser leap, and wall-jump circuits.
* **Stage 5 (Stages 39–52):**
  * **World 1-2 & 2-1 reliability:** Sideways exit pipe (`0x1F`) passthrough, non-hostile `0x34` filtering, Goomba/stair-gated underground jump caps, pipe-pit takeoff delay, and overhead Green Paratroopa (`0x0E`) sprint-under.
  * **World 1-3 clear:** Screen-top treetop overshoot cap (`my <= 8`, `dx=1..6` far-ledge scan) and lip-landing pit-jump fix (`s=660`).
* **Stage 53–54 (World 2 Clear):** Expanded to `32 -> 24 -> 5`, compiled all composite jump-cap and brake rules into `mario_weights.npz`, and added the underwater swim controller (`H24`) to clear Worlds 2-2, 2-3, and 2-4.
* **Stage 89–96 (World 3 Analytical Push):** Added 2D firebar arm prediction (`H25`), wall-bonk short-hop cap (`H26`), post-wait pedestal runway (`H27`), and fast-dropping Paratroopa brake (`H28`). Cleared World 3-2 (`3337*`), but hit cross-stage timing interference on 3-1, 3-3, and 3-4.
* **Stage 97–99 (Hybrid ES Residual Fine-Tuning):** Added `train_es.py` (antithetic Natural Evolution Strategies) and moving-platform circuits (`H29`/`H30`), clearing World 3-1 (`3193*`), World 3-2 (`3337*`), and World 3-4 (`2262*`) across separate checkpoints.
* **Stage 100–102 (Area-Routed Experts):** Expanded to **`43 -> 31 -> 5`** (`1,524` base params + three `789`-param World 3+ experts), isolated lift sensors and residual routing to `RAM 0x075F >= 2` (restoring Worlds 1 & 2 parity), and merged all clears into `mario_weights_all.npz` via `merge_experts.py`.
* **Stage 104–118 (World 4-1, 4-2, 4-3 Clears & ES/PPO Tooling):** Added World 4-1 overhead Lakitu cap (`H20`), World 4-2/4-3 pit-lip takeoff delays, World 4-2 Koopa-pair jump delay and `X=2866` 4-tile pipe sprint-jump, plus **World 4 routed experts** (`_w4_ug`, `_w4_ug_win`, `_w4_athletic`, `_w4_castle`, `_w4_castle_win`). Upgraded `train_es.py` with persistent workers, loop detection, and breakthrough snapping, and added `train_ppo.py` (Windowed Residual PPO) to target `X >= 1200` in World 4-4.
* **Stage 135–140 (World 4-4 Maze-2 Clear & Cutscene Rendering):** Replaced left-side entry attempts with the **reverse-to-shaft circuit** (`w4_maze2_reverse_to_shaft`: clear `tx=95 r04`, drop through `tx=98..99`, walk `LEFT` from `r08` into `tx=95 r08=00`) and the **Bottom-corridor landing guard** (`in_w4_maze2_bottom`). Cleared **World 4-4** (`Max X: 2773, 2147 steps`), completing **16/16 stages across Worlds 1–4**, and updated `evaluate.py` to keep stepping past the axe hit for castle GIF cutscenes.
* **Stage 141–172 (World 5 Analytical Circuits & Windowed Experts):** Added World 5 analytical hazard handling—velocity-compensated Bullet Bill (`0x08`) jump lead, mid-air brake, and overhead `WAIT`; Hammer Bro (`0x05`) bonus-block suppression; World 5-2 pit-lip takeoff delay, `r11` treetop climb/runway (`on_r11_treetop_w5`, `w5_treetop_runway`), staircase & Piranha jump caps (`w5_stair_cap`, `w5_piranha_cap`), and 3-tile Piranha standoff; World 5-4 Podoboo (`0x0C`) pit-edge brake/wait & jump cap, long 12-fireball firebar (`0x1F`) 2D arm prediction (`r=16..72 px`), and `0x28` lift lookahead (`224 px`)—plus **World 5 windowed experts** (`_w5_athletic` for `5-3` `800 <= X < 1840`, `_w5_castle` for `5-4` `1500 <= X < 2080`).
* **Stage 173–179 (World 3-1 Final-Staircase & World 5-1 Polish):** Added the World 3-1 final-staircase early apex Koopa brake (`vy >= -2, dist_wall_t < 2.5, 10 <= edx <= 60, -24 <= edy <= 4`), clearing **World 3-1** (`Max X: 3193, Score: 3100, Steps: 1625`) while keeping World 3-2 (`3337*`) intact. Fixed World 5-1 overhead Paratroopa (`0x0E`) sprint-under (`edx <= 4, edy <= -6`) and full-sprint (`vx >= 44`) ledge-drop Goomba stomp carry.
* **Stage 211–216 (Current — World 6 Analytical Sweep, 4/4):** Fixed World 6-3 and World 6-1 purely in the analytical base (`mario_weights.npz`, no residual experts required):
  * **Stage 211:** Suppressed `H15` (`Tree Cap`) in World 6+ Overworld/Athletic when `my > 48` so wide treetop gaps get full-arc jumps (`6-3: 985 -> 1547`).
  * **Stage 212:** Added pit-lip takeoff (`dist_pit_t <= 0.45`) on `r11` treetops (`feet_ty == 10`, no `r12` ground) to clear the `r07` ledge (`6-3: 1547 -> 1727`).
  * **Stage 213:** Kept overhead Bullet Bill (`0x08`) `hazard_wait` active at the left edge of platforms (`mtx` or `mtx - 1` solid) (`6-3: 1727 -> 1844`).
  * **Stage 214:** Bypassed `H29` (`WAIT`) and `H21` (`LEFT`) while standing on a falling `0x29` drop-lift, **clearing World 6-3** (`Max X: 2665, Score: 1400, Steps: 1407`).
  * **Stage 215–216:** Added `w6_stair_cap` (`mx >= 2680, my <= 104, wall_height_t >= 1.0`) to `H20` (`HiFB Cap`) so Mario lands on the `r06` step before launching over the `r03` pillar, **clearing World 6-1** and completing **World 6 (4/4)** alongside **6-2 (`3449`)** and **6-4 (`2253`)**. All 79 unit checks pass in `test_stage216.py`.

---

## Quick Start

```bash
pip install -r requirements.txt
python generate_weights.py
python test_stage216.py

# Merge updated Stage 216 base weights into mario_weights_all.npz (strips stale _w6_* experts)
copy mario_weights_all.npz mario_weights_all_backup.npz
python -c "import numpy as np; base=dict(np.load('mario_weights.npz')); all_w=dict(np.load('mario_weights_all.npz')); merged={k:v for k,v in all_w.items() if not k.endswith(('_w6_ow','_w6_athletic','_w6_castle'))}; merged.update({k:base[k] for k in ('W1','b1','W2','b2')}); np.savez('mario_weights_all.npz', **merged); print('Merged keys:', sorted(merged.keys()))"

# Optional: merge separately trained World 3 experts into mario_weights_all.npz
python merge_experts.py

# Optional: fine-tune a World 4 or World 5 residual expert with ES or Windowed Residual PPO
python train_es.py --base-weights mario_weights_all.npz --out mario_weights_all.npz --expert w5_athletic --stages SuperMarioBros-5-3-v0
python train_ppo.py --base-weights mario_weights_all.npz --out mario_weights_all.npz --expert w5_castle --stage SuperMarioBros-5-4-v0 --window-x 1500 --num-envs 4 --updates 200 --hid-res 32

# Evaluate unified checkpoint across Worlds 1–6 (24 stages)
for %w in (1 2 3 4 5 6) do @for %s in (1 2 3 4) do @python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-%w-%s-v0
