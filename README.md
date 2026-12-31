# ML Fun

A collection of hands-on machine learning experiments, mini-projects, and unconventional neural network explorations.

---

## Zero-Training Weight-Space Neural Networks

An exploration of **Weight-Space Programming**—building neural networks completely by hand using spatial geometry, control theory, and game physics, with **zero training**, **no gradient descent**, and **no reinforcement learning rollouts**. Every connection weight and bias in these multilayer perceptrons (MLPs) is analytically authored like a computer program.

### 1. MinAtar Breakout (`600 -> 32 -> 32 -> 6`)

A compact, hand-wired MLP operating directly on flattened `(6, 10, 10)` MinAtar observation tensors:
* **Perception (`Hidden 1`):** Extracts continuous horizontal paddle and ball coordinates (`x - 4.5`), ball presence, row-independent horizontal velocity (`vx`), and left/right wall-bounce clamping detectors.
* **Control (`Hidden 2` & `Output`):** Uses high-gain saturated `tanh` comparators with a half-cell dead-zone to align the paddle with `ball_x + vx` without jitter, outputting clean logit margins for `No-op`, `Left`, and `Right`.

![BreakOut MinAtar - Weight Space Neural Network](https://github.com/aarayas2/ml-fun/blob/main/atari/breakout/breakout_episode.gif)

---

### 2. Atari Breakout `ALE/Breakout-v5` (`1024 -> 64 -> 32 -> 4`)

A full-scale analytical policy built across 8 iterative stages for the Arcade Learning Environment (`210 × 160 × 3` RGB frames encoded into a `4 × 16 × 16` spatial tensor) achieving a **316.61 mean score** (**428.0 peak**) across 100 stochastic episodes (`frameskip=4`, `25%` sticky actions):
* **Trajectory & Physics Engine:** Combines unit-mass bilinear centroid splatting, an 8-point closed-form Ordinary Least Squares (OLS) descent fit, and triangle-wave wall-reflection projection to predict exact paddle-row landing coordinates.
* **Robust Control Circuits:** Incorporates target-clamped directional lookahead to counteract `25%` sticky-action overshoots, dynamic catch-zone switching between wide (`16 px`) and shrunk (`8 px`) paddle regimes, 2-stage outer-sprint proportional gains, and sharp `NOOP` margins (`+10.0`) to eliminate stationary `softmax` twitching (`0.0091%/step`).

![Atari Breakout - Weight Space Neural Network](https://github.com/aarayas2/ml-fun/blob/main/atari/breakout/ALE/breakout_episode.gif)

---

### 3. Flappy Bird (`5 -> 8 -> 2`)

A minimal **66-parameter** (`30` nonzero `float32` weights) analytical MLP built across 4 iterative stages for a pure-Python Flappy Bird simulator (`288 × 512`, `100 px` pipe gaps, `190 px` spacing) achieving a **100.00 mean score** (**100 / 100 full clears**, zero deaths across 10,000 consecutive pipes) — [Full README & Code](https://github.com/aarayas2/ml-fun/blob/main/games/flappy-bird/README.md):
* **State Simplification:** Discards all cosmetic detail and feeds a lossless 5-feature normalized vector (`Bird Y`, `Bird Vel`, `Pipe Dist`, `Top Pipe`, `Bot Pipe`) into the network.
* **Priority Control Circuits (`Hidden` & `Output`):** Wires 6 interpretable `tanh` units (`Drop Trigger`, `Ceiling Guard`, `Ground Reflex`, `Dive Rescue`, `Upward Brake`, `Sky Guard`) with an exact priority hierarchy anchored `18 px` above the bottom pipe lip, producing crisp single-tick `NO_FLAP` vs. `FLAP` decisions alongside a live neural network visualizer.

![Flappy Bird - Weight Space Neural Network (25 Pipes)](https://github.com/aarayas2/ml-fun/blob/main/games/flappy-bird/flappy_25pipes.gif)

---

### 4. Super Mario Bros. (NES) (`43 -> 31 -> 5` + World 3–5 Area-Routed & Windowed Residual Experts)

A **hybrid Weight-Space Neural Network** built across 179 iterative stages (Stage 179) combining a **1,524-parameter** (`148` nonzero `float32` weights, `9.7%` density) hand-authored analytical base MLP with **World 3, World 4 & World 5 Area-Routed / Windowed Residual Experts** (trained via Evolution Strategies in `train_es.py` and Windowed Residual PPO in `train_ppo.py`), playing real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM with a **20/20 stage target across Worlds 1-1 through 5-4** in a single unified checkpoint (`mario_weights_all.npz`) — [Full README & Code](https://github.com/aarayas2/ml-fun/blob/main/games/mario/README.md):
* **NES RAM Perception (`43` Features):** Reads Mario's physics registers, 6-slot sprite table (5 hostile slots plus dedicated powerup slot 5 with `RAM 0x0039` subtype decoding and non-powerup decor filtering), area/world/stage flags (`RAM 0x074E`, `0x075F`, `0x075C`), moving platforms (`0x24..0x2C`, including `0x28` lift lookahead in W5+), rotating firebar angles (`RAM 0x00A0+slot`, including 12-ball `0x1F`), and the `0x0500–0x069F` circular tilemap directly from the 2,048-byte NES RAM—applying exact 1985 `CheckForSolidMTiles` collision rules, same-elevation vertical threat-band filtering (`|ey - my| <= 48 px`), velocity-compensated Bowser/Bullet Bill leads, elevation-relative pit scanning, underwater swim sensing (`AreaType == 0`), sideways exit-pipe passthrough (`0x1F`), overhead Paratroopa/flame sprint-under logic, and World 3–5 lift/routing flags (`Lift dX`, `Lift dY`, `Lift Rch`, `Area Cst`, `Athl Zone`, `World 3+`) to feed a normalized **43-feature** vector directly into the network.
* **Control Circuits (`31` Hidden `tanh` & `5` Output Logits):** Compiles **31 interpretable `tanh` circuits** directly into `W1`/`b1`/`W2`/`b2`—covering core movement (`Wall Jump`, `Pit Jump`, `Enemy Jump`, `Air Hold A`, `Bonus Jump`, `Land Reset`, `Cruise Run`, `Stall Bck` including World 4-4 Maze-2 reverse-to-shaft and W5 treetop runway, `Fire Pulse`, `Stuck Hop`, `Pwr Jump`, `Pwr Back`, `Wall Clip`), standoff/geometry waiting (`Haz Wait`, `FB ArmWt`, `PostWtCap`), jump-cap overrides (`Tunl Cap`, `Tree Cap`, `Top Cap`, `UG Cap`, `W2 CapLo`/`W2 CapHi` band-pass filter, `HiFB Cap` including W4-1 Lakitu and W5 stair/Piranha/Podoboo hazards, `Bonk Cap`), underwater swimming (`Swim Strk`), moving platforms (`LiftWait`, `LiftJump`), and dedicated brake circuits (`FB Brake`, `Air Brake` including W3-1 final-staircase Koopa apex brake and W5 Bullet Bill/Paratroopa brakes, `W2 GndBrk` skipping full-sprint W5+ ledge drops, `DropBrk`)—mapped into 5 `SIMPLE_MOVEMENT` action logits (`RIGHT`, `RUN (R+B)`, `JUMP (R+A+B)`, `LEFT`, `WAIT (NOOP)`) alongside a live side-by-side neural network visualizer (`912 × 480`) and full castle-walk/cutscene telemetry (`--score-report`, `--death-trace`, `--stop-after-stage`).
* **Why Hybrid ES & PPO Fine-Tuning Was Added:** While the pure analytical MLP cleared Worlds 1–2, 4-1, and 5-1/5-2, later stages hit reactive threshold walls—full-sprint skid distances (`vx=48`) caused late braking into descending Paratroopas (`3-1`), static rules struggled with moving-lift timing (`3-3`, `5-3`), fixed `WAIT` budgets occasionally released into rotating firebars (`3-4`, `5-4`), and World 4-4 Maze-2 required clearing a one-way `tx=94/95` wall and reversing `LEFT` from `r08` into the `tx=95` drop shaft. World-isolated area-routed and windowed residual experts (`W1_res*` gated by `x[42]`) trained via antithetic OpenAI ES (`train_es.py` with persistent workers, loop detection, and breakthrough snapping) and temperature-scaled Windowed Residual PPO (`train_ppo.py` with `--window-x` fast-forwarding) supported the World 3–5 push, paired with targeted analytical fixes for World 4-4 Maze-2 (`Max X: 2773`), World 3-1's final staircase (`Max X: 3193`, `3100` pts), and World 5-1's close overhead Paratroopa and full-sprint ledge-drop stomp.

| | |
|---|---|
| ![Super Mario Bros. World 1-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_1_1_no_nn.gif) | ![Super Mario Bros. World 1-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_1_2_no_nn.gif) |
| ![Super Mario Bros. World 1-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_1_3_no_nn.gif) | ![Super Mario Bros. World 1-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_1_4_no_nn.gif) |
| ![Super Mario Bros. World 2-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_2_1_no_nn.gif) | ![Super Mario Bros. World 2-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_2_2_no_nn.gif) |
| ![Super Mario Bros. World 2-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_2_3_no_nn.gif) | ![Super Mario Bros. World 2-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_2_4_no_nn.gif) |
| ![Super Mario Bros. World 3-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_3_1_no_nn.gif) | ![Super Mario Bros. World 3-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_3_2_no_nn.gif) |
| ![Super Mario Bros. World 3-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_3_3_no_nn.gif) | ![Super Mario Bros. World 3-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_3_4_no_nn.gif) |
| ![Super Mario Bros. World 4-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_4_1_no_nn.gif) | ![Super Mario Bros. World 4-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_4_2_no_nn.gif) |
| ![Super Mario Bros. World 4-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_4_3_no_nn.gif) | ![Super Mario Bros. World 4-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_4_4_no_nn.gif) |
| ![Super Mario Bros. World 5-1 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_5_1_no_nn.gif) | ![Super Mario Bros. World 5-2 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_5_2_no_nn.gif) |
| ![Super Mario Bros. World 5-3 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_5_3_no_nn.gif) | ![Super Mario Bros. World 5-4 Demo](https://github.com/aarayas2/ml-fun/blob/main/games/mario/mario_5_4_no_nn.gif) |

---

### 5. MNIST Handwritten Digits (`784 -> 32 -> 32 -> 10`)

A **26,506-parameter** pure-NumPy MLP (`9,516` nonzero hand-authored `float32` weights, `35.9%` density) for `28 x 28` grayscale MNIST digits (`0-9`), built in 2 stages — **Stage 1:** zero-training weight-space programming achieving **26.80% Top-1** (`268/1000`) and **62.70% Top-3** on 1,000 test samples, **Stage 2:** warm-start pure-NumPy Adam fine-tuning for 5 epochs from the hand-authored weights (est. `~92%-94%` Top-1) — [Full README & Code](MNIST/README.md):

- **Geometric Perception (`Hidden 1`):** Wires 32 interpretable linear stroke detectors for horizontal/vertical bars, diagonals, arches, upper/lower loops, hollow-oval cavities, junctions, digit motifs (`1`, `7`, `4`, `2`, `5`), and global mass/symmetry features, kept in the smooth linear regime of `tanh` (`[-0.12, +0.12]`).

- **Digit Combiners & Disambiguators (`Hidden 2` & `Output`):** Uses high-gain saturated `tanh` combiners (`c_gain = 12.0`) for primary digits and handwriting variants, plus 12 pairwise contrast gates (`p_gain = 14.0`) for confusable pairs (`7 vs 1`, `3 vs 5`, `8 vs 3`, `9 vs 4`, `0 vs 8`, etc.), read out as `+20.0` / `+10.0` / `-2.0` / `±8.0` logits. Stage 2 softens `W2` (`0.15x`) and `W3` (`0.10x`) to un-saturate `tanh` and restore gradients, then fine-tunes with an L2 anchor on `W1` to preserve the stroke masks while adapting to real handwriting.

![MNIST Zero-Training Weight-Space Predictions](MNIST/mnist_prediction.gif)

![MNIST Warm-Start Fine-Tuned Predictions](MNIST/mnist_prediction_finetuned.gif)