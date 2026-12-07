# ML Fun

A collection of hands-on machine learning experiments, mini-projects, and unconventional neural network explorations.

---

## Atari Breakout: Zero-Training Weight-Space Neural Networks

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