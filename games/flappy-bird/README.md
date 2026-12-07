# Hand-Authored Analytical Neural Policy for Flappy Bird

A zero-training, gradient-free **Weight-Space Neural Network** policy for **Flappy Bird** achieving a **100.00 mean score** (**100 / 100 full clears**, zero deaths across 10,000 consecutive pipes) under classic `288 x 512` geometry and `100 px` pipe gaps.

All **66 parameters** (`30` nonzero `float32` weights) of the `5 -> 8 -> 2` multilayer perceptron (`flappy_weights.npz`) are constructed analytically from projectile physics, collision bounds, and control-priority algebra-without backpropagation, reinforcement learning rollouts, or neuroevolution.

![Flappy Bird Weight-Space Neural Network MLP Gameplay](flappy_25pipes_nn.gif) 
![Flappy Bird Weight-Space Neural Network MLP Gameplay](flappy_10pipes_nn.gif)


---

## Performance Progression Across Development Stages

Performance was built systematically across four iterative stages-each resolving a specific physical or control-boundary failure mode:

| Stage | Milestone & Core Breakthrough | 100-Ep Mean Score | Full-Clear Rate | Key Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **Stage 1** | **Initial Analytical `5 -> 8 -> 2` Baseline** | `13.42` | `0 / 100` (`0.0%`) | First lossless 5-feature state extractor (`y_bird`, `v_bird`, `dx_pipe`, `y_top`, `y_bot`) and 6-circuit `tanh` hidden layer with `24%` top / `76%` bottom flight line. |
| **Stage 2** | **Lower Flight Line & Sky-Ceiling Guard** | `76.54` | `62 / 100` (`62.0%`) | Lowered flight line to `10%` top / `90%` bottom (`70 px` upper-pipe headroom for the `56 px` flap apex), added `Sky Guard` (`H5`), and strengthened `Ceiling Guard` (`H1`) override. |
| **Stage 3** | **Gap-Independent Bottom-Lip Trigger & Dive-Rescue Priority** | `64.85` *(tight `175 px` spacing)* | `44 / 100` (`44.0%`) | Switched `Drop Trigger` (`H0`) to track a fixed `18 px` (`0.045`) clearance above `y_bot` with `0.018` velocity lookahead, eliminating **100%** of bottom-pipe, ground, and ceiling collisions (`BOT: 0`, `GND: 0`, `CEIL: 0`). |
| **Stage 4** | **Classic `190 px` Pipe Spacing Calibration** | **`100.00`** | **`100 / 100` (`100.0%`)** | Aligned horizontal pipe spacing to classic `190 px` geometry, eliminating physically unreachable steep-drop transitions and achieving **10,000 / 10,000** consecutive pipe clears with zero deaths. |

### Final 100-Episode Benchmark Summary (Stage 4 Champion)
* **Mean Score:** `100.00` (capped at `100` pipes/episode)
* **Median / Min / Max:** `100.0` / `100` / `100`
* **Full-Clear Rate:** `100 / 100` (`100.0%` survival; `0` collisions across `10,000` pipes)
* **Model Footprint:** `66` total `float32` parameters (`30` nonzero, `45.5%` density)

---

## Architecture Overview

### 1. State Simplification & Physics Simulator (`flappy_env.py`, `flappy_policy.py`)
The pure-Python simulator (`288 x 512`, `400 px` playable height above scrolling ground, `g = 0.55`, `v_flap = -7.6`) discards all cosmetic detail (clouds, ground stripes, sprites, score text) and feeds a lossless **5-element normalized `float32` vector** into the network:
* **`x[0]` (`Bird Y`):** Normalized vertical position in `[0, 1]` (`0` = sky ceiling, `1` = ground).
* **`x[1]` (`Bird Vel`):** Normalized vertical velocity in `[-1, 1]` (negative = rising, positive = falling).
* **`x[2]` (`Pipe Dist`):** Normalized horizontal distance to the right edge of the next pipe in `[0, 1]`.
* **`x[3]` (`Top Pipe`):** Normalized upper pipe lip Y in `[0, 1]`.
* **`x[4]` (`Bot Pipe`):** Normalized lower pipe lip Y in `[0, 1]`.

### 2. Hand-Authored MLP (`5 -> 8 -> 2`)
* **Hidden Layer (`W1`, `b1`, `tanh`):** Maps the 5 normalized inputs into 6 interpretable physical control circuits (with 2 spare units zeroed out for sparsity):
  * `H0` (**`Drop Trigger`**): Fires when velocity-adjusted bird height drops below `y_bot - 0.045` (`18 px` above bottom lip).
  * `H1` (**`Ceiling Guard`**): Fires within `66 px` (`0.165`) below the upper pipe lip (`56 px` flap apex + `11 px` bird radius) to prevent top-pipe collisions.
  * `H2` (**`Ground Reflex`**): Emergency floor-recovery trigger above `y_bird = 0.92` that overrides all inhibitors.
  * `H3` (**`Dive Rescue`**): Fires within `4 px` (`0.010`) of the bottom pipe lip, boosting rapid climb chaining on low-to-high pipe transitions.
  * `H4` (**`Upward Brake`**): Inhibits double-flapping while the bird is still rising briskly (`v_bird < -0.30`).
  * `H5` (**`Sky Guard`**): Inhibits flaps within `64 px` (`0.16`) of the top of the screen.
  * `H6-H7`: Zeroed spare units.
* **Output Layer (`W2`, `b2` $\rightarrow$ `[NO_FLAP, FLAP]`):** Combines hidden activations using an exact priority hierarchy (`Ground Reflex (+3.0)` > `Ceiling Guard (-2.2)` > `Sky Guard (-1.5)` > `Dive Rescue (+1.4)` > `Upward Brake (-1.1)` > `Drop Trigger (+1.0)`) scaled by `w2_scale = 12.0` for crisp, single-tick flap decisions.

---

## Architectural Ablations & Lessons Learned

* **Why Bottom-Lip Clearance (`y_bot - 18 px`) Beat Center-Gap Targeting:**
  Because a flap imparts an instantaneous upward impulse (`~56 px` apex rise) while gravity pulls down gradually, centering inside the gap leaves too little upper headroom and causes frequent top-pipe collisions (`13.42` mean in Stage 1). Anchoring `H0` strictly `18 px` above `y_bot` guarantees the flap apex clears the upper pipe lip while keeping the bird safely above the lower lip.
* **Why `Dive Rescue` (`+1.4`) Must Outweigh `Upward Brake` (`-1.1`):**
  During a steep climb from a low pipe to a high pipe, inhibiting consecutive flaps (`Upward Brake`) prevents double-flapping into the ceiling-but if `Upward Brake` overrides `Dive Rescue`, the bird cannot climb fast enough to clear the next bottom lip. Setting `Dive Rescue` above `Upward Brake` (while keeping `Ceiling Guard` at `-2.2` above both) eliminated all bottom-pipe collisions.

---

## Repository Structure

```text
ÃÄÄ flappy_env.py            # Pure-Python Flappy Bird physics simulator (seeded, stress-testable)
ÃÄÄ flappy_policy.py         # 5-feature state extractor & analytical 5 -> 8 -> 2 weight builder
ÃÄÄ generate_weights.py      # Builds, verifies, and exports flappy_weights.npz
ÃÄÄ flappy_weights.npz       # Pre-generated 66-parameter float32 weight archive
ÃÄÄ evaluate.py              # 100-episode benchmark, step debugger, and animated GIF renderer
ÃÄÄ eval_results.json        # Saved 100-episode benchmark summary (100.00 mean)
ÃÄÄ flappy_episode.gif       # Side-by-side Gameplay + Live Neural Network Visualizer GIF
ÃÄÄ flappy_gameplay_only.gif # Gameplay-only GIF (--no-nn)
ÀÄÄ requirements.txt         # Python dependencies (numpy, pillow)
```

---

## Quickstart

### 1. Extract Archive & Install Dependencies
```bash
unzip -o flappy_bird_weight_space.zip -d flappy_ws
cd flappy_ws
pip install -r requirements.txt
```

### 2. Generate & Verify Weights
```bash
python generate_weights.py
```

### 3. Run Benchmarks & Stress Tests (`evaluate.py`)
```bash
# Standard 100-episode benchmark (up to 100 pipes per episode)
python evaluate.py --episodes 100 --max-pipes 100

# Stress test with narrower pipe gaps or stochastic sticky flaps
python evaluate.py --episodes 50 --pipe-gap 85 --max-pipes 100
python evaluate.py --episodes 50 --sticky-prob 0.15 --stochastic --max-pipes 100
```

### 4. Inspect Step-by-Step Hidden Activations
```bash
python evaluate.py --debug-episode --seed 42
```

### 5. Render Animated Gameplay GIFs (With or Without Live Neural Network)
```bash
# Side-by-side Gameplay + Live Neural Network Visualizer (680x512, 12 pipes, default)
python evaluate.py --render-episode --save-gif flappy_episode.gif --seed 42

# Gameplay only without the neural network panel (288x512)
python evaluate.py --render-episode --no-nn --save-gif flappy_gameplay_only.gif --seed 42

# Longer run (25 pipes) using --frame-skip 2 to keep file size compact
python evaluate.py --render-episode --render-pipes 25 --max-frames 1200 --frame-skip 2 --save-gif flappy_25pipes.gif

# Native 1x speed (every physics frame) for 15 pipes
python evaluate.py --render-episode --render-pipes 15 --max-frames 1200 --frame-skip 1 --save-gif flappy_1x.gif
```
