# Super Mario Bros. (NES) - Weight-Space Neural Network

A **zero-training, hand-authored Weight-Space Neural Network** (`14 -> 16 -> 4` sparse MLP, **308 `float32` parameters**, **54 nonzero**) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) by reading game state directly from NES RAM—consistently clearing **World 1-1** (`3/3`, `100%` castle clear rate, `Max X: 3161`).

No reinforcement learning, no backpropagation, and no gradient descent—every weight and bias is derived analytically from NES *Super Mario Bros.* physics, tilemap memory layout, and jump mechanics.

![Super Mario Bros. World 1-1 Demo](mario_1_1_no_nn.gif)
<!-- Replace with mario_1_1_nn.gif once rendered via evaluate.py --render-episode -->

---

## Architecture (`14 -> 16 -> 4` Sparse MLP)

- **Input Layer (14):** Normalized physical & tactical features extracted directly from the 2,048-byte NES RAM (`0x0500-0x069F` circular tilemap, 6 sprite slots including dedicated powerup slot 5, and Mario physics registers).
- **Hidden Layer (16):** `tanh` activations encoding **12 interpretable physical control circuits** + 4 spare units.
- **Output Layer (4):** Action logits mapped to `gym_super_mario_bros.actions.SIMPLE_MOVEMENT` indices `(1, 3, 4, 6)` (`RIGHT`, `RUN (R+B)`, `JUMP (R+A+B)`, `LEFT`).
- **Parameters:** `14x16 + 16 + 16x4 + 4 = 308` `float32` parameters (`54` nonzero, `17.5%` density) stored in `mario_weights.npz`.

### Input Features (14)

| Index | Label | Description |
| :--- | :--- | :--- |
| `x[0]` | `Wall Dist` | Normalized distance to nearest solid wall/pipe/stair obstacle (8-tile lookahead) |
| `x[1]` | `Wall Hgt` | Normalized height of the detected obstacle (up to 4 tiles) |
| `x[2]` | `Pit Dist` | Normalized distance to nearest floor pit ledge |
| `x[3]` | `Pit Width` | Normalized width of the upcoming pit (up to 4 tiles) |
| `x[4]` | `Enemy dX` | Horizontal distance to closest hostile enemy in Mario's vertical threat band |
| `x[5]` | `Enemy Y` | Binary flag indicating a hostile enemy within `|ey - my| <= 48` px |
| `x[6]` | `Grounded` | `1.0` if Mario is standing on solid ground (`float_state == 0`) |
| `x[7]` | `Rising` | `1.0` if Mario is airborne and ascending (`mario_vy < 0`) |
| `x[8]` | `Backstep` | Active runway backstep timer when stuck flush against a tall pipe/wall |
| `x[9]` | `Land RelA` | Forces 1-frame `A` button release on landing so the next jump can re-trigger |
| `x[10]` | `Bonus Blk` | Safe overhead `?`/item block or top-of-staircase flagpole leap trigger |
| `x[11]` | `Fire Shot` | Fire Mario (`powerup == 2`) fireball pulse trigger when an enemy is 16-144 px ahead |
| `x[12]` | `Pwr Jump` | Jumps to collect an overhead active powerup sprite (Mushroom / Fire Flower / Starman) |
| `x[13]` | `Pwr Back` | Bounded backstep (`LEFT`) to collect a grounded powerup slightly behind Mario |

### Hidden Circuits (12 Active + 4 Spares)

| Neuron | Circuit | Role |
| :--- | :--- | :--- |
| `H0` | `Wall Jump` | Triggers jump when approaching a wall/pipe/staircase (scaled by obstacle height) |
| `H1` | `Pit Jump` | Triggers jump near a floor pit ledge (scaled by pit width) |
| `H2` | `Enemy Jump` | Triggers jump within `3.04` tiles (`48.6` px) of an approaching hostile enemy |
| `H3` | `Air Hold A` | Holds `A` while airborne and rising for full jump height |
| `H4` | `Bonus Jump` | Jumps for safe overhead `?`/item blocks and leaps from the top staircase ledge onto the flagpole |
| `H5` | `Land Reset` | Inhibits `JUMP` for one frame upon landing to reset NES edge-triggered jump input |
| `H6` | `Cruise Run` | Always-active forward sprint drive (`RIGHT + B`) |
| `H7` | `Backstep` | Overrides forward motion with `LEFT` to build runway when wedged against a tall pipe |
| `H8` | `Fire Pulse` | Briefly drops `B` (`RIGHT` only) to fire a fireball as Fire Mario while yielding to hazard jumps |
| `H9` | `Stuck Hop` | Emergency short hop when flush against a low obstacle (`wall_dist < 0.14`) |
| `H10` | `Pwr Jump` | Jumps to grab overhead powerups from NES sprite slot 5 (`0x2E`) when safe |
| `H11` | `Pwr Back` | Bounded backstep (`LEFT`) to pick up grounded powerups right behind Mario |
| `H12-H15` | `Spare 12-15` | Zero-initialized spare neurons |

---

## Development Stages

1. **Stage 1 - NES RAM Tilemap & Physics Extraction:** Built the initial `10 -> 16 -> 4` RAM-reading pipeline (`0x0500-0x069F` circular tilemap, player coordinates/velocities, and 5 hostile enemy slots).
2. **Stage 2 - Takeoff Latency & Pipe Recovery:** Fixed the 1-frame NES jump-takeoff latency bug with post-airborne `Land RelA`, aligned `feet_y = mario_y + 31`, and added sustained `Backstep` runway recovery (`12 -> 16 -> 4`, `276` params).
3. **Stage 3 - Exact NES `CheckForSolidMTiles` Collision Filter:** Implemented exact 1985 SMB1 ROM solid-tile palette bounds so background bushes, hills, clouds, and castle scenery no longer trigger phantom walls, plus enemy-state filtering for stomped enemies.
4. **Stage 4 - World 1-1 Level-Clear Breakthrough:** Fixed enemy-shadowing by filtering enemies to Mario's vertical threat band (`|ey - my| <= 48`) before taking minimum distance, widened `Enemy Jump` (`3.04` tiles), and achieved Mario's first full World 1-1 castle clears.
5. **Stage 5-6 - Powerup Collector (`14 -> 16 -> 4`) & Top-of-Staircase Flagpole Leap:** Expanded the network to `14 -> 16 -> 4` (`308` params, `54` nonzero) with dedicated NES powerup slot 5 parsing (`H10`/`H11`), calibrated the `144` px safe enemy margin for optional `?` blocks, and extended the flagpole leap horizon to `3-11` tiles from the top staircase ledge (`feet_ty <= 4`).
6. **Stage 7-9b (Current) - Safe High-Value Scoring & Full Castle-Walk Telemetry:**
   - Separated same-elevation ground threats (`ground_enemy_ahead_px`) from upper-platform enemies so high Goombas do not block safe overhead blocks.
   - Split high-value item blocks (`0xC0`, `0x55-0x5E`) from regular single-coin `?` blocks (`0xC1`, gated at `>= 144` px) and filtered non-powerup decor (`0x30` flagpole flag, `0x31` castle flag, `0x32` vine) while decoding powerup subtypes from `RAM 0x0039`.
   - Preserved `100%` (`3/3`) World 1-1 castle completion momentum (`Max X: 3161`) and added `--score-report`, `--death-trace`, and `--stop-after-stage` (for full flagpole slide, castle walk, and NES time-bonus tally on `SuperMarioBros-v0`).

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate & Verify Weights

```bash
python generate_weights.py
```

Builds and verifies the `14 -> 16 -> 4` weight matrices (`W1`, `b1`, `W2`, `b2`) and exports them to `mario_weights.npz`.

### 3. Evaluate & Visualize

```bash
# Verify live NES RAM tilemap & enemy extraction on World 1-1
python evaluate.py --probe-ram --stage SuperMarioBros-1-1-v0

# Run World 1-1 benchmark with per-event score telemetry & death trace
python evaluate.py --episodes 3 --stage SuperMarioBros-1-1-v0 --score-report --death-trace

# Run through the FULL flagpole slide, castle walk, and NES time-bonus tally (stops at World 1-2)
python evaluate.py --episodes 1 --stage SuperMarioBros-v0 --stop-after-stage --score-report

# Inspect step-by-step hidden neuron activations
python evaluate.py --debug-episode --max-steps 400

# Render side-by-side NES Gameplay + Live Neural Network Visualizer GIF (912x480)
python evaluate.py --render-episode --stage SuperMarioBros-v0 --stop-after-stage --save-gif mario_1_1_nn.gif --frame-skip 2 --max-frames 1800

# Render NES Gameplay-only GIF (512x480)
python evaluate.py --render-episode --no-nn --stage SuperMarioBros-v0 --stop-after-stage --save-gif mario_1_1_gameplay.gif --frame-skip 2 --max-frames 1800
```

---

## Files

| File | Description |
| :--- | :--- |
| `mario_policy.py` | NES RAM parser, 14-feature extractor, and analytical `14 -> 16 -> 4` Weight-Space MLP |
| `generate_weights.py` | Builds, verifies shapes/dtypes/sparsity, and saves `mario_weights.npz` |
| `mario_weights.npz` | Pre-generated `float32` weight tensors (308 parameters, 54 nonzero) |
| `evaluate.py` | Benchmark runner, RAM tilemap prober, `--score-report`/`--death-trace`/`--stop-after-stage`, and live NN GIF renderer |
| `README.md` | Project documentation, architecture tables, stage history, and quickstart guide |
| `requirements.txt` | Pinned environment dependencies (`gym==0.25.2`, `gym-super-mario-bros==7.4.0`, `nes-py==8.2.1`) |