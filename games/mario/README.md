# Super Mario Bros. (NES) - Weight-Space Neural Network

A **zero-training, hand-authored Weight-Space Neural Network** (`17 -> 16 -> 5` sparse MLP, **373 `float32` parameters**, **65 nonzero**, `17.4%` density) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM. **Worlds 1-1, 1-2, 1-4, and 2-1** all clear at 100%.

No reinforcement learning, no backpropagation, and no gradient descent-every weight and bias is derived analytically from NES *Super Mario Bros.* physics, tilemap memory layout, and jump mechanics.

| | | |
|---|---|---|
| ![Super Mario Bros. World 1-1 Demo](mario_1_1_no_nn.gif) | ![Super Mario Bros. World 1-2 Demo](mario_1_2_no_nn.gif) | ![Super Mario Bros. World 1-3 Demo](mario_1_3_no_nn.gif) |
| ![Super Mario Bros. World 1-4 Demo](mario_1_4_no_nn.gif) | ![Super Mario Bros. World 2-1 Demo](mario_2_1_no_nn.gif) | |

---

## Architecture (`12 -> 16 -> 4` Sparse MLP)

- **Input Layer (12):** Normalized physical & tactical features extracted directly from the 2,048-byte NES RAM (`0x0500-0x069F` circular tilemap, sprite slots, and Mario physics registers).
- **Hidden Layer (16):** `tanh` activations encoding **10 interpretable physical control circuits** + 6 spare units.
- **Output Layer (4):** Action logits mapped to `gym_super_mario_bros.actions.SIMPLE_MOVEMENT` indices `(1, 3, 4, 6)` (`RIGHT`, `RUN (R+B)`, `JUMP (R+A+B)`, `LEFT`).
- **Parameters:** `12x16 + 16 + 16x4 + 4 = 276` `float32` parameters stored in `mario_weights.npz`.

### Input Features (12)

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
| `x[10]` | `Bonus Blk` | Safe overhead `?`/item block or final flagpole leap trigger |
| `x[11]` | `Fire Shot` | Fire Mario (`powerup == 2`) fireball pulse trigger when an enemy is 24-112 px ahead |

### Hidden Circuits (10 Active + 6 Spares)

| Neuron | Circuit | Role |
| :--- | :--- | :--- |
| `H0` | `Wall Jump` | Triggers jump when approaching a wall/pipe/staircase (scaled by obstacle height) |
| `H1` | `Pit Jump` | Triggers jump near a floor pit ledge (scaled by pit width) |
| `H2` | `Enemy Jump` | Triggers jump within `3.04` tiles (`48.6` px) of an approaching hostile enemy |
| `H3` | `Air Hold A` | Holds `A` while airborne and rising for full jump height |
| `H4` | `Bonus Jump` | Jumps for safe overhead `?`/item blocks and leaps onto the flagpole |
| `H5` | `Land Reset` | Inhibits `JUMP` for one frame upon landing to reset NES edge-triggered jump input |
| `H6` | `Cruise Run` | Always-active forward sprint drive (`RIGHT + B`) |
| `H7` | `Backstep` | Overrides forward motion with `LEFT` to build runway when wedged against a tall pipe |
| `H8` | `Fire Pulse` | Briefly drops `B` (`RIGHT` only) to fire a fireball as Fire Mario |
| `H9` | `Stuck Hop` | Emergency short hop when flush against a low obstacle (`wall_dist < 0.14`) |
| `H10-H15` | `Spare 10-15` | Zero-initialized spare neurons |

---

## Development Stages

1. **Stage 1 - NES RAM Tilemap & Physics Extraction:** Implemented exact NES *Super Mario Bros.* (1985) `CheckForSolidMTiles` collision filtering (ignoring bushes, hills, clouds, and background tiles) and 5-slot hostile sprite parsing directly from `env.unwrapped.ram`.
2. **Stage 2 - Core Weight-Space Control Circuits:** Authored the `12 -> 16 -> 4` analytical MLP with obstacle/pit/enemy jump triggers, `Air Hold A`, `Land Reset` edge-trigger handling, and `Backstep` runway recovery.
3. **Stage 3 - Score Hunting & Fire Mario Support:** Added overhead `?`/item block jumping, Fire Mario fireball pulsing, and a high-score flagpole leap from the final staircase.
4. **Stage 4 - World 1-1 Level-Clear Focus:**
   - Fixed the **enemy-shadowing bug** by filtering enemies to Mario's vertical threat band (`|ey - my| <= 48`) and strictly ahead (`dx >= -2`) before selecting the closest threat.
   - Made `Bonus_Block_Jump` safe by requiring no enemy within `120` px and no pit/wall within 3 tiles, preventing mid-air landings onto incoming Goomba pairs.
   - Widened `Enemy_Jump_Trigger` (`0.38` = `3.04` tiles) for reliable clearance over moving Goomba pairs at full sprint speed.

5. **Stage 5 - World 1-3** (`s=628` Earlier Screen-Top Cap):** Raised `near_screen_top` from `my <= 4` to `my <= 8` (still well below `s=209`'s `Y=15`). In Stage 51, Mario landed on `tx=119` for only 1 frame (`s=660`, `X=1914`), outputting `JUMP (R+A+B)` too late before `vx=+48` carried him off the edge on `s=661`. Capping 2 frames earlier at `s=628` (`Y=7`) lands Mario ~`6 px` earlier (`X~1908`) with 3 grounded frames to launch cleanly.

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

Builds and verifies the `12 -> 16 -> 4` weight matrices (`W1`, `b1`, `W2`, `b2`) and exports them to `mario_weights.npz`.

### 3. Evaluate & Visualize

```bash
# Verify live NES RAM tilemap & enemy extraction on World 1-1
python evaluate.py --probe-ram --stage SuperMarioBros-1-1-v0

# Run benchmark episodes on World 1-1 (walks all the way into the castle)
python evaluate.py --episodes 5 --stage SuperMarioBros-1-1-v0

# Inspect step-by-step hidden neuron activations
python evaluate.py --debug-episode --max-steps 400

# Render side-by-side NES Gameplay + Live Neural Network Visualizer GIF (912x480)
python evaluate.py --render-episode --save-gif mario_1_1_nn.gif --frame-skip 2 --max-frames 1200

# Render NES Gameplay-only GIF (512x480)
python evaluate.py --render-episode --no-nn --save-gif mario_1_1_gameplay.gif --frame-skip 2 --max-frames 1200
```

---

## Files

| File | Description |
| :--- | :--- |
| `mario_policy.py` | NES RAM parser, 12-feature extractor, and analytical `12 -> 16 -> 4` Weight-Space MLP |
| `generate_weights.py` | Builds, verifies shapes/dtypes/sparsity, and saves `mario_weights.npz` |
| `mario_weights.npz` | Pre-generated `float32` weight tensors (276 parameters) |
| `evaluate.py` | Benchmark runner, RAM tilemap prober, activation debugger, and live NN GIF renderer |
| `requirements.txt` | Pinned environment dependencies (`gym==0.25.2`, `gym-super-mario-bros==7.4.0`, `nes-py==8.2.1`) |