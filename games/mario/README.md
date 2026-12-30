# Super Mario Bros. (NES) — Weight-Space Neural Network

A **hybrid Weight-Space Neural Network** (`43 -> 31 -> 5` sparse analytical base MLP with **1,524 `float32` parameters**, **148 nonzero**, `9.7%` density, paired with **World 3 & World 4 Area-Routed Residual Experts** fine-tuned via Evolution Strategies and Windowed Residual PPO) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM. **Worlds 1-1 through 4-4 (16/16 stages)** are cleared in a single unified checkpoint (`mario_weights_all.npz`).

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
| **World 3-1** | `3193` | **True (100%)** | `2100` | `1428` | Base + Overworld Residual |
| **World 3-2** | `3337` | **True (100%)** | `500` | `1305` | Base + Overworld Residual |
| **World 3-3** | `2409` | **True (100%)** | `1700` | `978` | Base + Athletic Residual |
| **World 3-4** | `2262` | **True (100%)** | `600` | `1499` | Base + Castle Residual |
| **World 4-1** | — | **True (100%)** | — | — | Pure Analytical Base (Lakitu cap) |
| **World 4-2** | — | **True (100%)** | — | — | Base + W4 Underground / Window Residual |
| **World 4-3** | — | **True (100%)** | — | — | Base + W4 Athletic Residual |
| **World 4-4** | `2773` | **True (100%)** | `0` | `2147` | Base + W4 Castle / Maze-2 Analytical Route |

---

## Why Fine-Tuning (Hybrid ES Residual Experts & PPO Attempts) Was Added

While the pure zero-training analytical MLP cleared Worlds 1 and 2 cleanly, **Worlds 3 and 4 hit reactive threshold walls**:

1. **Momentum vs. Single-Frame Thresholds (World 3-1):** At full sprint (`vx=48`), SMB1's skid distance is ~20–25 px. When a descending Paratroopa (`0x0E`) dropped in front of Mario at `X=2631`, even an immediate `LEFT` brake skidded forward into it (`X=2650`). Tuning `H28` by hand fixed 3-1 timing only by breaking World 3-2.
2. **Moving Platforms & Athletic Timing (World 3-3):** Hand-authoring static pit/wall rules couldn't time jumps onto moving lifts (`0x24..0x2C`), and adding a blind `WAIT` caused sprinting Mario to coast off the ledge (`X=546..591`).
3. **Phase-Locked Firebar Pedestals (World 3-4):** Fixed 56-frame `WAIT` budgets occasionally released into rotating firebar arms (`0x1B`/`0x1D`), causing Mario to skid into the 40 px sweep radius (`X=1241`).
4. **Shared-Weight Interference:** When a single shared residual adapter (`train_es.py`) was trained on all of World 3 at once, perturbations that helped 3-3 or 3-4 broke 3-1 or 3-2. Switching to **World-Isolated Area-Routed Residual Experts** (`W1_res`, `W1_res_athletic`, `W1_res_castle`) gated on `RAM 0x075F == 2` allowed each World 3 stage type to be evolved cleanly without risking Worlds 1–2 or other stage types.
5. **World 4-4 Maze-2 & Windowed Residual Training (`train_es.py` & `train_ppo.py`):**
   * **ES (`train_es.py`)** was extended with persistent per-worker environments, single-thread BLAS/OMP pinning, **breakthrough snapping** (snapping `theta` and resetting Adam moments on `>= +50` gains), and a **Castle Maze loop detector** (`x_pos < max_x - 128`) that aborts silent wrong-path warps with a `-500` penalty.
   * **Windowed Residual PPO (`train_ppo.py`)** was built in PyTorch to fast-forward deterministically to `X >= 1200` and train a `43 -> 32 -> 5` residual actor (`w4_castle_win`) with dense Bottom-corridor rewards (`1520 <= X <= 1980, Y >= 148`).
   * **Why Analytical Routing Won for Maze 2:** Neither `train_es.py` nor `train_ppo.py` reliably discovered the exact counter-intuitive World 4-4 Maze-2 maneuver on its own—clearing the `tx=95 r04` block, dropping through `tx=98..99`, **reversing `LEFT`** from `r08` back into the one-way `tx=95 (r08=00)` drop shaft onto `r11..r12`, and clearing the residual `backstep_timer` on landing. Combining the World 4 routed experts with that analytical reverse-to-shaft circuit finally cleared 4-4 (`Max X: 2773, 2147 steps`).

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

---

## Input Features (`43`)

| Index | Label | Description |
| :---: | :--- | :--- |
| `0` | `Wall Dist` | Normalized distance to nearest solid wall/pipe/stair (`0..1`) |
| `1` | `Wall Hgt` | Normalized obstacle height (`height / 4.0`) |
| `2` | `Pit Dist` | Normalized distance to nearest floor gap (`0..1`) |
| `3` | `Pit Width` | Normalized gap width (`width / 4.0`) |
| `4` | `Enemy dX` | Normalized horizontal distance to nearest threat |
| `5` | `Enemy Y` | Binary flag if threat is in Mario's vertical band |
| `6` | `Grounded` | `1.0` when standing on solid ground (`float_state == 0`) |
| `7` | `Rising` | `1.0` when ascending in a jump (`mario_vy < 0`) |
| `8` | `Stall Bck` | Stall/dead-end shelf backstep or Maze-2 reverse-to-shaft trigger |
| `9` | `Land RelA` | 1-frame A-button release on landing or wall-jump frame 1 |
| `10` | `Bonus Blk` | Safe high-value block, flagpole, or upper-treetop jump trigger |
| `11` | `Fire Shot` | Fire Mario fireball pulse trigger |
| `12` | `Pwr Jump` | Powerup above Mario jump trigger |
| `13` | `Pwr Back` | Overshot powerup backstep trigger |
| `14` | `Wall Clip` | Airborne 16 px tile-boundary wall-jump re-trigger |
| `15` | `Tunl Ceil` | Solid ceiling directly above Small Mario |
| `16` | `Haz Wait` | Standoff wait gate for firebars and 4-tile Piranha pipes |
| `17` | `Void Blw` | Over void (`rows 11..12` empty ahead) while elevated |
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
| `28` | `HiFirebar` | High rotating castle firebar or World 4-1 overhead Lakitu (`0x11`) ahead |
| `29` | `FB Brake` | Phase-1 skid-brake for firebars, Piranha pipes, and distant lifts |
| `30` | `Air Brake` | Core mid-air descent brake (stomp/elevated/castle) |
| `31` | `W2 GndBrk` | World 2-1 ground-level Goomba descent brake |
| `32` | `Swim Strk` | 1-frame `A` pulse trigger for underwater swimming (`AreaType == 0`) |
| `33` | `FB ArmHit` | 2D rotating firebar arm collision predictor (`RAM 0x00A0+slot`) |
| `34` | `Wall Bonk` | Rising wall-bonk short-hop cap trigger (`vx <= 16`) |
| `35` | `PostWtCD` | Post-WAIT 1-tile pedestal runway trigger |
| `36` | `FastDropE` | Fast-descending `0x0E` Paratroopa brake trigger |
| `37` | `Lift dX` | Normalized horizontal distance to nearest moving lift (`World 3+`, `4-2 X >= 2650`) |
| `38` | `Lift dY` | Normalized vertical offset to nearest moving lift (`World 3+`, `4-2 X >= 2650`) |
| `39` | `Lift Rch` | `1.0` when moving lift is inside reachable jump window |
| `40` | `Area Cst` | World 3/4 Castle routing flag (`0x075F in (2, 3), 0x074E == 3`) |
| `41` | `Athl Zone` | World 3/4 Athletic routing flag (`0x075F in (2, 3), 0x074E == 1, 0x075C >= 2`) |
| `42` | `World 3+` | Isolation & routing gate (`0`=W1–2, `+1`=W3, `-1`=W4, `-2/-3`=W4 win windows) |

---

## Hidden Layer Circuits (`31`)

| Neuron | Label | Role |
| :---: | :--- | :--- |
| `H0` | `Wall Jump` | Jump before solid walls, pipes, and stairs |
| `H1` | `Pit Jump` | Jump before gaps (elevation-relative on treetops) |
| `H2` | `Enemy Jump` | Jump over approaching enemies (early leap vs. Bowser) |
| `H3` | `Air Hold A` | Hold `A` while rising for full jump arc |
| `H4` | `Bonus Jump` | Jump for safe blocks, flagpole, and upper treetops |
| `H5` | `Land Reset` | Force 1-frame `A` release on landing / wall-jump prep |
| `H6` | `Cruise Run` | Default `RUN (R+B)` forward drive |
| `H7` | `Stall Bck` | Backstep `LEFT` on wall stall, dead-end upper shelf, or Maze-2 reverse-to-shaft |
| `H8` | `Fire Pulse` | Tap `RIGHT` (release `B`) to fire as Fire Mario |
| `H9` | `Stuck Hop` | Emergency flush wall hop |
| `H10` | `Pwr Jump` | Jump to collect powerups above |
| `H11` | `Pwr Back` | Backstep to collect overshot powerups |
| `H12` | `Wall Clip` | Airborne 16 px boundary wall-jump re-trigger |
| `H13` | `Tunl Cap` | Suppress jump under 1-tile tunnels |
| `H14` | `Haz Wait` | Hold `WAIT (NOOP)` for firebars and 4-tile Piranha pipes |
| `H15` | `Tree Cap` | Release `A` over elevated void to avoid overshooting ledges |
| `H16` | `Top Cap` | Release `A` near screen top (`Y <= 8`, World 1-3) |
| `H17` | `UG Cap` | Release `A` in World 1-2 underground before Goombas/stairs |
| `H18` | `W2 CapLo` | World 2-1 Goomba jump-cap lower bound (`Y >= 80`) |
| `H19` | `W2 CapHi` | World 2-1 Goomba jump-cap upper cancel (`Y > 95`) |
| `H20` | `HiFB Cap` | Release `A` under high castle firebars or World 4-1 overhead Lakitu |
| `H21` | `FB Brake` | Skid-brake `LEFT` before firebars, Piranha pipes, and distant lifts |
| `H22` | `Air Brake` | Mid-air `LEFT` brake for stomp/elevated/castle threats |
| `H23` | `W2 GndBrk` | Mid-air `LEFT` brake for World 2-1 ground Goombas |
| `H24` | `Swim Strk` | Underwater swim stroke pulse (World 2-2) |
| `H25` | `FB ArmWt` | Hold `WAIT (NOOP)` when 2D firebar arm sweeps Mario's path |
| `H26` | `Bonk Cap` | Short-hop arc cap after flush wall bonk before a pit |
| `H27` | `PostWtCap` | Runway hold on 1-tile pedestals right after `WAIT` release |
| `H28` | `DropBrk` | Skid-brake `LEFT` for fast-descending `0x0E` Paratroopas |
| `H29` | `LiftWait` | Hold `WAIT (NOOP)` at pit edge while lift is out of reach |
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
* **Stage 135–140 (Current — World 4-4 Maze-2 Clear & Cutscene Rendering):** After discovering that `tx=94 (r06..r08)` and `tx=95 (r04..r05)` form a one-way wall blocking left-side entry, replaced the left-side cap/brake attempts with the **reverse-to-shaft circuit** (`w4_maze2_reverse_to_shaft`: clear `tx=95 r04`, drop through `tx=98..99`, walk `LEFT` from `r08` into `tx=95 r08=00`) and the **Bottom-corridor landing guard** (`in_w4_maze2_bottom` clearing `backstep_timer` on `r11..r12`). Cleared **World 4-4** (`Max X: 2773, 2147 steps`), completing **16/16 stages across Worlds 1–4**, and updated `evaluate.py` to keep stepping past the axe hit so castle GIFs capture the ending cutscene.

---

## Quick Start

```bash
pip install -r requirements.txt
python generate_weights.py
python test_stage140.py

# Optional: merge separately trained World 3 experts into mario_weights_all.npz
python merge_experts.py

# Optional: fine-tune a World 4 residual expert with ES or Windowed Residual PPO
python train_es.py --base-weights mario_weights_all.npz --out mario_weights_all.npz --expert w4_castle --stages SuperMarioBros-4-4-v0
python train_ppo.py --base-weights mario_weights_all.npz --out mario_weights_all.npz --expert w4_castle_win --stage SuperMarioBros-4-4-v0 --window-x 1200 --num-envs 4 --updates 200 --hid-res 32

# Evaluate unified checkpoint across Worlds 1, 2, 3, and 4
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-1-1-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-1-2-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-1-3-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-1-4-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-2-1-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-2-2-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-2-3-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-2-4-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-3-1-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-3-2-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-3-3-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-3-4-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-4-1-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-4-2-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-4-3-v0 --death-trace
python evaluate.py --episodes 1 --weights mario_weights_all.npz --stage SuperMarioBros-4-4-v0 --path-trace --death-trace
