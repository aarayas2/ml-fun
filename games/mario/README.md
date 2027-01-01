# Super Mario Bros. (NES) — Weight-Space Neural Network (Stage 53)

A **zero-training, hand-authored Weight-Space Neural Network** (`32 -> 24 -> 5` sparse MLP, **917 `float32` parameters**, **115 nonzero**, `12.5%` density) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM. **Worlds 1-1, 1-2, 1-3, 1-4, and 2-1** all clear at 100%.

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

## Verified Benchmark Results (Stage 53)

| Stage | Max X | Castle Clear | Score | Steps |
| :--- | :---: | :---: | :---: | :---: |
| **World 1-1** | `3161` | **True (100%)** | `900` | `1253` |
| **World 1-2** | `3161` | **True (100%)** | `2900` | `1333` |
| **World 1-3** | `2425` | **True (100%)** | `1100` | `910` |
| **World 1-4** | `2246` | **True (100%)** | `0` | `1151` |
| **World 2-1** | `3193` | **True (100%)** | `1900` | `1750` |

---

## Architecture (`32 -> 24 -> 5` Sparse MLP)

* **Input Layer (`32`):** Normalized NES RAM features (tilemap distances, enemy/hazard states, elevation/area flags, and Mario's position/velocity).
* **Hidden Layer (`24`, `tanh`):** Analytical threshold circuits (`W1`, `b1`) representing physical control rules.
* **Output Layer (`5`, `argmax`):** Action logits (`W2`, `b2`) mapped to `SIMPLE_MOVEMENT`: `RIGHT`, `RUN (R+B)`, `JUMP (R+A+B)`, `LEFT`, `WAIT (NOOP)`.
* **Weights File:** `mario_weights.npz` (`917` total `float32` parameters, `115` nonzero, `12.5%` density).

---

## Input Features (`32`)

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
| `8` | `Stall Bck` | Stall/dead-end shelf backstep trigger |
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
| `28` | `HiFirebar` | High rotating castle firebar ahead |
| `29` | `FB Brake` | Phase-1 skid-brake for firebars / 4-tile Piranha pipes |
| `30` | `Air Brake` | Core mid-air descent brake (stomp/elevated/castle) |
| `31` | `W2 GndBrk` | World 2-1 ground-level Goomba descent brake |

---

## Hidden Layer Circuits (`24`)

| Neuron | Label | Role |
| :---: | :--- | :--- |
| `H0` | `Wall Jump` | Jump before solid walls, pipes, and stairs |
| `H1` | `Pit Jump` | Jump before gaps (elevation-relative on treetops) |
| `H2` | `Enemy Jump` | Jump over approaching enemies (early leap vs. Bowser) |
| `H3` | `Air Hold A` | Hold `A` while rising for full jump arc |
| `H4` | `Bonus Jump` | Jump for safe blocks, flagpole, and upper treetops |
| `H5` | `Land Reset` | Force 1-frame `A` release on landing / wall-jump prep |
| `H6` | `Cruise Run` | Default `RUN (R+B)` forward drive |
| `H7` | `Stall Bck` | Backstep `LEFT` on wall stall or dead-end upper shelf |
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
| `H20` | `HiFB Cap` | Release `A` under high castle firebars (World 1-4) |
| `H21` | `FB Brake` | Skid-brake `LEFT` before firebars / 4-tile Piranha pipes |
| `H22` | `Air Brake` | Mid-air `LEFT` brake for stomp/elevated/castle threats |
| `H23` | `W2 GndBrk` | Mid-air `LEFT` brake for World 2-1 ground Goombas |

---

## Development Stages

* **Stage 1–4:** Core `17 -> 16 -> 5` sparse MLP clearing World 1-1 (`3161`), World 1-2 (`3161`), and World 1-4 (`2246`) using tunnel clearance, shelf escape, firebar standoff/wait, Bowser leap, and wall-jump circuits.
* **Stage 5 (Stages 39–52):**
  * **World 1-2 & 2-1 reliability:** Sideways exit pipe (`0x1F`) passthrough, non-hostile `0x34` filtering, Goomba/stair-gated underground jump caps, pipe-pit takeoff delay, and overhead Green Paratroopa (`0x0E`) sprint-under.
  * **World 1-3 clear:** Screen-top treetop overshoot cap (`my <= 8`, `dx=1..6` far-ledge scan) and lip-landing pit-jump fix (`s=660`).
* **Stage 53 (Current):** Expanded to **`32 -> 24 -> 5`** (`917` params, `115` nonzero) and compiled the composite jump-cap and brake rules (`H13`, `H15..H23`) directly into `mario_weights.npz` with exact 5/5 parity.

---

## Quick Start

```bash
pip install -r requirements.txt
python generate_weights.py
python test_stage53.py

python evaluate.py --episodes 1 --stage SuperMarioBros-1-1-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-2-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-3-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-4-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-2-1-v0 --death-trace
```
