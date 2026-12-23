# Super Mario Bros. (NES) - Weight-Space Neural Network (Stage 52)

A **zero-training, hand-authored Weight-Space Neural Network** (`17 -> 16 -> 5` sparse MLP, **373 `float32` parameters**, **65 nonzero**, `17.4%` density) that plays real NES *Super Mario Bros.* (`gym-super-mario-bros`) directly from NES RAM. **Worlds 1-1, 1-2, 1-4, and 2-1** all clear at 100%.

## Stage 52 Changes (vs. Stage 51)

1. **World 1-3 (`s=628` Earlier Screen-Top Cap):** Raised `near_screen_top` from `my <= 4` to `my <= 8` (still well below `s=209`'s `Y=15`). In Stage 51, Mario landed on `tx=119` for only 1 frame (`s=660`, `X=1914`), outputting `JUMP (R+A+B)` too late before `vx=+48` carried him off the edge on `s=661`. Capping 2 frames earlier at `s=628` (`Y=7`) lands Mario ~`6 px` earlier (`X~1908`) with 3 grounded frames to launch cleanly.
2. **Worlds 1-1, 1-2, 1-4, 2-1:** Isolated and unchanged (`3161`, `3161`, `2246`, `3193` — all `Castle: True`).

## Quick Start

```bash
pip install -r requirements.txt
python generate_weights.py
python test_stage52.py

python evaluate.py --episodes 1 --stage SuperMarioBros-1-1-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-2-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-3-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-1-4-v0 --death-trace
python evaluate.py --episodes 1 --stage SuperMarioBros-2-1-v0 --death-trace
```
