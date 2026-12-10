```markdown
# Hand-Authored Weight-Space Neural Network & Warm-Start Fine-Tuning for MNIST

An exploration of **Weight-Space Programming** applied to **MNIST Handwritten Digit Recognition** (`28 x 28` grayscale images, classes `0-9`), built as a two-stage experiment on a fixed, pure-NumPy **`784 -> 32 (tanh) -> 32 (tanh) -> 10`** multilayer perceptron (`26,506` `float32` parameters).

* **Stage 1 - Zero-Training Weight-Space (`mnist_weights.npz`):** Every weight and bias (`9,516` nonzero parameters, `35.9%` density) is analytically authored from digit geometry, stroke masks, loop cavities, and pairwise disambiguation logic-with **zero gradient descent, zero training loops, and zero data fitting**.
* **Stage 2 - Warm-Start Pure-NumPy Fine-Tuning (`mnist_weights_finetuned.npz`):** Starts directly from the hand-authored `mnist_weights.npz` (no random initialization, no PyTorch optimizer), softens saturated `tanh` gains so gradients flow cleanly through all three layers, and runs 5 epochs of pure-NumPy mini-batch Adam with a gentle L2 anchor on `W1` to adapt the geometric stroke masks to real handwritten variation.

---

## Visual Comparison: Stage 1 vs. Stage 2

### Stage 1: Zero-Training Weight-Space (`mnist_prediction.gif`)
![MNIST Zero-Training Weight-Space Predictions](mnist_prediction.gif)

### Stage 2: Warm-Start Fine-Tuned (`mnist_prediction_finetuned.gif`)
![MNIST Warm-Start Fine-Tuned Predictions](mnist_prediction_finetuned.gif)

---

## Stage Progression Summary

| Stage | Weight File | Method | Trainable Params | 1,000-Sample Test Top-1 | Test Top-3 | Key Focus |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1** | `mnist_weights.npz` | Pure Weight-Space (hand-authored geometry, 0 gradient steps) | `0` (`9,516` hand-set) | **`26.80%`** (`268/1000`) | **`62.70%`** | Interpretable stroke detectors (`W1`), saturated combiners (`W2`), logit readout (`W3`) |
| **Stage 2** | `mnist_weights_finetuned.npz` | Warm-Start Pure-NumPy Adam (`5` epochs from Stage 1 weights) | `26,506` (softened `W2/W3`, anchored `W1`) | *Run `fine_tune.py` (~`92%-94%` est.)* | *(~`99%` est.)* | Un-saturating `H2` gains, fixing unbalanced `W3` margins, adapting `W1` to handwriting slant |

---

## Architecture & Frozen Specification

All experiments share one locked pure-NumPy inference contract (`mnist_policy.py`):

* **Topology:** `Input (784) -> Hidden 1 (32, tanh) -> Hidden 2 (32, tanh) -> Output (10 logits)`
* **Parameter Budget (`26,506` total `float32`):**
  * `W1`: `(784, 32)` | `b1`: `(32,)`
  * `W2`: `(32, 32)` | `b2`: `(32,)`
  * `W3`: `(32, 10)` | `b3`: `(10,)`
* **Input Encoding:** Row-major flattening (`index = y * 28 + x`, `x = 0..27` left-to-right, `y = 0..27` top-to-bottom), scaled by `pixel / 255.0` to `[0.0, 1.0]`, with centered coordinates `xc = x - 13.5`, `yc = y - 13.5` and bias calibration anchored around the `> 0.3` effective ink core.
* **Output Mapping:** `argmax(logits)` for predicted digit `0-9`; numerically stable `softmax(logits)` for confidence scores and Top-3 ranking.

---

## Stage 1: Zero-Training Weight-Space Programming (`mnist_policy.py`)

Instead of initializing randomly and running backpropagation, `build_weights()` compiles a human-readable digit-recognition program directly into the three weight matrices:

### 1. Hidden Layer 1 (`784 -> 32`): Linear Geometric Stroke & Global Detectors
Weights are kept small (`[-0.12, +0.12]`) so pre-activations remain in the smooth linear regime of `tanh`, responding proportionally to stroke ink:
* **Horizontal & Vertical Bars (`H1_0..6`):** Top, middle, and bottom horizontal bars plus four quadrant vertical segments (`lu_vert`, `ru_vert`, `ll_vert`, `rl_vert`).
* **Diagonals & Arches (`H1_7..10`):** Main diagonal (`TL -> BR`), anti-diagonal (`TR -> BL`), top curve, and bottom curve with inner-cavity inhibition.
* **Loops & Enclosures (`H1_11..14`):** Upper closed loop (`top_loop`), lower closed loop (`bot_loop`), full-digit hollow oval (`zero_hole` with `-0.10` central core penalty), and left-vs-right wall contrast (`lr_cavity`).
* **Junctions & Digit Motifs (`H1_15..23`):** Center vertical spine (`1`), open-left detector (`2, 3`), middle-right T-junction, center cross/pinch (`8` vs `0`), and composite templates for `1`, `7`, `4`, `2`, and `5`.
* **Global Mass & Symmetry (`H1_24..31`):** Total ink, top-vs-bottom balance, left-vs-right balance, center-of-mass `(x, y)`, narrow-core concentration, diagonal quadrant balance, and perimeter-vs-core ratio.

### 2. Hidden Layer 2 (`32 -> 32`): High-Gain Digit Combiners & Pairwise Disambiguators
* **`H2_0..9` (Primary Digit Combiners, `c_gain = 12.0`):** Weighted sum of required (`+`) and forbidden (`-`) `H1` strokes with a dead-zone bias so a digit fires near `+1.0` when its strokes match and `-1.0` otherwise.
* **`H2_10..19` (Secondary Handwriting Variants, `c_gain = 12.0`):** Alternate stroke combinations for slanted, open, or bottom-heavy handwriting styles.
* **`H2_20..31` (Confusable-Pair Disambiguators, `p_gain = 14.0`):** Dedicated contrast gates for `7 vs 1`, `3 vs 5`, `8 vs 3`, `8 vs 5`, `9 vs 4`, `0 vs 8`, `6 vs 0`, `9 vs 0`, `8 vs 6`, `8 vs 9`, `2 vs 3`, and `6 vs 5`.

### 3. Output Layer (`32 -> 10`): Logit Readout (`b3 = 0.0`)
Each digit receives `+20.0` from its primary combiner, `+10.0` from its secondary variant, `-2.0` from every rival primary combiner, and `ñ8.0` from its pairwise disambiguators.

### Stage 1 Benchmark Results (`N = 1,000`, `seed = 0`)
* **Top-1 Accuracy:** `26.80%` (`268 / 1000`) - **Top-3 Accuracy:** `62.70%` (`627 / 1000`)
* **Strongest Digits:** Digit `8` (`69.57%`), Digit `0` (`59.38%`), Digit `1` (`57.63%`)
* **Weakest Digits:** Digit `7` (`0.00%`), Digit `9` (`8.82%`), Digit `2` (`8.89%`)
* **Verified Weight Artifact (`mnist_weights.npz`):** `104.94 KB`, `9,516 / 26,506` nonzero (`35.9%`), `0` NaNs/Infs, SHA256 `755e7a1e3c4c708ddfc0f2f93c777fff417567c320fa8fd92565bbcf767dfb68`.

---

## Stage 2: Warm-Start Pure-NumPy Fine-Tuning (`fine_tune.py`)

Stage 2 keeps the exact same `784 -> 32 -> 32 -> 10` architecture and pure-NumPy engine, using the Stage 1 hand-authored weights as a **structured warm-start** instead of random initialization:

1. **Gain Softening Before Step 1 (`--h2-scale 0.15`, `--w3-scale 0.10`):**
   Stage 1's high-gain `W2` (`c_gain = 12-14`) saturates `tanh(z2)` to `ñ1.0`, where the derivative $1 - \tanh^2(z_2) \approx 0$ blocks gradients from reaching `W1` and `W2`. Scaling `W2/b2` and `W3/b3` down preserves the exact geometric direction of every hand-authored circuit while restoring smooth, non-vanishing gradients across all layers.
2. **Pure-NumPy Mini-Batch Adam (`--epochs 5 --batch-size 128 --lr 0.005`):**
   Computes exact analytical cross-entropy gradients (`dlogits -> dW3/db3 -> dz2 -> dW2/db2 -> dz1 -> dW1/db1`) with gradient clipping (`[-5.0, +5.0]`) and zero deep-learning framework optimizers.
3. **Structure-Preserving `W1` Adaptation (`--w1-lr-mult 0.5`, `--l2-anchor-w1 1e-4`):**
   Updates `W1/b1` at half the learning rate of `W2/W3` with a gentle L2 anchor toward the hand-authored stroke masks, allowing the receptive fields to adapt to handwritten slant and thickness while logging a full **Weight Drift Table** (`Base L2`, `New L2`, and `CosSim` per tensor).
4. **Non-Destructive Export:** Saves to `mnist_weights_finetuned.npz` so `mnist_weights.npz` remains intact for side-by-side A/B evaluation.

---

## Architectural Ablations & Lessons Learned

* **Why Unbalanced Pairwise Bonuses Turned `Digit 8` Into a Black Hole:** In Stage 1's `W3`, `Digit 8` was wired to **5** pairwise disambiguators (`ñ40.0` total swing), whereas `Digit 7`, `Digit 4`, and `Digit 2` each had only **1** (`ñ8.0`). Because `H2_20..31` saturate to `ñ1.0`, `Digit 8` received large free logit bonuses even when its own primary combiner was `-1.0`, absorbing `452 / 1000` predictions.
* **Why `Digit 7` Scored `0.00%` Even When `H1` & `H2` Detected It:** Running `--debug-sample --index 0` (True `7`, Pred `3`) revealed that `motif_7` fired at **`+0.99`** and `H2[7]` fired at **`+1.00`**. The network *saw* the `7`, but premature `tanh` saturation flattened confidence across `H2[3, 4, 7, 9] = +1.00`, letting `Digit 3`'s extra pairwise bonuses (`+55.49` vs. `+21.83`) steal the argmax.
* **Why Gain Softening Is Mandatory for Warm-Start Fine-Tuning:** Attempting to fine-tune raw saturated weight-space networks directly stalls early epochs because $1 - \tanh^2(z) \approx 0$ kills backpropagated signal. Softening `W2/b2` (`0.15x`) and `W3/b3` (`0.10x`) at epoch 0 keeps the hand-authored decision geometry intact while unlocking immediate convergence across all three layers.

---

## Repository Structure

```text
ÃÄÄ mnist_policy.py                # Pure-NumPy 784 -> 32 -> 32 -> 10 network & hand-authored build_weights()
ÃÄÄ generate_weights.py            # Compiles, verifies (shapes/NaN/Inf/smoke-test/SHA256), saves mnist_weights.npz
ÃÄÄ mnist_weights.npz              # Stage 1 pre-generated zero-training float32 weights (26,506 params)
ÃÄÄ fine_tune.py                   # Stage 2 warm-start pure-NumPy Adam fine-tuning script
ÃÄÄ mnist_weights_finetuned.npz    # Stage 2 fine-tuned float32 weights (generated by fine_tune.py)
ÃÄÄ evaluate.py                    # 1,000-sample benchmark, single-sample debugger, and animated GIF renderer
ÃÄÄ eval_results.json              # Saved evaluation metrics (Top-1, Top-3, per-digit accuracy, confusion matrix)
ÃÄÄ eval_log.txt                   # Full text evaluation log and failure dump
ÃÄÄ mnist_prediction.gif           # Stage 1 (Zero-Training) 20-sample random MNIST prediction GIF
ÃÄÄ mnist_prediction_finetuned.gif # Stage 2 (Warm-Start Fine-Tuned) 20-sample random MNIST prediction GIF
ÀÄÄ requirements.txt               # Python dependencies (numpy, pillow, torchvision)
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# If torchvision hits an optree/C++ extension error on Windows, either run:
#   pip install --force-reinstall --no-cache-dir optree
# or install scikit-learn as a fallback MNIST loader:
#   pip install scikit-learn
```

### 2. Stage 1 - Generate, Verify & Benchmark Zero-Training Weights
```bash
# Compile & verify mnist_weights.npz (shapes, float32, 0 NaN/Inf, SHA256)
python generate_weights.py

# Run 1,000-sample MNIST test benchmark -> saves eval_results.json & eval_log.txt
python evaluate.py --samples 1000 --seed 0 --show-failures

# Inspect single-sample H1/H2 activations (e.g., test index 0) + optional PNG
python evaluate.py --debug-sample --index 0 --save-png sample_0.png

# Render 20-sample animated GIF for Stage 1
python evaluate.py --render-gif --save-gif mnist_prediction.gif --num-gif-samples 20 --seed 42
```

### 3. Stage 2 - Warm-Start Pure-NumPy Fine-Tuning & Evaluation
```bash
# Warm-start fine-tune from mnist_weights.npz (5 epochs, pure NumPy) -> saves mnist_weights_finetuned.npz
python fine_tune.py --epochs 5 --lr 0.005

# Evaluate fine-tuned weights on the exact same 1,000-sample test split (seed=0)
python evaluate.py --weights mnist_weights_finetuned.npz --samples 1000 --seed 0 --show-failures

# Compare sample 0 activations after fine-tuning
python evaluate.py --weights mnist_weights_finetuned.npz --debug-sample --index 0

# Render 20-sample animated GIF for Stage 2
python evaluate.py --weights mnist_weights_finetuned.npz --render-gif --save-gif mnist_prediction_finetuned.gif --num-gif-samples 20 --seed 42
```

```
