# mnist_policy.py
"""
Zero-Training Weight-Space Neural Network for MNIST Digit Recognition.
Architecture: 784 -> 32 (tanh) -> 32 (tanh) -> 10 (logits)
Pure NumPy implementation — all weights analytically authored from digit geometry.
"""
import numpy as np


def cell_index(y: int, x: int) -> int:
    """Row-major flattening matching FROZEN SPEC: index = y * 28 + x."""
    return y * 28 + x


def preprocess_image(image_28x28: np.ndarray) -> np.ndarray:
    """Flatten (28, 28) grayscale image in row-major order and normalize to [0.0, 1.0]."""
    arr = np.asarray(image_28x28, dtype=np.float32)
    if arr.shape == (784,):
        flat = arr
    else:
        flat = arr.reshape(28, 28).reshape(784)
    if flat.max() > 1.0:
        flat = flat / 255.0
    return flat.astype(np.float32)


def _add_rect(W1: np.ndarray, unit: int, y0: int, y1: int, x0: int, x1: int, val: float) -> None:
    """Add constant weight `val` to inclusive rectangle [y0..y1, x0..x1] for H1 `unit`."""
    for y in range(max(0, y0), min(27, y1) + 1):
        for x in range(max(0, x0), min(27, x1) + 1):
            W1[cell_index(y, x), unit] += val


def build_weights() -> dict:
    """
    Construct hand-authored float32 weights for 784 -> 32 -> 32 -> 10 MLP.
    No random initialization, no training, no data fitting.
    """
    W1 = np.zeros((784, 32), dtype=np.float32)
    b1 = np.zeros((32,), dtype=np.float32)

    W2 = np.zeros((32, 32), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)

    W3 = np.zeros((32, 10), dtype=np.float32)
    b3 = np.zeros((10,), dtype=np.float32)

    # =========================================================================
    # HIDDEN LAYER 1 (32 units): Linear Geometric Stroke & Global Detectors
    # =========================================================================

    # H1_0..2: Horizontal bars (top, middle, bottom)
    _add_rect(W1, 0, 4, 9, 8, 19, 0.07)
    b1[0] = -0.90

    _add_rect(W1, 1, 11, 16, 9, 18, 0.08)
    b1[1] = -0.85

    _add_rect(W1, 2, 19, 24, 8, 19, 0.07)
    b1[2] = -0.90

    # H1_3..6: Vertical bars (left-upper, right-upper, left-lower, right-lower)
    _add_rect(W1, 3, 6, 14, 5, 11, 0.08)
    b1[3] = -0.70

    _add_rect(W1, 4, 6, 14, 16, 22, 0.08)
    b1[4] = -0.70

    _add_rect(W1, 5, 14, 22, 5, 11, 0.08)
    b1[5] = -0.70

    _add_rect(W1, 6, 14, 22, 16, 22, 0.08)
    b1[6] = -0.70

    # H1_7..8: Diagonals (TL->BR and TR->BL)
    for y in range(6, 23):
        yc = y - 13.5
        for x in range(4, 24):
            xc = x - 13.5
            idx = cell_index(y, x)
            if abs(xc - yc) <= 2.2:
                W1[idx, 7] += 0.06
            elif abs(xc + yc) <= 2.2:
                W1[idx, 7] -= 0.025

            if abs(xc + yc) <= 2.5:
                W1[idx, 8] += 0.065
            elif abs(xc + yc) >= 5.5:
                W1[idx, 8] -= 0.02
    b1[7] = -0.30
    b1[8] = -0.45

    # H1_9..10: Top arch and bottom arch (arc minus inner cavity)
    _add_rect(W1, 9, 4, 9, 9, 18, 0.07)
    _add_rect(W1, 9, 9, 13, 11, 16, -0.06)
    b1[9] = -0.40

    _add_rect(W1, 10, 19, 24, 9, 18, 0.07)
    _add_rect(W1, 10, 15, 19, 11, 16, -0.06)
    b1[10] = -0.40

    # H1_11: Top loop closed (upper ring minus interior hole)
    _add_rect(W1, 11, 5, 8, 9, 18, 0.04)
    _add_rect(W1, 11, 8, 13, 7, 10, 0.04)
    _add_rect(W1, 11, 8, 13, 17, 20, 0.04)
    _add_rect(W1, 11, 12, 15, 10, 17, 0.04)
    _add_rect(W1, 11, 9, 12, 11, 16, -0.12)
    b1[11] = -0.55

    # H1_12: Bottom loop closed (lower ring minus interior hole)
    _add_rect(W1, 12, 13, 15, 10, 17, 0.04)
    _add_rect(W1, 12, 15, 20, 7, 10, 0.04)
    _add_rect(W1, 12, 15, 20, 17, 20, 0.04)
    _add_rect(W1, 12, 20, 23, 9, 18, 0.04)
    _add_rect(W1, 12, 16, 19, 11, 16, -0.12)
    b1[12] = -0.55

    # H1_13: Full-digit hollow loop (0-detector: oval perimeter minus central core)
    for y in range(28):
        yc = y - 13.5
        for x in range(28):
            xc = x - 13.5
            r = np.hypot(xc, yc)
            idx = cell_index(y, x)
            if 5.5 <= r <= 9.5:
                W1[idx, 13] += 0.035
    _add_rect(W1, 13, 9, 18, 10, 17, -0.10)
    b1[13] = -0.45

    # H1_14: Right-vs-Left enclosure contrast (+ for 3/7/9, - for 5/6)
    _add_rect(W1, 14, 9, 18, 17, 21, 0.05)
    _add_rect(W1, 14, 9, 18, 6, 10, -0.05)
    b1[14] = 0.0

    # H1_15: Center vertical spine (1-detector core)
    _add_rect(W1, 15, 5, 22, 11, 16, 0.06)
    _add_rect(W1, 15, 5, 22, 4, 9, -0.08)
    _add_rect(W1, 15, 5, 22, 18, 23, -0.08)
    b1[15] = -0.35

    # H1_16: Open-left detector (strong in 2, 3)
    _add_rect(W1, 16, 5, 8, 9, 19, 0.03)
    _add_rect(W1, 16, 7, 20, 16, 21, 0.03)
    _add_rect(W1, 16, 19, 23, 9, 19, 0.03)
    _add_rect(W1, 16, 7, 14, 5, 10, -0.09)
    b1[16] = -0.10

    # H1_17: Middle-right T-junction
    _add_rect(W1, 17, 11, 16, 13, 19, 0.08)
    b1[17] = -0.75

    # H1_18: Center cross / pinch (8, 3, 4, 5, 6, 9 vs 0)
    _add_rect(W1, 18, 11, 16, 11, 16, 0.09)
    b1[18] = -0.75

    # H1_19: Digit-1 motif (narrow spine + small top-left serif, no wide wings)
    _add_rect(W1, 19, 5, 23, 12, 16, 0.06)
    _add_rect(W1, 19, 6, 10, 9, 11, 0.03)
    _add_rect(W1, 19, 11, 22, 4, 8, -0.09)
    _add_rect(W1, 19, 5, 22, 19, 23, -0.09)
    b1[19] = -0.30

    # H1_20: Digit-7 motif (top bar + sloped descending stem, no bottom base)
    _add_rect(W1, 20, 4, 8, 7, 20, 0.06)
    for y in range(9, 24):
        cx = int(round(19.0 - 0.5 * (y - 8)))
        for x in range(max(4, cx - 2), min(23, cx + 2) + 1):
            W1[cell_index(y, x), 20] += 0.07
    _add_rect(W1, 20, 20, 24, 15, 22, -0.08)
    _add_rect(W1, 20, 11, 20, 5, 9, -0.07)
    b1[20] = -0.75

    # H1_21: Digit-4 motif (left-upper + mid crossbar + right stem, open top roof)
    _add_rect(W1, 21, 6, 15, 6, 11, 0.06)
    _add_rect(W1, 21, 13, 17, 8, 20, 0.06)
    _add_rect(W1, 21, 6, 23, 14, 19, 0.05)
    _add_rect(W1, 21, 4, 7, 10, 16, -0.11)
    _add_rect(W1, 21, 19, 24, 6, 12, -0.09)
    b1[21] = -0.80

    # H1_22: Digit-2 motif (top arch + anti-diagonal + flat bottom bar)
    _add_rect(W1, 22, 5, 9, 9, 19, 0.05)
    for y in range(9, 20):
        cx = int(round(27.0 - y))
        for x in range(max(5, cx - 2), min(22, cx + 2) + 1):
            W1[cell_index(y, x), 22] += 0.06
    _add_rect(W1, 22, 20, 24, 7, 21, 0.07)
    _add_rect(W1, 22, 10, 15, 5, 9, -0.09)
    _add_rect(W1, 22, 14, 19, 18, 22, -0.08)
    b1[22] = -0.80

    # H1_23: Digit-5 motif (top bar + left-upper + mid + right-lower, open right-upper)
    _add_rect(W1, 23, 4, 8, 8, 20, 0.05)
    _add_rect(W1, 23, 7, 14, 6, 11, 0.07)
    _add_rect(W1, 23, 12, 15, 9, 18, 0.05)
    _add_rect(W1, 23, 14, 21, 15, 20, 0.06)
    _add_rect(W1, 23, 8, 12, 16, 22, -0.11)
    _add_rect(W1, 23, 15, 19, 5, 9, -0.08)
    b1[23] = -0.75

    # H1_24..31: Global features
    for y in range(28):
        yc = y - 13.5
        for x in range(28):
            xc = x - 13.5
            r = np.hypot(xc, yc)
            idx = cell_index(y, x)

            # H1_24: Total ink
            W1[idx, 24] = 0.012
            # H1_25: Top half vs bottom half
            W1[idx, 25] = 0.025 if y < 14 else -0.025
            # H1_26: Left half vs right half
            W1[idx, 26] = 0.025 if x < 14 else -0.025
            # H1_27: Center of mass X
            W1[idx, 27] = 0.005 * xc
            # H1_28: Center of mass Y
            W1[idx, 28] = 0.005 * yc
            # H1_29: Narrow center concentration vs wide flanks
            if abs(xc) <= 3.5:
                W1[idx, 29] = 0.03
            elif abs(xc) > 5.5:
                W1[idx, 29] = -0.03
            # H1_30: Diagonal quadrant balance (Q1/Q3 vs Q2/Q4)
            W1[idx, 30] = 0.025 if (xc * yc < 0.0) else -0.025
            # H1_31: Perimeter vs core ratio
            if 4.5 <= r <= 9.5:
                W1[idx, 31] = 0.02
            elif r < 4.0:
                W1[idx, 31] = -0.04

    b1[24] = -1.05
    b1[31] = -0.20

    # =========================================================================
    # HIDDEN LAYER 2 (32 units): High-Gain Saturated Digit-Evidence Combiners
    # =========================================================================
    c_gain = 12.0

    def wire_h2(unit: int, weights_dict: dict, bias_scaled: float) -> None:
        for h1_idx, coeff in weights_dict.items():
            W2[h1_idx, unit] = float(coeff * c_gain)
        b2[unit] = float(bias_scaled * c_gain)

    # --- H2_0..9: Primary Digit Evidence Combiners ---
    wire_h2(0, {0: 0.7, 2: 0.7, 3: 0.7, 4: 0.7, 5: 0.7, 6: 0.7, 13: 2.0, 31: 1.2, 1: -1.4, 18: -1.5}, -2.4)
    wire_h2(1, {15: 2.0, 19: 1.8, 29: 1.4, 0: -0.9, 2: -0.8, 3: -0.8, 4: -0.8, 24: -0.9}, -2.0)
    wire_h2(2, {0: 0.8, 2: 1.1, 4: 0.7, 5: 0.8, 8: 1.2, 22: 1.8, 3: -1.2, 6: -1.1, 13: -0.8}, -2.1)
    wire_h2(3, {0: 0.9, 1: 1.0, 2: 0.9, 4: 1.0, 6: 1.1, 14: 0.9, 16: 1.2, 3: -1.2, 5: -1.2, 13: -0.8}, -2.2)
    wire_h2(4, {1: 1.0, 3: 1.0, 4: 0.8, 6: 0.9, 17: 0.8, 21: 1.8, 0: -1.1, 2: -1.2, 5: -0.8, 11: -0.8}, -2.0)
    wire_h2(5, {0: 0.9, 1: 1.0, 2: 0.9, 3: 1.2, 6: 1.0, 23: 1.8, 4: -1.4, 5: -1.1, 13: -0.8}, -2.1)
    wire_h2(6, {1: 0.8, 2: 1.0, 3: 0.9, 5: 1.2, 6: 1.0, 10: 0.8, 12: 1.6, 25: -0.9, 4: -1.3, 11: -0.8}, -2.1)
    wire_h2(7, {0: 1.3, 4: 0.9, 8: 1.2, 20: 1.9, 25: 1.0, 1: -1.0, 2: -1.2, 3: -0.9, 5: -0.9, 12: -0.8}, -2.1)
    wire_h2(8, {0: 0.7, 1: 1.1, 2: 0.7, 3: 0.8, 4: 0.8, 5: 0.8, 6: 0.8, 11: 1.2, 12: 1.2, 18: 1.2, 13: -1.4}, -2.5)
    wire_h2(9, {0: 0.9, 1: 0.9, 3: 0.9, 4: 1.1, 6: 1.0, 9: 0.8, 11: 1.6, 25: 1.0, 5: -1.3, 12: -0.9}, -2.1)

    # --- H2_10..19: Secondary / Handwritten Variant Evidence Combiners ---
    wire_h2(10, {9: 1.0, 10: 1.0, 13: 1.8, 18: -1.4, 1: -1.2}, -1.4)
    wire_h2(11, {15: 1.5, 29: 1.5, 24: -1.2, 0: -1.0, 2: -1.0}, -1.4)
    wire_h2(12, {8: 1.4, 30: 1.2, 2: 1.2, 28: 0.8, 3: -1.1, 6: -1.0}, -1.4)
    wire_h2(13, {9: 0.9, 10: 0.9, 14: 1.3, 18: 0.9, 3: -1.0, 5: -1.0}, -1.3)
    wire_h2(14, {17: 1.4, 21: 1.5, 30: -0.8, 9: -1.0, 10: -1.0}, -1.3)
    wire_h2(15, {7: 0.9, 14: -1.1, 23: 1.5, 30: -1.0, 4: -1.2}, -1.3)
    wire_h2(16, {12: 1.5, 28: 1.2, 5: 1.1, 14: -0.9, 4: -1.2}, -1.3)
    wire_h2(17, {0: 1.4, 25: 1.3, 30: 1.1, 24: -0.8, 2: -1.3}, -1.4)
    wire_h2(18, {9: 0.9, 10: 0.9, 18: 1.4, 24: 1.0, 13: -1.3, 15: -1.0}, -1.5)
    wire_h2(19, {11: 1.5, 28: -1.2, 4: 1.1, 14: 0.9, 5: -1.2}, -1.3)

    # --- H2_20..31: Confusable-Pair Disambiguators (gain = 14.0) ---
    p_gain = 14.0

    def wire_pair(unit: int, weights_dict: dict, bias_val: float = 0.0) -> None:
        for h1_idx, coeff in weights_dict.items():
            W2[h1_idx, unit] = float(coeff * p_gain)
        b2[unit] = float(bias_val * p_gain)

    wire_pair(20, {0: 1.2, 8: 0.8, 20: 1.2, 15: -1.2, 19: -1.2, 29: -0.8})
    wire_pair(21, {4: 1.3, 14: 0.8, 16: 0.9, 3: -1.3, 23: -1.0})
    wire_pair(22, {3: 1.0, 5: 1.0, 11: 0.9, 12: 0.9, 16: -1.2, 14: -0.6})
    wire_pair(23, {4: 1.2, 5: 1.1, 11: 0.9, 12: 0.9, 23: -1.1})
    wire_pair(24, {0: 1.2, 9: 1.0, 11: 1.1, 21: -1.5})
    wire_pair(25, {13: 1.6, 31: 1.0, 1: -1.3, 18: -1.4})
    wire_pair(26, {1: 1.0, 12: 1.2, 18: 0.9, 28: 0.8, 13: -1.5, 4: -1.1})
    wire_pair(27, {1: 1.0, 11: 1.2, 18: 0.9, 25: 0.9, 13: -1.5, 5: -1.1})
    wire_pair(28, {4: 1.4, 11: 1.1, 25: 0.9, 28: -0.7})
    wire_pair(29, {5: 1.3, 2: 1.0, 12: 1.1, 25: -0.9})
    wire_pair(30, {5: 1.2, 8: 1.0, 22: 1.3, 6: -1.4, 1: -0.5})
    wire_pair(31, {5: 1.3, 12: 1.2, 28: 0.8, 0: -0.7, 23: -1.0})

    # =========================================================================
    # OUTPUT LAYER (10 logits): Symmetric Evidence & Rival Margins (b3 = 0.0)
    # =========================================================================
    for d in range(10):
        W3[d, d] = 20.0
        W3[10 + d, d] = 10.0
        for r in range(10):
            if r != d:
                W3[r, d] = -2.0

    pair_routing = [
        (20, 7, 1),
        (21, 3, 5),
        (22, 8, 3),
        (23, 8, 5),
        (24, 9, 4),
        (25, 0, 8),
        (26, 6, 0),
        (27, 9, 0),
        (28, 8, 6),
        (29, 8, 9),
        (30, 2, 3),
        (31, 6, 5),
    ]
    for h2_unit, pos_digit, neg_digit in pair_routing:
        W3[h2_unit, pos_digit] += 8.0
        W3[h2_unit, neg_digit] -= 8.0

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }


def forward_with_activations(x_flat: np.ndarray, weights: dict):
    """Run forward pass and return (logits, h1, h2) for a single (784,) or batch (N, 784)."""
    x = np.asarray(x_flat, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    h2 = np.tanh(np.dot(h1, weights["W2"]) + weights["b2"])
    logits = np.dot(h2, weights["W3"]) + weights["b3"]
    return logits, h1, h2


def forward(x_flat: np.ndarray, weights: dict) -> np.ndarray:
    """Return raw 10-class logits."""
    logits, _, _ = forward_with_activations(x_flat, weights)
    return logits


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def predict_proba(x_flat: np.ndarray, weights: dict) -> np.ndarray:
    """Return softmax class probabilities over digits 0..9."""
    return softmax(forward(x_flat, weights))


def predict(x_flat: np.ndarray, weights: dict):
    """Return argmax digit prediction (int for single input, ndarray for batch)."""
    logits = forward(x_flat, weights)
    if logits.ndim == 1:
        return int(np.argmax(logits))
    return np.argmax(logits, axis=-1)
