# breakout_policy.py
import numpy as np


def cell_index(c: int, y: int, x: int) -> int:
    """Map (channel, row, col) to flat index under Channel-Major (C, H, W) order."""
    return c * 100 + y * 10 + x


def build_weights() -> dict:
    """
    Construct hand-designed MLP weights for MinAtar Breakout.
    Architecture: 600 -> 32 (tanh) -> 32 (tanh) -> 6 (logits).
    """
    W1 = np.zeros((600, 32), dtype=np.float32)
    b1 = np.zeros((32,), dtype=np.float32)
    W2 = np.zeros((32, 32), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)
    W3 = np.zeros((32, 6), dtype=np.float32)
    b3 = np.zeros((6,), dtype=np.float32)

    # =========================================================================
    # HIDDEN LAYER 1: Spatial Coordinates, Velocity, & Wall-Bounce Detectors
    # =========================================================================
    for y in range(10):
        for x in range(10):
            x_centered = x - 4.5
            x_linear = 0.05 * x_centered

            # Unit 0: paddle_x (Channel 0)
            W1[cell_index(0, y, x), 0] = x_linear

            # Unit 1: ball_x (Channel 3)
            W1[cell_index(3, y, x), 1] = x_linear

            # Unit 2: has_ball boolean detector (Channel 3)
            W1[cell_index(3, y, x), 2] = 20.0

            # Unit 3: horizontal velocity vx = 0.05 * (x_ball - x_trail)
            # Uniform across y so row transitions (y-1 -> y) cancel cleanly
            W1[cell_index(3, y, x), 3] = x_linear
            W1[cell_index(4, y, x), 3] = -x_linear

            # Unit 4: Left-wall bounce / spawn detector (ball at x=0 AND trail at x=0)
            # In MinAtar Breakout, dx=0 at x=0 always means new velocity is +1 (Right)
            if x == 0:
                W1[cell_index(3, y, x), 4] = 20.0
                W1[cell_index(4, y, x), 4] = 20.0

            # Unit 5: Right-wall bounce / spawn detector (ball at x=9 AND trail at x=9)
            # In MinAtar Breakout, dx=0 at x=9 always means new velocity is -1 (Left)
            if x == 9:
                W1[cell_index(3, y, x), 5] = 20.0
                W1[cell_index(4, y, x), 5] = 20.0

    b1[2] = -10.0  # +1 when ball present, -1 when absent
    b1[4] = -30.0  # +1 only when BOTH ball and trail are at x=0, else -1
    b1[5] = -30.0  # +1 only when BOTH ball and trail are at x=9, else -1

    # =========================================================================
    # HIDDEN LAYER 2: High-Gain Target Comparators with Saturated Dead-Zone
    # =========================================================================
    # 1 grid cell = 0.05 * 200.0 = 10.0 pre-activation units.
    # Dead-zone = 5.0 (0.5 grid cells):
    #   - At 0 error: pre-activation = -5.0 -> tanh(-5.0) = -0.9999 (fully off)
    #   - At 1 cell error: pre-activation = +5.0 -> tanh(+5.0) = +0.9999 (fully on)
    c_gain = 200.0
    dead_zone = 5.0
    lead_cells = 1.0
    lead_gain = c_gain * lead_cells
    wall_v_weight = 5.0 * lead_cells  # +2 jump on H1_4/5 (-1 -> +1) adds +10.0 * lead_cells

    # Unit 0: Move Right when (ball_x + lead * vx) - paddle_x > 0.5 cells
    W2[2, 0] = 20.0
    W2[1, 0] = c_gain
    W2[3, 0] = lead_gain
    W2[4, 0] = wall_v_weight
    W2[5, 0] = -wall_v_weight
    W2[0, 0] = -c_gain
    b2[0] = -20.0 - dead_zone

    # Unit 1: Move Left when paddle_x - (ball_x + lead * vx) > 0.5 cells
    W2[2, 1] = 20.0
    W2[1, 1] = -c_gain
    W2[3, 1] = -lead_gain
    W2[4, 1] = -wall_v_weight
    W2[5, 1] = wall_v_weight
    W2[0, 1] = c_gain
    b2[1] = -20.0 - dead_zone

    # =========================================================================
    # OUTPUT LAYER: Action Logits (6 units)
    # =========================================================================
    # When aligned (H2_0 = -1, H2_1 = -1):
    #   No-op (0) = +5.0, Left (1) = 0.0, Right (3) = 0.0
    # When active (e.g. H2_0 = +1):
    #   Right (3) = +40.0, No-op (0) = +5.0, Left (1) = 0.0
    b3[0] = 5.0

    # Action 1: Left (reads H2_1)
    W3[1, 1] = 20.0
    b3[1] = 20.0

    # Action 3: Right (reads H2_0)
    W3[0, 3] = 20.0
    b3[3] = 20.0

    # Actions 2, 4, 5: Up, Down, Fire (suppressed)
    b3[2] = -20.0
    b3[4] = -20.0
    b3[5] = -20.0

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }


def forward_with_activations(obs_flat: np.ndarray, weights: dict):
    """Return (logits, h1, h2) for step-by-step inspection in debug mode."""
    x = np.asarray(obs_flat, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    h2 = np.tanh(np.dot(h1, weights["W2"]) + weights["b2"])
    logits = np.dot(h2, weights["W3"]) + weights["b3"]
    return logits, h1, h2


def forward(obs_flat: np.ndarray, weights: dict) -> np.ndarray:
    """Forward pass through 600 -> 32 (tanh) -> 32 (tanh) -> 6 MLP."""
    logits, _, _ = forward_with_activations(obs_flat, weights)
    return logits


def act(obs_flat: np.ndarray, weights: dict, deterministic: bool = False, rng: np.random.Generator = None) -> int:
    """Select action from MLP output logits."""
    logits = forward(obs_flat, weights)
    if deterministic:
        return int(np.argmax(logits))

    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits)

    if rng is None:
        return int(np.random.choice(len(probs), p=probs))
    return int(rng.choice(len(probs), p=probs))