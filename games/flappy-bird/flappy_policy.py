# flappy_policy.py
"""
Zero-training, hand-authored Weight-Space Neural Network (5 -> 8 -> 2 sparse MLP)
for Flappy Bird.

Architecture:
  Input  (5): [y_bird, v_bird, dx_pipe, y_top, y_bot]  (normalized)
  Hidden (8): tanh activations with interpretable physical control circuits
  Output (2): [NO_FLAP, FLAP] logits with sharp stationary margins

Total Parameters: 5*8 + 8 + 8*2 + 2 = 66 float32 parameters.
"""
import numpy as np


INPUT_LABELS = ["Bird Y", "Bird Vel", "Pipe Dist", "Top Pipe", "Bot Pipe"]
HIDDEN_LABELS = [
    "Drop Trigger",
    "Ceiling Guard",
    "Ground Reflex",
    "Dive Rescue",
    "Upward Brake",
    "Sky Guard",
    "Spare 6",
    "Spare 7",
]
OUTPUT_LABELS = ["NO_FLAP", "FLAP"]


DEFAULT_WEIGHT_PARAMS = {
    "bot_margin": 0.045,       # Target flight line: 18px above bottom lip (gap-independent)
    "vel_lead": 0.018,         # Velocity lookahead in normalized Y per normalized V
    "drop_gain": 80.0,         # Steepness of Unit 0 (Target_Drop_Trigger)
    "ceil_margin": 0.165,      # 66px headroom below top pipe lip (56px flap apex + 11px radius)
    "ceil_gain": 80.0,         # Steepness of Unit 1 (Ceiling_Safety_Guard)
    "ground_thresh": 0.92,     # Emergency ground floor reflex threshold
    "ground_gain": 85.0,       # Steepness of Unit 2 (Ground_Reflex)
    "dive_margin": 0.010,      # Trigger when within 4px of bottom lip (rapid climb chaining)
    "dive_gain": 75.0,         # Steepness of Unit 3 (Dive_Rescue)
    "up_brake_v": -0.30,       # Inhibit double-flap while rising faster than -3.0 px/frame
    "up_brake_gain": 60.0,     # Steepness of Unit 4 (Upward_Brake)
    "sky_thresh": 0.16,        # Screen-top safety margin (64px below sky roof)
    "sky_gain": 60.0,          # Steepness of Unit 5 (Sky_Guard)
    "w2_scale": 12.0,          # Output logit margin scale
}


def extract_features(obs: dict) -> np.ndarray:
    """
    Discard all visual/cosmetic detail and map raw simulator state to a
    clean, lossless 5-element float32 vector:
      x[0]: y_bird  in [0, 1]  (0 = ceiling, 1 = ground)
      x[1]: v_bird  in [-1, 1] (negative = rising, positive = falling)
      x[2]: dx_pipe in [0, 1]  (normalized horizontal distance to next pipe's right edge)
      x[3]: y_top   in [0, 1]  (upper pipe lip)
      x[4]: y_bot   in [0, 1]  (lower pipe lip)
    """
    h = float(obs["ground_y"])
    w = float(obs["width"])
    vmax = float(obs["max_vel"])

    x0 = float(np.clip(obs["bird_y"] / h, 0.0, 1.0))
    x1 = float(np.clip(obs["bird_v"] / vmax, -1.0, 1.0))
    x2 = float(np.clip(obs["dx_pipe"] / w, 0.0, 1.0))
    x3 = float(np.clip(obs["pipe_top_y"] / h, 0.0, 1.0))
    x4 = float(np.clip(obs["pipe_bot_y"] / h, 0.0, 1.0))
    return np.array([x0, x1, x2, x3, x4], dtype=np.float32)


def build_weights(params: dict = None) -> dict:
    """
    Construct hand-authored 5 -> 8 -> 2 MLP weights analytically from Flappy Bird physics.
    """
    cfg = dict(DEFAULT_WEIGHT_PARAMS)
    if params is not None:
        cfg.update(params)

    bot_margin = float(cfg["bot_margin"])
    vel_lead = float(cfg["vel_lead"])
    drop_gain = float(cfg["drop_gain"])
    ceil_margin = float(cfg["ceil_margin"])
    ceil_gain = float(cfg["ceil_gain"])
    ground_thresh = float(cfg["ground_thresh"])
    ground_gain = float(cfg["ground_gain"])
    dive_margin = float(cfg["dive_margin"])
    dive_gain = float(cfg["dive_gain"])
    up_brake_v = float(cfg["up_brake_v"])
    up_brake_gain = float(cfg["up_brake_gain"])
    sky_thresh = float(cfg["sky_thresh"])
    sky_gain = float(cfg["sky_gain"])
    w2_scale = float(cfg["w2_scale"])

    W1 = np.zeros((5, 8), dtype=np.float32)
    b1 = np.zeros((8,), dtype=np.float32)
    W2 = np.zeros((8, 2), dtype=np.float32)
    b2 = np.zeros((2,), dtype=np.float32)

    # Unit 0: Target_Drop_Trigger
    # Fires (+1) when velocity-adjusted bird Y drops below (y_bot - bot_margin):
    W1[0, 0] = drop_gain
    W1[1, 0] = drop_gain * vel_lead
    W1[4, 0] = -drop_gain
    b1[0] = drop_gain * bot_margin

    # Unit 1: Ceiling_Safety_Guard
    # Fires (+1) when bird is within ceil_margin below top pipe lip:
    W1[0, 1] = -ceil_gain
    W1[3, 1] = ceil_gain
    b1[1] = ceil_gain * ceil_margin

    # Unit 2: Ground_Reflex
    # Fires (+1) when bird approaches ground floor (y_bird > ground_thresh):
    W1[0, 2] = ground_gain
    b1[2] = -ground_gain * ground_thresh

    # Unit 3: Emergency_Dive_Recovery
    # Fires (+1) when bird drops near/below bottom pipe lip (enables rapid climb chaining):
    W1[0, 3] = dive_gain
    W1[4, 3] = -dive_gain
    b1[3] = dive_gain * dive_margin

    # Unit 4: Upward_Momentum_Brake
    # Fires (+1) when bird is still rising briskly (v_bird < up_brake_v), preventing double-flaps:
    W1[1, 4] = -up_brake_gain
    b1[4] = up_brake_gain * up_brake_v

    # Unit 5: Sky_Guard
    # Fires (+1) when bird approaches top of screen (y_bird < sky_thresh):
    W1[0, 5] = -sky_gain
    b1[5] = sky_gain * sky_thresh

    # Units 6 & 7: Zeroed spares for maximum sparsity and interpretability

    # Output Layer W2 (8 x 2), b2 (2) -> [NO_FLAP, FLAP]
    # Priority hierarchy via (h_i + 1)/2 in [0, 1]:
    #   +1.0 Drop Trigger, -2.2 Ceiling Guard, +3.0 Ground Reflex,
    #   +1.4 Dive Rescue, -1.1 Upward Brake, -1.5 Sky Guard, threshold -0.5
    coeffs = np.array([1.0, -2.2, 3.0, 1.4, -1.1, -1.5, 0.0, 0.0], dtype=np.float32)
    w_flap = (coeffs * 0.5) * w2_scale
    b_flap = (float(np.sum(coeffs)) * 0.5 - 0.5) * w2_scale

    W2[:, 0] = -w_flap * 0.5
    W2[:, 1] = w_flap * 0.5
    b2[0] = -b_flap * 0.5
    b2[1] = b_flap * 0.5

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def forward_with_activations(x: np.ndarray, weights: dict):
    x = np.asarray(x, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    logits = np.dot(h1, weights["W2"]) + weights["b2"]
    return logits, h1


def forward(x: np.ndarray, weights: dict) -> np.ndarray:
    logits, _ = forward_with_activations(x, weights)
    return logits


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def act(
    x: np.ndarray,
    weights: dict,
    deterministic: bool = True,
    rng: np.random.Generator = None,
) -> int:
    logits = forward(x, weights)
    if deterministic:
        return int(np.argmax(logits))
    probs = softmax(logits)
    if rng is None:
        return int(np.random.choice(len(probs), p=probs))
    return int(rng.choice(len(probs), p=probs))
