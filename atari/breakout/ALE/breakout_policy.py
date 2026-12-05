# breakout_policy.py
import json
import os
import numpy as np


DEFAULT_WEIGHT_PARAMS = {
    "pos_scale": 0.2,
    "gate_w": 500.0,
    "c_gain": 375.0,
    "y_catch_row": 11.25,
    "dead_zone_far": 12.3,
    "dead_zone_near_shrunk": 10.3,
    "dead_zone_near_wide": 11.3,
    "dead_zone_up": 12.3,
    "sprint_thresh": 22.0,
    "w3_scale": 35.0,
    "noop_logit": 6.0,
    "noop_margin": 10.0,
}


def cell_index(c: int, y: int, x: int) -> int:
    """Map (channel, row, col) to flat index under Channel-Major (C, H, W) order."""
    return c * 256 + y * 16 + x


def _max_pool_16x16(mask: np.ndarray) -> np.ndarray:
    """Downsample a boolean/float mask of shape (H, W) into a (16, 16) binary float32 grid."""
    h, w = mask.shape
    grid = np.zeros((16, 16), dtype=np.float32)
    ys = np.linspace(0, h, 17, dtype=int)
    xs = np.linspace(0, w, 17, dtype=int)
    for r in range(16):
        for c in range(16):
            sub = mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if np.any(sub):
                grid[r, c] = 1.0
    return grid


def _splat_point_16x16(fx: float, fy: float) -> np.ndarray:
    """Bilinearly splat a single continuous (fx, fy) in [0, 15] onto a (16, 16) unit-mass grid."""
    grid = np.zeros((16, 16), dtype=np.float32)
    fx = float(np.clip(fx, 0.0, 15.0))
    fy = float(np.clip(fy, 0.0, 15.0))
    y0 = int(np.floor(fy))
    x0 = int(np.floor(fx))
    y1 = min(15, y0 + 1)
    x1 = min(15, x0 + 1)
    wy = fy - y0
    wx = fx - x0
    grid[y0, x0] += (1.0 - wy) * (1.0 - wx)
    grid[y0, x1] += (1.0 - wy) * wx
    grid[y1, x0] += wy * (1.0 - wx)
    grid[y1, x1] += wy * wx
    return grid


def _bilinear_centroid_16x16(mask: np.ndarray, default_y: float = None):
    """
    Encode an object's exact sub-pixel centroid into a (16, 16) grid via bilinear splatting.
    Preserves unit mass (sum == 1.0) for boolean presence gates while giving
    zero-quantization-error continuous (x, y) coordinates to linear W1 ramps.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((16, 16), dtype=np.float32), None, None

    h, w = mask.shape
    mean_y = float(np.mean(ys))
    mean_x = float(np.mean(xs))

    fy = float(np.clip(mean_y * 15.0 / max(1, h - 1), 0.0, 15.0))
    fx = float(np.clip(mean_x * 15.0 / max(1, w - 1), 0.0, 15.0))
    if default_y is not None:
        fy = float(np.clip(default_y, 0.0, 15.0))

    return _splat_point_16x16(fx, fy), fx, fy


def _reflect_x(raw_x: float) -> float:
    """Triangle-wave reflection on [0.0, 15.0] (period = 30.0)."""
    m = raw_x % 30.0
    return float(m if m <= 15.0 else 30.0 - m)


def _project_reflected_landing_x(
    bx_f: float,
    by_f: float,
    vx: float,
    vy: float,
    paddle_row: float = 14.5,
    max_slope: float = 3.0,
) -> float:
    """
    Project the ball's exact wall-reflected landing X at the paddle impact row.
    Uses a triangle-wave reflection across playfield walls [0.0, 15.0].
    """
    if vy <= 0.15 or by_f >= paddle_row or abs(vx) > 6.0:
        return bx_f

    slope = vx / vy
    if abs(slope) > max_slope:
        slope = float(np.clip(slope, -max_slope, max_slope))

    raw_x = bx_f + slope * (paddle_row - by_f)
    return _reflect_x(raw_x)


def _fit_ols_reflected_landing_x(
    pts: list,
    paddle_row: float = 14.5,
    max_slope: float = 3.0,
) -> float:
    """
    Closed-form Ordinary Least Squares (OLS) linear fit x(y) = mean_x + slope * (y - mean_y)
    across all clean descending points in the current bounce-free segment.
    Eliminates endpoint quantization noise compared to a 2-point secant.
    """
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    my = float(np.mean(ys))
    mx = float(np.mean(xs))
    dy = ys - my
    denom = float(np.dot(dy, dy))
    if denom < 1e-4:
        return float(xs[-1])

    slope = float(np.dot(dy, xs - mx) / denom)
    if abs(slope) > max_slope:
        slope = float(np.clip(slope, -max_slope, max_slope))

    raw_x = mx + slope * (paddle_row - my)
    return _reflect_x(raw_x)


def preprocess_obs(rgb_obs: np.ndarray, prev_state: dict = None):
    """
    Convert raw ALE RGB observation (210, 160, 3) into flattened (1024,) float32 vector.
    v27a (v26a Defensive Physics + Sharpened W3/W2 Weight Space + Subspace Tuner):
      - Preserves v26a's proven defensive core: 8-point closed-form OLS descent fit,
        wall-contact reflection hold, 0.55/0.45 upward shadow, 0.35 * pad_vx directional
        sticky braking, high-altitude bounce dampening, and CH0 row-encoded paddle width
        (row 15 = 16-px wide, row 14 = 8-px shrunk).
    """
    obs = np.asarray(rgb_obs, dtype=np.uint8)
    playfield = obs[32:196, 8:152, :]  # shape (164, 144, 3)

    r = playfield[:, :, 0]
    g = playfield[:, :, 1]
    b = playfield[:, :, 2]

    is_red_ball_paddle = (r > 185) & (g < 85) & (b < 85)
    is_colored = ((r > 50) | (g > 50) | (b > 50)) & ~((r == g) & (g == b))

    paddle_region = np.zeros_like(is_red_ball_paddle)
    paddle_region[156:162, :] = is_red_ball_paddle[156:162, :]

    brick_region = np.zeros_like(is_colored)
    brick_region[24:90, :] = is_colored[24:90, :]

    # Isolate 2x4 ball across full playfield (0..156) while filtering out 8-pixel-wide red bricks
    ball_candidates = is_red_ball_paddle[0:156, :].copy()
    w = ball_candidates.shape[1]
    run5 = (
        ball_candidates[:, 0:w - 4]
        & ball_candidates[:, 1:w - 3]
        & ball_candidates[:, 2:w - 2]
        & ball_candidates[:, 3:w - 1]
        & ball_candidates[:, 4:w]
    )
    wide_red = np.zeros_like(ball_candidates)
    for shift in range(5):
        wide_red[:, shift:w - 4 + shift] |= run5

    ball_region = np.zeros_like(is_red_ball_paddle)
    ball_region[0:156, :] = ball_candidates & (~wide_red)

    # Detect paddle pixel width (16 px wide -> row 15.0; 8 px shrunk -> row 14.0)
    _, pad_xs = np.nonzero(paddle_region)
    if len(pad_xs) > 0:
        pad_width_px = int(pad_xs.max() - pad_xs.min() + 1)
        is_wide_paddle = (pad_width_px >= 12)
    else:
        pad_width_px = 16
        is_wide_paddle = True
    pad_row_y = 15.0 if is_wide_paddle else 14.0

    ch0_paddle, px_f, _ = _bilinear_centroid_16x16(paddle_region, default_y=pad_row_y)
    ch1_bricks = _max_pool_16x16(brick_region)
    raw_ball_grid, bx_f, by_f = _bilinear_centroid_16x16(ball_region)

    if prev_state is None or "ball_grid" not in prev_state:
        ch3_trail = np.zeros((16, 16), dtype=np.float32)
        pbx_f, pby_f = None, None
        p2bx_f, p2by_f = None, None
        prev_px_f = None
        last_target_x = None
        last_vx = None
        descent_pts = []
    else:
        ch3_trail = prev_state["ball_grid"].astype(np.float32).copy()
        pbx_f = prev_state.get("ball_x_f", None)
        pby_f = prev_state.get("ball_y_f", None)
        p2bx_f = prev_state.get("prev_ball_x_f", None)
        p2by_f = prev_state.get("prev_ball_y_f", None)
        prev_px_f = prev_state.get("paddle_x_f", None)
        last_target_x = prev_state.get("last_target_x", None)
        last_vx = prev_state.get("last_vx", None)
        descent_pts = list(prev_state.get("descent_pts", []))

    missed_count = 0 if prev_state is None else int(prev_state.get("missed_count", 0))
    held_flicker = False
    if np.sum(raw_ball_grid) < 0.5:
        missed_count += 1
        prev_y = prev_state.get("ball_y_f", 15.0) if prev_state is not None else 15.0
        max_hold = 2 if (prev_y is not None and prev_y < 7.0) else 1
        if (
            missed_count <= max_hold
            and prev_state is not None
            and np.sum(prev_state.get("ball_grid", 0)) > 0.5
        ):
            held_flicker = True
            raw_ball_grid = prev_state["ball_grid"].astype(np.float32).copy()
            ch3_trail = prev_state.get("prev_ball_grid", raw_ball_grid).astype(np.float32).copy()
            bx_f = prev_state.get("ball_x_f", None)
            by_f = prev_state.get("ball_y_f", None)
            pbx_f = prev_state.get("prev_ball_x_f", None)
            pby_f = prev_state.get("prev_ball_y_f", None)
            p2bx_f = prev_state.get("prev2_ball_x_f", None)
            p2by_f = prev_state.get("prev2_ball_y_f", None)
        else:
            last_target_x = None
            last_vx = None
            descent_pts = []
    else:
        missed_count = 0

    if bx_f is not None and by_f is not None and pbx_f is not None and pby_f is not None:
        vx1 = bx_f - pbx_f
        vy1 = by_f - pby_f

        moving_up = (vy1 < -0.05)
        vx_flipped = (last_vx is not None and abs(vx1) > 0.05 and (vx1 * last_vx < -0.02))
        near_side_wall = (bx_f < 1.2 or bx_f > 13.8)

        if moving_up:
            target_x_f = 0.55 * bx_f + 0.45 * 7.5
            new_last_target_x = None
            new_descent_pts = []
        elif by_f >= 14.5:
            target_x_f = bx_f
            new_last_target_x = None
            new_descent_pts = []
        elif near_side_wall and (last_target_x is not None):
            target_x_f = last_target_x
            new_last_target_x = last_target_x
            new_descent_pts = []
        elif vy1 > 0.15:
            first_after_bounce = (last_target_x is None)
            if held_flicker or vx_flipped:
                new_descent_pts = []
            elif first_after_bounce:
                new_descent_pts = [(bx_f, by_f)]
            else:
                new_descent_pts = list(descent_pts)
                if len(new_descent_pts) == 0:
                    new_descent_pts.append((pbx_f, pby_f))
                if len(new_descent_pts) >= 2:
                    win_vx = new_descent_pts[-1][0] - new_descent_pts[0][0]
                    if abs(vx1) > 0.05 and abs(win_vx) > 0.05 and (vx1 * win_vx < -0.02):
                        new_descent_pts = [(pbx_f, pby_f)]
                new_descent_pts.append((bx_f, by_f))
                if len(new_descent_pts) > 8:
                    new_descent_pts = new_descent_pts[-8:]

            use_window = (
                (not held_flicker)
                and (not first_after_bounce)
                and len(new_descent_pts) >= 2
                and (by_f - new_descent_pts[0][1]) > 0.25
            )

            if use_window:
                if len(new_descent_pts) >= 3:
                    target_x_f = _fit_ols_reflected_landing_x(
                        new_descent_pts, paddle_row=14.5, max_slope=3.0
                    )
                else:
                    vx_use = bx_f - new_descent_pts[0][0]
                    vy_use = by_f - new_descent_pts[0][1]
                    target_x_f = _project_reflected_landing_x(
                        bx_f, by_f, vx_use, vy_use, paddle_row=14.5, max_slope=3.0
                    )
            else:
                if first_after_bounce and vy1 < 0.45:
                    slope_cap = 0.85
                elif first_after_bounce and by_f < 8.5:
                    slope_cap = 1.0
                elif first_after_bounce:
                    slope_cap = 1.5
                else:
                    slope_cap = 3.0
                target_x_f = _project_reflected_landing_x(
                    bx_f, by_f, vx1, vy1, paddle_row=14.5, max_slope=slope_cap
                )
            new_last_target_x = target_x_f
        else:
            if (last_target_x is not None) and (not vx_flipped):
                target_x_f = last_target_x
                new_last_target_x = last_target_x
                new_descent_pts = list(descent_pts)
            else:
                target_x_f = 0.55 * bx_f + 0.45 * 7.5
                new_last_target_x = None
                new_descent_pts = []

        if abs(vx1) > 0.05:
            new_last_vx = vx1
        elif moving_up:
            new_last_vx = None
        else:
            new_last_vx = last_vx

        ch2_ball = _splat_point_16x16(target_x_f, by_f)
    else:
        target_x_f = bx_f
        new_last_target_x = None
        new_last_vx = None
        new_descent_pts = []
        ch2_ball = raw_ball_grid

    if px_f is not None and prev_px_f is not None and target_x_f is not None:
        pad_vx = float(np.clip(px_f - prev_px_f, -3.0, 3.0))
        err_to_target = target_x_f - px_f
        if err_to_target * pad_vx > 0.0:
            brake_shift = 0.35 * pad_vx
            if abs(brake_shift) > abs(err_to_target):
                eff_px_f = float(np.clip(target_x_f, 0.0, 15.0))
            else:
                eff_px_f = float(np.clip(px_f + brake_shift, 0.0, 15.0))
        else:
            eff_px_f = px_f
        ch0_paddle = _splat_point_16x16(eff_px_f, pad_row_y)
    else:
        eff_px_f = px_f

    new_prev_state = {
        "ball_grid": raw_ball_grid.copy(),
        "prev_ball_grid": ch3_trail.copy(),
        "missed_count": missed_count,
        "ball_x_f": bx_f,
        "ball_y_f": by_f,
        "prev_ball_x_f": pbx_f,
        "prev_ball_y_f": pby_f,
        "prev2_ball_x_f": p2bx_f,
        "prev2_ball_y_f": p2by_f,
        "paddle_x_f": px_f,
        "eff_paddle_x_f": eff_px_f,
        "paddle_width_px": pad_width_px,
        "is_wide_paddle": is_wide_paddle,
        "last_target_x": new_last_target_x,
        "last_vx": new_last_vx,
        "descent_pts": new_descent_pts,
        "target_x_f": target_x_f,
        "ball_x": int(round(bx_f)) if bx_f is not None else None,
        "ball_y": int(round(by_f)) if by_f is not None else None,
        "prev_ball_x": int(round(pbx_f)) if pbx_f is not None else None,
        "prev_ball_y": int(round(pby_f)) if pby_f is not None else None,
        "paddle_x": int(round(px_f)) if px_f is not None else None,
    }

    tensor = np.stack([ch0_paddle, ch1_bricks, ch2_ball, ch3_trail], axis=0).astype(np.float32)
    obs_flat = tensor.reshape(1024)
    return obs_flat, new_prev_state


def build_weights(params: dict = None) -> dict:
    """
    Construct hand-authored MLP weights for ALE/Breakout-v5 (v27a).
    Architecture: 1024 -> 64 (tanh) -> 32 (tanh) -> 4 (logits) [67,812 params].

    Weight-Space Upgrades over v26a:
      1. Sharpened W3 Logit Margins (Eliminates 3.53% Stationary Softmax Twitch):
         - Increases W3 directional weights from 20.0 -> 35.0 and sets NOOP margin
           to +10.0 logits ([+6.0, -24.0, -4.0, -4.0] when parked dead-center).
         - Drops unprovoked stationary softmax twitching from 3.53%/step (30.2% per
           10-step wait) down to 0.009%/step (390x cleaner), and doubles boundary slope.
      2. 2-Stage Nonlinear W2 Outer-Sprint Units (H2[11, 12]):
         - Adds steeper outer-sprint units (2x c_gain = 750.0, active beyond sprint_thresh
           = 2.2 cells off-target) so cross-screen chases saturate immediately while inner
           dead-zone transitions stay smooth and controlled.
      3. Parameterized Subspace Interface (params=dict):
         - Exposes all structural weight scalars cleanly for gradient-free calibration
           via tune_weights.py.
    """
    cfg = dict(DEFAULT_WEIGHT_PARAMS)
    if params is not None:
        cfg.update(params)

    pos_scale = float(cfg["pos_scale"])
    gate_w = float(cfg["gate_w"])
    c_gain = float(cfg["c_gain"])
    y_catch_row = float(cfg["y_catch_row"])
    dead_zone_far = float(cfg["dead_zone_far"])
    dead_zone_near_shrunk = float(cfg["dead_zone_near_shrunk"])
    dead_zone_near_wide = float(cfg["dead_zone_near_wide"])
    dead_zone_up = float(cfg["dead_zone_up"])
    sprint_thresh = float(cfg["sprint_thresh"])
    w3_scale = float(cfg["w3_scale"])
    noop_logit = float(cfg["noop_logit"])
    noop_margin = float(cfg["noop_margin"])

    W1 = np.zeros((1024, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)

    W2 = np.zeros((64, 32), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)

    W3 = np.zeros((32, 4), dtype=np.float32)
    b3 = np.zeros((4,), dtype=np.float32)

    for y in range(16):
        y_norm = (y - 7.5) / 7.5
        for x in range(16):
            x_norm = (x - 7.5) / 7.5

            W1[cell_index(0, y, x), 0] = pos_scale * x_norm
            W1[cell_index(2, y, x), 1] = pos_scale * x_norm
            W1[cell_index(2, y, x), 2] = pos_scale * y_norm
            W1[cell_index(2, y, x), 3] = 10.0

            W1[cell_index(2, y, x), 5] = 200.0 * y_norm + 200.0
            W1[cell_index(3, y, x), 5] = -200.0 * y_norm + 200.0

            W1[cell_index(3, y, x), 8] = 10.0
            W1[cell_index(2, y, x), 9] = 200.0 * (y - y_catch_row)
            W1[cell_index(0, y, x), 10] = 200.0 * (1.25 - x)
            W1[cell_index(0, y, x), 11] = 200.0 * (x - 13.75)

            # Paddle-width regime detector (H1 Unit 15): row 15 = wide (+1), row 14 = shrunk (-1)
            if y == 15:
                W1[cell_index(0, y, x), 15] = 10.0
            elif y == 14:
                W1[cell_index(0, y, x), 15] = -10.0

    b1[3] = -5.0
    b1[5] = -395.0
    b1[8] = -5.0
    b1[9] = -5.0
    b1[10] = -5.0
    b1[11] = -5.0
    b1[15] = 0.0

    # Unit 0: Move_Right_Descending_Far
    W2[3, 0] = gate_w
    W2[5, 0] = gate_w
    W2[8, 0] = gate_w
    W2[9, 0] = -gate_w
    W2[11, 0] = -gate_w
    W2[1, 0] = c_gain
    W2[0, 0] = -c_gain
    b2[0] = -5.0 * gate_w - dead_zone_far

    # Unit 1: Move_Left_Descending_Far
    W2[3, 1] = gate_w
    W2[5, 1] = gate_w
    W2[8, 1] = gate_w
    W2[9, 1] = -gate_w
    W2[10, 1] = -gate_w
    W2[1, 1] = -c_gain
    W2[0, 1] = c_gain
    b2[1] = -5.0 * gate_w - dead_zone_far

    # Unit 2: Move_Right_NoTrail_Fallback
    W2[3, 2] = gate_w
    W2[8, 2] = -gate_w
    W2[11, 2] = -gate_w
    W2[1, 2] = c_gain
    W2[0, 2] = -c_gain
    b2[2] = -3.0 * gate_w - dead_zone_far

    # Unit 3: Move_Left_NoTrail_Fallback
    W2[3, 3] = gate_w
    W2[8, 3] = -gate_w
    W2[10, 3] = -gate_w
    W2[1, 3] = -c_gain
    W2[0, 3] = c_gain
    b2[3] = -3.0 * gate_w - dead_zone_far

    # Unit 4: Upward_Shadow_Right
    W2[3, 4] = gate_w
    W2[5, 4] = -gate_w
    W2[8, 4] = gate_w
    W2[11, 4] = -gate_w
    W2[1, 4] = c_gain
    W2[0, 4] = -c_gain
    b2[4] = -4.0 * gate_w - dead_zone_up

    # Unit 5: Upward_Shadow_Left
    W2[3, 5] = gate_w
    W2[5, 5] = -gate_w
    W2[8, 5] = gate_w
    W2[10, 5] = -gate_w
    W2[1, 5] = -c_gain
    W2[0, 5] = c_gain
    b2[5] = -4.0 * gate_w - dead_zone_up

    # Unit 6: Waiting_For_Launch detector (NOT has_ball)
    W2[3, 6] = -20.0
    b2[6] = 0.0

    # Unit 7: Move_Right_CatchZone_Shrunk (8-px paddle: H1[15] = -1)
    W2[3, 7] = gate_w
    W2[5, 7] = gate_w
    W2[8, 7] = gate_w
    W2[9, 7] = gate_w
    W2[11, 7] = -gate_w
    W2[15, 7] = -gate_w
    W2[1, 7] = c_gain
    W2[0, 7] = -c_gain
    b2[7] = -6.0 * gate_w - dead_zone_near_shrunk

    # Unit 8: Move_Left_CatchZone_Shrunk (8-px paddle: H1[15] = -1)
    W2[3, 8] = gate_w
    W2[5, 8] = gate_w
    W2[8, 8] = gate_w
    W2[9, 8] = gate_w
    W2[10, 8] = -gate_w
    W2[15, 8] = -gate_w
    W2[1, 8] = -c_gain
    W2[0, 8] = c_gain
    b2[8] = -6.0 * gate_w - dead_zone_near_shrunk

    # Unit 9: Move_Right_CatchZone_Wide (16-px paddle: H1[15] = +1)
    W2[3, 9] = gate_w
    W2[5, 9] = gate_w
    W2[8, 9] = gate_w
    W2[9, 9] = gate_w
    W2[11, 9] = -gate_w
    W2[15, 9] = gate_w
    W2[1, 9] = c_gain
    W2[0, 9] = -c_gain
    b2[9] = -6.0 * gate_w - dead_zone_near_wide

    # Unit 10: Move_Left_CatchZone_Wide (16-px paddle: H1[15] = +1)
    W2[3, 10] = gate_w
    W2[5, 10] = gate_w
    W2[8, 10] = gate_w
    W2[9, 10] = gate_w
    W2[10, 10] = -gate_w
    W2[15, 10] = gate_w
    W2[1, 10] = -c_gain
    W2[0, 10] = c_gain
    b2[10] = -6.0 * gate_w - dead_zone_near_wide

    # Unit 11: Outer_Sprint_Right (2x steep gain beyond sprint_thresh, ball visible & not at right wall)
    sprint_gain = 2.0 * c_gain
    W2[3, 11] = gate_w
    W2[11, 11] = -gate_w
    W2[1, 11] = sprint_gain
    W2[0, 11] = -sprint_gain
    b2[11] = -2.0 * gate_w - 2.0 * sprint_thresh

    # Unit 12: Outer_Sprint_Left (2x steep gain beyond sprint_thresh, ball visible & not at left wall)
    W2[3, 12] = gate_w
    W2[10, 12] = -gate_w
    W2[1, 12] = -sprint_gain
    W2[0, 12] = sprint_gain
    b2[12] = -2.0 * gate_w - 2.0 * sprint_thresh

    # Output Layer W3/b3 (6 H2 units per direction)
    # All 6 inactive (-1): -6 * w3_scale + b3_dir = noop_logit - noop_margin (-4.0 vs NOOP +6.0)
    # 1 active (+1):       +2 * w3_scale + (noop_logit - noop_margin) = +66.0 vs NOOP +6.0
    # 2 active (sprint):   +4 * w3_scale + (noop_logit - noop_margin) = +136.0 vs NOOP +6.0
    b3[0] = noop_logit
    W3[6, 1] = 40.0
    b3[1] = 16.0

    b3_dir = 6.0 * w3_scale + (noop_logit - noop_margin)

    for u in (0, 2, 4, 7, 9, 11):
        W3[u, 2] = w3_scale
    b3[2] = b3_dir

    for u in (1, 3, 5, 8, 10, 12):
        W3[u, 3] = w3_scale
    b3[3] = b3_dir

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }


def forward_with_activations(obs_flat: np.ndarray, weights: dict):
    x = np.asarray(obs_flat, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    h2 = np.tanh(np.dot(h1, weights["W2"]) + weights["b2"])
    logits = np.dot(h2, weights["W3"]) + weights["b3"]
    return logits, h1, h2


def forward(obs_flat: np.ndarray, weights: dict) -> np.ndarray:
    logits, _, _ = forward_with_activations(obs_flat, weights)
    return logits


def act(
    obs_flat: np.ndarray,
    weights: dict,
    deterministic: bool = False,
    rng: np.random.Generator = None,
) -> int:
    logits = forward(obs_flat, weights)
    if deterministic:
        return int(np.argmax(logits))
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits)
    if rng is None:
        return int(np.random.choice(len(probs), p=probs))
    return int(rng.choice(len(probs), p=probs))
