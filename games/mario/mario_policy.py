# mario_policy.py
"""
Zero-training, hand-authored Weight-Space Neural Network (12 -> 16 -> 4 sparse MLP)
for real NES Super Mario Bros. (gym-super-mario-bros) using direct NES RAM extraction.

Stage 4 (v4) — World 1-1 Level-Clear Focus:
  - Fixes enemy-shadowing bug: filters enemies by vertical threat band (|ey - my| <= 48)
    and strictly ahead (dx >= -2) BEFORE selecting the closest enemy, so an enemy on an
    upper brick platform or behind Mario can never blind Mario to a ground Goomba.
  - Safer Bonus_Block_Jump: only jumps for overhead ?/item blocks when NO enemy is within
    the full 8-tile scan horizon (enemy_dx >= 120px) and no pit/wall is within 3 tiles,
    eliminating mid-air landings onto incoming Goomba pairs (e.g. X=1962 in World 1-1).
  - Keeps high-score flagpole leap (2000-5000 bonus pts) and Fire Mario fireball pulse.
  - Slightly widens Enemy_Jump_Trigger (0.38 = 3.04 tiles = 48.6px) for reliable clearance
    over moving Goomba pairs at full sprint speed.

Architecture:
  Input  (12): [wall_dist, wall_hgt, pit_dist, pit_w, enemy_dx, enemy_y,
                grounded, rising, backstep, must_rel_a, bonus_blk, fire_shot]
  Hidden (16): tanh activations (10 interpretable physical control circuits + 6 spares)
  Output  (4): [RIGHT, RIGHT+B, RIGHT+A+B, LEFT] logits mapped to SIMPLE_MOVEMENT

Total Parameters: 12*16 + 16 + 16*4 + 4 = 276 float32 parameters.
"""
import numpy as np


# Mapping from our 4 policy outputs to gym_super_mario_bros.actions.SIMPLE_MOVEMENT indices:
#   0: ['NOOP'], 1: ['right'], 2: ['right', 'A'], 3: ['right', 'B'],
#   4: ['right', 'A', 'B'], 5: ['A'], 6: ['left']
ACTION_TO_SIMPLE_MOVEMENT = (1, 3, 4, 6)
OUTPUT_LABELS = ["RIGHT", "RUN (R+B)", "JUMP (R+A+B)", "LEFT"]

INPUT_LABELS = [
    "Wall Dist",
    "Wall Hgt",
    "Pit Dist",
    "Pit Width",
    "Enemy dX",
    "Enemy Y",
    "Grounded",
    "Rising",
    "Backstep",
    "Land RelA",
    "Bonus Blk",
    "Fire Shot",
]

HIDDEN_LABELS = [
    "Wall Jump",
    "Pit Jump",
    "Enemy Jump",
    "Air Hold A",
    "Bonus Jump",
    "Land Reset",
    "Cruise Run",
    "Backstep",
    "Fire Pulse",
    "Stuck Hop",
    "Spare 10",
    "Spare 11",
    "Spare 12",
    "Spare 13",
    "Spare 14",
    "Spare 15",
]

# Active ? blocks (0xC0, 0xC1) + item/multi-coin/Starman/1-UP bricks (0x55..0x5D)
BONUS_BLOCK_TILES = frozenset((0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0xC0, 0xC1))

# Flagpole shaft/ball tiles (for high-score leap from the final staircase)
FLAGPOLE_TILES = frozenset((0x24, 0x25))

# Non-hostile sprite types (powerups: mushroom, fire flower, star, 1-up, vine)
POWERUP_ENEMY_TYPES = frozenset((0x2E, 0x2F, 0x30, 0x31, 0x32))

DEFAULT_WEIGHT_PARAMS = {
    "scan_tiles": 8,            # Forward lookahead horizon in tiles (8 tiles = 128 px)
    "wall_jump_dist": 0.28,     # Base wall jump trigger distance (2.3-3.0 tiles scaled by height)
    "pit_jump_dist": 0.21,      # Trigger jump within 1.7-2.5 tiles of a floor pit ledge
    "enemy_jump_dist": 0.38,    # Trigger jump within 3.04 tiles (48.6px) of approaching enemies
    "gain": 24.0,               # Saturated tanh steepness
    "w2_scale": 10.0,           # Output logit margin scale
}


def read_tile(ram: np.ndarray, tile_x: int, tile_y: int) -> int:
    """
    Read a single 16x16 metatile from NES Super Mario Bros. circular tilemap RAM (0x0500-0x069F).
    tile_y=0 corresponds to screen y=32px (below the 32px HUD); tile_y=11..12 is standard ground.
    """
    if tile_x < 0 or tile_y < 0 or tile_y >= 13:
        return 0
    page = (tile_x // 16) % 2
    sub_x = tile_x % 16
    addr = 0x0500 + page * 208 + tile_y * 16 + sub_x
    return int(ram[addr])


def is_solid_metatile(tile_id: int) -> bool:
    """
    Exact NES Super Mario Bros. (1985) CheckForSolidMTiles collision rule.
    Ignores bushes (0x02-0x04), hills (0x05-0x0A), clouds (0x80-0x85),
    castle background (0x40-0x50), flagpole (0x24-0x25), and floating coins (0xC2-0xC3).
    """
    t = int(tile_id)
    if 0x10 <= t < 0x24:
        return True
    if 0x51 <= t < 0x6D:
        return True
    if 0x86 <= t < 0x8A:
        return True
    if t in (0xC0, 0xC1, 0xC4, 0xC5):
        return True
    return False


def is_solid_tile(ram: np.ndarray, tile_x: int, tile_y: int) -> bool:
    return is_solid_metatile(read_tile(ram, tile_x, tile_y))


def _signed_byte(val: int) -> int:
    v = int(val)
    return v - 256 if v >= 128 else v


def parse_ram_state(ram: np.ndarray) -> dict:
    """
    Decode Mario's world coordinates, velocities, ground state, powerup status,
    and active hostile enemies directly from the 2048-byte NES RAM array.
    """
    mario_x = int(ram[0x006D]) * 256 + int(ram[0x0086])
    mario_y = int(ram[0x00CE])
    mario_vp = int(ram[0x00B5])
    float_state = int(ram[0x001D])
    mario_vx = _signed_byte(ram[0x0057])
    mario_vy = _signed_byte(ram[0x009F])
    powerup = int(ram[0x0756])

    # In SMB1, the player OAM bounding box is 32px tall for both small and big Mario.
    mario_tx = (mario_x + 8) // 16
    feet_y = mario_y + 31
    feet_ty = int(np.clip((feet_y - 32) // 16, 0, 12))

    # Extract active hostile enemies (5 NES object slots: 0..4), filtering powerups & dying enemies
    enemies = []
    for slot in range(5):
        if int(ram[0x000F + slot]) == 0:
            continue
        etype = int(ram[0x0016 + slot])
        if etype in POWERUP_ENEMY_TYPES:
            continue
        estate = int(ram[0x001E + slot])
        if (estate & 0x20) != 0 or estate in (0x04, 0x05):
            continue
        ex = int(ram[0x006E + slot]) * 256 + int(ram[0x0087 + slot])
        ey = int(ram[0x00CF + slot])
        enemies.append({"slot": slot, "type": etype, "state": estate, "x": ex, "y": ey})

    return {
        "mario_x": mario_x,
        "mario_y": mario_y,
        "mario_vp": mario_vp,
        "mario_tx": mario_tx,
        "feet_ty": feet_ty,
        "float_state": float_state,
        "mario_vx": mario_vx,
        "mario_vy": mario_vy,
        "powerup": powerup,
        "enemies": enemies,
    }


def extract_features(ram: np.ndarray, prev_state: dict = None, scan_tiles: int = 8):
    """
    Compress raw NES RAM (2048 bytes) into a clean 12-element float32 state vector
    plus an updated prev_state dictionary.
    """
    st = parse_ram_state(ram)
    mx = st["mario_x"]
    my = st["mario_y"]
    mtx = st["mario_tx"]
    ref_row = min(10, st["feet_ty"])
    frac_tile = float(16 - ((mx + 8) % 16)) / 16.0

    # 1. Scan ahead for nearest true solid wall/pipe/stair obstacle at Mario's body rows
    dist_wall_t = float(scan_tiles)
    wall_height_t = 0.0
    for dx in range(1, scan_tiles + 1):
        tx = mtx + dx
        hit_body = is_solid_tile(ram, tx, ref_row) or is_solid_tile(ram, tx, max(0, ref_row - 1))
        if hit_body:
            h_count = 0
            for dy in range(0, 5):
                r = ref_row - dy
                if r >= 0 and is_solid_tile(ram, tx, r):
                    h_count += 1
                elif h_count > 0:
                    break
            dist_wall_t = float(dx - 1) + frac_tile
            wall_height_t = float(max(1, h_count))
            break

    # 2. Scan ahead for nearest floor pit (both bottom ground rows 11 and 12 empty)
    dist_pit_t = float(scan_tiles)
    pit_width_t = 0.0
    for dx in range(1, scan_tiles + 1):
        tx = mtx + dx
        has_floor = is_solid_tile(ram, tx, 11) or is_solid_tile(ram, tx, 12)
        if not has_floor:
            dist_pit_t = float(dx - 1) + frac_tile
            w_count = 0
            for wx in range(0, 5):
                if not (is_solid_tile(ram, tx + wx, 11) or is_solid_tile(ram, tx + wx, 12)):
                    w_count += 1
                else:
                    break
            pit_width_t = float(w_count)
            break

    # 3. Closest active hostile enemy IN MARIO'S VERTICAL THREAT BAND and ahead of Mario
    #    (prevents an overhead/passed enemy from shadowing an incoming ground Goomba!)
    max_enemy_px = float(scan_tiles * 16)
    enemy_dx_px = max_enemy_px
    enemy_near_y = 0.0
    any_enemy_ahead_px = max_enemy_px
    for e in st["enemies"]:
        edx = e["x"] - mx
        if -2 <= edx <= max_enemy_px:
            if edx < any_enemy_ahead_px:
                any_enemy_ahead_px = max(0.0, float(edx))
            if abs(e["y"] - my) <= 48:
                if edx < enemy_dx_px:
                    enemy_dx_px = max(0.0, float(edx))
                    enemy_near_y = 1.0

    # 4. Safe score-hunting: only jump for overhead ?/item blocks when NO enemy is within
    #    120px ahead and no pit/wall is within 3 tiles; always leap for the flagpole!
    bonus_blk = 0.0
    if dist_pit_t > 3.0 and any_enemy_ahead_px >= 120.0 and dist_wall_t > 3.0:
        for dx in (0, 1):
            for dy in (2, 3, 4):
                t_id = read_tile(ram, mtx + dx, ref_row - dy)
                if t_id in BONUS_BLOCK_TILES:
                    bonus_blk = 1.0
                    break
            if bonus_blk > 0.5:
                break
    if bonus_blk < 0.5 and dist_pit_t > 2.0:
        for dx in (2, 3, 4):
            for ty in range(2, 11):
                if read_tile(ram, mtx + dx, ty) in FLAGPOLE_TILES:
                    bonus_blk = 1.0
                    break
            if bonus_blk > 0.5:
                break

    # 5. Grounded, rising, takeoff-safe landing release, backstep runway, and fireball pulse
    is_grounded = 1.0 if (st["float_state"] == 0 and st["mario_vp"] == 1) else 0.0
    is_rising = 1.0 if (st["float_state"] == 1 and st["mario_vy"] < 0) else 0.0

    prev_x = None if prev_state is None else prev_state.get("mario_x", None)
    was_airborne = False if prev_state is None else bool(prev_state.get("was_airborne", False))
    prev_jump = 0.0 if prev_state is None else float(prev_state.get("prev_jump", 0.0))
    prev_b_held = False if prev_state is None else bool(prev_state.get("prev_b_held", False))
    ground_jump_frames = 0 if prev_state is None else int(prev_state.get("ground_jump_frames", 0))
    stuck_frames = 0 if prev_state is None else int(prev_state.get("stuck_frames", 0))
    backstep_timer = 0 if prev_state is None else int(prev_state.get("backstep_timer", 0))

    if is_grounded > 0.5 and prev_jump > 0.5:
        ground_jump_frames += 1
    else:
        ground_jump_frames = 0

    must_release_a = 1.0 if (
        is_grounded > 0.5 and prev_jump > 0.5 and (was_airborne or ground_jump_frames >= 3)
    ) else 0.0

    if prev_x is not None and mx <= prev_x and is_grounded > 0.5 and st["float_state"] != 3:
        stuck_frames += 1
    elif prev_x is not None and mx > prev_x:
        stuck_frames = 0

    if backstep_timer > 0:
        backstep_timer -= 1
    elif stuck_frames >= 12 and dist_wall_t < 1.35 and wall_height_t >= 2.0:
        backstep_timer = 16
        stuck_frames = 0

    need_backstep = 1.0 if backstep_timer > 0 else 0.0

    fire_shot = 1.0 if (
        st["powerup"] == 2
        and is_grounded > 0.5
        and 24.0 <= enemy_dx_px <= 112.0
        and prev_b_held
        and need_backstep < 0.5
    ) else 0.0

    x = np.array(
        [
            float(np.clip(dist_wall_t / scan_tiles, 0.0, 1.0)),
            float(np.clip(wall_height_t / 4.0, 0.0, 1.0)),
            float(np.clip(dist_pit_t / scan_tiles, 0.0, 1.0)),
            float(np.clip(pit_width_t / 4.0, 0.0, 1.0)),
            float(np.clip(enemy_dx_px / max_enemy_px, 0.0, 1.0)),
            float(enemy_near_y),
            float(is_grounded),
            float(is_rising),
            float(need_backstep),
            float(must_release_a),
            float(bonus_blk),
            float(fire_shot),
        ],
        dtype=np.float32,
    )

    new_prev_state = {
        "mario_x": mx,
        "mario_y": my,
        "was_airborne": (is_grounded < 0.5),
        "prev_jump": prev_jump,
        "prev_b_held": prev_b_held,
        "ground_jump_frames": ground_jump_frames,
        "stuck_frames": stuck_frames,
        "backstep_timer": backstep_timer,
        "ram_state": st,
        "dist_wall_t": dist_wall_t,
        "wall_height_t": wall_height_t,
        "dist_pit_t": dist_pit_t,
        "pit_width_t": pit_width_t,
        "enemy_dx_px": enemy_dx_px,
    }
    return x, new_prev_state


def build_weights(params: dict = None) -> dict:
    """
    Construct hand-authored 12 -> 16 -> 4 MLP weights analytically from NES Super Mario Bros. physics.
    """
    cfg = dict(DEFAULT_WEIGHT_PARAMS)
    if params is not None:
        cfg.update(params)

    wall_d = float(cfg["wall_jump_dist"])
    pit_d = float(cfg["pit_jump_dist"])
    enemy_d = float(cfg["enemy_jump_dist"])
    g = float(cfg["gain"])
    w2_scale = float(cfg["w2_scale"])

    W1 = np.zeros((12, 16), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    W2 = np.zeros((16, 4), dtype=np.float32)
    b2 = np.zeros((4,), dtype=np.float32)

    # H0: Wall_Jump_Trigger
    W1[0, 0] = -g * 2.0
    W1[1, 0] = g * 0.25
    W1[6, 0] = g * 1.0
    b1[0] = g * (2.0 * wall_d - 0.05 - 1.00)

    # H1: Pit_Jump_Trigger
    W1[2, 1] = -g * 2.0
    W1[3, 1] = g * 0.25
    W1[6, 1] = g * 1.0
    b1[1] = g * (2.0 * pit_d - 0.05 - 1.00)

    # H2: Enemy_Jump_Trigger
    W1[4, 2] = -g * 2.0
    W1[5, 2] = g * 1.0
    W1[6, 2] = g * 1.0
    b1[2] = g * (2.0 * enemy_d - 2.00)

    # H3: Air_Hold_Jump -> (is_grounded == 0) AND (is_rising == 1)
    W1[6, 3] = -g
    W1[7, 3] = g
    b1[3] = -g * 0.5

    # H4: Bonus_Block_And_Flag_Jump -> grounded AND (bonus_blk == 1)
    W1[6, 4] = g
    W1[10, 4] = g
    b1[4] = -g * 1.5

    # H5: Landing_Release_Inhibitor -> must_release_a == 1
    W1[9, 5] = g
    b1[5] = -g * 0.5

    # H6: Cruise_Run_Drive -> Always active (+1)
    b1[6] = g

    # H7: Backstep_Runway -> need_backstep == 1
    W1[8, 7] = g
    b1[7] = -g * 0.5

    # H8: Fireball_Pulse -> fire_shot == 1
    W1[11, 8] = g
    b1[8] = -g * 0.5

    # H9: Emergency_Flush_Wall_Hop -> grounded AND (wall_dist < 0.14) AND (wall_hgt >= 0.25)
    W1[0, 9] = -g * 2.0
    W1[1, 9] = g * 0.5
    W1[6, 9] = g * 1.0
    b1[9] = g * (2.0 * 0.14 - 0.10 - 1.00)

    def set_output(col: int, coeffs_16, bias_offset: float):
        c = np.asarray(coeffs_16, dtype=np.float32)
        W2[:, col] = (c * 0.5) * w2_scale
        b2[col] = (float(np.sum(c)) * 0.5 + float(bias_offset)) * w2_scale

    c_right = np.zeros(16, dtype=np.float32)
    c_right[8] = 1.8
    set_output(0, c_right, bias_offset=-0.3)

    c_run = np.zeros(16, dtype=np.float32)
    c_run[6] = 1.0
    c_run[5] = 0.8
    set_output(1, c_run, bias_offset=-0.4)

    c_jump = np.zeros(16, dtype=np.float32)
    c_jump[0] = 1.5
    c_jump[1] = 1.6
    c_jump[2] = 1.5
    c_jump[3] = 1.5
    c_jump[4] = 1.3
    c_jump[9] = 1.4
    c_jump[5] = -5.0
    c_jump[7] = -4.0
    set_output(2, c_jump, bias_offset=-0.1)

    c_left = np.zeros(16, dtype=np.float32)
    c_left[7] = 3.5
    set_output(3, c_left, bias_offset=-0.8)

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
):
    logits = forward(x, weights)
    if deterministic:
        p_idx = int(np.argmax(logits))
    else:
        probs = softmax(logits)
        p_idx = int(np.random.choice(len(probs), p=probs)) if rng is None else int(rng.choice(len(probs), p=probs))
    env_action = ACTION_TO_SIMPLE_MOVEMENT[p_idx]
    jumped = (p_idx == 2)
    b_held = p_idx in (1, 2)
    return p_idx, env_action, jumped, b_held
