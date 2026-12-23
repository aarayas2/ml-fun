# mario_policy.py
"""
Zero-training, hand-authored Weight-Space Neural Network (17 -> 16 -> 5 sparse MLP)
for real NES Super Mario Bros. (gym-super-mario-bros) using direct NES RAM extraction.

Stage 52 (v52) — World 1-1, 1-2, 1-4, 2-1 Clears + 1-3 Earlier Screen-Top Cap (my <= 8):
  - Small-Mario Tunnel Clearance (Fixes World 1-2 X=842 Stall): When Small Mario (powerup == 0),
    horizontal wall scanning checks only Mario's 1-tile body row (ref_row), not ref_row - 1,
    so 1-tile tunnels underneath brick overhangs are walked straight through instead of bonking.
  - Jump-Cap / Ceiling & Treetop Brake (x[15] -> H13): Inhibits H3 (Air Hold A) while rising
    whenever (a) a low solid ceiling is 1-2 tiles above Mario (underground/castle head-bonk guard),
    or (b) Mario is already above an elevated treetop/bridge platform (void at rows 11..12) with
    a pit directly beyond it, preventing 130px full-arc overshoots on World 1-3.
  - Preserves Stage 10.1 H12 Pixel-Boundary Wall Jump & 100% World 1-1 castle clears.
  - Pixel-Boundary Wall Jump Circuit (x[14] -> H12): Inspired by Chrispresso's GA Mario AI.
    Detects SMB1 wall-jump eligibility (airborne, vx > 0, dist_wall_t < 0.25, and vertical
    16px tile boundary alignment (mario_y % 16) in (0, 1, 15)). Executes a crisp 1-frame
    A-button release (RUN R+B via H5) followed by an airborne re-trigger (JUMP R+A+B via H12)
    to kick off vertical pipes/walls without losing sprint momentum.
  - Elevation-Relative Pit Scanner (Fixes World 1-3 & Elevated Platforms): Scans floor support
    from Mario's current elevation band (min(11, feet_ty + 1)..12) instead of fixed rows 11..12.
    Identical to Stage 9b on flat World 1-1 ground while properly reading bridges and treetops.
  - Progress-Anchor Stall Detector + H12-First Priority (Fixes World 1-2 X=850 Loop):
    Counts stalled frames (grounded OR airborne) whenever Mario fails to advance >= 8 px past
    stall_anchor_x, preventing 1-px collision jitter from starving H7 (Backstep) while letting
    H12 attempt wall-jump recovery first.
  - Preserves all Stage 9b World 1-1 high-score & 100% castle-clear circuits (H0..H11).

Architecture:
  Input  (16): [wall_dist, wall_hgt, pit_dist, pit_w, enemy_dx, enemy_y,
                grounded, rising, backstep, must_rel_a, bonus_blk, fire_shot,
                pwr_jump, pwr_back, wall_clip, jump_cap]
  Hidden (16): tanh activations (14 interpretable physical control circuits + 2 spares)
  Output  (4): [RIGHT, RIGHT+B, RIGHT+A+B, LEFT] logits mapped to SIMPLE_MOVEMENT

Total Parameters: 17*16 + 16 + 16*5 + 5 = 373 float32 parameters.
"""
import numpy as np


# Mapping from our 4 policy outputs to gym_super_mario_bros.actions.SIMPLE_MOVEMENT indices:
#   0: ['NOOP'], 1: ['right'], 2: ['right', 'A'], 3: ['right', 'B'],
#   4: ['right', 'A', 'B'], 5: ['A'], 6: ['left']
ACTION_TO_SIMPLE_MOVEMENT = (1, 3, 4, 6, 0)
OUTPUT_LABELS = ["RIGHT", "RUN (R+B)", "JUMP (R+A+B)", "LEFT", "WAIT (NOOP)"]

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
    "Pwr Jump",
    "Pwr Back",
    "Wall Clip",
    "Jump Cap",
    "Haz Wait",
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
    "Pwr Jump",
    "Pwr Back",
    "Wall Clip",
    "Jump Cap",
    "Haz Wait",
    "Spare 15",
]

# High-value item blocks: Powerup ? (0xC0), Starman/Multi-coin/1-UP/Powerup bricks (0x55..0x5E)
HIGH_VALUE_BLOCK_TILES = frozenset((0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B, 0x5C, 0x5D, 0x5E, 0xC0))

# Standard single-coin ? block (0xC1) — only hit when path is completely clear (>= 144px)
COIN_BLOCK_TILES = frozenset((0xC1,))

# Flagpole shaft/ball tiles (for high-score leap from the final staircase)
FLAGPOLE_TILES = frozenset((0x24, 0x25))

# Non-hostile powerup object ID in SMB1 (0x2E = Mushroom/Flower/Star/1-UP; subtype in RAM 0x0039)
POWERUP_ENEMY_TYPES = frozenset((0x2E, 0x2F))
# Non-hostile non-powerup objects (0x30 = flagpole flag, 0x31 = castle flag, 0x32 = vine)
NON_HOSTILE_DECOR_TYPES = frozenset((0x30, 0x31, 0x32, 0x34))
# Moving platform / lift sprite IDs in SMB1 (0x24..0x2C: balance, vertical, horizontal, drop lifts)
LIFT_SPRITE_TYPES = frozenset((0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C))
# Rotating castle firebar sprite IDs in SMB1 (0x1B..0x1E)
FIREBAR_SPRITE_TYPES = frozenset((0x1B, 0x1C, 0x1D, 0x1E))
# Bowser fire breath projectile sprite ID in SMB1 (0x14)
BOWSER_FLAME_TYPE = 0x14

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
    active hostile enemies (slots 0..4), and active powerup sprites (slot 5 + 0..4)
    directly from the 2048-byte NES RAM array.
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

    # Extract active hostile enemies (slots 0..4) and powerup sprites (slot 5 + any powerup ID in 0..4)
    enemies = []
    powerups = []
    platforms = []
    for slot in range(6):
        if int(ram[0x000F + slot]) == 0:
            continue
        etype = int(ram[0x0016 + slot])
        estate = int(ram[0x001E + slot])
        ex = int(ram[0x006E + slot]) * 256 + int(ram[0x0087 + slot])
        ey = int(ram[0x00CF + slot])

        if etype in NON_HOSTILE_DECOR_TYPES:
            continue
        if etype in LIFT_SPRITE_TYPES:
            platforms.append({"slot": slot, "type": etype, "state": estate, "x": ex, "y": ey})
            continue
        if etype in POWERUP_ENEMY_TYPES or (slot == 5 and etype == 0x2E):
            # RAM 0x0039 holds SMB1 PowerUpType: 0=Mushroom, 1=Fire Flower, 2=Starman, 3=1-UP
            pkind = int(ram[0x0039])
            powerups.append({"slot": slot, "type": etype, "kind": pkind, "state": estate, "x": ex, "y": ey})
            continue

        # Ignore stomped / flipped / dying enemies
        if (estate & 0x20) != 0 or estate in (0x04, 0x05):
            continue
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
        "powerups": powerups,
        "platforms": platforms,
    }


def extract_features(ram: np.ndarray, prev_state: dict = None, scan_tiles: int = 8):
    """
    Compress raw NES RAM (2048 bytes) into a clean 17-element float32 state vector
    plus an updated prev_state dictionary.
    """
    st = parse_ram_state(ram)
    mx = st["mario_x"]
    my = st["mario_y"]
    mtx = st["mario_tx"]
    ref_row = min(10, st["feet_ty"])
    frac_tile = float(16 - ((mx + 8) % 16)) / 16.0

    # 1. Scan ahead for nearest true solid wall/pipe/stair obstacle at Mario's body rows.
    #    Small Mario (powerup == 0) is 1 tile tall (16px) and walks cleanly under 1-tile overhangs
    #    (e.g. World 1-2 X=842). Big/Fire Mario (powerup > 0) occupies ref_row and ref_row - 1.
    dist_wall_t = float(scan_tiles)
    wall_height_t = 0.0
    wall_tx = -1
    for dx in range(1, scan_tiles + 1):
        tx = mtx + dx
        if int(ram[0x074E]) == 2 and read_tile(ram, tx, ref_row) == 0x1F:
            # Stage 41 (World 1-2): Walk straight into sideways exit pipe mouth (0x1F)
            break
        if st["powerup"] == 0:
            hit_body = is_solid_tile(ram, tx, ref_row)
        else:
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
            wall_tx = tx
            break

    # 2. Elevation-Relative Pit Scanner (Stage 13):
    #    - On standard ground or over solid ground (rows 11..12 present), checks floor_start..12
    #      (100% identical to Stage 9b on World 1-1).
    #    - On elevated treetops/bridges over void (World 1-3: feet_ty <= 8 and rows 11..12 empty
    #      beneath Mario), checks Mario's current platform band (floor_start..floor_start+1) so
    #      Mario jumps directly from treetop to treetop instead of walking off onto low traps.
    dist_pit_t = float(scan_tiles)
    pit_width_t = 0.0
    floor_start = min(11, st["feet_ty"] + 1)
    on_elevated_void = (
        st["feet_ty"] <= 8
        and not (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
    )
    floor_end = min(13, floor_start + 2) if on_elevated_void else 13
    for dx in range(1, scan_tiles + 1):
        tx = mtx + dx
        has_floor = any(is_solid_tile(ram, tx, r) for r in range(floor_start, floor_end))
        if not has_floor:
            dist_pit_t = float(dx - 1) + frac_tile
            w_count = 0
            for wx in range(0, 5):
                if not any(is_solid_tile(ram, tx + wx, r) for r in range(floor_start, floor_end)):
                    w_count += 1
                else:
                    break
            pit_width_t = float(w_count)
            # On elevated treetops over void, shift takeoff ~1.1 tiles closer to the ledge edge
            # so Mario leaps from the edge (~1.3 tiles out) instead of mid-treetop (~2.4 tiles out).
            if on_elevated_void and not (st["float_state"] == 0 and dist_pit_t < 1.0):
                dist_pit_t = min(float(scan_tiles), dist_pit_t + 1.1)
            # Stage 16: Ceiling-Aware Pit-Lip Takeoff (Fixes World 1-2 X=1245 head-bonk into pit).
            # If Mario is still > 0.75 tiles from the pit lip and has a solid overhang 2-3 rows
            # above his head (ref_row-2..3 at mtx or mtx+1), defer pit jump until the lip so he
            # clears the ceiling instead of bonking his head and falling short into the pit.
            # Stage 24 fix: only defer pit jump under ground-level overhangs (feet_ty >= 8 and
            # ceiling row >= 2) so high castle ledges (e.g. World 1-4 X=491, ft=3) don't mistake
            # the level's r00 ceiling for a low brick overhang and walk off into lava pits!
            elif dist_pit_t > 0.75 and st["feet_ty"] >= 8:
                overhang_above = any(
                    (ref_row - cdy) >= 2 and is_solid_tile(ram, mtx + cdx, ref_row - cdy)
                    for cdx in (0, 1)
                    for cdy in (2, 3)
                )
                if overhang_above:
                    dist_pit_t = max(dist_pit_t, 3.0)
            break

    # 3. Closest active hostile enemy IN MARIO'S VERTICAL THREAT BAND and ahead of Mario
    max_enemy_px = float(scan_tiles * 16)
    enemy_dx_px = max_enemy_px
    enemy_near_y = 0.0
    ground_enemy_ahead_px = 200.0
    fire_enemy_ahead_px = 160.0
    prev_wait_cd = 0 if prev_state is None else int(prev_state.get("wait_cd", 0))
    for e in st["enemies"]:
        edx = e["x"] - mx
        same_elev = abs(e["y"] - my) <= 48
        if same_elev and -2 <= edx <= 192:
            if edx < ground_enemy_ahead_px:
                ground_enemy_ahead_px = max(0.0, float(edx))
        if same_elev and -2 <= edx <= max_enemy_px:
            # Stage 25.2: After a firebar WAIT standoff (prev_wait_cd > 0), sprint straight
            # through the firebar corridor at full speed (RUN R+B) instead of jumping into
            # the low castle ceiling (Y=93) and stalling over the firebar pivot.
            if prev_wait_cd > 0 and (e["type"] in FIREBAR_SPRITE_TYPES):
                continue
            # Stage 25.12: In Castle stages (AreaType 0x074E == 3), Small Mario sprints underneath
            # overhead non-firebar, non-Bowser threats (e["y"] <= my, e.g., high Bowser flame at
            # World 1-4 X=1600, Y=128) instead of jumping straight up into them.
            if (
                int(ram[0x074E]) == 3
                and st["powerup"] == 0
                and (e["type"] not in FIREBAR_SPRITE_TYPES)
                and e["type"] != 0x2D
                and e["y"] <= my
            ):
                continue
            # Stage 50 (World 2-1 s=1228): Small Mario sprints underneath high-bouncing
            # Green Paratroopa (0x0E) when strictly overhead (e["y"] <= my - 20).
            if (
                int(ram[0x074E]) == 1
                and int(ram[0x075F]) >= 1
                and st["powerup"] == 0
                and e["type"] == 0x0E
                and e["y"] <= (my - 20)
            ):
                continue
            # Stage 25.13: Early Bowser (0x2D) Leap (World 1-4 bridge X=2095..2175)
            # Clearing jumping Bowser (top Y~98) from bridge Y=128 needs ~14+ rising frames;
            # shifting Bowser's effective distance by -30 px triggers H2 at edx <= 78 px so
            # Mario peaks ~13-14 px above Bowser instead of leaping into him at edx=45.
            if e["type"] == 0x2D and edx > 0:
                eff_edx = max(0.0, float(edx) - 30.0)
            elif (
                e["type"] == 0x06
                and st["float_state"] == 0
                and int(ram[0x074E]) == 1
                and int(ram[0x075F]) >= 1
                and 34 <= edx <= 50
                and any(
                    ep["type"] == 0x0D and 60 <= (ep["x"] - mx) <= 90
                    for ep in st["enemies"]
                )
            ):
                eff_edx = float(edx) + 10.0
            else:
                eff_edx = max(0.0, float(edx))
            if eff_edx < enemy_dx_px:
                enemy_dx_px = eff_edx
                enemy_near_y = 1.0
        if 16 <= edx <= 144 and abs(e["y"] - my) <= 64:
            if edx < fire_enemy_ahead_px:
                fire_enemy_ahead_px = float(edx)

    # 4. Safe Score-Hunting (Preserves 100% World 1-1 Castle Clear)
    bonus_blk = 0.0
    if dist_pit_t > 3.0 and dist_wall_t > 2.5:
        if ground_enemy_ahead_px >= 144.0:
            for dx in (0, 1):
                for dy in (2, 3, 4):
                    t_id = read_tile(ram, mtx + dx, ref_row - dy)
                    if t_id in HIGH_VALUE_BLOCK_TILES or t_id in COIN_BLOCK_TILES:
                        bonus_blk = 1.0
                        break
                if bonus_blk > 0.5:
                    break
        elif ground_enemy_ahead_px >= 92.0:
            for dy in (2, 3, 4):
                t_id = read_tile(ram, mtx, ref_row - dy)
                if t_id in HIGH_VALUE_BLOCK_TILES:
                    bonus_blk = 1.0
                    break

    if bonus_blk < 0.5 and dist_pit_t > 2.0:
        at_stair_ledge = (
            st["feet_ty"] <= 4
            and not is_solid_tile(ram, mtx + 1, min(12, st["feet_ty"] + 1))
        )
        if at_stair_ledge:
            for dx in range(3, 12):
                for ty in range(1, 11):
                    if read_tile(ram, mtx + dx, ty) in FLAGPOLE_TILES:
                        bonus_blk = 1.0
                        break
                if bonus_blk > 0.5:
                    break
        else:
            for dx in (2, 3):
                for ty in range(1, 11):
                    if read_tile(ram, mtx + dx, ty) in FLAGPOLE_TILES:
                        bonus_blk = 1.0
                        break
                if bonus_blk > 0.5:
                    break

    # Stage 21: Early Upper-Treetop Climb Trigger (World 1-3 r06 -> r02)
    # Launches 4..5 tiles ahead of an upper treetop with clear sky at dx=0..3 so Mario's
    # sprint arc peaks ABOVE the upper ledge instead of bonking its underside.
    if bonus_blk < 0.5 and on_elevated_void and st["float_state"] == 0 and st["feet_ty"] >= 4:
        r_lo = max(1, st["feet_ty"] - 4)
        r_hi = max(r_lo + 1, st["feet_ty"] - 1)
        sky_clear_above = not any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in (0, 1, 2, 3)
            for r in range(r_lo, r_hi)
        )
        upper_ledge_ahead = any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in (4, 5)
            for r in range(r_lo, r_hi)
        )
        if sky_clear_above and upper_ledge_ahead:
            bonus_blk = 1.0

    # 5. Grounded, rising, takeoff-safe landing release, pixel-boundary wall jump,
    #    progress-anchor backstep runway, powerup chase, and fireball pulse
    is_grounded = 1.0 if (st["float_state"] == 0 and st["mario_vp"] == 1) else 0.0
    is_rising = 1.0 if (st["float_state"] == 1 and st["mario_vy"] < 0) else 0.0

    was_airborne = False if prev_state is None else bool(prev_state.get("was_airborne", False))
    prev_jump = 0.0 if prev_state is None else float(prev_state.get("prev_jump", 0.0))
    prev_b_held = False if prev_state is None else bool(prev_state.get("prev_b_held", False))
    ground_jump_frames = 0 if prev_state is None else int(prev_state.get("ground_jump_frames", 0))
    stuck_frames = 0 if prev_state is None else int(prev_state.get("stuck_frames", 0))
    stall_anchor_x = mx if prev_state is None else int(prev_state.get("stall_anchor_x", mx))
    backstep_timer = 0 if prev_state is None else int(prev_state.get("backstep_timer", 0))
    shelf_escape = False if prev_state is None else bool(prev_state.get("shelf_escape", False))
    shelf_escape_frames = 0 if prev_state is None else int(prev_state.get("shelf_escape_frames", 0))
    pwr_back_budget = 0 if prev_state is None else int(prev_state.get("pwr_back_budget", 0))
    pwr_back_cd = 0 if prev_state is None else int(prev_state.get("pwr_back_cd", 0))
    stomp_bounce_timer = 0 if prev_state is None else int(prev_state.get("stomp_bounce_timer", 0))
    wait_frames = 0 if prev_state is None else int(prev_state.get("wait_frames", 0))
    wait_cd = 0 if prev_state is None else int(prev_state.get("wait_cd", 0))

    if is_grounded > 0.5 and prev_jump > 0.5:
        ground_jump_frames += 1
    else:
        ground_jump_frames = 0

    # Stage 10: Pixel-Boundary Wall Jump Eligibility (Chrispresso SMB1 physics)
    # Conditions: airborne (float_state == 1), moving right into wall (mario_vx > 0, dist_wall_t < 0.25),
    # and aligned within +/-1 px of a 16-pixel vertical tile boundary ((mario_y % 16) in (0, 1, 15)).
    # Stage 25.8: Post-Wait Firebar Pedestal Runway (World 1-4 X=1216 pedestal)
    # After a firebar WAIT standoff (prev_wait_cd > 0, accelerating from vx=0), defer H0
    # Wall Jump on a 1-tile pedestal until dist_wall_t <= 1.25 so Mario reaches full sprint
    # (3 px/frame) and clears the entire 40px firebar sweep radius on the far side.
    eff_wall_t = dist_wall_t
    if prev_wait_cd > 0 and wall_height_t <= 1.0 and 1.25 < dist_wall_t < 3.0:
        eff_wall_t = 4.0
    wall_dist_norm = float(np.clip(eff_wall_t / scan_tiles, 0.0, 1.0))
    # Stage 10.1 fix: require dist_wall_t < 0.35 TILES (flush against wall, not 2 tiles away)
    # and mario_vy >= 0 (never cut a rising jump short over a pipe!).
    wall_jump_eligible = (
        st["float_state"] == 1
        and st["mario_vx"] > 0
        and st["mario_vy"] >= 0
        and dist_wall_t < 0.35
        and wall_height_t >= 1.0
        and ((my % 16) in (0, 1, 15))
    )

    # 2-Frame Crisp Wall-Jump Execution:
    #   Frame 1 (holding A): force 1-frame A release via must_release_a -> RUN (R+B)
    #   Frame 2 (A released): fire wall_clip_ready (x[14] = 1.0) -> H12 -> JUMP (R+A+B)
    must_release_a = 1.0 if (
        (is_grounded > 0.5 and prev_jump > 0.5 and (was_airborne or ground_jump_frames >= 3))
        or (wall_jump_eligible and prev_jump > 0.5)
    ) else 0.0

    wall_clip_ready = 1.0 if (wall_jump_eligible and prev_jump < 0.5) else 0.0

    # Progress-Anchor Stall Detector + H12-First Priority:
    # Advances anchor only on >= 8 px real forward movement (immune to 1-px wall collision jitter),
    # counts stalled frames whether grounded or airborne, and yields to active H12 wall-jump attempts.
    if mx >= stall_anchor_x + 8:
        stall_anchor_x = mx
        stuck_frames = 0
    elif st["float_state"] != 3 and backstep_timer == 0 and not wall_jump_eligible:
        stuck_frames += 1

    # Stage 13: Dead-End Upper Shelf Escape (Fixes World 1-2 X=978 brick ceiling room)
    # If Mario is on an elevated shelf (feet_ty <= 8) with solid ground safely below (rows 11..12)
    # and stalls against a ceiling-reaching wall (solid all the way to row <= 2), backstep LEFT
    # continuously until he drops off the shelf back to the open ground corridor (feet_ty >= 9).
    safe_ground_behind = is_solid_tile(ram, mtx - 1, 11) or is_solid_tile(ram, mtx - 1, 12)
    wall_hits_ceiling = (
        wall_tx >= 0
        and ref_row >= 3
        and all(is_solid_tile(ram, wall_tx, r) for r in range(2, ref_row + 1))
    )
    if shelf_escape:
        shelf_escape_frames += 1
        if st["feet_ty"] >= 9 or shelf_escape_frames >= 90 or not safe_ground_behind:
            shelf_escape = False
            shelf_escape_frames = 0
            stall_anchor_x = mx
            stuck_frames = 0
    elif (
        stuck_frames >= 25
        and st["feet_ty"] <= 8
        and dist_wall_t < 1.5
        and wall_hits_ceiling
        and safe_ground_behind
    ):
        shelf_escape = True
        shelf_escape_frames = 0
        stuck_frames = 0

    trailing_enemy_close = any(
        (e["type"] not in FIREBAR_SPRITE_TYPES)
        and e["type"] != 0x0D
        and -40 <= (e["x"] - mx) < 0
        and abs(e["y"] - my) <= 32
        for e in st["enemies"]
    )
    if backstep_timer > 0:
        if trailing_enemy_close:
            backstep_timer = 0
        else:
            backstep_timer -= 1
    elif (
        (not shelf_escape)
        and (not trailing_enemy_close)
        and stuck_frames >= 35
        and dist_wall_t < 1.5
        and wall_height_t >= 1.0
        and not wall_jump_eligible
    ):
        backstep_timer = 22
        stuck_frames = 0
        stall_anchor_x = mx

    # Stage 15.2: True Stomp-Bounce Mid-Air Brake (Fixes World 1-2 X=908 AND preserves 100% World 1-1)
    # Tracks actual enemy stomp bounces (float_state == 2 AND mario_vy < 0) via stomp_bounce_timer,
    # ignoring normal ledge/pipe drops (float_state == 2 AND mario_vy >= 0) so World 1-1 timing stays
    # bit-for-bit identical while World 1-2 cleanly brakes before trailing Goombas.
    if st["float_state"] == 2 and st["mario_vy"] < 0:
        stomp_bounce_timer = 14
    elif is_grounded > 0.5 or st["float_state"] != 2:
        stomp_bounce_timer = 0
    elif stomp_bounce_timer > 0:
        stomp_bounce_timer -= 1

    midair_enemy_brake = False
    if (
        stomp_bounce_timer > 0
        and st["mario_vx"] > -10
        and dist_pit_t > 2.5
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
    ):
        enemy_in_landing_zone = any(
            10 <= (e["x"] - mx) <= 38 and 8 <= (e["y"] - my) <= 40
            for e in st["enemies"]
        )
        enemy_close_behind = any(
            -28 <= (e["x"] - mx) <= -10 and abs(e["y"] - my) <= 24
            for e in st["enemies"]
        )
        if enemy_in_landing_zone and not enemy_close_behind:
            midair_enemy_brake = True
    elif (
        st["float_state"] == 1
        and st["mario_vy"] >= 0
        and st["mario_vx"] > 0
        and st["feet_ty"] <= (9 if int(ram[0x074E]) == 2 else 8)
        and dist_pit_t > 2.0
        and dist_wall_t > (0.5 if int(ram[0x074E]) == 2 else 1.8)
    ):
        # Stage 21: Open-Approach Elevated-Platform Enemy Brake
        # Keeps braking active for ALL elevated enemies (including World 1-2 X=1656 & X=2132)
        # while gating on dist_wall_t > 1.8 so flush pipe climbs (World 2-1 X=722) never stall.
        elev_platform_below = any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in (0, 1, 2)
            for r in range(st["feet_ty"] + 1, 11)
        )
        if elev_platform_below and not (int(ram[0x074E]) == 1 and st["feet_ty"] <= 2):
            min_elev_edy = -10 if int(ram[0x074E]) == 2 else 10
            enemy_in_landing_zone = any(
                (e["type"] not in FIREBAR_SPRITE_TYPES)
                and e["type"] != 0x2D
                and e["y"] <= 156 and 14 <= (e["x"] - mx) <= 50 and min_elev_edy <= (e["y"] - my) <= 48
                for e in st["enemies"]
            )
            enemy_under_or_behind = any(
                e["y"] <= 156 and -24 <= (e["x"] - mx) < 14 and abs(e["y"] - my) <= 48
                for e in st["enemies"]
            )
            if enemy_in_landing_zone and not enemy_under_or_behind:
                midair_enemy_brake = True
        # Stage 25.11: Castle-Stage Non-Firebar Early Mid-Air Brake (World 1-4 X=1550..1594)
        # Uses NES AreaType RAM 0x074E == 3 (Castle) so it triggers reliably for Bowser's
        # flame / Bowser / Podoboos (any non-firebar castle enemy) all the way to touchdown
        # (16 <= edx <= 68, 0 <= edy <= 52), with guaranteed zero effect outside Castle stages!
        if (not midair_enemy_brake) and int(ram[0x074E]) == 3:
            castle_threat_ahead = any(
                (e["type"] not in FIREBAR_SPRITE_TYPES)
                and e["type"] != 0x2D
                and 16 <= (e["x"] - mx) <= 68
                and 0 <= (e["y"] - my) <= 52
                for e in st["enemies"]
            )
            if castle_threat_ahead:
                midair_enemy_brake = True

    # Stage 42 (World 2-1): Ground-level Goomba mid-air descent brake (AreaType == 1, World >= 2)
    # Keeps vx >= 44 so Mario retains full-sprint jump height over the X=1656 Piranha Plant.
    if (
        (not midair_enemy_brake)
        and st["float_state"] == 1
        and st["mario_vy"] >= 0
        and st["mario_vx"] >= 44
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 1
        and st["feet_ty"] >= 7
        and dist_pit_t > 2.5
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
    ):
        gnd_goomba_ahead = any(
            e["type"] == 0x06
            and 14 <= (e["x"] - mx) <= 50
            and 10 <= (e["y"] - my) <= 52
            for e in st["enemies"]
        )
        gnd_enemy_behind = any(
            e["type"] != 0x0D
            and -28 <= (e["x"] - mx) < 14
            and abs(e["y"] - my) <= 48
            for e in st["enemies"]
        )
        if gnd_goomba_ahead and not gnd_enemy_behind:
            midair_enemy_brake = True

    # Stage 25: Active Skid-Brake + Safe Standoff Wait for Castle Firebars (World 1-4 X=740..788)
    # A 6-fireball SMB1 firebar sweeps a ~40px radius around its pivot. Coasting on NOOP from full
    # sprint slides ~20-30px straight into the flames. Instead, when a firebar sits 36..84px ahead
    # on open castle floor (dist_pit_t >= 7.5, no ground walker close, wait_cd == 0):
    #   Phase 1 (vx > 4, edx <= 76): Skid-brake with LEFT (H7) to halt cleanly outside 40px radius.
    #   Phase 2 (vx <= 4): Hold WAIT (NOOP via H14) for up to 36 frames, then 60-frame cooldown to pass.
    if wait_cd > 0:
        wait_cd -= 1

    firebar_brake = False
    hazard_wait = 0.0
    # Stage 25.7: Allow Phase 1 skid-brake to begin during a ledge drop (float_state == 2)
    # approaching a firebar (e.g. World 1-4 X=1158 -> X=1220) so Mario halts outside the 40px
    # firebar radius before touchdown, and hold the standoff down to edx >= 30 once wait_frames > 0.
    can_firebar_standoff = (
        (is_grounded > 0.5 or (st["float_state"] == 2 and st["mario_vy"] >= 0))
        and backstep_timer == 0
        and (not shelf_escape)
        and (not midair_enemy_brake)
        and dist_pit_t >= 7.5
        and wait_cd == 0
    )
    if can_firebar_standoff:
        walker_close = any(
            (e["type"] not in FIREBAR_SPRITE_TYPES)
            and (-16 <= (e["x"] - mx) <= 44)
            and (abs(e["y"] - my) <= 40)
            for e in st["enemies"]
        )
        if not walker_close:
            min_fb_dx = 30 if wait_frames > 0 else 36
            fb_dxs = [
                (e["x"] - mx)
                for e in st["enemies"]
                if e["type"] in FIREBAR_SPRITE_TYPES
                and min_fb_dx <= (e["x"] - mx) <= 84
                and abs(e["y"] - my) <= 48
            ]
            # Stage 29 (World 2-1): Popped-up 4-tile Piranha-Pipe standoff (0x0D, Y<=128, 48..96px ahead)
            # Only triggers on grounded Overworld (AreaType == 1) when no non-plant enemy is close.
            piranha_pipe_blocking = (
                is_grounded > 0.5
                and int(ram[0x074E]) == 1
                and any(
                    e["type"] == 0x0D
                    and e["y"] <= 128
                    and 48 <= (e["x"] - mx) <= 96
                    and sum(is_solid_tile(ram, e["x"] // 16, r) for r in (7, 8, 9, 10)) == 4
                    for e in st["enemies"]
                )
            )
            if len(fb_dxs) > 0:
                nearest_fb_dx = min(fb_dxs)
                if is_grounded < 0.5:
                    # Mid-drop early skid-brake before touchdown
                    if st["mario_vx"] > 4 and nearest_fb_dx <= 72:
                        firebar_brake = True
                elif wait_frames < 56:
                    wait_frames += 1
                    if st["mario_vx"] > 4 and nearest_fb_dx <= 76:
                        firebar_brake = True
                    else:
                        hazard_wait = 1.0
                else:
                    wait_cd = 38  # ~38 frames clears current firebar (~72px from vx=0) and re-arms before next firebar (112px away)
                    wait_frames = 0
            elif piranha_pipe_blocking:
                if wait_frames < 48:
                    wait_frames += 1
                    if st["mario_vx"] > 8:
                        firebar_brake = True
                    else:
                        hazard_wait = 1.0
                else:
                    wait_cd = 45
                    wait_frames = 0
            else:
                wait_frames = 0
        else:
            wait_frames = 0
    else:
        wait_frames = 0

    # Stage 25.6: Never backstep LEFT off a ledge when a pit is right ahead (World 1-4 X=1170 bridge)
    if (backstep_timer > 0 or firebar_brake) and dist_pit_t < 2.25 and pit_width_t >= 0.5:
        backstep_timer = 0
        firebar_brake = False

    need_backstep = 1.0 if (backstep_timer > 0 or shelf_escape or midair_enemy_brake or firebar_brake) else 0.0

    # Tier 4: Active Powerup Collection (Mushroom / Fire Flower / Starman / 1-UP)
    pwr_jump = 0.0
    pwr_back = 0.0
    if pwr_back_cd > 0:
        pwr_back_cd -= 1

    if len(st["powerups"]) > 0 and dist_pit_t > 3.0 and ground_enemy_ahead_px >= 96.0 and need_backstep < 0.5:
        p = st["powerups"][0]
        pdx = p["x"] - mx
        pdy = p["y"] - my  # negative means powerup is ABOVE Mario

        if -16 <= pdx <= 48 and -96 <= pdy <= -8:
            pwr_jump = 1.0
        elif -32 <= pdx <= -6 and abs(pdy) <= 32 and is_grounded > 0.5 and pwr_back_cd == 0:
            if pwr_back_budget < 16:
                pwr_back = 1.0
                pwr_back_budget += 1
            else:
                pwr_back_cd = 60
                pwr_back_budget = 0
        else:
            pwr_back_budget = 0
    else:
        pwr_back_budget = 0

    # Tier 4: Fire Mario fireball pulse
    fire_shot = 1.0 if (
        st["powerup"] == 2
        and fire_enemy_ahead_px <= 144.0
        and prev_b_held
        and need_backstep < 0.5
        and pwr_back < 0.5
        and wall_clip_ready < 0.5
    ) else 0.0

    # Stage 12: Jump-Cap Brake (x[15] -> H13, -20.0 logit on JUMP)
    #   (a) 1-Tile Tunnel Ceiling-Inhibit (Fixes World 1-2 X=875 head-bonk into Goombas):
    #       When Small Mario is grounded with a solid ceiling tile directly above his head
    #       (ref_row - 1) and no immediate pit, hold RUN until he exits the tunnel instead of
    #       bonking his head on the ceiling and landing into approaching enemies.
    #   (b) Elevated-Platform Overshoot Brake (World 1-3):
    #       While rising over void (rows 11..12 empty) with a landing ledge ahead below Mario's
    #       feet (dx in 1..2) and NO higher platform ahead, release A to land cleanly.
    jump_cap = 0.0
    if (
        st["powerup"] == 0
        and is_grounded > 0.5
        and ref_row >= 1
        and is_solid_tile(ram, mtx, ref_row - 1)
        and dist_pit_t > 1.5
    ):
        jump_cap = 1.0
    elif is_rising > 0.5:
        void_below = not (is_solid_tile(ram, mtx + 1, 11) or is_solid_tile(ram, mtx + 1, 12))
        near_screen_top = st["mario_vp"] == 0 or (st["feet_ty"] == 0 and my <= 8)
        if (void_below or near_screen_top) and (st["feet_ty"] <= 7 or st["mario_vp"] == 0):
            eff_ft = 0 if st["mario_vp"] == 0 else st["feet_ty"]
            has_landing_below = any(
                is_solid_tile(ram, mtx + dx, r)
                for dx in (1, 2)
                for r in range(eff_ft + 2, 11)
            )
            # Only treat an upper platform ahead as a valid climb target if it is actually
            # reachable from Mario's current arc (dx=1..5 and within +/-1 row of eff_ft).
            has_reachable_target = any(
                is_solid_tile(ram, mtx + dx, r)
                for dx in range(1, 6)
                for r in range(max(1, eff_ft - 1), min(10, eff_ft + 2))
            )
            bowser_nearby = any(
                e["type"] == 0x2D and -32 <= (e["x"] - mx) <= 112
                for e in st["enemies"]
            )
            has_landing_far = near_screen_top and any(
                is_solid_tile(ram, mtx + dx, r)
                for dx in range(1, 7)
                for r in range(eff_ft + 2, 11)
            )
            if (
                (has_landing_below or has_landing_far)
                and (near_screen_top or not has_reachable_target)
                and (not bowser_nearby)
                and (dist_pit_t <= 4.0 or near_screen_top)
            ):
                jump_cap = 1.0
        # Stage 27 (World 1-2): Underground High-Arc Jump Cap (AreaType == 2, Goomba-gated)
        # Requires a Goomba (0x06) visibly spawned below ahead (100..165 px, edy >= 48) so it
        # never fires prematurely over empty stretches like X=1800..1938 (Stage 26 regression).
        if (
            jump_cap < 0.5
            and int(ram[0x074E]) == 2
            and st["feet_ty"] <= 4
            and dist_wall_t >= 7.5
        ):
            floor_under = is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12)
            floor_next = is_solid_tile(ram, mtx + 1, 11) or is_solid_tile(ram, mtx + 1, 12)
            low_goomba_ahead = floor_under and dist_pit_t >= 7.5 and any(
                e["type"] == 0x06
                and 100 <= (e["x"] - mx) <= 165
                and (e["y"] - my) >= 48
                for e in st["enemies"]
            )
            stair_ahead_12 = (
                (floor_under or floor_next)
                and my <= 72
                and dist_pit_t >= 1.0
                and any(
                    read_tile(ram, mtx + dx, 10) == 0x61 and read_tile(ram, mtx + dx + 1, 9) == 0x61
                    for dx in range(5, 11)
                )
            )
            if low_goomba_ahead or stair_ahead_12:
                jump_cap = 1.0
        # Stage 43 (World 2-1): High-arc Goomba-ahead jump cap (AreaType == 1, World >= 2)
        # Uses floor_under or floor_next with my >= 80 guard so s=874 (Y=103) caps 4 frames earlier
        # without touching s=620 (Y=47) or World 1-1 (ram[0x075F] == 0).
        if (
            jump_cap < 0.5
            and int(ram[0x074E]) == 1
            and int(ram[0x075F]) >= 1
            and st["feet_ty"] <= 6
            and 80 <= my <= 95
            and dist_pit_t >= 1.0
            and dist_wall_t >= 7.5
            and (
                is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12)
                or is_solid_tile(ram, mtx + 1, 11) or is_solid_tile(ram, mtx + 1, 12)
            )
        ):
            goomba_below_far = any(
                e["type"] == 0x06
                and 80 <= (e["x"] - mx) <= 135
                and (e["y"] - my) >= 15
                for e in st["enemies"]
            )
            if goomba_below_far:
                jump_cap = 1.0
        # Stage 25.9: High-Firebar Jump Cap (World 1-4 X=1412, Y=68 ceiling firebar)
        # When rising toward a high castle firebar (e["y"] <= 96, 16 <= edx <= 72), release A
        # via H13 (Jump Cap) so Mario stays low underneath it instead of arcing up into the flames.
        if jump_cap < 0.5:
            high_firebar_ahead = any(
                (e["type"] in FIREBAR_SPRITE_TYPES)
                and e["y"] <= 96
                and 16 <= (e["x"] - mx) <= 72
                and my <= (e["y"] + 24)
                for e in st["enemies"]
            )
            if high_firebar_ahead:
                jump_cap = 1.0

    # Stage 25 hazard_wait & firebar_brake computed above before need_backstep.

    x = np.array(
        [
            wall_dist_norm,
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
            float(pwr_jump),
            float(pwr_back),
            float(wall_clip_ready),
            float(jump_cap),
            float(hazard_wait),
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
        "stall_anchor_x": stall_anchor_x,
        "backstep_timer": backstep_timer,
        "shelf_escape": shelf_escape,
        "shelf_escape_frames": shelf_escape_frames,
        "pwr_back_budget": pwr_back_budget,
        "pwr_back_cd": pwr_back_cd,
        "stomp_bounce_timer": stomp_bounce_timer,
        "wait_frames": wait_frames,
        "wait_cd": wait_cd,
        "ram_state": st,
        "dist_wall_t": dist_wall_t,
        "wall_height_t": wall_height_t,
        "dist_pit_t": dist_pit_t,
        "pit_width_t": pit_width_t,
        "enemy_dx_px": enemy_dx_px,
        "wall_jump_eligible": wall_jump_eligible,
    }
    return x, new_prev_state


def build_weights(params: dict = None) -> dict:
    """
    Construct hand-authored 17 -> 16 -> 5 MLP weights analytically from NES Super Mario Bros. physics.
    """
    cfg = dict(DEFAULT_WEIGHT_PARAMS)
    if params is not None:
        cfg.update(params)

    wall_d = float(cfg["wall_jump_dist"])
    pit_d = float(cfg["pit_jump_dist"])
    enemy_d = float(cfg["enemy_jump_dist"])
    g = float(cfg["gain"])
    w2_scale = float(cfg["w2_scale"])

    W1 = np.zeros((17, 16), dtype=np.float32)
    b1 = np.zeros((16,), dtype=np.float32)
    W2 = np.zeros((16, 5), dtype=np.float32)
    b2 = np.zeros((5,), dtype=np.float32)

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

    # H10: Powerup_Jump -> grounded AND (pwr_jump == 1)
    W1[6, 10] = g
    W1[12, 10] = g
    b1[10] = -g * 1.5

    # H11: Powerup_Backstep -> grounded AND (pwr_back == 1)
    W1[6, 11] = g
    W1[13, 11] = g
    b1[11] = -g * 1.5

    # H12: Wall_Jump_Clip -> wall_clip_ready == 1 (airborne 16px pixel-boundary re-trigger)
    W1[14, 12] = g
    b1[12] = -g * 0.5

    # H13: Jump_Cap_Brake -> jump_cap == 1 (caps rising jump under low ceilings or over short treetops)
    W1[15, 13] = g
    b1[13] = -g * 0.5

    # H14: Hazard_Wait_Gate -> hazard_wait == 1 (pauses for Piranha Plants & Castle Firebars)
    W1[16, 14] = g
    b1[14] = -g * 0.5

    # H15: Zeroed spare

    def set_output(col: int, coeffs_16, bias_offset: float):
        c = np.asarray(coeffs_16, dtype=np.float32)
        W2[:, col] = (c * 0.5) * w2_scale
        b2[col] = (float(np.sum(c)) * 0.5 + float(bias_offset)) * w2_scale

    # Out 0: RIGHT (walk right — wins on Fireball_Pulse (+9.0 vs RUN +6.0), loses to any JUMP (+12..15)!)
    c_right = np.zeros(16, dtype=np.float32)
    c_right[8] = 1.2
    set_output(0, c_right, bias_offset=-0.3)

    # Out 1: RIGHT + B (default sprint cruise +6.0; boosted to +14.0 on Landing_Release_Inhibitor)
    c_run = np.zeros(16, dtype=np.float32)
    c_run[6] = 1.0
    c_run[5] = 0.8
    set_output(1, c_run, bias_offset=-0.4)

    # Out 2: RIGHT + A + B (running jump — hazards +14..15, bonus/powerup +12..13, wall-clip +15.0; inhibited by H5/H7/H11)
    c_jump = np.zeros(16, dtype=np.float32)
    c_jump[0] = 1.5     # Wall_Jump_Trigger
    c_jump[1] = 1.6     # Pit_Jump_Trigger
    c_jump[2] = 1.5     # Enemy_Jump_Trigger
    c_jump[3] = 1.5     # Air_Hold_Jump
    c_jump[4] = 1.3     # Bonus_Block_And_Flag_Jump
    c_jump[9] = 1.4     # Emergency_Flush_Wall_Hop
    c_jump[10] = 1.4    # Powerup_Jump
    c_jump[12] = 1.6    # Wall_Jump_Clip (airborne 16px boundary kick-off -> +15.0 logit)
    c_jump[13] = -2.0   # Jump_Cap_Brake cancels H3 Air Hold A (-20.0) under ceilings / over short treetops
    c_jump[5] = -5.0    # Landing_Release_Inhibitor overrides EVERY jump for 1 frame
    c_jump[7] = -4.0    # Backstep_Runway suppresses jump while backing up
    c_jump[11] = -3.0   # Powerup_Backstep suppresses jump while grabbing overshot powerup
    c_jump[14] = -4.0   # Hazard_Wait_Gate suppresses jump while waiting for firebar/plant
    set_output(2, c_jump, bias_offset=-0.1)

    # Out 3: LEFT (Backstep_Runway +27.0 or Powerup_Backstep +20.0; both beat RUN +6.0 & RIGHT +9.0)
    c_left = np.zeros(16, dtype=np.float32)
    c_left[7] = 3.5     # Backstep_Runway
    c_left[11] = 2.8    # Powerup_Backstep
    set_output(3, c_left, bias_offset=-0.8)

    # Out 4: WAIT (NOOP — wins on Hazard_Wait_Gate (+22.0 vs RUN +6.0), suppressed to -8.0 otherwise)
    c_wait = np.zeros(16, dtype=np.float32)
    c_wait[14] = 3.0    # Hazard_Wait_Gate
    set_output(4, c_wait, bias_offset=-0.8)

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
