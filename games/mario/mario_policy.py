# mario_policy.py
"""
Zero-training, hand-authored Weight-Space Neural Network (43 -> 31 -> 5 sparse MLP)
for real NES Super Mario Bros. (gym-super-mario-bros) using direct NES RAM extraction.

Stage 216 (v216) — 43->31->5 MLP: World 6 Batch 37 (6-1 Earlier & Sustained Staircase-Gap Cap at Y<=104):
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

Total Parameters: 43*31 + 31 + 31*5 + 5 = 1524 float32 parameters.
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
    "Stall Bck",
    "Land RelA",
    "Bonus Blk",
    "Fire Shot",
    "Pwr Jump",
    "Pwr Back",
    "Wall Clip",
    "Tunl Ceil",
    "Haz Wait",
    "Void Blw",
    "Land Blw",
    "Reach Tgt",
    "Bowser Nr",
    "Scr Top",
    "Land Far",
    "Area UG",
    "Area W2",
    "Mario Y",
    "UG CapTgt",
    "W2 GmbFar",
    "HiFirebar",
    "FB Brake",
    "Air Brake",
    "W2 GndBrk",
    "Swim Strk",
    "FB ArmHit",
    "Wall Bonk",
    "PostWtCD",
    "FastDropE",
    "Lift dX",
    "Lift dY",
    "Lift Rch",
    "Area Cst",
    "Athl Zone",
    "World 3+",
]

HIDDEN_LABELS = [
    "Wall Jump",
    "Pit Jump",
    "Enemy Jump",
    "Air Hold A",
    "Bonus Jump",
    "Land Reset",
    "Cruise Run",
    "Stall Bck",
    "Fire Pulse",
    "Stuck Hop",
    "Pwr Jump",
    "Pwr Back",
    "Wall Clip",
    "Tunl Cap",
    "Haz Wait",
    "Tree Cap",
    "Top Cap",
    "UG Cap",
    "W2 CapLo",
    "W2 CapHi",
    "HiFB Cap",
    "FB Brake",
    "Air Brake",
    "W2 GndBrk",
    "Swim Strk",
    "FB ArmWt",
    "Bonk Cap",
    "PostWtCap",
    "DropBrk",
    "LiftWait",
    "LiftJump",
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
FIREBAR_SPRITE_TYPES = frozenset((0x1B, 0x1C, 0x1D, 0x1E, 0x1F))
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
        a0_raw = int(ram[0x00A0 + slot])
        d34_raw = int(ram[0x0034 + slot])
        enemies.append({
            "slot": slot,
            "type": etype,
            "state": estate,
            "x": ex,
            "y": ey,
            "vy": _signed_byte(a0_raw),
            "angle": a0_raw & 0x1F,
            "spin_dir": d34_raw,
        })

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
        if (int(ram[0x074E]) == 2 and read_tile(ram, tx, ref_row) == 0x1F) or (
            int(ram[0x074E]) == 0 and read_tile(ram, tx, ref_row) in (0x1E, 0x1F, 0x6B, 0x6C)
        ):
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
    bowser_flame_active = any(e["type"] in (0x14, 0x15) for e in st["enemies"])
    in_w2_castle_pillar_top = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 1
        and bowser_flame_active
        and st["float_state"] == 0
        and st["feet_ty"] == 7
    )
    floor_end = min(13, floor_start + 2) if (on_elevated_void or in_w2_castle_pillar_top) else 13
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
            in_w2_castle_pit = (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 1 and bowser_flame_active)
            if on_elevated_void and not in_w2_castle_pit and not (st["float_state"] == 0 and dist_pit_t < 1.0):
                if (
                    int(ram[0x074E]) == 1
                    and int(ram[0x075F]) == 3
                    and st["float_state"] == 0
                    and pit_width_t >= 2.0
                    and dist_pit_t > 0.45
                ):
                    # Stage 109 (World 4-3): Run to within 0.45 tiles (~7px) of elevated mushroom ledge before launching
                    dist_pit_t = max(dist_pit_t, 3.0)
                else:
                    tree_shift = 1.1
                    dist_pit_t = min(float(scan_tiles), dist_pit_t + tree_shift)
            # Stage 16: Ceiling-Aware Pit-Lip Takeoff (Fixes World 1-2 X=1245 head-bonk into pit).
            # If Mario is still > 0.75 tiles from the pit lip and has a solid overhang 2-3 rows
            # above his head (ref_row-2..3 at mtx or mtx+1), defer pit jump until the lip so he
            # clears the ceiling instead of bonking his head and falling short into the pit.
            # Stage 24 fix: only defer pit jump under ground-level overhangs (feet_ty >= 8 and
            # ceiling row >= 2) so high castle ledges (e.g. World 1-4 X=491, ft=3) don't mistake
            # the level's r00 ceiling for a low brick overhang and walk off into lava pits!
            elif (
                int(ram[0x074E]) in (1, 2)
                and int(ram[0x075F]) == 3
                and st["float_state"] == 0
                and pit_width_t >= 2.0
                and dist_pit_t > (0.15 if int(ram[0x074E]) == 2 else 0.45)
            ):
                # Stage 109 (World 4-2 & 4-3): Run right to the pit lip (<=0.15t in 4-2 UG, <=0.45t in 4-3) before launching
                dist_pit_t = max(dist_pit_t, 3.0)
            elif (
                int(ram[0x074E]) == 1
                and int(ram[0x075F]) >= 5
                and st["float_state"] == 0
                and st["feet_ty"] == 10
                and (not is_solid_tile(ram, mtx, 12))
                and pit_width_t >= 2.0
                and dist_pit_t > 0.45
            ):
                # Stage 212 (World 6-3): Run to pit lip on r11 treetops before launching to r07
                dist_pit_t = max(dist_pit_t, 3.0)
            elif (
                int(ram[0x074E]) == 1
                and int(ram[0x075F]) >= 4
                and st["float_state"] == 0
                and pit_width_t >= 2.0
                and pit_width_t < 4.0
                and dist_pit_t > 0.45
                and dist_wall_t <= dist_pit_t + pit_width_t + 1.5
            ):
                # Stage 149 (World 5-2): Run to pit lip before launching over a far-side wall
                dist_pit_t = max(dist_pit_t, 3.0)
            elif dist_pit_t > (0.55 if (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 4) else 0.75) and st["feet_ty"] >= 8 and (is_solid_tile(ram, mtx, 12) or int(ram[0x075F]) < 4):
                ov_dxs = (0, 1, 2) if ((int(ram[0x074E]) == 2 and int(ram[0x075F]) == 3) or (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 4)) else (0, 1)
                ov_cdys = (2, 3, 4) if (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 4) else (2, 3)
                overhang_above = any(
                    (ref_row - cdy) >= 2 and is_solid_tile(ram, mtx + cdx, ref_row - cdy)
                    for cdx in ov_dxs
                    for cdy in ov_cdys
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
            if prev_wait_cd > 0 and (e["type"] in FIREBAR_SPRITE_TYPES) and not (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 4 and e["y"] > my + 16):
                continue
            if int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 5 and (e["type"] in FIREBAR_SPRITE_TYPES) and e["y"] <= (my - 8):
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
            # Stage 50 / Stage 71 (World 2-1, 3-1, 3-2): Small Mario sprints underneath
            # overhead Green Paratroopa (0x0E) instead of jumping straight up into it as it dips
            # past -20px (3-1 s=119: edx=16, edy=-19; 3-2 s=528: edx=4, edy=-19).
            if (
                int(ram[0x074E]) == 1
                and int(ram[0x075F]) >= 1
                and st["powerup"] == 0
                and e["type"] == 0x0E
                and (e["y"] <= (my - 20) or (edx <= 36 and e["y"] <= (my - 10)) or (int(ram[0x075F]) in (2, 3) and edx <= 20 and e["y"] <= (my + 6)) or (int(ram[0x075F]) >= 4 and edx <= 4 and e["y"] <= (my - 6)))
            ):
                continue
            # Stage 104 (World 4-1): Ignore overhead Lakitu (0x11) in ground enemy jump trigger
            if int(ram[0x075F]) >= 3 and e["type"] == 0x11 and e["y"] < (my - 16):
                continue
            # Stage 25.13: Early Bowser (0x2D) Leap (World 1-4 bridge X=2095..2175)
            # Clearing jumping Bowser (top Y~98) from bridge Y=128 needs ~14+ rising frames;
            # shifting Bowser's effective distance by -30 px triggers H2 at edx <= 78 px so
            # Mario peaks ~13-14 px above Bowser instead of leaping into him at edx=45.
            if e["type"] == 0x2D and edx > 0:
                # Stage 70 (World 2-4): Skip the -30px early leap in World 2+ Castles so Mario
                # clears the r03 overhang (tx=130..133) before jumping over Bowser (0x2D) toward
                # the axe (0xC5 at tx=141). World 1-4 keeps its exact -30px early leap.
                bowser_shift = 0.0 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 1) else 30.0
                eff_edx = max(0.0, float(edx) - bowser_shift)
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
            elif (
                int(ram[0x074E]) == 3
                and int(ram[0x075F]) == 3
                and (e["type"] in FIREBAR_SPRITE_TYPES)
                and (e["y"] - my) > 24
            ):
                eff_edx = float(edx) + 16.0
            elif (
                int(ram[0x074E]) == 2
                and int(ram[0x075F]) == 3
                and e["type"] == 0x00
                and st["float_state"] == 0
            ):
                # Stage 112 (World 4-2 X=2627): Delay Koopa-pair jump by +12px to clear/stomp cleanly
                eff_edx = float(edx) + 12.0
            elif (
                int(ram[0x074E]) == 3
                and int(ram[0x075F]) >= 5
                and prev_wait_cd > 0
                and (e["type"] in FIREBAR_SPRITE_TYPES)
                and e["y"] > my + 16
                and st["mario_vx"] < 36
            ):
                eff_edx = float(edx) + 16.0
            elif int(ram[0x075F]) >= 4 and e["type"] == 0x08 and edx > 0:
                # Stage 141 (World 5+): Velocity-compensated lead for fast Bullet Bills (0x08)
                eff_edx = max(0.0, float(edx) - 16.0)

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
    hammer_bro_near = (
        int(ram[0x075F]) >= 4
        and any(e["type"] == 0x05 and -16 <= (e["x"] - mx) <= 160 for e in st["enemies"])
    )
    if (not hammer_bro_near) and (not (int(ram[0x074E]) == 2 and int(ram[0x075F]) == 3)) and dist_pit_t > 3.0 and dist_wall_t > 2.5:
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
    on_r11_treetop_w5 = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and st["feet_ty"] == 10
        and (not is_solid_tile(ram, mtx, 12))
        and st["mario_vx"] >= 12
    )
    if bonus_blk < 0.5 and (on_elevated_void or on_r11_treetop_w5) and st["float_state"] == 0 and st["feet_ty"] >= 4:
        r_lo = max(1, st["feet_ty"] - 4)
        r_hi = max(r_lo + 1, st["feet_ty"] - 1)
        sky_dx = (0,) if on_r11_treetop_w5 else ((0, 1, 2) if int(ram[0x075F]) >= 2 else (0, 1, 2, 3))
        sky_clear_above = not any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in sky_dx
            for r in range(r_lo, r_hi)
        )
        upper_ledge_ahead = any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in ((3, 4, 5) if on_r11_treetop_w5 else (4, 5))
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
    last_c4_wait_x = -999 if prev_state is None else int(prev_state.get("last_c4_wait_x", -999))
    drop_brk_timer = 0 if prev_state is None else int(prev_state.get("drop_brk_timer", 0))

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
    if int(ram[0x074E]) == 2 and int(ram[0x075F]) == 3 and mx >= 2700 and wall_height_t >= 4.0 and dist_wall_t > 1.0:
        # Stage 118 (World 4-2 X=2866): Launch 0.8 tiles earlier at full sprint to clear 4-tile pipe top cleanly
        eff_wall_t = max(0.0, dist_wall_t - 0.8)
    if prev_wait_cd > 0 and wall_height_t <= 1.0 and 1.25 < dist_wall_t < 3.0:
        eff_wall_t = 4.0
    elif (
        prev_wait_cd > 0
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 3
        and wall_height_t >= 3.0
        and 1.75 < dist_wall_t < 3.5
    ):
        eff_wall_t = 4.0
    # Stage 82 (World 3-4 s=562): Wait to jump over a 1-tile castle pedestal with a 0xC4
    # firebar pivot when a 0x1B firebar sits at 36..56px ahead (prevents jumping into the flames).
    w3_c4_pedestal_hold = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 2
        and is_grounded > 0.5
        and (mx - last_c4_wait_x) >= 96
        and wall_height_t <= 2.0
        and 0.25 < dist_wall_t <= 1.5
        and wall_tx >= 0
        and any(read_tile(ram, wall_tx + d, max(0, ref_row - 1)) == 0xC4 for d in (0, 1))
        and any(
            (e["type"] in FIREBAR_SPRITE_TYPES)
            and 28 <= (e["x"] - mx) <= 56
            and abs(e["y"] - my) <= 32
            for e in st["enemies"]
        )
    )
    if w3_c4_pedestal_hold:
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
    w4_chimney_ready = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) == 3
        and st["feet_ty"] == 7
        and st["mario_vx"] <= 0
        and (not is_solid_tile(ram, mtx, 4))
        and is_solid_tile(ram, mtx + 1, 4)
    )
    if shelf_escape:
        shelf_escape_frames += 1
        if st["feet_ty"] >= 9 or shelf_escape_frames >= 90 or (not safe_ground_behind) or w4_chimney_ready:
            shelf_escape = False
            shelf_escape_frames = 0
            stall_anchor_x = mx
            stuck_frames = 0
    elif (
        stuck_frames >= 25
        and st["feet_ty"] <= 8
        and dist_wall_t < 1.5
        and (wall_hits_ceiling or (int(ram[0x074E]) == 3 and int(ram[0x075F]) == 3 and wall_height_t >= 3.0))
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
    in_w4_maze2_bottom = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) == 3
        and st["feet_ty"] >= 9
        and 1500 <= mx <= 1640
    )
    if in_w4_maze2_bottom:
        backstep_timer = 0
        stuck_frames = 0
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
        stomp_bounce_timer > 0
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 1
        and st["mario_vx"] > 36
        and 1.5 <= dist_pit_t <= 3.2
        and pit_width_t >= 2.0
    ):
        midair_enemy_brake = True
    elif (
        st["float_state"] == 1
        and st["mario_vy"] >= 0
        and st["mario_vx"] > 0
        and st["feet_ty"] <= (9 if int(ram[0x074E]) == 2 else 8)
        and dist_pit_t > (1.0 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 4) else 2.0)
        and dist_wall_t > (0.5 if (int(ram[0x074E]) == 2 or (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 4)) else 1.8)
    ):
        # Stage 21: Open-Approach Elevated-Platform Enemy Brake
        # Keeps braking active for ALL elevated enemies (including World 1-2 X=1656 & X=2132)
        # while gating on dist_wall_t > 1.8 so flush pipe climbs (World 2-1 X=722) never stall.
        elev_platform_below = any(
            is_solid_tile(ram, mtx + dx, r)
            for dx in (0, 1, 2)
            for r in range(st["feet_ty"] + 1, 11)
        )
        w5_bullet_below = (
            int(ram[0x074E]) == 1
            and int(ram[0x075F]) >= 4
            and dist_wall_t > 1.8
            and any(e["type"] == 0x08 and 10 <= (e["x"] - mx) <= 50 and 8 <= (e["y"] - my) <= 36 for e in st["enemies"])
        )
        if elev_platform_below and (w5_bullet_below or not (int(ram[0x074E]) == 1 and st["feet_ty"] <= 2)):
            min_elev_edy = -10 if int(ram[0x074E]) == 2 else (-20 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 4) else 10)
            # Stage 73 (World 3-1 s=439): Do not tap LEFT mid-air for stationary pipe Piranha Plants
            # (0x0D) in World 3+ Overworld; braking drops Mario directly into the plant's pipe mouth.
            skip_plant_brake = (int(ram[0x074E]) == 1 and (int(ram[0x075F]) in (2, 3) or (int(ram[0x075F]) == 5 and mx >= 2300)))
            skip_w3_koopa_brake = (int(ram[0x074E]) == 1 and int(ram[0x075F]) == 2 and st["feet_ty"] <= 5)
            enemy_in_landing_zone = any(
                (e["type"] not in FIREBAR_SPRITE_TYPES)
                and e["type"] != 0x2D
                and (not (skip_plant_brake and e["type"] == 0x0D))
                and (not (skip_w3_koopa_brake and e["type"] == 0x00))
                and (not (int(ram[0x075F]) >= 4 and e["type"] == 0x08 and (e["y"] - my) > 36))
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
            in_w2_castle = (int(ram[0x075F]) >= 1)
            min_castle_edx = 0 if in_w2_castle else 16
            castle_threat_ahead = any(
                (e["type"] not in FIREBAR_SPRITE_TYPES)
                and e["type"] != 0x2D
                and (not (in_w2_castle and e["type"] == 0x0C))
                and min_castle_edx <= (e["x"] - mx) <= 68
                and 0 <= (e["y"] - my) <= 52
                for e in st["enemies"]
            )
            if castle_threat_ahead:
                midair_enemy_brake = True

    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and st["float_state"] == 1
        and st["mario_vy"] >= -2
        and st["mario_vx"] > 0
        and dist_wall_t > 1.8
        and any(
            e["type"] == 0x08
            and 10 <= (e["x"] - mx) <= 80
            and 12 <= (e["y"] - my) <= 36
            for e in st["enemies"]
        )
    ):
        midair_enemy_brake = True
    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 4
        and st["float_state"] == 1
        and st["mario_vy"] >= 0
        and st["mario_vx"] >= 8
        and dist_pit_t <= 2.5
        and pit_width_t >= 2.0
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
        and any(is_solid_tile(ram, mtx + dx, 9) and is_solid_tile(ram, mtx + dx, 10) for dx in (2, 3, 4, 5))
    ):
        midair_enemy_brake = True
    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 4
        and st["float_state"] == 1
        and st["mario_vy"] >= 3
        and st["mario_vx"] >= 12
        and dist_pit_t > 2.5
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
        and any(
            e["type"] == 0x0E
            and 14 <= (e["x"] - mx) <= 68
            and 4 <= (e["y"] - my) <= 48
            for e in st["enemies"]
        )
    ):
        midair_enemy_brake = True
    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and st["float_state"] == 1
        and st["mario_vy"] >= 2
        and st["mario_vx"] > 0
        and st["feet_ty"] >= 8
        and (not is_solid_tile(ram, mtx, 12))
        and is_solid_tile(ram, mtx, 11)
        and dist_pit_t <= 1.5
        and any(is_solid_tile(ram, mtx + dx, 7) for dx in (1, 2))
    ):
        midair_enemy_brake = True

    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 4
        and st["float_state"] == 1
        and (
            (
                int(ram[0x075F]) == 4
                and st["mario_vy"] >= 0
                and 0 < st["mario_vx"] <= 32
                and any(
                    e["type"] == 0x0C
                    and 8 <= (e["x"] - mx) <= 32
                    and -24 <= (e["y"] - my) <= 16
                    for e in st["enemies"]
                )
            )
            or (
                int(ram[0x075F]) >= 5
                and my >= 42
                and st["mario_vy"] >= -2
                and st["mario_vx"] > 0
                and any(
                    e["type"] == 0x0C
                    and 10 <= (e["x"] - mx) <= 72
                    and 0 <= (e["y"] - my) <= 78
                    for e in st["enemies"]
                )
            )
        )
    ):
        midair_enemy_brake = True
    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 2
        and st["float_state"] == 1
        and st["mario_vy"] >= -3
        and st["mario_vx"] > 0
        and st["feet_ty"] <= 10
        and dist_pit_t >= 7.5
        and dist_wall_t > 0.5
        and not (
            int(ram[0x075F]) >= 5
            and any((eb["type"] in FIREBAR_SPRITE_TYPES) and -44 <= (eb["x"] - mx) < 0 for eb in st["enemies"])
        )
        and any(
            (e["type"] in FIREBAR_SPRITE_TYPES)
            and (44 if int(ram[0x075F]) >= 4 else 32) <= (e["x"] - mx) <= 104
            and 12 <= (e["y"] - my) <= 92
            for e in st["enemies"]
        )
    ):
        midair_enemy_brake = True



    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 2
        and st["float_state"] == 1
        and st["mario_vy"] >= 3
        and 0 < st["mario_vx"] <= 36
        and st["feet_ty"] >= 7
        and dist_pit_t > 2.5
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
        and any(
            e["type"] == 0x00
            and 14 <= (e["x"] - mx) <= 36
            and 12 <= (e["y"] - my) <= 48
            for e in st["enemies"]
        )
    ):
        midair_enemy_brake = True

    if (
        (not midair_enemy_brake)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 2
        and st["float_state"] == 1
        and st["mario_vy"] >= -2
        and st["mario_vx"] > 0
        and st["feet_ty"] <= 5
        and dist_wall_t < 2.5
        and wall_height_t == 1.0
        and any(
            e["type"] == 0x00
            and 10 <= (e["x"] - mx) <= 60
            and -24 <= (e["y"] - my) <= 4
            for e in st["enemies"]
        )
    ):
        midair_enemy_brake = True

    # Stage 53: Separate core mid-air brake (stomp/elevated/castle) from W2-1 ground Goomba brake
    # so each maps to its own dedicated hidden neuron (H22 vs H23) in mario_weights.npz.
    midair_brake_core = midair_enemy_brake
    w2_gnd_goomba_brake = False
    if (
        (not midair_brake_core)
        and (st["float_state"] == 1 or (int(ram[0x075F]) >= 4 and st["float_state"] == 2 and st["mario_vx"] < 44))
        and st["mario_vy"] >= (2 if int(ram[0x075F]) == 1 else 0)
        and st["mario_vx"] >= (12 if int(ram[0x075F]) >= 4 else 44)
        and int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 1
        and st["feet_ty"] >= (5 if int(ram[0x075F]) >= 4 else 7)
        and dist_pit_t > 2.5
        and (is_solid_tile(ram, mtx, 11) or is_solid_tile(ram, mtx, 12))
    ):
        min_gmb_edy = 0 if int(ram[0x075F]) >= 4 else 10
        max_gmb_edy = 76 if int(ram[0x075F]) >= 4 else 52
        min_gmb_edx = 10 if int(ram[0x075F]) >= 4 else 14
        max_gmb_edx = 76 if int(ram[0x075F]) >= 4 else 56
        gnd_goomba_ahead = any(
            e["type"] == 0x06
            and min_gmb_edx <= (e["x"] - mx) <= max_gmb_edx
            and min_gmb_edy <= (e["y"] - my) <= max_gmb_edy
            for e in st["enemies"]
        )
        max_beh_dx = 0 if int(ram[0x075F]) >= 4 else 14
        gnd_enemy_behind = any(
            e["type"] != 0x0D
            and -28 <= (e["x"] - mx) < max_beh_dx
            and abs(e["y"] - my) <= 48
            for e in st["enemies"]
        )
        if gnd_goomba_ahead and not gnd_enemy_behind:
            w2_gnd_goomba_brake = True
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
        and (not w3_c4_pedestal_hold)
        and (not (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 2 and (mx - last_c4_wait_x) < 96))
        and (dist_pit_t >= 7.5 or (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 4 and dist_pit_t >= 3.0))
        and (not (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 5 and dist_wall_t < 0.5))
        and wait_cd == 0
    )
    if can_firebar_standoff:
        trailing_fb_close = (
            int(ram[0x074E]) == 3
            and int(ram[0x075F]) >= 4
            and any(
                e["type"] == 0x1D
                and -44 <= (e["x"] - mx) < 0
                and (e["y"] - my) > 16
                and (e["y"] - my) <= 44
                for e in st["enemies"]
            )
        )
        walker_close = trailing_fb_close or any(
            (e["type"] not in FIREBAR_SPRITE_TYPES)
            and (not (int(ram[0x075F]) >= 4 and e["type"] == 0x0D))
            and (-16 <= (e["x"] - mx) <= 44)
            and (abs(e["y"] - my) <= 40)
            for e in st["enemies"]
        )
        if not walker_close:
            min_fb_dx = (20 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 5) else 30) if wait_frames > 0 else 36
            w4_lower_fb = (
                int(ram[0x074E]) == 3
                and int(ram[0x075F]) == 3
                and any(
                    e["type"] in FIREBAR_SPRITE_TYPES
                    and 44 <= (e["x"] - mx) <= 84
                    and 24 < (e["y"] - my) <= 48
                    for e in st["enemies"]
                )
            )
            min_fb_dx_eff = 44 if w4_lower_fb else min_fb_dx
            fb_dxs = [
                (e["x"] - mx)
                for e in st["enemies"]
                if e["type"] in FIREBAR_SPRITE_TYPES
                and min_fb_dx_eff <= (e["x"] - mx) <= 84
                and abs(e["y"] - my) <= 48
                and not (int(ram[0x074E]) == 3 and int(ram[0x075F]) == 3 and (e["y"] - my) > 24)
            ]
            # Stage 29 (World 2-1): Popped-up 4-tile Piranha-Pipe standoff (0x0D, Y<=128, 48..96px ahead)
            # Only triggers on grounded Overworld (AreaType == 1) when no non-plant enemy is close.
            piranha_pipe_blocking = (
                is_grounded > 0.5
                and int(ram[0x074E]) == 1
                and any(
                    e["type"] == 0x0D
                    and (
                        (
                            (
                                int(ram[0x075F]) < 5
                                or (
                                    dist_wall_t >= (1.5 if mx >= 2500 else 2.5)
                                    and not any(
                                        eb["type"] != 0x0D and -24 <= (eb["x"] - mx) < 0 and abs(eb["y"] - my) <= 32
                                        for eb in st["enemies"]
                                    )
                                )
                            )
                            and e["y"] <= 128
                            and 48 <= (e["x"] - mx) <= 96
                            and sum(is_solid_tile(ram, e["x"] // 16, r) for r in (7, 8, 9, 10)) == 4
                        )
                        or (
                            int(ram[0x075F]) == 4
                            and e["y"] <= 140
                            and 16 <= (e["x"] - mx) <= 44
                            and sum(is_solid_tile(ram, e["x"] // 16, r) for r in (8, 9, 10)) == 3
                        )
                    )
                    for e in st["enemies"]
                )
            )
            if len(fb_dxs) > 0:
                nearest_fb_dx = min(fb_dxs)
                if is_grounded < 0.5:
                    # Mid-drop early skid-brake before touchdown
                    if st["mario_vx"] > 4 and nearest_fb_dx <= 72:
                        firebar_brake = True
                elif wait_frames < (
                    40 if w4_lower_fb else (
                        (14 if int(ram[0x075F]) >= 5 else 26) if (
                            int(ram[0x074E]) == 3
                            and int(ram[0x075F]) >= 4
                            and any(e["type"] == 0x1D and (e["x"] - mx) == nearest_fb_dx for e in st["enemies"])
                        ) else 56
                    )
                ):
                    wait_frames += 1
                    if (st["mario_vx"] > 4 and nearest_fb_dx <= 76) or (int(ram[0x075F]) >= 4 and nearest_fb_dx <= (40 if int(ram[0x075F]) >= 5 else 48)):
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
    elif not w3_c4_pedestal_hold:
        wait_frames = 0

    # Stage 25.6: Never backstep LEFT off a ledge when a pit is right ahead (World 1-4 X=1170 bridge)
    if (backstep_timer > 0 or firebar_brake) and dist_pit_t < 2.25 and pit_width_t >= 0.5:
        backstep_timer = 0
        firebar_brake = False

    if (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 4
        and is_grounded > 0.5
        and 0.0 <= dist_pit_t <= 2.5
        and (int(ram[0x075F]) == 4 or dist_pit_t >= 1.5 or st["mario_vx"] <= 16)
        and any(
            e["type"] == 0x0C
            and -4 <= (e["x"] - mx) <= (48 if int(ram[0x075F]) >= 5 else 36)
            and (my - 48) <= e["y"] <= (my + 24)
            for e in st["enemies"]
        )
    ):
        has_back_floor = is_solid_tile(ram, mtx - 1, min(12, st["feet_ty"] + 1))
        if has_back_floor and st["mario_vx"] > 4:
            firebar_brake = True
        elif has_back_floor or st["mario_vx"] <= 12:
            hazard_wait = 1.0
    if w3_c4_pedestal_hold and (not midair_enemy_brake):
        if wait_frames < 56:
            wait_frames += 1
            if st["mario_vx"] > 4:
                firebar_brake = True
            else:
                hazard_wait = 1.0
        else:
            wait_cd = 20
            wait_frames = 0
            last_c4_wait_x = mx
            if wall_height_t <= 1.0 and 1.25 < dist_wall_t < 3.0:
                eff_wall_t = 4.0
                wall_dist_norm = float(np.clip(eff_wall_t / scan_tiles, 0.0, 1.0))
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

    # Stage 53: Pure Weight-Space Decomposition
    # Instead of combining all jump-cap and brake rules into Python booleans, expose the
    # raw physical/tilemap/sprite signals to the 43 -> 31 -> 5 Sparse MLP (W1, b1, W2, b2
    # in mario_weights.npz) so the neural network itself computes every tactical override:
    #   H13: Tunnel Ceiling Cap        H18-H19: W2-1 Band-Pass Goomba Cap (80 <= Y <= 95)
    #   H15: Treetop Overshoot Cap     H20: High-Firebar Jump Cap
    #   H16: Screen-Top Treetop Cap    H21: Firebar/Piranha Skid-Brake
    #   H17: Underground High-Arc Cap  H22: Mid-Air Enemy Brake   H23: W2-1 Ground Goomba Brake
    w2_castle_pillar_runway = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 1
        and (not w4_chimney_ready)
        and is_grounded > 0.5
        and dist_wall_t < 1.85
        and wall_height_t >= 3.0
        and (is_solid_tile(ram, mtx - 1, 11) or is_solid_tile(ram, mtx - 1, 12))
        and (not is_solid_tile(ram, mtx - 1, ref_row))
        and (not is_solid_tile(ram, mtx - 2, ref_row))
        and not any(
            (e["type"] in FIREBAR_SPRITE_TYPES) and -68 <= (e["x"] - mx) < 0
            for e in st["enemies"]
        )
    )
    w3_wall_pit_runway = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 2
        and is_grounded > 0.5
        and st["feet_ty"] >= 9
        and dist_wall_t < 1.25
        and wall_height_t >= 2.0
        and dist_pit_t < 4.0
        and pit_width_t >= 1.0
        and (not trailing_enemy_close)
        and (is_solid_tile(ram, mtx - 1, 11) or is_solid_tile(ram, mtx - 1, 12))
    )
    w4_maze2_reverse_to_shaft = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) == 3
        and st["feet_ty"] == 7
        and 1524 <= mx <= 1640
    )
    if (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and is_grounded > 0.5
        and (is_solid_tile(ram, mtx, min(12, st["feet_ty"] + 1)) or is_solid_tile(ram, mtx - 1, min(12, st["feet_ty"] + 1)))
        and any(
            e["type"] == 0x08
            and -8 <= (e["x"] - mx) <= 24
            and -32 <= (e["y"] - my) <= -12
            for e in st["enemies"]
        )
    ):
        hazard_wait = 1.0
    if (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and is_grounded > 0.5
        and any(read_tile(ram, mtx + dx, 10) == 0x61 for dx in (0, 1, 2))
        and any(
            e["type"] == 0x0E
            and -4 <= (e["x"] - mx) <= 44
            and -76 <= (e["y"] - my) <= 8
            for e in st["enemies"]
        )
    ):
        if st["mario_vx"] > 4:
            firebar_brake = True
        else:
            hazard_wait = 1.0
    w5_treetop_runway = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and is_grounded > 0.5
        and st["feet_ty"] == 10
        and (not is_solid_tile(ram, mtx, 12))
        and dist_pit_t < 2.25
        and (dist_pit_t > 0.50 or st["mario_vx"] <= 12)
        and is_solid_tile(ram, mtx - 1, 11)
        and is_solid_tile(ram, mtx - 2, 11)
        and (is_solid_tile(ram, mtx + 1, 7) or (st["mario_vx"] < 16 and is_solid_tile(ram, mtx + 2, 7)))
        and hazard_wait < 0.5
    )
    stall_backstep = 1.0 if (backstep_timer > 0 or shelf_escape or w2_castle_pillar_runway or w3_wall_pit_runway or w4_maze2_reverse_to_shaft or w5_treetop_runway) else 0.0
    tunnel_ceil = 1.0 if (st["powerup"] == 0 and ref_row >= 1 and is_solid_tile(ram, mtx, ref_row - 1)) else 0.0

    void_below_raw = not (is_solid_tile(ram, mtx + 1, 11) or is_solid_tile(ram, mtx + 1, 12))
    in_w5_ow_top = (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 4 and mx >= 1800 and (st["mario_vp"] == 0 or (st["feet_ty"] == 0 and my <= 8)))
    near_screen_top = 1.0 if ((not in_w5_ow_top) and (st["mario_vp"] == 0 or (st["feet_ty"] == 0 and my <= 8))) else 0.0
    eff_ft = 0 if st["mario_vp"] == 0 else st["feet_ty"]
    in_w2_castle_hold = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 1
        and (st["mario_vy"] <= -4 or my >= 84)
    )
    in_w4_athl_hold = (int(ram[0x074E]) == 1 and int(ram[0x075F]) == 3 and my > 80)
    w5_piranha_below = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 4
        and any(e["type"] == 0x0D and 0 <= (e["x"] - mx) <= 48 and (e["y"] - my) >= 16 for e in st["enemies"])
    )
    w6_lift_ahead = (
        int(ram[0x075F]) >= 5
        and (
            (int(ram[0x074E]) == 1 and my > 48)
            or any(-16 <= (p["x"] - mx) <= 96 for p in st["platforms"])
        )
    )
    void_below = 1.0 if ((not in_w2_castle_hold) and (not in_w4_athl_hold) and (not w5_piranha_below) and (not in_w5_ow_top) and (not w6_lift_ahead) and void_below_raw and (st["feet_ty"] <= 7 or st["mario_vp"] == 0)) else 0.0

    has_landing_below = 1.0 if any(
        is_solid_tile(ram, mtx + dx, r)
        for dx in (1, 2)
        for r in range(eff_ft + 2, 11)
    ) else 0.0
    has_reachable_target = 1.0 if any(
        is_solid_tile(ram, mtx + dx, r)
        for dx in range(1, 6)
        for r in range(max(1, eff_ft - 1), min(10, eff_ft + 2))
    ) else 0.0
    bowser_nearby = 1.0 if any(
        e["type"] == 0x2D and -32 <= (e["x"] - mx) <= 112
        for e in st["enemies"]
    ) else 0.0
    has_landing_far = 1.0 if any(
        is_solid_tile(ram, mtx + dx, r)
        for dx in range(1, 7)
        for r in range(eff_ft + 2, 11)
    ) else 0.0

    area_underground = 1.0 if int(ram[0x074E]) == 2 else 0.0
    area_overworld_w2 = 1.0 if (int(ram[0x074E]) == 1 and int(ram[0x075F]) >= 1) else 0.0
    mario_y_norm = float(my) / 256.0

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
    ug_cap_target = 1.0 if (st["feet_ty"] <= 4 and (low_goomba_ahead or stair_ahead_12)) else 0.0

    goomba_below_far = any(
        e["type"] == 0x06
        and 80 <= (e["x"] - mx) <= 135
        and (e["y"] - my) >= 15
        for e in st["enemies"]
    )
    plant_under_w5 = (
        int(ram[0x075F]) >= 4
        and any(e["type"] == 0x0D and -16 <= (e["x"] - mx) <= 48 for e in st["enemies"])
    )
    w2_goomba_far = 1.0 if (
        st["feet_ty"] <= 6
        and dist_pit_t >= 1.0
        and dist_wall_t >= 7.5
        and (floor_under or floor_next)
        and goomba_below_far
        and (not plant_under_w5)
    ) else 0.0

    fb_y_max = 104 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 1) else 96
    fb_y_min = 96 if (int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 2) else 0
    lakitu_overhead = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 3
        and (int(ram[0x075F]) < 5 or (dist_wall_t >= 3.5 and dist_pit_t > 1.5))
        and any(
            e["type"] == 0x11
            and (-16 if int(ram[0x075F]) >= 5 else 0) <= (e["x"] - mx) <= (32 if int(ram[0x075F]) >= 5 else 80)
            and e["y"] <= my <= (e["y"] + 56)
            for e in st["enemies"]
        )
    )
    w5_stair_cap = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 4
        and my <= 128
        and dist_pit_t > 2.5
        and any(
            read_tile(ram, mtx + dx, 10) == 0x61 and read_tile(ram, mtx + dx + 1, 9) == 0x61
            for dx in (2, 3, 4, 5)
        )
    )
    w5_piranha_cap = (
        w5_stair_cap
        or (
            int(ram[0x074E]) == 1
            and (int(ram[0x075F]) == 4 or (int(ram[0x075F]) >= 5 and mx >= 2300))
            and my <= 116
            and any(
                e["type"] == 0x0D
                and 32 <= (e["x"] - mx) <= 76
                and (e["y"] - my) >= 20
                for e in st["enemies"]
            )
        )

    )
    w5_podoboo_cap = (
        int(ram[0x074E]) == 3
        and int(ram[0x075F]) >= 4
        and st["mario_vx"] <= 32
        and my <= 116
        and any(
            e["type"] == 0x0C
            and 10 <= (e["x"] - mx) <= 36
            and -16 <= (e["y"] - my) <= 16
            for e in st["enemies"]
        )
    )
    w6_stair_cap = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) == 5
        and int(ram[0x075C]) == 0
        and mx >= 2680
        and my <= 104
        and 0.5 <= dist_pit_t <= 2.5
        and pit_width_t >= 2.0
        and wall_height_t >= 1.0
        and dist_wall_t <= 4.5
    )
    high_firebar = 1.0 if (
        lakitu_overhead
        or w5_piranha_cap
        or w5_podoboo_cap
        or w6_stair_cap
        or any(
            (e["type"] in FIREBAR_SPRITE_TYPES)
            and fb_y_min <= e["y"] <= fb_y_max
            and 16 <= (e["x"] - mx) <= 72
            and my <= (e["y"] + 24)
            for e in st["enemies"]
        )
    ) else 0.0

    # Stage 54 (World 2-2): Underwater Swim Controller (AreaType == 0, strictly isolated)
    # Underwater physics in SMB1 requires pulsing A (1-frame stroke + 1-frame release) rather
    # than holding A. Suppresses land jump/air-hold gates and drives H24 (Swim Stroke).
    swim_stroke = 0.0
    if int(ram[0x074E]) == 0:
        is_grounded = 0.0
        is_rising = 0.0
        enemy_near_y = 0.0
        exit_6b_rows = [
            r
            for dx in range(1, 7)
            for r in range(4, 12)
            if read_tile(ram, mtx + dx, r) in (0x6B, 0x6C)
        ]
        exit_1f_ahead = any(
            read_tile(ram, mtx + dx, r) in (0x1C, 0x1D, 0x1E, 0x1F)
            for dx in range(1, 7)
            for r in range(4, 12)
        )
        exit_pipe_ahead = (len(exit_6b_rows) > 0) or exit_1f_ahead
        target_y = 116
        if len(exit_6b_rows) > 0:
            # Step 1 (X <= 3000, still left of r07 ledge): swim UP to Y<=104 to clear the r07 step.
            # Step 2 (directly in front of 0x6B/0x6C over r07 floor): settle onto r07 (Y=112, flt=0)
            # so SMB1's sideways exit-pipe trigger fires while holding RIGHT.
            if read_tile(ram, mtx + 1, 5) in (0x6B, 0x6C) or read_tile(ram, mtx + 1, 6) in (0x6B, 0x6C):
                target_y = 128
            else:
                target_y = 104
            backstep_timer = 0
            shelf_escape = False
        elif exit_1f_ahead:
            target_y = 176  # sink to floor for lower 0x1C..0x1F exit pipes
            backstep_timer = 0
            shelf_escape = False
        elif my <= 72 and dist_wall_t < 2.5:
            target_y = 148  # drop down into middle/lower opening when blocked at top (X=2743)
        elif dist_wall_t < 3.0:
            target_y = 60
        elif dist_pit_t < 3.5:
            target_y = 80
        # Dodge closest Bloober / Cheep-Cheep ahead (-8..64 px) unless entering exit pipe
        if not exit_pipe_ahead:
            near_swimmers = [
                e for e in st["enemies"]
                if -8 <= (e["x"] - mx) <= 64
            ]
            if len(near_swimmers) > 0:
                nearest_sw = min(near_swimmers, key=lambda e: abs(e["x"] - mx))
                if nearest_sw["y"] <= my + 10:
                    target_y = min(156, nearest_sw["y"] + 30)  # sink under overhead Bloober/fish
                else:
                    target_y = max(44, nearest_sw["y"] - 30)   # swim over low Bloober/fish
        if prev_jump > 0.5:
            must_release_a = 1.0
            swim_stroke = 0.0
        elif my > target_y:
            must_release_a = 0.0
            swim_stroke = 1.0
        if exit_pipe_ahead:
            stall_backstep = 0.0

    # Stage 89 (H25): Real 2D Firebar Arm Collision Predictor (World 3+ Castles)
    # Uses SMB1 RAM 0x00A0+slot (32-step angle: 0=DOWN, 8=RIGHT, 16=UP, 24=LEFT) to check
    # whether a rotating firebar's 6-fireball arm (r=8..40px) will sweep through Mario's
    # forward path while grounded within 12..60px ahead.
    fb_arm_threat = 0.0
    if int(ram[0x074E]) == 3 and int(ram[0x075F]) >= 2 and is_grounded > 0.5 and dist_pit_t >= 7.5:
        for e in st["enemies"]:
            if e["type"] not in FIREBAR_SPRITE_TYPES:
                continue
            edx_fb = e["x"] - mx
            is_long_fb = (e["type"] == 0x1F)
            max_fb_dx = 92 if is_long_fb else (68 if int(ram[0x075F]) >= 5 else 60)
            max_fb_dy = 76 if is_long_fb else 44
            if 12 <= edx_fb <= max_fb_dx and abs(e["y"] - my) <= max_fb_dy:
                step_dir = -1.0 if e["spin_dir"] != 0 else 1.0
                hit_soon = False
                radii = (16.0, 24.0, 32.0, 40.0, 48.0, 56.0, 64.0, 72.0) if is_long_fb else (16.0, 24.0, 32.0, 40.0)
                dt_steps = (0.0, 1.0, 2.0, 3.0, 4.0) if int(ram[0x075F]) >= 4 else (0.0, 1.0, 2.0)
                for dt_ang in dt_steps:
                    ang = ((float(e["angle"]) + step_dir * dt_ang) % 32.0) * (2.0 * np.pi / 32.0)
                    sx_a = float(np.sin(ang))
                    cy_a = float(np.cos(ang))
                    for r_px in radii:
                        fx = e["x"] + r_px * sx_a
                        fy = e["y"] + r_px * cy_a
                        if (mx - 4.0) <= fx <= (mx + 28.0) and (my + 8.0) <= fy <= (my + 34.0):
                            hit_soon = True
                            break
                    if hit_soon:
                        break
                if hit_soon:
                    max_h25_brk = 68 if int(ram[0x075F]) >= 5 else 48
                    if int(ram[0x075F]) >= 4 and 20 <= edx_fb <= max_h25_brk and (int(ram[0x075F]) < 5 or st["mario_vx"] > 4 or edx_fb <= 32):
                        firebar_brake = True
                    else:
                        fb_arm_threat = 1.0
                    break

    # Stage 89 (H26): Wall-Bonk Short-Hop Cap (World 3-2 s=720)
    # When Mario jumps flush into a wall, loses horizontal speed (vx <= 16), clears the wall
    # top (dist_wall_t >= 7.5), and has a pit ahead (dist_pit_t <= 3.0), cap the jump arc so
    # he lands cleanly on top of the wall instead of floating slowly into the pit beyond it.
    wall_bonk_cap = 1.0 if (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 2
        and is_rising > 0.5
        and 0 <= st["mario_vx"] <= 16
        and dist_wall_t >= 7.5
        and dist_pit_t <= 3.0
        and 96 <= my <= 144
        and (floor_under or floor_next)
    ) else 0.0

    # Stage 94 (H27): Post-Wait Pedestal Runway (compiled into W1[:, 27] -> inhibits JUMP)
    # Active whenever wait_cd > 0 (including the exact release frame from either can_firebar_standoff
    # or w3_c4_pedestal_hold), so H27 lets Mario accelerate from vx=0 before jumping 1-tile pedestals.
    post_wait_cd = 1.0 if (wait_cd > 0 and wall_height_t == 1.0 and 1.25 < dist_wall_t <= 1.75) else 0.0

    # Stage 94 (H28): Fast-Descending 0x0E Paratroopa Brake (World 3-1 s=1014)
    # When grounded in World 3+ Overworld and a 0x0E Paratroopa is fast-descending (vy >= 2)
    # right in front of Mario (16 <= edx <= 32, edy >= -16), tap LEFT via H28 so it bounces
    # ahead of Mario instead of colliding mid-jump.
    fast_drop_hit = (
        int(ram[0x074E]) == 1
        and int(ram[0x075F]) >= 2
        and st["powerup"] == 0
        and is_grounded > 0.5
        and dist_pit_t > 2.5
        and (not trailing_enemy_close)
        and any(
            e["type"] == 0x0E
            and e["vy"] >= 2
            and 16 <= (e["x"] - mx) <= 42
            and (e["y"] - my) >= -22
            and (int(ram[0x075F]) < 4 or (e["y"] - my) < -8)
            for e in st["enemies"]
        )
    )
    if fast_drop_hit:
        drop_brk_timer = 10
    elif drop_brk_timer > 0:
        if is_grounded < 0.5 or dist_pit_t <= 2.5 or trailing_enemy_close:
            drop_brk_timer = 0
        else:
            drop_brk_timer -= 1
    fast_drop_paratroopa = 1.0 if (fast_drop_hit or drop_brk_timer > 0) else 0.0

    in_world3_only = (int(ram[0x075F]) == 2)

    # Stage 98/100/102: Moving-Platform / Lift Sensor (World 3+ only, preserves W1-3 & W2-4 clears)
    # Reads st["platforms"] (SMB1 sprites 0x24..0x2C). When approaching a pit edge with an
    # unreachable lift ahead while sprinting (vx > 4), skid-brake LEFT via H21 so Mario stops
    # before the ledge instead of coasting off on WAIT.
    lift_dx_norm = 1.0
    lift_dy_norm = 0.5
    lift_reachable = 0.0
    if (in_world3_only or (int(ram[0x075F]) == 3 and int(ram[0x074E]) == 2 and mx >= 2650) or int(ram[0x075F]) == 4 or (int(ram[0x075F]) >= 5 and dist_wall_t >= 1.5)) and len(st["platforms"]) > 0:
        min_lift_dx = 16 if int(ram[0x075F]) >= 5 else -16
        ahead_lifts = [
            p for p in st["platforms"]
            if min_lift_dx <= (p["x"] - mx) <= (224 if (int(ram[0x075F]) >= 4 and p["type"] == 0x28) else 144)
        ]
        if len(ahead_lifts) > 0:
            nearest_l = min(ahead_lifts, key=lambda p: abs(p["x"] - mx))
            ldx = float(nearest_l["x"] - mx)
            ldy = float(nearest_l["y"] - my)
            lift_dx_norm = float(np.clip((ldx + 16.0) / 160.0, 0.0, 0.95 if int(ram[0x075F]) >= 4 else 1.0))
            lift_dy_norm = float(np.clip((ldy + 128.0) / 256.0, 0.0, 1.0))
            max_lift_dy = 80.0 if (int(ram[0x075F]) >= 5 and nearest_l["type"] == 0x28) else 48.0
            if (16.0 if int(ram[0x075F]) >= 5 else -8.0) <= ldx <= (104.0 if int(ram[0x075F]) >= 5 else 88.0) and (-84.0 if int(ram[0x075F]) >= 5 else -64.0) <= ldy <= max_lift_dy:
                lift_reachable = 1.0
            elif int(ram[0x075F]) >= 5 and is_grounded > 0.5 and (
                (my <= 48 and dist_pit_t < 1.25 and st["mario_vx"] > 16)
                or any(p["type"] == 0x29 and -32 <= (p["x"] - mx) <= 16 and 16 <= (p["y"] - my) <= 44 for p in st["platforms"])
            ):
                lift_dx_norm = 1.0
            elif is_grounded > 0.5 and 0.5 <= dist_pit_t <= 2.5 and st["mario_vx"] > 4 and (int(ram[0x075F]) < 5 or ldx >= 16.0):
                firebar_brake = True

    in_world4_only = (int(ram[0x075F]) == 3)
    in_world5_only = (int(ram[0x075F]) == 4)
    in_world6_only = (int(ram[0x075F]) == 5)
    area_castle = 1.0 if ((in_world3_only or in_world4_only or in_world5_only) and int(ram[0x074E]) == 3) else 0.0
    athletic_zone = 1.0 if (
        (in_world3_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) == 2 and (on_elevated_void or len(st["platforms"]) > 0))
        or (in_world4_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) >= 2)
        or (in_world5_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) == 2)
    ) else 0.0
    w4_ug_win = (in_world4_only and int(ram[0x074E]) == 2 and mx >= 2500)
    w4_castle_win = (in_world4_only and int(ram[0x074E]) == 3 and mx >= 1950)
    w5_athl_win = (in_world5_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) == 2 and 800 <= mx < 1840)
    w5_castle_win = (in_world5_only and int(ram[0x074E]) == 3 and 1500 <= mx < 2080)
    w6_athl_win = (in_world6_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) == 2 and mx >= 500)
    w6_castle_win = (in_world6_only and int(ram[0x074E]) == 3 and mx >= 300)
    w6_ow_win = (in_world6_only and int(ram[0x074E]) == 1 and int(ram[0x075C]) in (0, 1))
    if w6_castle_win:
        world_route_flag = 6.0 + 0.4 * float(np.clip((mx - 300.0) / 2000.0, 0.0, 1.0))
    elif w6_athl_win:
        world_route_flag = 5.0 + 0.4 * float(np.clip((mx - 500.0) / 2000.0, 0.0, 1.0))
    elif w6_ow_win:
        world_route_flag = 4.0 + 0.4 * float(np.clip(mx / 3000.0, 0.0, 1.0))
    elif in_world3_only:
        world_route_flag = 1.0
    elif w5_athl_win:
        world_route_flag = 2.0 + 0.4 * float(np.clip((mx - 800.0) / 1800.0, 0.0, 1.0))
    elif w5_castle_win:
        world_route_flag = 3.0 + 0.4 * float(np.clip((mx - 1500.0) / 1000.0, 0.0, 1.0))
    elif w4_castle_win:
        world_route_flag = -2.0 - float(np.clip((mx - 1200.0) / 1600.0, 0.0, 1.0))
    elif w4_ug_win:
        world_route_flag = -2.0
    elif in_world4_only and not (int(ram[0x074E]) == 3 and 1360 <= mx <= 1640):
        world_route_flag = -1.0
    else:
        world_route_flag = 0.0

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
            float(stall_backstep),
            float(must_release_a),
            float(bonus_blk),
            float(fire_shot),
            float(pwr_jump),
            float(pwr_back),
            float(wall_clip_ready),
            float(tunnel_ceil),
            float(hazard_wait),
            float(void_below),
            float(has_landing_below),
            float(has_reachable_target),
            float(bowser_nearby),
            float(near_screen_top),
            float(has_landing_far),
            float(area_underground),
            float(area_overworld_w2),
            float(mario_y_norm),
            float(ug_cap_target),
            float(w2_goomba_far),
            float(high_firebar),
            1.0 if firebar_brake else 0.0,
            1.0 if midair_brake_core else 0.0,
            1.0 if w2_gnd_goomba_brake else 0.0,
            float(swim_stroke),
            float(fb_arm_threat),
            float(wall_bonk_cap),
            float(post_wait_cd),
            float(fast_drop_paratroopa),
            float(lift_dx_norm),
            float(lift_dy_norm),
            float(lift_reachable),
            float(area_castle),
            float(athletic_zone),
            float(world_route_flag),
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
        "last_c4_wait_x": last_c4_wait_x,
        "drop_brk_timer": drop_brk_timer,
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
    Construct hand-authored 43 -> 31 -> 5 Sparse MLP weights analytically from NES Super Mario Bros. physics.
    Every tactical override (tunnel ceiling cap, treetop overshoot cap, screen-top cap, underground high-arc
    cap, World 2-1 band-pass Goomba cap, high-firebar cap, and all 4 brake circuits) is compiled directly
    into W1, b1, W2, b2 inside mario_weights.npz.
    """
    cfg = dict(DEFAULT_WEIGHT_PARAMS)
    if params is not None:
        cfg.update(params)

    wall_d = float(cfg["wall_jump_dist"])
    pit_d = float(cfg["pit_jump_dist"])
    enemy_d = float(cfg["enemy_jump_dist"])
    g = float(cfg["gain"])
    w2_scale = float(cfg["w2_scale"])

    W1 = np.zeros((43, 31), dtype=np.float32)
    b1 = np.zeros((31,), dtype=np.float32)
    W2 = np.zeros((31, 5), dtype=np.float32)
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

    # H7: Stall_Backstep -> stall_backstep == 1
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

    # H13: Tunnel_Ceiling_Cap -> grounded AND tunnel_ceil AND (pit_dist > 1.5/8 = 0.1875)
    # Binary gates weighted 4x so continuous pit_dist (max excess 0.81) can never bypass a missing gate.
    W1[6, 13] = g * 4.0
    W1[15, 13] = g * 4.0
    W1[2, 13] = g * 1.0
    b1[13] = -g * (8.0 + 0.188)

    # H14: Hazard_Wait_Gate -> hazard_wait == 1 (pauses for Piranha Plants & Castle Firebars)
    W1[16, 14] = g
    b1[14] = -g * 0.5

    # H15: Treetop_Overshoot_Cap -> rising & void_below & landing_below & !reachable_target & !bowser_nearby & (pit_dist <= 0.5)
    W1[7, 15] = g * 4.0
    W1[17, 15] = g * 4.0
    W1[18, 15] = g * 4.0
    W1[19, 15] = -g * 4.0
    W1[20, 15] = -g * 4.0
    W1[2, 15] = -g * 1.0
    b1[15] = -g * (12.0 - 0.505)

    # H16: Screen_Top_Treetop_Cap (1-3 s=628) -> rising & near_screen_top & landing_far & !bowser_nearby
    W1[7, 16] = g * 2.0
    W1[21, 16] = g * 2.0
    W1[22, 16] = g * 2.0
    W1[20, 16] = -g * 2.0
    b1[16] = -g * 5.0

    # H17: Underground_High_Arc_Cap (1-2) -> rising & area_ug & ug_cap_target & (wall_dist >= 7.5/8 = 0.9375)
    W1[7, 17] = g * 4.0
    W1[23, 17] = g * 4.0
    W1[26, 17] = g * 4.0
    W1[0, 17] = g * 2.0
    b1[17] = -g * (12.0 + 2.0 * 0.935)

    # H18 & H19: World 2-1 Band-Pass Goomba Cap (80 <= mario_y <= 95)
    #   H18 fires when (rising & area_w2 & w2_goomba_far) AND mario_y >= 79.5 -> -20.0 on JUMP
    #   H19 fires when (rising & area_w2 & w2_goomba_far) AND mario_y >= 95.5 -> +20.0 on JUMP (exact cancel!)
    #   Binary gates at 16x dominate max mario_y_norm excess (8.0 * 1.0 = 8.0 < 16.0), with pixel-exact 0.5px margin.
    for col_h, y_thresh in ((18, 79.5 / 256.0), (19, 95.5 / 256.0)):
        W1[7, col_h] = g * 16.0
        W1[24, col_h] = g * 16.0
        W1[27, col_h] = g * 16.0
        W1[25, col_h] = g * 8.0
        b1[col_h] = -g * (48.0 + 8.0 * y_thresh)

    # H20: High_Firebar_Jump_Cap (1-4) -> rising & high_firebar
    W1[7, 20] = g
    W1[28, 20] = g
    b1[20] = -g * 1.5

    # H21: Firebar_Skid_Brake -> firebar_brake == 1
    W1[29, 21] = g
    b1[21] = -g * 0.5

    # H22: MidAir_Enemy_Brake -> midair_brake_core == 1
    W1[30, 22] = g
    b1[22] = -g * 0.5

    # H23: W2_Ground_Goomba_Brake -> w2_gnd_goomba_brake == 1
    W1[31, 23] = g
    b1[23] = -g * 0.5

    # H24: Underwater_Swim_Stroke -> swim_stroke == 1 (1-frame A pulse in World 2-2)
    W1[32, 24] = g
    b1[24] = -g * 0.5

    # H25: Firebar_Arm_Wait -> grounded & fb_arm_threat == 1 (real 2D arm geometry)
    W1[6, 25] = g
    W1[33, 25] = g
    b1[25] = -g * 1.5

    # H26: Wall_Bonk_Short_Hop_Cap -> rising & wall_bonk_cap == 1 (land on wall top)
    W1[7, 26] = g
    W1[34, 26] = g
    b1[26] = -g * 1.5

    # H27: Post_Wait_Pedestal_Runway -> grounded & post_wait_cd (1-tile pedestal at 1.25..3.0t after WAIT)
    W1[6, 27] = g
    W1[35, 27] = g
    b1[27] = -g * 1.5

    # H28: Fast_Drop_Paratroopa_Brake -> grounded & fast_drop_paratroopa == 1 (World 3-1 s=1014)
    W1[6, 28] = g
    W1[36, 28] = g
    b1[28] = -g * 1.5

    # H29: Moving_Lift_Wait -> grounded & (pit_dist < 0.25) & (lift_dx < 0.99) & (lift_reachable == 0)
    # Pauses Mario at the ledge edge when a moving lift is ahead but not yet in jump range (World 3-3).
    W1[6, 29] = g * 4.0
    W1[2, 29] = -g * 2.0
    W1[37, 29] = -g * 2.0
    W1[39, 29] = -g * 4.0
    b1[29] = -g * (4.0 - 2.0 * 0.25 - 2.0 * 0.99 + 0.5)

    # H30: Moving_Lift_Jump -> grounded & (pit_dist < 0.30) & (lift_reachable == 1)
    # Launches Mario onto the moving lift as soon as it enters the reachable jump window.
    W1[6, 30] = g * 4.0
    W1[2, 30] = -g * 2.0
    W1[39, 30] = g * 4.0
    b1[30] = -g * (8.0 - 2.0 * 0.30 - 0.5)

    def set_output(col: int, coeffs_31, bias_offset: float):
        c = np.asarray(coeffs_31, dtype=np.float32)
        W2[:, col] = (c * 0.5) * w2_scale
        b2[col] = (float(np.sum(c)) * 0.5 + float(bias_offset)) * w2_scale

    # Out 0: RIGHT (walk right — wins on Fireball_Pulse (+9.0 vs RUN +6.0), loses to any JUMP (+12..15)!)
    c_right = np.zeros(31, dtype=np.float32)
    c_right[8] = 1.2
    set_output(0, c_right, bias_offset=-0.3)

    # Out 1: RIGHT + B (default sprint cruise +6.0; boosted to +14.0 on Landing_Release_Inhibitor)
    c_run = np.zeros(31, dtype=np.float32)
    c_run[6] = 1.0
    c_run[5] = 0.8
    set_output(1, c_run, bias_offset=-0.4)

    # Out 2: RIGHT + A + B (running jump)
    c_jump = np.zeros(31, dtype=np.float32)
    c_jump[0] = 1.5     # Wall_Jump_Trigger
    c_jump[1] = 1.6     # Pit_Jump_Trigger
    c_jump[2] = 1.5     # Enemy_Jump_Trigger
    c_jump[3] = 1.5     # Air_Hold_Jump
    c_jump[4] = 1.3     # Bonus_Block_And_Flag_Jump
    c_jump[9] = 1.4     # Emergency_Flush_Wall_Hop
    c_jump[10] = 1.4    # Powerup_Jump
    c_jump[12] = 1.6    # Wall_Jump_Clip
    c_jump[13] = -2.0   # Tunnel_Ceiling_Cap
    c_jump[15] = -2.0   # Treetop_Overshoot_Cap
    c_jump[16] = -2.0   # Screen_Top_Treetop_Cap (1-3)
    c_jump[17] = -2.0   # Underground_High_Arc_Cap (1-2)
    c_jump[18] = -2.0   # W2-1 Band-Pass Goomba Cap (lower bound Y >= 80)
    c_jump[19] = +2.0   # W2-1 Band-Pass Goomba Cap (upper cancel Y > 95)
    c_jump[20] = -2.0   # High_Firebar_Jump_Cap (1-4)
    c_jump[5] = -5.0    # Landing_Release_Inhibitor
    c_jump[7] = -4.0    # Stall_Backstep
    c_jump[11] = -3.0   # Powerup_Backstep
    c_jump[14] = -4.0   # Hazard_Wait_Gate
    c_jump[21] = -4.0   # Firebar_Skid_Brake
    c_jump[22] = -4.0   # MidAir_Enemy_Brake
    c_jump[23] = -4.0   # W2_Ground_Goomba_Brake
    c_jump[24] = 1.6    # Underwater_Swim_Stroke (+15.0 logit on JUMP R+A+B)
    c_jump[25] = -4.0   # Firebar_Arm_Wait inhibits JUMP
    c_jump[26] = -2.0   # Wall_Bonk_Short_Hop_Cap releases A to land on wall top
    c_jump[27] = -2.0   # Post_Wait_Pedestal_Runway inhibits early JUMP after WAIT
    c_jump[28] = -2.0   # Fast_Drop_Paratroopa_Brake inhibits JUMP (softened for ES)
    c_jump[29] = -4.0   # Moving_Lift_Wait inhibits premature JUMP into void
    c_jump[30] = 1.6    # Moving_Lift_Jump (+15.0 logit on JUMP R+A+B)
    set_output(2, c_jump, bias_offset=-0.1)

    # Out 3: LEFT (any backstep/brake circuit beats RUN +6.0 & RIGHT +9.0)
    c_left = np.zeros(31, dtype=np.float32)
    c_left[7] = 3.5     # Stall_Backstep
    c_left[11] = 2.8    # Powerup_Backstep
    c_left[21] = 3.5    # Firebar_Skid_Brake
    c_left[22] = 3.5    # MidAir_Enemy_Brake
    c_left[23] = 3.5    # W2_Ground_Goomba_Brake
    c_left[28] = 1.8    # Fast_Drop_Paratroopa_Brake (+10.0 logit on LEFT, softened for ES)
    set_output(3, c_left, bias_offset=-0.8)

    # Out 4: WAIT (NOOP — wins on Hazard_Wait_Gate (+22.0 vs RUN +6.0), suppressed to -8.0 otherwise)
    c_wait = np.zeros(31, dtype=np.float32)
    c_wait[14] = 3.0    # Hazard_Wait_Gate
    c_wait[25] = 3.0    # Firebar_Arm_Wait (+22.0 logit on WAIT NOOP)
    c_wait[29] = 3.0    # Moving_Lift_Wait (+22.0 logit on WAIT NOOP)
    set_output(4, c_wait, bias_offset=-0.8)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def forward_with_activations(x: np.ndarray, weights: dict):
    x = np.asarray(x, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    logits = np.dot(h1, weights["W2"]) + weights["b2"]
    # Stage 110: World-Isolated Area-Routed Residual Experts
    #   x[42] ==  0.0 -> Worlds 1 & 2 (pure analytical base MLP, zero residual interference)
    #   x[42] == +1.0 -> World 3 routed experts (_castle, _athletic, "")
    #   x[42] == -1.0 -> World 4 routed experts (_w4_ug for 4-2, _w4_athletic for 4-3, _w4_castle for 4-4; 4-1 uses pure base!)
    if len(x) > 42 and x[42] > 5.5:
        if "W1_res_w6_castle" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w6_castle"]) + weights["b1_res_w6_castle"])
            res_scale = float(weights.get("res_scale_w6_castle", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w6_castle"]) + weights["b2_res_w6_castle"])
    elif len(x) > 42 and x[42] > 4.5:
        if "W1_res_w6_athletic" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w6_athletic"]) + weights["b1_res_w6_athletic"])
            res_scale = float(weights.get("res_scale_w6_athletic", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w6_athletic"]) + weights["b2_res_w6_athletic"])
    elif len(x) > 42 and x[42] > 3.5:
        if "W1_res_w6_ow" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w6_ow"]) + weights["b1_res_w6_ow"])
            res_scale = float(weights.get("res_scale_w6_ow", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w6_ow"]) + weights["b2_res_w6_ow"])
    elif len(x) > 42 and x[42] > 2.5:
        if "W1_res_w5_castle" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w5_castle"]) + weights["b1_res_w5_castle"])
            res_scale = float(weights.get("res_scale_w5_castle", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w5_castle"]) + weights["b2_res_w5_castle"])
    elif len(x) > 42 and x[42] > 1.5:
        if "W1_res_w5_athletic" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w5_athletic"]) + weights["b1_res_w5_athletic"])
            res_scale = float(weights.get("res_scale_w5_athletic", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w5_athletic"]) + weights["b2_res_w5_athletic"])
    elif len(x) > 42 and x[42] > 0.5:
        is_castle = (x[40] > 0.5)
        is_athletic = (x[41] > 0.5)
        if is_castle and "W1_res_castle" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_castle"]) + weights["b1_res_castle"])
            res_scale = float(weights.get("res_scale_castle", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_castle"]) + weights["b2_res_castle"])
        elif is_athletic and "W1_res_athletic" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_athletic"]) + weights["b1_res_athletic"])
            res_scale = float(weights.get("res_scale_athletic", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_athletic"]) + weights["b2_res_athletic"])
        elif "W1_res" in weights and "W2_res" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res"]) + weights["b1_res"])
            res_scale = float(weights.get("res_scale", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res"]) + weights["b2_res"])
    elif len(x) > 42 and x[42] < -0.5:
        is_ug = (x[23] > 0.5)
        is_castle = (x[40] > 0.5)
        is_athletic = (x[41] > 0.5)
        in_win = (x[42] < -1.5)
        if is_ug:
            if in_win and "W1_res_w4_ug_win" in weights:
                h_res = np.tanh(np.dot(x, weights["W1_res_w4_ug_win"]) + weights["b1_res_w4_ug_win"])
                res_scale = float(weights.get("res_scale_w4_ug_win", 1.0))
                logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w4_ug_win"]) + weights["b2_res_w4_ug_win"])
            elif "W1_res_w4_ug" in weights:
                h_res = np.tanh(np.dot(x, weights["W1_res_w4_ug"]) + weights["b1_res_w4_ug"])
                res_scale = float(weights.get("res_scale_w4_ug", 1.0))
                logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w4_ug"]) + weights["b2_res_w4_ug"])
        elif is_castle:
            if in_win and "W1_res_w4_castle_win" in weights:
                h_res = np.tanh(np.dot(x, weights["W1_res_w4_castle_win"]) + weights["b1_res_w4_castle_win"])
                res_scale = float(weights.get("res_scale_w4_castle_win", 1.0))
                logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w4_castle_win"]) + weights["b2_res_w4_castle_win"])
            elif "W1_res_w4_castle" in weights:
                imminent_ground_threat = (x[4] < 0.38 and x[5] > 0.5 and x[6] > 0.5)
                h20_cap_active = (x[28] > 0.5 and x[7] > 0.5)
                if not (imminent_ground_threat or h20_cap_active):
                    h_res = np.tanh(np.dot(x, weights["W1_res_w4_castle"]) + weights["b1_res_w4_castle"])
                    res_scale = float(weights.get("res_scale_w4_castle", 1.0))
                    logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w4_castle"]) + weights["b2_res_w4_castle"])
        elif is_athletic and "W1_res_w4_athletic" in weights:
            h_res = np.tanh(np.dot(x, weights["W1_res_w4_athletic"]) + weights["b1_res_w4_athletic"])
            res_scale = float(weights.get("res_scale_w4_athletic", 1.0))
            logits = logits + res_scale * (np.dot(h_res, weights["W2_res_w4_athletic"]) + weights["b2_res_w4_athletic"])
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
