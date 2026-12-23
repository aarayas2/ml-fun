# diag_stages.py
from collections import deque
from evaluate import make_mario_env, _env_reset, _env_step, load_or_build_weights
from mario_policy import (
    OUTPUT_LABELS, extract_features, act, parse_ram_state,
    read_tile, is_solid_metatile,
)

TARGETS = [
    ("SuperMarioBros-1-3-v0", 710, 65),
]

w = load_or_build_weights("mario_weights.npz")

for stage, max_s, keep_n in TARGETS:
    env = make_mario_env(stage)
    _, info = _env_reset(env)
    prev = None
    prev_life = int(info.get("life", 2))
    buf = deque(maxlen=keep_n)
    last_ram = None
    last_st = None
    for s in range(max_s):
        ram = env.unwrapped.ram
        x, prev = extract_features(ram, prev)
        p_idx, a, jmp, bh = act(x, w, deterministic=True)
        st = parse_ram_state(ram)
        enms = [
            (e["x"] - st["mario_x"], e["y"] - st["mario_y"], f"0x{e['type']:02X}")
            for e in st["enemies"][:3]
        ]
        plats = [
            (p["x"] - st["mario_x"], p["y"] - st["mario_y"], f"0x{p['type']:02X}")
            for p in st["platforms"][:3]
        ]
        buf.append((
            s, st["mario_x"], st["mario_y"], st["feet_ty"], st["float_state"],
            st["mario_vx"], st["mario_vy"], x[0], x[1], x[2], x[3], x[4],
            x[8], x[9], x[14], x[15], OUTPUT_LABELS[p_idx], enms, plats
        ))
        last_ram = ram.copy()
        last_st = st
        _, _, term, trunc, info = _env_step(env, a)
        cur_life = int(info.get("life", prev_life))
        if cur_life < prev_life:
            prev = None
            prev_life = cur_life
        else:
            prev["prev_jump"] = 1.0 if jmp else 0.0
            prev["prev_b_held"] = bool(bh)
        if term or trunc:
            break
    env.close()

    print(f"\n=== {stage} (ended s={buf[-1][0]+1}, X={last_st['mario_x']}, Y={last_st['mario_y']}, area={int(last_ram[0x074E])}) ===")
    for s, mx, my, ft, flt, vx, vy, wd, wh, pd, pw, ed, bk, rel, wc, jc, act_s, enms, plats in buf:
        print(
            f"s={s:4d} X={mx:4d} Y={my:3d} ft={ft:2d} f={flt} v=({vx:+3d},{vy:+3d}) "
            f"W=({wd:.2f},{wh:.2f}) P=({pd:.2f},{pw:.2f}) E={ed:.2f} "
            f"b={bk:.0f} r={rel:.0f} wc={wc:.0f} jc={jc:.0f} | {act_s:<12} | enms={enms} plats={plats}"
        )
    print(f"--- Tilemap at end (tx={last_st['mario_tx']}, ft={last_st['feet_ty']}) ---")
    for ty in range(13):
        cells = []
        for dx in range(-4, 9):
            t = read_tile(last_ram, last_st["mario_tx"] + dx, ty)
            if dx == 0 and ty == last_st["feet_ty"]:
                cells.append("M  ")
            elif t:
                cells.append(f"{t:02X}" + ("*" if is_solid_metatile(t) else " "))
            else:
                cells.append(".. ")
        print(f"r{ty:02d}: " + "".join(cells))