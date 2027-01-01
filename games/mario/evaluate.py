# evaluate.py
"""
Real NES Super Mario Bros. (gym-super-mario-bros) evaluator, RAM probe,
step-by-step activation debugger, and side-by-side Live Neural Network Visualizer
GIF renderer for the hand-authored 43 -> 31 -> 5 Weight-Space MLP (Stage 216).

Usage:
  # 1. Verify NES RAM tilemap & enemy extraction on World 1-1:
  python evaluate.py --probe-ram --stage SuperMarioBros-1-1-v0

  # 2. Run benchmark episodes on World 1-1 (walks all the way into the castle!):
  python evaluate.py --episodes 5 --stage SuperMarioBros-1-1-v0

  # 3. Inspect step-by-step hidden neuron activations:
  python evaluate.py --debug-episode --max-steps 400

  # 4. Render side-by-side NES Gameplay + Live Neural Network Visualizer GIF:
  python evaluate.py --render-episode --save-gif mario_1_1_nn.gif --frame-skip 2 --max-frames 1200

  # 5. Render NES Gameplay-only GIF (without neural network panel):
  python evaluate.py --render-episode --no-nn --save-gif mario_1_1_gameplay.gif --frame-skip 2 --max-frames 1200
"""
import argparse
import contextlib
import io
import os
import warnings
from collections import deque
import numpy as np

# Suppress noisy legacy gym 0.25 / gym-super-mario-bros / NumPy deprecation warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r"gym(\..*)?$")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"gym(\..*)?$")
warnings.filterwarnings("ignore", message=r".*np\.bool8.*")
from PIL import Image, ImageDraw, ImageFont

from mario_policy import (
    HIDDEN_LABELS,
    INPUT_LABELS,
    OUTPUT_LABELS,
    act,
    build_weights,
    extract_features,
    forward_with_activations,
    is_solid_tile,
    parse_ram_state,
    read_tile,
    softmax,
)


def make_mario_env(stage: str = "SuperMarioBros-1-1-v0"):
    """
    Create a gym-super-mario-bros environment wrapped with SIMPLE_MOVEMENT.
    Handles both classic gym (0.21-0.25) and newer gym (0.26+) step/reset signatures.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import gym
            import gym_super_mario_bros
            from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
            from nes_py.wrappers import JoypadSpace
            if hasattr(gym, "logger") and hasattr(gym.logger, "set_level"):
                gym.logger.set_level(40)

        try:
            env = gym_super_mario_bros.make(stage, apply_api_compatibility=True, render_mode="rgb_array")
        except TypeError:
            env = gym_super_mario_bros.make(stage)
        env = JoypadSpace(env, SIMPLE_MOVEMENT)
    return env


def _env_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], out[1]
    return out, {}


def _env_step(env, action: int):
    out = env.step(int(action))
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated), bool(truncated), info
    obs, reward, done, info = out
    return obs, float(reward), bool(done), False, info


def load_or_build_weights(weights_path: str = "mario_weights.npz") -> dict:
    if weights_path and os.path.exists(weights_path):
        data = np.load(weights_path)
        if data["W1"].shape[0] in (43, 42, 40, 37) and data["W2"].shape[1] == 5:
            w = {k: np.array(data[k], dtype=np.float32) for k in ("W1", "b1", "W2", "b2")}
            if w["W1"].shape[0] < 43:
                pad_rows = 43 - w["W1"].shape[0]
                w["W1"] = np.vstack([w["W1"], np.zeros((pad_rows, w["W1"].shape[1]), dtype=np.float32)])
            for sfx in ("", "_castle", "_athletic", "_w4_ug", "_w4_ug_win", "_w4_athletic", "_w4_castle", "_w4_castle_win", "_w5_athletic", "_w5_castle", "_w6_ow", "_w6_athletic", "_w6_castle"):
                for base_k in ("W1_res", "b1_res", "W2_res", "b2_res", "res_scale"):
                    rk = base_k + sfx
                    if rk in data:
                        arr = np.array(data[rk], dtype=np.float32)
                        if base_k == "W1_res" and arr.shape[0] < 43:
                            pad_rows = 43 - arr.shape[0]
                            arr = np.vstack([arr, np.zeros((pad_rows, arr.shape[1]), dtype=np.float32)])
                        w[rk] = arr
            return w
    return build_weights()


def _lerp_color(c1, c2, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def render_frame(
    rgb_obs: np.ndarray,
    x: np.ndarray,
    h1: np.ndarray,
    probs: np.ndarray,
    policy_idx: int,
    weights: dict,
    info: dict,
    show_nn: bool = True,
) -> Image.Image:
    """
    Render a frame:
      - show_nn=True  (912x480): Left 2x-upscaled NES gameplay (512x480) + Right Live 43 -> 31 -> 5 MLP (400x480)
      - show_nn=False (512x480): 2x-upscaled NES gameplay only
    """
    game_w, game_h = 512, 480
    panel_w = 400 if show_nn else 0
    total_w = game_w + panel_w
    total_h = game_h

    nes_img = Image.fromarray(np.asarray(rgb_obs, dtype=np.uint8)).resize((game_w, game_h), Image.Resampling.NEAREST)

    img = Image.new("RGB", (total_w, total_h), (18, 22, 32))
    img.paste(nes_img, (0, 0))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    x_pos = int(info.get("x_pos", 0))
    score = int(info.get("score", 0))
    flag_str = " | CASTLE!" if info.get("flag_get", False) else ""
    draw.rectangle([8, game_h - 26, 330, game_h - 6], fill=(16, 20, 30), outline=(220, 230, 245))
    draw.text(
        (14, game_h - 21),
        f"X:{x_pos:4d} | PTS:{score:5d} | {OUTPUT_LABELS[policy_idx]}{flag_str}",
        fill=(255, 235, 110),
        font=font,
    )

    if not show_nn:
        return img

    draw.line([(game_w, 0), (game_w, total_h)], fill=(65, 75, 95), width=2)

    # ---------------- RIGHT PANEL: LIVE 43 -> 31 -> 5 NEURAL NETWORK ----------------
    ox = game_w
    draw.text((ox + 14, 8), "WEIGHT-SPACE MLP (43 -> 31 -> 5)", fill=(235, 242, 255), font=font)
    draw.text((ox + 14, 22), "Real NES RAM | Zero-Training Analytical Weights", fill=(140, 160, 190), font=font)

    in_x = ox + 86
    hid_x = ox + 210
    out_x = ox + 314

    in_ys = [36 + int(round(i * 9.6)) for i in range(43)]
    hid_ys = [38 + int(round(j * 13.5)) for j in range(31)]
    out_ys = [95, 165, 235, 305, 375]

    W1 = weights["W1"]
    W2 = weights["W2"]
    max_w1 = max(1e-6, float(np.max(np.abs(W1))))
    max_w2 = max(1e-6, float(np.max(np.abs(W2))))

    for i in range(43):
        for j in range(31):
            w = float(W1[i, j])
            if abs(w) < 1e-4:
                continue
            strength = min(1.0, abs(w) / max_w1)
            col = _lerp_color((38, 52, 82), (75, 175, 255), strength) if w > 0 else _lerp_color((72, 38, 44), (255, 95, 95), strength)
            width = 1 + int(round(1.5 * strength))
            draw.line([(in_x, in_ys[i]), (hid_x, hid_ys[j])], fill=col, width=width)

    for j in range(31):
        for k in range(5):
            w = float(W2[j, k])
            if abs(w) < 1e-4:
                continue
            strength = min(1.0, abs(w) / max_w2)
            col = _lerp_color((38, 52, 82), (85, 225, 155), strength) if w > 0 else _lerp_color((72, 38, 44), (255, 105, 95), strength)
            width = 1 + int(round(2.0 * strength))
            draw.line([(hid_x, hid_ys[j]), (out_x, out_ys[k])], fill=col, width=width)

    for i in range(43):
        cy = in_ys[i]
        val = float(x[i])
        fill = _lerp_color((42, 55, 78), (95, 210, 255), val)
        draw.ellipse([in_x - 8, cy - 8, in_x + 8, cy + 8], fill=fill, outline=(210, 225, 245), width=2)
        draw.text((ox + 8, cy - 9), INPUT_LABELS[i], fill=(205, 215, 230), font=font)
        draw.text((ox + 8, cy + 1), f"{val:.2f}", fill=(135, 195, 240), font=font)

    for j in range(31):
        cy = hid_ys[j]
        act_v = float(h1[j])
        if act_v >= 0.0:
            fill = _lerp_color((45, 55, 70), (70, 235, 145), act_v)
            outline = (225, 255, 235) if act_v > 0.5 else (175, 190, 210)
        else:
            fill = _lerp_color((45, 55, 70), (195, 70, 85), -act_v)
            outline = (165, 175, 195)
        draw.ellipse([hid_x - 9, cy - 9, hid_x + 9, cy + 9], fill=fill, outline=outline, width=2)
        draw.text((hid_x - 7, cy - 5), f"H{j}", fill=(15, 18, 25) if act_v > 0.4 else (225, 232, 245), font=font)
        lbl_col = (120, 245, 175) if act_v > 0.4 else (175, 185, 205)
        draw.text((hid_x - 30, cy + 10), HIDDEN_LABELS[j], fill=lbl_col, font=font)

    for k in range(5):
        cy = out_ys[k]
        p_val = float(probs[k])
        is_chosen = (k == policy_idx)
        fill = (255, 215, 75) if (k == 2 and is_chosen) else ((85, 195, 255) if is_chosen else (45, 52, 68))
        outline = (255, 255, 255) if is_chosen else (130, 140, 160)
        draw.ellipse([out_x - 13, cy - 13, out_x + 13, cy + 13], fill=fill, outline=outline, width=2)
        draw.text((out_x + 17, cy - 10), OUTPUT_LABELS[k], fill=(255, 245, 175) if is_chosen else (180, 190, 210), font=font)
        draw.text((out_x + 17, cy + 2), f"{p_val*100:4.0f}%", fill=(220, 230, 245), font=font)

    draw.rectangle([ox + 10, total_h - 26, total_w - 10, total_h - 6], fill=(28, 34, 48), outline=(60, 72, 95))
    draw.text((ox + 16, total_h - 21), "Edges: +Blue/Green, -Red | Nodes: Green=+1 | 1524 Params", fill=(165, 180, 205), font=font)

    return img


def probe_ram(stage: str):
    """Print an ASCII view of Mario's live 13x12 local RAM tilemap to verify NES RAM alignment."""
    env = make_mario_env(stage)
    obs, _ = _env_reset(env)
    for _ in range(15):
        obs, _, term, trunc, info = _env_step(env, 3)
        if term or trunc:
            break
    ram = env.unwrapped.ram
    st = parse_ram_state(ram)
    x, _ = extract_features(ram, None)
    print(f"Stage: {stage} | Mario world=({st['mario_x']}, {st['mario_y']}) | tile=({st['mario_tx']}, {st['feet_ty']}) | float={st['float_state']}")
    print(f"Enemies active: {st['enemies']}")
    print("Local RAM Tilemap (M=Mario, #=Solid, .=Air):")
    for ty in range(13):
        row_chars = []
        for dx in range(-2, 10):
            tx = st["mario_tx"] + dx
            if dx == 0 and ty == st["feet_ty"]:
                row_chars.append("M")
            elif is_solid_tile(ram, tx, ty):
                row_chars.append("#")
            else:
                row_chars.append(".")
        print(f"  row {ty:2d} | {''.join(row_chars)}")
    print("Extracted 43-input feature vector:", np.round(x, 3))
    env.close()


def run_episode(
    env,
    weights: dict,
    max_steps: int = 5000,
    deterministic: bool = True,
    collect_frames: bool = False,
    max_frames: int = 1200,
    frame_skip: int = 2,
    show_nn: bool = True,
    debug: bool = False,
    death_trace: bool = False,
    path_trace: bool = False,
    score_report: bool = False,
    stop_after_stage: bool = False,
):
    obs_rgb, info = _env_reset(env)
    prev_state = None
    frames = []
    steps = 0
    total_reward = 0.0
    max_x = 0
    flag_get = False
    prev_life = int(info.get("life", 2))
    start_world = None
    start_stage = None
    prev_score = int(info.get("score", 0))
    prev_pwr_active = False
    trace_buf = deque(maxlen=60)
    frame_skip = max(1, int(frame_skip))

    if debug:
        print("=" * 132)
        print(
            f"{'Step':>4} | {'X':>4} {'Y':>3} | {'WallD':>5} {'WH':>4} | {'PitD':>4} {'PW':>4} | "
            f"{'EnmD':>4} {'EY':>2} | {'Gnd':>3} {'Ris':>3} {'Bck':>3} {'Rel':>3} {'Bon':>3} | "
            f"{'H0(W)':>5} {'H1(P)':>5} {'H3(A)':>5} {'H4(B)':>5} {'H5(R)':>5} | {'Action':<12}"
        )
        print("-" * 132)

    while steps < max_steps:
        ram = env.unwrapped.ram
        x, prev_state = extract_features(ram, prev_state)
        logits, h1 = forward_with_activations(x, weights)
        probs = softmax(logits)
        p_idx, env_action, jumped, b_held = act(x, weights, deterministic=deterministic)

        if debug and steps < 300:
            st = prev_state["ram_state"]
            print(
                f"{steps:4d} | {st['mario_x']:4d} {st['mario_y']:3d} | "
                f"{x[0]:5.2f} {x[1]:4.2f} | {x[2]:4.2f} {x[3]:4.2f} | "
                f"{x[4]:4.2f} {int(x[5]):2d} | {int(x[6]):3d} {int(x[7]):3d} {int(x[8]):3d} {int(x[9]):3d} {int(x[10]):3d} | "
                f"{h1[0]:+5.2f} {h1[1]:+5.2f} {h1[3]:+5.2f} {h1[4]:+5.2f} {h1[5]:+5.2f} | "
                f"{OUTPUT_LABELS[p_idx]:<12}"
            )

        if path_trace and (steps % 60 == 0):
            st_p = prev_state["ram_state"]
            print(f"  [PATH] step={steps:4d} X={st_p['mario_x']:4d} Y={st_p['mario_y']:3d} ft={st_p['feet_ty']:2d} act={OUTPUT_LABELS[p_idx]}")
        if death_trace:
            st = prev_state["ram_state"]
            enm_str = [(e["x"] - st["mario_x"], e["y"] - st["mario_y"], f"0x{e['type']:02X}") for e in st["enemies"][:5]]
            plt_str = [(p["x"] - st["mario_x"], p["y"] - st["mario_y"], f"0x{p['type']:02X}") for p in st["platforms"][:2]]
            plt_tag = f" | plts={plt_str}" if plt_str else ""
            act_h = [f"H{j}" for j in range(len(h1)) if h1[j] > 0.5 and j != 6]
            h_tag = f" | H={','.join(act_h[:6])}" if act_h else ""
            trace_buf.append(
                f"  step={steps:4d} X={st['mario_x']:4d} Y={st['mario_y']:3d} flt={st['float_state']} vx={st['mario_vx']:+3d} vy={st['mario_vy']:+3d} "
                f"| W=({x[0]:.2f},{x[1]:.2f}) P=({x[2]:.2f},{x[3]:.2f}) E=({x[4]:.2f},{int(x[5])}) B={int(x[10])} "
                f"| act={OUTPUT_LABELS[p_idx]:<12}{h_tag} | enms={enm_str}{plt_tag}"
            )

        if collect_frames and (steps % frame_skip == 0) and len(frames) < max_frames:
            frames.append(render_frame(obs_rgb, x, h1, probs, p_idx, weights, info, show_nn=show_nn))

        obs_rgb, reward, terminated, truncated, info = _env_step(env, env_action)
        cur_life = int(info.get("life", prev_life))
        if cur_life < prev_life:
            prev_state = None
            prev_life = cur_life
        else:
            prev_state["prev_jump"] = 1.0 if jumped else 0.0
            prev_state["prev_b_held"] = bool(b_held)
        total_reward += reward
        steps += 1

        cur_pwr_active = (len(prev_state["ram_state"]["powerups"]) > 0) if prev_state is not None else False
        if score_report and cur_pwr_active and not prev_pwr_active:
            p0 = prev_state["ram_state"]["powerups"][0]
            print(
                f"  [POWERUP SPAWNED] step={steps:4d} X={int(info.get('x_pos', 0)):4d} "
                f"pwr_sprite=({p0['x']},{p0['y']},type=0x{p0['type']:02X})"
            )
        prev_pwr_active = cur_pwr_active
        cur_score = int(info.get("score", prev_score))
        if score_report and cur_score > prev_score:
            print(
                f"  [SCORE +{cur_score - prev_score:4d} -> {cur_score:6d}] "
                f"step={steps:4d} X={int(info.get('x_pos', 0)):4d} Y={int(info.get('y_pos', 0)):3d} "
                f"pwr={int(env.unwrapped.ram[0x0756])} flag={info.get('flag_get', False)}"
            )
        prev_score = cur_score
        x_pos = int(info.get("x_pos", prev_state["mario_x"]))
        if x_pos > max_x:
            max_x = x_pos
        if start_world is None and "world" in info:
            start_world = int(info["world"])
            start_stage = int(info["stage"])
        if info.get("flag_get", False):
            flag_get = True
        stage_advanced = (
            stop_after_stage
            and start_world is not None
            and (int(info.get("world", start_world)) != start_world or int(info.get("stage", start_stage)) != start_stage)
        )

        # Do NOT break early on flag_get: let Mario slide down the flagpole,
        # walk all the way into the castle, and tally the full time bonus!
        if terminated or truncated or stage_advanced or steps >= max_steps or (collect_frames and len(frames) >= max_frames):
            if collect_frames and len(frames) < max_frames:
                frames.append(render_frame(obs_rgb, x, h1, probs, p_idx, weights, info, show_nn=show_nn))
            if collect_frames and flag_get and len(frames) < max_frames:
                for c_i in range(300):
                    if hasattr(env.unwrapped, "done"):
                        env.unwrapped.done = False
                    step_out = env.unwrapped.step(1)  # hold RIGHT through castle cutscene
                    obs_rgb = step_out[0]
                    if (c_i % frame_skip == 0) and len(frames) < max_frames:
                        frames.append(render_frame(obs_rgb, x, h1, probs, p_idx, weights, info, show_nn=show_nn))
            if death_trace and not flag_get:
                print("\n--- Last 60 Steps Before Episode End ---")
                for line in trace_buf:
                    print(line)
                if True:
                    st_end = parse_ram_state(env.unwrapped.ram)
                    print(f"--- End Tilemap (X={st_end['mario_x']}, Y={st_end['mario_y']}, tx={st_end['mario_tx']}, ft={st_end['feet_ty']}, area={int(env.unwrapped.ram[0x074E])}) ---")
                    for r in range(13):
                        row_s = " ".join(
                            f"{read_tile(env.unwrapped.ram, st_end['mario_tx'] + dx, r):02X}"
                            for dx in range(-2, 9)
                        )
                        print(f"  r{r:02d}: {row_s}")
            break

    return {
        "max_x": int(max_x),
        "flag_get": bool(flag_get),
        "score": int(info.get("score", 0)),
        "reward": float(total_reward),
        "steps": int(steps),
        "frames": frames,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Real NES Super Mario Bros. Weight-Space MLP")
    parser.add_argument("--stage", type=str, default="SuperMarioBros-1-1-v0")
    parser.add_argument("--weights", type=str, default="mario_weights.npz")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--probe-ram", action="store_true")
    parser.add_argument("--debug-episode", action="store_true")
    parser.add_argument("--death-trace", action="store_true", help="Print last 15 frames if Mario does not reach the castle")
    parser.add_argument("--path-trace", action="store_true", help="Print Mario X/Y/ft every 60 steps (useful for Castle Mazes)")
    parser.add_argument("--score-report", action="store_true", help="Print each score-gain event with X/Y/powerup")
    parser.add_argument("--stop-after-stage", action="store_true", help="Stop right after entering the castle & advancing stage (for SuperMarioBros-v0 full flagpole/time bonus)")
    parser.add_argument("--render-episode", action="store_true")
    parser.add_argument("--no-nn", action="store_true", help="Render gameplay only (512x480) without neural network panel")
    parser.add_argument("--save-gif", type=str, default="mario_episode.gif")
    parser.add_argument("--max-frames", type=int, default=1600)
    parser.add_argument("--frame-skip", type=int, default=2)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if args.probe_ram:
        probe_ram(args.stage)
        return

    out_dir = os.path.dirname(os.path.abspath(__file__))
    w_path = args.weights if os.path.isabs(args.weights) else os.path.join(out_dir, args.weights)
    weights = load_or_build_weights(w_path)
    env = make_mario_env(args.stage)

    try:
        if args.debug_episode:
            res = run_episode(env, weights, max_steps=args.max_steps, deterministic=not args.stochastic, debug=True)
            print(f"\nDebug Episode ({args.stage}) | Max X: {res['max_x']} | Flag/Castle: {res['flag_get']} | Score: {res['score']} | Steps: {res['steps']}")
            return

        if args.render_episode:
            show_nn = not args.no_nn
            res = run_episode(
                env,
                weights,
                max_steps=args.max_steps,
                deterministic=not args.stochastic,
                collect_frames=True,
                max_frames=args.max_frames,
                frame_skip=args.frame_skip,
                show_nn=show_nn,
                stop_after_stage=args.stop_after_stage,
            )
            gif_path = args.save_gif if os.path.isabs(args.save_gif) else os.path.join(out_dir, args.save_gif)
            duration_ms = int(round(1000.0 / max(1, args.fps)))
            pal_frames = [
                f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                for f in res["frames"]
            ]
            pal_frames[0].save(
                gif_path,
                save_all=True,
                append_images=pal_frames[1:],
                duration=duration_ms,
                loop=0,
                optimize=True,
            )
            mode_str = "gameplay+NN (912x480)" if show_nn else "gameplay-only (512x480)"
            print(
                f"Saved {len(pal_frames)}-frame animated GIF [{mode_str}] to {gif_path} "
                f"(stage={args.stage}, max_x={res['max_x']}, flag={res['flag_get']}, "
                f"score={res['score']}, steps={res['steps']}, size={os.path.getsize(gif_path):,} bytes)"
            )
            return

        results = []
        flags = 0
        for ep in range(args.episodes):
            res = run_episode(env, weights, max_steps=args.max_steps, deterministic=not args.stochastic, death_trace=args.death_trace, path_trace=args.path_trace, score_report=args.score_report, stop_after_stage=args.stop_after_stage)
            results.append(res)
            if res["flag_get"]:
                flags += 1
            print(
                f"Episode {ep + 1:2d}/{args.episodes} | Max X: {res['max_x']:4d} | "
                f"Castle: {str(res['flag_get']):<5} | Score: {res['score']:6d} | Steps: {res['steps']:4d}"
            )

        xs = np.array([r["max_x"] for r in results], dtype=np.float64)
        sc = np.array([r["score"] for r in results], dtype=np.float64)
        print("-" * 74)
        print(
            f"Summary ({args.stage}, {args.episodes} eps) | Mean Max X: {xs.mean():.1f} | "
            f"Mean Score: {sc.mean():.0f} | Castle Clear Rate: {flags}/{args.episodes} ({100.0 * flags / max(1, args.episodes):.1f}%)"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
