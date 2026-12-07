# evaluate.py
"""
Benchmark, step-by-step debugger, and side-by-side Live Neural Network Visualizer
GIF renderer for the Flappy Bird Weight-Space Neural Network (5 -> 8 -> 2).

Usage:
  # Standard 100-episode benchmark (up to 100 pipes per episode):
  python evaluate.py --episodes 100 --max-pipes 100

  # Stress test (narrower 80px gap + 15% sticky flaps):
  python evaluate.py --episodes 100 --pipe-gap 80 --sticky-prob 0.15

  # Step-by-step activation trace:
  python evaluate.py --debug-episode --seed 42

  # Render GIF WITH live neural network panel (default: clears 12 pipes):
  python evaluate.py --render-episode --save-gif flappy_episode.gif --seed 42

  # Render GIF WITHOUT neural network panel (gameplay only, 288x512):
  python evaluate.py --render-episode --no-nn --save-gif flappy_gameplay_only.gif --seed 42

  # Render a longer run (e.g., 25 pipes) while keeping GIF compact with --frame-skip 2:
  python evaluate.py --render-episode --render-pipes 25 --max-frames 1200 --frame-skip 2 --save-gif flappy_long.gif
"""
import argparse
import json
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flappy_env import FlappyBirdEnv
from flappy_policy import (
    DEFAULT_WEIGHT_PARAMS,
    HIDDEN_LABELS,
    INPUT_LABELS,
    OUTPUT_LABELS,
    act,
    build_weights,
    extract_features,
    forward_with_activations,
    softmax,
)


def load_or_build_weights(weights_path: str = "flappy_weights.npz") -> dict:
    if weights_path and os.path.exists(weights_path):
        data = np.load(weights_path)
        return {k: np.array(data[k], dtype=np.float32) for k in ("W1", "b1", "W2", "b2")}
    return build_weights()


def run_episode(
    env: FlappyBirdEnv,
    weights: dict,
    seed: int,
    deterministic: bool = True,
    collect_frames: bool = False,
    max_frames: int = 900,
    frame_skip: int = 1,
    show_nn: bool = True,
    render_pipes: int = None,
    debug: bool = False,
):
    rng = np.random.default_rng(int(seed) + 10000)
    obs, info = env.reset(seed=int(seed))
    frames = []
    steps = 0
    frame_skip = max(1, int(frame_skip))

    if debug:
        print("=" * 116)
        print(
            f"{'Step':>4} | {'BirdY':>6} | {'Vel':>6} | {'dx':>5} | {'Top':>5} | {'Bot':>5} | "
            f"{'H0(Drp)':>7} {'H1(Cil)':>7} {'H2(Gnd)':>7} {'H3(Div)':>7} {'H4(UpB)':>7} | {'Action':<7} | {'Score':>5}"
        )
        print("-" * 116)

    while True:
        x = extract_features(obs)
        logits, h1 = forward_with_activations(x, weights)
        probs = softmax(logits)
        action = int(np.argmax(logits)) if deterministic else int(rng.choice(len(probs), p=probs))

        if debug and steps < 200:
            print(
                f"{steps:4d} | {obs['bird_y']:6.1f} | {obs['bird_v']:+6.2f} | {obs['dx_pipe']:5.1f} | "
                f"{obs['pipe_top_y']:5.1f} | {obs['pipe_bot_y']:5.1f} | "
                f"{h1[0]:+7.2f} {h1[1]:+7.2f} {h1[2]:+7.2f} {h1[3]:+7.2f} {h1[4]:+7.2f} | "
                f"{OUTPUT_LABELS[action]:<7} | {obs['score']:5d}"
            )

        if collect_frames and (steps % frame_skip == 0) and len(frames) < max_frames:
            frames.append(render_frame(obs, x, h1, logits, probs, action, weights, show_nn=show_nn))

        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

        reached_render_target = (
            collect_frames
            and (
                len(frames) >= max_frames
                or (render_pipes is not None and render_pipes > 0 and info["score"] >= render_pipes)
            )
        )

        if terminated or truncated or reached_render_target:
            if collect_frames and len(frames) < max_frames:
                x_end = extract_features(obs)
                l_end, h_end = forward_with_activations(x_end, weights)
                frames.append(
                    render_frame(obs, x_end, h_end, l_end, softmax(l_end), 0, weights, show_nn=show_nn)
                )
            break

    return {
        "score": int(info["score"]),
        "steps": int(steps),
        "survived": bool(not terminated),
        "frames": frames,
    }


def _lerp_color(c1, c2, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def render_frame(
    obs: dict,
    x: np.ndarray,
    h1: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    action: int,
    weights: dict,
    show_nn: bool = True,
) -> Image.Image:
    """
    Render a frame:
      - show_nn=True  (680x512): Left Flappy Bird gameplay + Right Live 5 -> 8 -> 2 Neural Network visualizer
      - show_nn=False (288x512): Flappy Bird gameplay only
    """
    game_w = 288
    panel_w = 392 if show_nn else 0
    total_w = game_w + panel_w
    total_h = 512

    img = Image.new("RGB", (total_w, total_h), (20, 24, 34))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # ---------------- LEFT PANEL: FLAPPY BIRD GAMEPLAY ----------------
    ground_y = int(obs["ground_y"])
    # Sky
    draw.rectangle([0, 0, game_w - 1, ground_y], fill=(112, 197, 206))
    # Subtle distant clouds
    for cx, cy in ((55, 90), (175, 65), (245, 115)):
        draw.ellipse([cx - 26, cy - 12, cx + 26, cy + 12], fill=(225, 247, 250))
        draw.ellipse([cx - 16, cy - 20, cx + 16, cy + 6], fill=(235, 250, 252))

    # Pipes
    pw = int(obs["pipe_width"])
    for p in obs["pipes"]:
        px = int(round(p["x"]))
        ty = int(round(p["top_y"]))
        by = int(round(p["bot_y"]))
        if px + pw < -4 or px > game_w + 4:
            continue
        # Top pipe body + lip
        draw.rectangle([px, 0, px + pw, ty], fill=(115, 191, 46), outline=(45, 85, 20), width=2)
        draw.rectangle([px + 6, 0, px + 14, max(0, ty - 18)], fill=(154, 224, 82))
        draw.rectangle([px - 3, max(0, ty - 18), px + pw + 3, ty], fill=(115, 191, 46), outline=(45, 85, 20), width=2)

        # Bottom pipe body + lip
        draw.rectangle([px, by, px + pw, ground_y], fill=(115, 191, 46), outline=(45, 85, 20), width=2)
        draw.rectangle([px + 6, by + 18, px + 14, ground_y], fill=(154, 224, 82))
        draw.rectangle([px - 3, by, px + pw + 3, min(ground_y, by + 18)], fill=(115, 191, 46), outline=(45, 85, 20), width=2)

    # Analytical target flight line inside next pipe gap
    bot_margin = DEFAULT_WEIGHT_PARAMS["bot_margin"]
    tgt_y = int(round(obs["pipe_bot_y"] - bot_margin * obs["ground_y"]))
    nx0 = max(0, int(round(obs["pipe_x"])) - 20)
    nx1 = min(game_w - 1, int(round(obs["pipe_x"] + pw)) + 10)
    for dx in range(nx0, nx1, 10):
        draw.line([(dx, tgt_y), (min(dx + 5, nx1), tgt_y)], fill=(255, 240, 120), width=2)

    # Scrolling ground
    draw.rectangle([0, ground_y, game_w - 1, ground_y + 14], fill=(115, 191, 46), outline=(45, 85, 20))
    draw.rectangle([0, ground_y + 14, game_w - 1, total_h - 1], fill=(222, 216, 149))
    off = int(round(obs["ground_offset"]))
    for gx in range(-24, game_w + 24, 24):
        sx = gx - off
        pts = [
            (max(0, min(game_w - 1, sx)), ground_y + 14),
            (max(0, min(game_w - 1, sx + 10)), ground_y + 14),
            (max(0, min(game_w - 1, sx + 18)), ground_y + 2),
            (max(0, min(game_w - 1, sx + 8)), ground_y + 2),
        ]
        draw.polygon(pts, fill=(154, 224, 82))

    # Bird sprite (body, wing, eye, beak, subtle flap glow)
    bx = int(round(obs["bird_x"]))
    by = int(round(obs["bird_y"]))
    r = 11
    if action == 1:
        draw.ellipse([bx - r - 4, by - r - 4, bx + r + 4, by + r + 4], outline=(255, 255, 180), width=2)
    draw.ellipse([bx - r - 2, by - r, bx + r + 2, by + r], fill=(248, 208, 48), outline=(70, 50, 15), width=2)
    # Wing
    wing_dy = 3 if action == 1 else -1
    draw.ellipse([bx - 9, by - 3 + wing_dy, bx + 1, by + 5 + wing_dy], fill=(255, 245, 185), outline=(70, 50, 15))
    # Eye
    draw.ellipse([bx + 2, by - 7, bx + 9, by], fill=(255, 255, 255), outline=(40, 40, 40))
    draw.ellipse([bx + 5, by - 5, bx + 8, by - 2], fill=(20, 20, 20))
    # Beak
    draw.polygon([(bx + 9, by - 1), (bx + 17, by + 2), (bx + 9, by + 5)], fill=(238, 102, 42), outline=(80, 30, 10))

    # Score badge
    draw.rectangle([10, 10, 118, 36], fill=(20, 24, 34), outline=(255, 255, 255))
    draw.text((20, 18), f"PIPES: {obs['score']:3d}", fill=(255, 235, 100), font=font)

    if not show_nn:
        return img

    # Divider line
    draw.line([(game_w, 0), (game_w, total_h)], fill=(65, 75, 95), width=2)

    # ---------------- RIGHT PANEL: LIVE 5 -> 8 -> 2 NEURAL NETWORK ----------------
    ox = game_w
    draw.text((ox + 16, 14), "WEIGHT-SPACE MLP (5 -> 8 -> 2)", fill=(235, 242, 255), font=font)
    draw.text((ox + 16, 30), "Zero-Training Analytical Weights | Live Activations", fill=(140, 160, 190), font=font)

    # Node coordinates
    in_x = ox + 78
    hid_x = ox + 206
    out_x = ox + 324

    in_ys = [100 + i * 74 for i in range(5)]
    hid_ys = [72 + i * 54 for i in range(8)]
    out_ys = [195, 315]

    W1 = weights["W1"]
    W2 = weights["W2"]
    max_w1 = max(1e-6, float(np.max(np.abs(W1))))
    max_w2 = max(1e-6, float(np.max(np.abs(W2))))

    # Draw W1 connections (input -> hidden)
    for i in range(5):
        for j in range(8):
            w = float(W1[i, j])
            if abs(w) < 1e-4:
                continue
            strength = min(1.0, abs(w) / max_w1)
            col = _lerp_color((40, 55, 85), (75, 175, 255), strength) if w > 0 else _lerp_color((75, 40, 45), (255, 95, 95), strength)
            width = 1 + int(round(2.0 * strength))
            draw.line([(in_x, in_ys[i]), (hid_x, hid_ys[j])], fill=col, width=width)

    # Draw W2 connections (hidden -> output)
    for j in range(8):
        for k in range(2):
            w = float(W2[j, k])
            if abs(w) < 1e-4:
                continue
            strength = min(1.0, abs(w) / max_w2)
            col = _lerp_color((40, 55, 85), (85, 220, 155), strength) if w > 0 else _lerp_color((75, 40, 45), (255, 110, 95), strength)
            width = 1 + int(round(2.5 * strength))
            draw.line([(hid_x, hid_ys[j]), (out_x, out_ys[k])], fill=col, width=width)

    # Draw Input nodes
    for i in range(5):
        cy = in_ys[i]
        val = float(x[i])
        t = (val + 1.0) * 0.5 if i == 1 else val
        fill = _lerp_color((45, 60, 85), (100, 210, 255), t)
        draw.ellipse([in_x - 13, cy - 13, in_x + 13, cy + 13], fill=fill, outline=(220, 230, 245), width=2)
        draw.text((ox + 10, cy - 11), INPUT_LABELS[i], fill=(205, 215, 230), font=font)
        draw.text((ox + 10, cy + 2), f"{val:+.2f}" if i == 1 else f"{val:.2f}", fill=(135, 195, 240), font=font)

    # Draw Hidden nodes (tanh in [-1, +1])
    for j in range(8):
        cy = hid_ys[j]
        act_v = float(h1[j])
        is_spare = (j >= 6)
        if is_spare:
            fill = (38, 42, 54)
            outline = (80, 88, 105)
        elif act_v >= 0.0:
            fill = _lerp_color((45, 55, 70), (70, 235, 145), act_v)
            outline = (225, 255, 235) if act_v > 0.5 else (175, 190, 210)
        else:
            fill = _lerp_color((45, 55, 70), (195, 70, 85), -act_v)
            outline = (165, 175, 195)
        draw.ellipse([hid_x - 13, cy - 13, hid_x + 13, cy + 13], fill=fill, outline=outline, width=2)
        draw.text((hid_x - 10, cy - 5), f"H{j}", fill=(15, 18, 25) if act_v > 0.4 else (220, 228, 240), font=font)
        lbl_col = (110, 120, 140) if is_spare else ((120, 245, 175) if act_v > 0.4 else (175, 185, 205))
        draw.text((hid_x - 36, cy + 15), HIDDEN_LABELS[j], fill=lbl_col, font=font)

    # Draw Output nodes
    for k in range(2):
        cy = out_ys[k]
        p_val = float(probs[k])
        is_chosen = (k == action)
        fill = (255, 215, 75) if (k == 1 and is_chosen) else ((85, 195, 255) if is_chosen else (45, 52, 68))
        outline = (255, 255, 255) if is_chosen else (130, 140, 160)
        draw.ellipse([out_x - 16, cy - 16, out_x + 16, cy + 16], fill=fill, outline=outline, width=2)
        draw.text((out_x + 22, cy - 12), OUTPUT_LABELS[k], fill=(255, 245, 175) if is_chosen else (180, 190, 210), font=font)
        draw.text((out_x + 22, cy + 2), f"{p_val*100:4.0f}%", fill=(220, 230, 245), font=font)

    # Footer legend
    draw.rectangle([ox + 12, total_h - 32, total_w - 12, total_h - 10], fill=(30, 36, 50), outline=(60, 72, 95))
    draw.text(
        (ox + 20, total_h - 26),
        "Edges: +Blue/Green, -Red | Nodes: Green=+1, Red=-1 | 66 Params",
        fill=(165, 180, 205),
        font=font,
    )

    return img


def main():
    parser = argparse.ArgumentParser(description="Evaluate Flappy Bird Weight-Space MLP")
    parser.add_argument("--weights", type=str, default="flappy_weights.npz")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pipes", type=int, default=100, help="Pipe cap per episode (prevents infinite runs)")
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--pipe-gap", type=float, default=100.0)
    parser.add_argument("--sticky-prob", type=float, default=0.0)
    parser.add_argument("--stochastic", action="store_true", help="Sample from softmax instead of argmax")
    parser.add_argument("--debug-episode", action="store_true")
    parser.add_argument("--render-episode", action="store_true")
    parser.add_argument("--no-nn", action="store_true", help="Render gameplay only (288x512) without neural network panel")
    parser.add_argument("--save-gif", type=str, default="flappy_episode.gif")
    parser.add_argument("--render-pipes", type=int, default=12, help="Stop GIF recording after N pipes cleared (0 = use --max-frames only)")
    parser.add_argument("--max-frames", type=int, default=900, help="Maximum frames to include in the GIF")
    parser.add_argument("--frame-skip", type=int, default=2, help="Record every Nth physics frame (2 = 2x more pipes per GIF frame)")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    w_path = args.weights if os.path.isabs(args.weights) else os.path.join(out_dir, args.weights)
    weights = load_or_build_weights(w_path)

    env = FlappyBirdEnv(
        pipe_gap=args.pipe_gap,
        sticky_prob=args.sticky_prob,
        max_pipes=max(args.max_pipes, args.render_pipes),
        max_steps=args.max_steps,
    )

    if args.debug_episode:
        res = run_episode(env, weights, seed=args.seed, deterministic=not args.stochastic, debug=True)
        print(f"\nDebug Episode (seed={args.seed}) | Pipes Cleared: {res['score']} | Steps: {res['steps']} | Survived: {res['survived']}")
        return

    if args.render_episode:
        show_nn = not args.no_nn
        res = run_episode(
            env,
            weights,
            seed=args.seed,
            deterministic=not args.stochastic,
            collect_frames=True,
            max_frames=args.max_frames,
            frame_skip=args.frame_skip,
            show_nn=show_nn,
            render_pipes=args.render_pipes if args.render_pipes > 0 else None,
        )
        gif_path = args.save_gif if os.path.isabs(args.save_gif) else os.path.join(out_dir, args.save_gif)
        duration_ms = int(round(1000.0 / max(1, args.fps)))
        # Convert to 128-color adaptive palette for crisp visuals and smaller file sizes on long runs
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
        mode_str = "gameplay+NN (680x512)" if show_nn else "gameplay-only (288x512)"
        print(
            f"Saved {len(pal_frames)}-frame animated GIF [{mode_str}] to {gif_path} "
            f"(seed={args.seed}, pipes={res['score']}, steps={res['steps']}, "
            f"frame_skip={args.frame_skip}, size={os.path.getsize(gif_path):,} bytes)"
        )
        return

    scores = []
    survived_count = 0
    for ep in range(args.episodes):
        ep_seed = args.seed + ep
        res = run_episode(env, weights, seed=ep_seed, deterministic=not args.stochastic)
        scores.append(res["score"])
        if res["survived"]:
            survived_count += 1
        if args.episodes <= 20 or (ep + 1) % 10 == 0 or ep == 0:
            print(
                f"Episode {ep + 1:3d}/{args.episodes} | Pipes: {res['score']:3d} | "
                f"Steps: {res['steps']:5d} | Survived: {res['survived']}"
            )

    arr = np.asarray(scores, dtype=np.float64)
    print("-" * 64)
    print(
        f"Summary ({args.episodes} eps, gap={args.pipe_gap:.0f}px, sticky={args.sticky_prob:.0%}) | "
        f"Mean: {arr.mean():.2f} | Median: {np.median(arr):.1f} | Min: {arr.min():.0f} | Max: {arr.max():.0f} | "
        f"Full-Clear Rate: {survived_count}/{args.episodes} ({100.0 * survived_count / args.episodes:.1f}%)"
    )

    results_path = os.path.join(out_dir, "eval_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "episodes": args.episodes,
                "pipe_gap": args.pipe_gap,
                "sticky_prob": args.sticky_prob,
                "max_pipes": args.max_pipes,
                "mean_score": float(arr.mean()),
                "median_score": float(np.median(arr)),
                "min_score": float(arr.min()),
                "max_score": float(arr.max()),
                "full_clear_rate": float(survived_count / max(1, args.episodes)),
                "scores": scores,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
