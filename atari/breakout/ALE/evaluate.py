# evaluate.py
import argparse
import json
import os
import numpy as np
import gymnasium as gym
import ale_py

from breakout_policy import (
    act,
    build_weights,
    forward_with_activations,
    preprocess_obs,
)

gym.register_envs(ale_py)

ACTION_NAMES = {0: "NOOP", 1: "FIRE", 2: "RIGHT", 3: "LEFT"}


def load_or_build_weights(weights_path: str) -> dict:
    if os.path.exists(weights_path):
        data = np.load(weights_path)
        return {k: data[k].astype(np.float32) for k in ["W1", "b1", "W2", "b2", "W3", "b3"]}
    weights = build_weights()
    np.savez(weights_path, **weights)
    return weights


def make_ale_env(render_mode=None):
    return gym.make(
        "ALE/Breakout-v5",
        frameskip=4,
        repeat_action_probability=0.25,
        render_mode=render_mode,
    )


def build_histogram(scores: list) -> dict:
    bins = [(0, 0), (1, 5), (6, 15), (16, 30), (31, 60), (61, 100), (101, 300), (301, 1000)]
    hist = {}
    for lo, hi in bins:
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        hist[label] = sum(1 for s in scores if lo <= s <= hi)
    return hist


def run_render_episode(
    weights: dict,
    save_gif_path: str = "breakout_episode.gif",
    seed: int = 42,
    max_steps: int = 10000,
    deterministic: bool = False,
):
    from PIL import Image

    env = make_ale_env(render_mode="rgb_array")
    rng = np.random.default_rng(seed)

    obs_rgb, info = env.reset(seed=seed)
    prev_state = None
    current_lives = int(info.get("lives", 5))
    frames = []
    ep_reward = 0.0
    steps = 0

    while steps < max_steps:
        img = Image.fromarray(obs_rgb).resize((320, 420), resample=Image.NEAREST)
        frames.append(img)

        obs_flat, prev_state = preprocess_obs(obs_rgb, prev_state)
        action = act(obs_flat, weights, deterministic=deterministic, rng=rng)
        obs_rgb, reward, terminated, truncated, info = env.step(action)

        ep_reward += float(reward)
        steps += 1

        new_lives = int(info.get("lives", current_lives))
        if new_lives < current_lives:
            prev_state = None
            current_lives = new_lives

        if terminated or truncated:
            break

    env.close()

    if frames:
        frames[0].save(
            save_gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=40,
            loop=0,
        )
    print(f"Saved GIF ({len(frames)} frames, Score={ep_reward:.1f}, Steps={steps}) to {save_gif_path}")


def run_debug_episode(weights: dict, seed: int = 42, debug_steps: int = 200, deterministic: bool = False):
    env = make_ale_env(render_mode=None)
    rng = np.random.default_rng(seed)

    obs_rgb, info = env.reset(seed=seed)
    prev_state = None
    current_lives = int(info.get("lives", 5))

    print("=" * 115)
    print(
        f"{'Step':>4} | {'Ball(x,y)':>9} | {'Prev(x,y)':>9} | {'Pad_x':>5} | "
        f"{'vx':>4} | {'vy':>4} | {'Target_x':>8} | {'HasBall':>7} | {'WaitLaunch':>10} | {'Action':<6} | {'Lives':>5}"
    )
    print("-" * 115)

    for step in range(debug_steps):
        obs_flat, prev_state = preprocess_obs(obs_rgb, prev_state)
        _, h1, h2 = forward_with_activations(obs_flat, weights)
        action = act(obs_flat, weights, deterministic=deterministic, rng=rng)

        bx = prev_state["ball_x"]
        by = prev_state["ball_y"]
        pbx = prev_state["prev_ball_x"]
        pby = prev_state["prev_ball_y"]
        px = prev_state["paddle_x"]
        tx_f = prev_state.get("target_x_f", None)

        has_ball = bool(h1[3] > 0.0)
        waiting_launch = bool(h2[6] > 0.0)

        if bx is not None and pbx is not None:
            vx = bx - pbx
            vy = by - pby
            vx_str = f"{vx:+4d}"
            vy_str = f"{vy:+4d}"
        elif bx is not None:
            vx_str = "   0"
            vy_str = "   0"
        else:
            vx_str = "  NA"
            vy_str = "  NA"

        target_str = f"{tx_f:8.2f}" if tx_f is not None else "      NA"
        ball_str = f"({bx:2d},{by:2d})" if bx is not None else " (NA,NA)"
        prev_str = f"({pbx:2d},{pby:2d})" if pbx is not None else " (NA,NA)"
        pad_str = f"{px:5d}" if px is not None else "   NA"

        print(
            f"{step:4d} | {ball_str:>9} | {prev_str:>9} | {pad_str:>5} | "
            f"{vx_str:>4} | {vy_str:>4} | {target_str:>8} | {str(has_ball):>7} | "
            f"{str(waiting_launch):>10} | {ACTION_NAMES[action]:<6} | {current_lives:5d}"
        )

        obs_rgb, _, terminated, truncated, info = env.step(action)
        new_lives = int(info.get("lives", current_lives))
        if new_lives < current_lives:
            prev_state = None
            current_lives = new_lives

        if terminated or truncated:
            print(f"Episode ended at step {step + 1} (terminated={terminated}, truncated={truncated}).")
            break

    env.close()


def run_benchmark(weights: dict, episodes: int = 100, seed: int = 42, max_steps: int = 10000, deterministic: bool = False):
    env = make_ale_env(render_mode=None)
    rng = np.random.default_rng(seed)

    scores = []
    lengths = []
    lives_used_list = []
    log_lines = []

    for ep in range(episodes):
        obs_rgb, info = env.reset(seed=seed + ep)
        prev_state = None
        ep_reward = 0.0
        steps = 0
        initial_lives = int(info.get("lives", 5))
        current_lives = initial_lives

        while steps < max_steps:
            obs_flat, prev_state = preprocess_obs(obs_rgb, prev_state)
            action = act(obs_flat, weights, deterministic=deterministic, rng=rng)
            obs_rgb, reward, terminated, truncated, info = env.step(action)

            ep_reward += float(reward)
            steps += 1

            new_lives = int(info.get("lives", current_lives))
            if new_lives < current_lives:
                prev_state = None
                current_lives = new_lives

            if terminated or truncated:
                break

        lives_used = initial_lives - int(info.get("lives", 0))
        scores.append(ep_reward)
        lengths.append(steps)
        lives_used_list.append(lives_used)

        line = f"Episode {ep + 1:3d}/{episodes} | Score: {ep_reward:6.1f} | Steps: {steps:5d} | Lives Used: {lives_used}"
        log_lines.append(line)
        print(line)

    env.close()

    scores_arr = np.array(scores, dtype=np.float32)
    lengths_arr = np.array(lengths, dtype=np.float32)
    lives_arr = np.array(lives_used_list, dtype=np.float32)
    hist = build_histogram(scores)

    results = {
        "environment": "ALE/Breakout-v5",
        "frameskip": 4,
        "repeat_action_probability": 0.25,
        "episodes": episodes,
        "max_steps": max_steps,
        "deterministic": deterministic,
        "mean_score": float(np.mean(scores_arr)),
        "std_score": float(np.std(scores_arr)),
        "median_score": float(np.median(scores_arr)),
        "max_score": float(np.max(scores_arr)),
        "min_score": float(np.min(scores_arr)),
        "mean_episode_length": float(np.mean(lengths_arr)),
        "mean_lives_used": float(np.mean(lives_arr)),
        "pct_score_gt_0": float(100.0 * np.mean(scores_arr > 0)),
        "pct_score_gt_100": float(100.0 * np.mean(scores_arr > 100)),
        "pct_score_gt_300": float(100.0 * np.mean(scores_arr > 300)),
        "histogram": hist,
        "per_episode_scores": [float(s) for s in scores],
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "eval_results.json")
    log_path = os.path.join(out_dir, "eval_log.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print(f"\nMean Score: {results['mean_score']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hand-Authored ALE Breakout Policy")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "breakout_weights.npz"),
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--debug-episode", action="store_true")
    parser.add_argument("--render-episode", action="store_true")
    parser.add_argument("--save-gif", type=str, default="breakout_episode.gif")
    args = parser.parse_args()

    weights = load_or_build_weights(args.weights)

    if args.debug_episode:
        run_debug_episode(weights, seed=args.seed, debug_steps=200, deterministic=args.deterministic)
    elif args.render_episode:
        run_render_episode(
            weights,
            save_gif_path=args.save_gif,
            seed=args.seed,
            max_steps=args.max_steps,
            deterministic=args.deterministic,
        )
    else:
        run_benchmark(
            weights,
            episodes=args.episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            deterministic=args.deterministic,
        )


if __name__ == "__main__":
    main()
