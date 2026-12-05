# evaluate.py
import argparse
import json
import os
import numpy as np

from breakout_policy import act, build_weights, forward_with_activations

try:
    from minatar import Environment
    HAS_MINATAR = True
except ImportError:
    HAS_MINATAR = False


class ExactMinAtarBreakoutFallback:
    """
    Exact replica of kenjyoung/MinAtar/minatar/environments/breakout.py
    with sticky_action_prob=0.1 wrapper, used only if `minatar` package is absent.
    """
    def __init__(self, sticky_action_prob: float = 0.1, seed: int = None):
        self.sticky_action_prob = sticky_action_prob
        self.random = np.random.RandomState(seed)
        self.action_map = ['n', 'l', 'u', 'r', 'd', 'f']
        self.reset()

    def reset(self):
        self.ball_y = 3
        ball_start = self.random.randint(2)
        self.ball_x, self.ball_dir = [(0, 2), (9, 3)][ball_start]
        self.pos = 4
        self.brick_map = np.zeros((10, 10), dtype=bool)
        self.brick_map[1:4, :] = True
        self.strike = False
        self.last_x = self.ball_x
        self.last_y = self.ball_y
        self.terminal = False
        self.last_action = 0

    def act(self, a: int):
        r = 0
        if self.terminal:
            return r, self.terminal

        if self.random.rand() < self.sticky_action_prob:
            a = self.last_action
        self.last_action = a
        a_char = self.action_map[a]

        if a_char == 'l':
            self.pos = max(0, self.pos - 1)
        elif a_char == 'r':
            self.pos = min(9, self.pos + 1)

        self.last_x = self.ball_x
        self.last_y = self.ball_y
        if self.ball_dir == 0:
            new_x, new_y = self.ball_x - 1, self.ball_y - 1
        elif self.ball_dir == 1:
            new_x, new_y = self.ball_x + 1, self.ball_y - 1
        elif self.ball_dir == 2:
            new_x, new_y = self.ball_x + 1, self.ball_y + 1
        elif self.ball_dir == 3:
            new_x, new_y = self.ball_x - 1, self.ball_y + 1

        strike_toggle = False
        if new_x < 0 or new_x > 9:
            new_x = max(0, min(9, new_x))
            self.ball_dir = [1, 0, 3, 2][self.ball_dir]
        if new_y < 0:
            new_y = 0
            self.ball_dir = [3, 2, 1, 0][self.ball_dir]
        elif self.brick_map[new_y, new_x] == 1:
            strike_toggle = True
            if not self.strike:
                r += 1
                self.strike = True
                self.brick_map[new_y, new_x] = False
                new_y = self.last_y
                self.ball_dir = [3, 2, 1, 0][self.ball_dir]
        elif new_y == 9:
            if np.count_nonzero(self.brick_map) == 0:
                self.brick_map[1:4, :] = True
            if self.ball_x == self.pos:
                self.ball_dir = [3, 2, 1, 0][self.ball_dir]
                new_y = self.last_y
            elif new_x == self.pos:
                self.ball_dir = [2, 3, 0, 1][self.ball_dir]
                new_y = self.last_y
            else:
                self.terminal = True

        if not strike_toggle:
            self.strike = False

        self.ball_x = new_x
        self.ball_y = new_y
        return r, self.terminal

    def state(self) -> np.ndarray:
        s = np.zeros((10, 10, 4), dtype=bool)
        s[self.ball_y, self.ball_x, 1] = True
        s[self.pos, 9, 0] = False  # ensure clean init
        s = np.zeros((10, 10, 4), dtype=bool)
        s[9, self.pos, 0] = True
        s[self.ball_y, self.ball_x, 1] = True
        s[self.last_y, self.last_x, 2] = True
        s[:, :, 3] = self.brick_map
        return s


def make_env(sticky_action_prob: float = 0.1, seed: int = 42):
    if HAS_MINATAR:
        # Fixed: Removed the invalid 'random_seed' argument which MinAtar's Environment.__init__ does not accept.
        env = Environment("breakout", sticky_action_prob=sticky_action_prob)
        # Set the global numpy random seed as a fallback for MinAtar's RNG
        np.random.seed(seed)
        return env
    return ExactMinAtarBreakoutFallback(sticky_action_prob=sticky_action_prob, seed=seed)


def state_to_frozen_flat(raw_state: np.ndarray) -> np.ndarray:
    """
    Convert MinAtar (10, 10, 4) state [paddle, ball, trail, brick]
    to FROZEN SPEC (6, 10, 10) float32 tensor and flatten in Channel-Major order.
    CH0: Paddle, CH1: Empty, CH2: Bricks, CH3: Ball, CH4: Trail, CH5: Empty.
    """
    obs = np.zeros((6, 10, 10), dtype=np.float32)
    obs[0] = raw_state[:, :, 0]  # Paddle
    obs[2] = raw_state[:, :, 3]  # Bricks
    obs[3] = raw_state[:, :, 1]  # Ball
    obs[4] = raw_state[:, :, 2]  # Trail
    return obs.reshape(600)


def run_debug_episode(weights: dict, seed: int = 42, max_debug_steps: int = 200):
    env = make_env(sticky_action_prob=0.1, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed)

    h1_names = [
        "H1_0(pad_x)", "H1_1(ball_x)", "H1_2(trail_x)", "H1_3(y_lead)",
        "H1_4(has_b)", "H1_5(vx_R)", "H1_6(vx_L)", "H1_7(has_tr)"
    ] + [f"H1_{i}" for i in range(8, 32)]
    action_names = ["NOOP", "LEFT", "UP", "RIGHT", "DOWN", "FIRE"]

    print("=" * 105)
    print(f"{'Step':>4} | {'Ball(x,y)':>9} | {'Trail(x,y)':>10} | {'Pad_x':>5} | {'Pred_x':>6} | {'Action':>6} | {'Top H1 Units'}")
    print("-" * 105)

    for step in range(max_debug_steps):
        raw_state = env.state()
        obs_flat = state_to_frozen_flat(raw_state)
        logits, h1, _ = forward_with_activations(obs_flat, weights)
        action = act(obs_flat, weights, deterministic=False, rng=rng)

        pad_pos = np.argwhere(raw_state[:, :, 0])
        ball_pos = np.argwhere(raw_state[:, :, 1])
        trail_pos = np.argwhere(raw_state[:, :, 2])

        px = int(pad_pos[0][1]) if len(pad_pos) else -1
        by, bx = (int(ball_pos[0][0]), int(ball_pos[0][1])) if len(ball_pos) else (-1, -1)
        ty, tx = (int(trail_pos[0][0]), int(trail_pos[0][1])) if len(trail_pos) else (-1, -1)

        vx_sign = 1 if h1[5] > 0 else (-1 if h1[6] > 0 else 0)
        pred_x = (h1[1] + vx_sign * h1[3]) / 0.05 + 4.5

        top_idx = np.argsort(np.abs(h1))[::-1][:3]
        top_str = ", ".join(f"{h1_names[i]}={h1[i]:+.2f}" for i in top_idx)

        print(f"{step:>4} | ({bx:>2},{by:>2})   | ({tx:>2},{ty:>2})    | {px:>5} | {pred_x:>6.1f} | {action_names[action]:>6} | {top_str}")

        _, done = env.act(action)
        if done:
            print(f"Episode terminated at step {step + 1}.")
            break


def run_render_episode(weights: dict, save_gif_path: str = "breakout_episode.gif", seed: int = 42, max_steps: int = 10000):
    env = make_env(sticky_action_prob=0.1, seed=seed)
    env.reset()
    rng = np.random.default_rng(seed)
    frames = []
    total_score = 0

    for step in range(max_steps):
        raw_state = env.state()
        # Create RGB image (10x10x3) upscaled to (100x100x3)
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[raw_state[:, :, 3]] = [60, 160, 255]   # Bricks: Blue
        img[raw_state[:, :, 2]] = [120, 80, 0]     # Trail: Dim Orange
        img[raw_state[:, :, 1]] = [255, 220, 0]    # Ball: Bright Yellow
        img[raw_state[:, :, 0]] = [50, 255, 100]   # Paddle: Green
        upscaled = np.repeat(np.repeat(img, 12, axis=0), 12, axis=1)
        frames.append(upscaled)

        obs_flat = state_to_frozen_flat(raw_state)
        action = act(obs_flat, weights, deterministic=False, rng=rng)
        r, done = env.act(action)
        total_score += int(r)
        if done:
            break

    try:
        from PIL import Image
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(
            save_gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=40,
            loop=0,
        )
        print(f"Saved full episode GIF ({len(frames)} frames, score={total_score}) to {save_gif_path}")
    except ImportError:
        npz_fallback = save_gif_path.replace(".gif", "_frames.npz")
        np.savez_compressed(npz_fallback, frames=np.array(frames, dtype=np.uint8))
        print(f"PIL not installed; saved {len(frames)} RGB frames (score={total_score}) to {npz_fallback}")


def evaluate_policy(weights: dict, episodes: int = 100, max_steps: int = 10000, seed: int = 42):
    scores = []
    lengths = []
    lives_used = []
    log_lines = []

    for ep in range(episodes):
        env = make_env(sticky_action_prob=0.1, seed=seed + ep)
        env.reset()
        rng = np.random.default_rng(seed + ep)

        ep_score = 0
        ep_steps = 0
        for step in range(max_steps):
            raw_state = env.state()
            obs_flat = state_to_frozen_flat(raw_state)
            action = act(obs_flat, weights, deterministic=False, rng=rng)
            r, done = env.act(action)
            ep_score += int(r)
            ep_steps += 1
            if done:
                break

        scores.append(ep_score)
        lengths.append(ep_steps)
        lives_used.append(1)  # MinAtar Breakout is strictly single-life
        line = f"Episode {ep + 1:04d} | Score: {ep_score:4d} | Steps: {ep_steps:5d} | Lives Used: 1"
        log_lines.append(line)

    scores_arr = np.array(scores, dtype=np.float32)
    lengths_arr = np.array(lengths, dtype=np.float32)

    hist_counts, hist_edges = np.histogram(scores_arr, bins=[0, 1, 25, 50, 100, 200, 300, 600])
    histogram = {
        f"[{int(hist_edges[i])}, {int(hist_edges[i+1])})": int(hist_counts[i])
        for i in range(len(hist_counts))
    }

    results = {
        "episodes": episodes,
        "max_steps": max_steps,
        "sticky_action_prob": 0.1,
        "action_selection": "categorical_softmax",
        "mean_score": round(float(np.mean(scores_arr)), 2),
        "median_score": round(float(np.median(scores_arr)), 2),
        "max_score": int(np.max(scores_arr)),
        "min_score": int(np.min(scores_arr)),
        "mean_episode_length": round(float(np.mean(lengths_arr)), 2),
        "mean_lives_used": 1.0,
        "pct_score_gt_0": round(float(np.mean(scores_arr > 0) * 100.0), 2),
        "pct_score_gt_100": round(float(np.mean(scores_arr > 100) * 100.0), 2),
        "pct_score_gt_300": round(float(np.mean(scores_arr > 300) * 100.0), 2),
        "score_histogram": histogram,
        "per_episode_scores": [int(s) for s in scores],
        "per_episode_lengths": [int(l) for l in lengths],
    }

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open("eval_log.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")

    print("=" * 68)
    print(f"EVALUATION SUMMARY ({episodes} Episodes | Sticky=0.1 | Softmax Sampling)")
    print("-" * 68)
    print(f"Mean Score          : {results['mean_score']}")
    print(f"Median Score        : {results['median_score']}")
    print(f"Max Score           : {results['max_score']}")
    print(f"Mean Episode Length : {results['mean_episode_length']} steps")
    print(f"Mean Lives Used     : {results['mean_lives_used']}")
    print(f"% Episodes > 0      : {results['pct_score_gt_0']}%")
    print(f"% Episodes > 100    : {results['pct_score_gt_100']}%")
    print(f"% Episodes > 300    : {results['pct_score_gt_300']}%")
    print("-" * 68)
    print("Score Histogram:")
    for bin_label, count in histogram.items():
        bar = "#" * int(round(count * 40 / max(1, episodes)))
        print(f"  {bin_label:<12}: {count:>4} | {bar}")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Hand-Designed MinAtar Breakout MLP Policy")
    parser.add_argument("--weights", type=str, default="breakout_weights.npz", help="Path to .npz weights file")
    parser.add_argument("--episodes", type=int, default=100, help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=10000, help="Max steps per episode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--debug-episode", action="store_true", help="Log first 200 steps of 1 episode in detail")
    parser.add_argument("--render-episode", action="store_true", help="Play and render 1 full episode")
    parser.add_argument("--save-gif", type=str, default="breakout_episode.gif", help="Output path for rendered GIF")
    args = parser.parse_args()

    if os.path.exists(args.weights):
        data = np.load(args.weights)
        weights = {k: data[k] for k in ["W1", "b1", "W2", "b2", "W3", "b3"]}
    else:
        weights = build_weights()
        np.savez(args.weights, **weights)

    if args.debug_episode:
        run_debug_episode(weights, seed=args.seed)
    elif args.render_episode:
        run_render_episode(weights, save_gif_path=args.save_gif, seed=args.seed, max_steps=args.max_steps)
    else:
        evaluate_policy(weights, episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)


if __name__ == "__main__":
    main()