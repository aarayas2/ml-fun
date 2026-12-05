# tune_weights.py
"""
Gradient-free subspace weight calibration for ALE/Breakout-v5 (v27a).
Optimizes the 6 core structural weight-generator scalars in build_weights(params)
using Common Random Numbers (paired seeds) + held-out validation so sparse,
hand-authored interpretability is 100% preserved while co-adapting weights to
frameskip=4 and 25% sticky actions.

Usage:
  python tune_weights.py                           # fast 2-round coordinate search (25 train / 25 val eps)
  python tune_weights.py --train-episodes 40 --val-episodes 40 --workers 4
  python tune_weights.py --method es --iters 20    # evolutionary perturbation search
"""
import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from breakout_policy import DEFAULT_WEIGHT_PARAMS, act, build_weights, preprocess_obs
from evaluate import make_ale_env


SEARCH_SPACE = {
    "dead_zone_near_shrunk": (0.5, 8.5, 12.5),
    "dead_zone_near_wide":   (0.5, 9.5, 13.5),
    "dead_zone_far":         (0.5, 10.0, 15.0),
    "dead_zone_up":          (0.5, 10.0, 15.0),
    "y_catch_row":           (0.5, 9.5, 13.0),
    "w3_scale":              (5.0, 20.0, 50.0),
}


def _eval_seed_batch(args):
    params, seeds, max_steps, deterministic = args
    weights = build_weights(params)
    env = make_ale_env(render_mode=None)
    scores = []
    for seed in seeds:
        seed = int(seed)
        rng = np.random.default_rng(seed)
        obs_rgb, info = env.reset(seed=seed)
        prev_state = None
        ep_reward = 0.0
        steps = 0
        current_lives = int(info.get("lives", 5))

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

        scores.append(ep_reward)
    env.close()
    return scores


def evaluate_params(
    params: dict,
    seeds: list,
    max_steps: int = 10000,
    deterministic: bool = False,
    workers: int = 1,
):
    if workers <= 1 or len(seeds) < 4:
        scores = _eval_seed_batch((params, seeds, max_steps, deterministic))
    else:
        chunks = [[int(s) for s in c] for c in np.array_split(seeds, workers) if len(c) > 0]
        tasks = [(params, chunk, max_steps, deterministic) for chunk in chunks]
        scores = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_eval_seed_batch, tasks):
                scores.extend(part)
    arr = np.asarray(scores, dtype=np.float32)
    return float(arr.mean()), float(np.median(arr)), float(arr.std()), scores


def run_coordinate_search(
    start_params: dict,
    train_seeds: list,
    rounds: int = 2,
    max_steps: int = 10000,
    deterministic: bool = False,
    workers: int = 1,
):
    best_params = dict(start_params)
    best_mean, best_med, best_std, _ = evaluate_params(
        best_params, train_seeds, max_steps, deterministic, workers
    )
    print(f"[Baseline Train] mean={best_mean:6.2f} | median={best_med:5.1f} | std={best_std:5.1f}")

    for r in range(1, rounds + 1):
        scale = 1.0 if r == 1 else 0.5
        improved_in_round = False
        print(f"\n--- Coordinate Search Round {r}/{rounds} (step_scale={scale}) ---")
        for name, (step, lo, hi) in SEARCH_SPACE.items():
            delta = step * scale
            cur_val = float(best_params[name])
            candidates = []
            for sign in (-1.0, +1.0):
                val = round(float(np.clip(cur_val + sign * delta, lo, hi)), 4)
                if abs(val - cur_val) > 1e-6:
                    candidates.append(val)

            best_local = (best_mean, cur_val, best_med, best_std)
            for val in candidates:
                cand_params = dict(best_params)
                cand_params[name] = val
                mean_s, med_s, std_s, _ = evaluate_params(
                    cand_params, train_seeds, max_steps, deterministic, workers
                )
                marker = " *" if mean_s > best_local[0] + 1e-6 else ""
                print(
                    f"  {name:<22s} = {val:6.2f} -> mean={mean_s:6.2f} | med={med_s:5.1f} | std={std_s:5.1f}{marker}"
                )
                if mean_s > best_local[0] + 1e-6:
                    best_local = (mean_s, val, med_s, std_s)

            if best_local[1] != cur_val:
                best_params[name] = best_local[1]
                best_mean, best_med, best_std = best_local[0], best_local[2], best_local[3]
                improved_in_round = True
                print(f"  => ACCEPTED {name} = {best_local[1]:.2f} (train mean={best_mean:.2f})")

        if not improved_in_round:
            print(f"Converged after Round {r}.")
            break

    return best_params, best_mean


def run_es_search(
    start_params: dict,
    train_seeds: list,
    iters: int = 20,
    seed: int = 123,
    max_steps: int = 10000,
    deterministic: bool = False,
    workers: int = 1,
):
    rng = np.random.default_rng(seed)
    best_params = dict(start_params)
    best_mean, best_med, best_std, _ = evaluate_params(
        best_params, train_seeds, max_steps, deterministic, workers
    )
    print(f"[Baseline Train] mean={best_mean:6.2f} | median={best_med:5.1f} | std={best_std:5.1f}")

    keys = list(SEARCH_SPACE.keys())
    for it in range(1, iters + 1):
        cand_params = dict(best_params)
        # Perturb 1-3 randomly selected weight scalars per candidate
        n_mut = int(rng.integers(1, min(4, len(keys) + 1)))
        chosen = rng.choice(keys, size=n_mut, replace=False)
        for name in chosen:
            step, lo, hi = SEARCH_SPACE[name]
            val = float(best_params[name]) + float(rng.normal(0.0, step))
            cand_params[name] = round(float(np.clip(val, lo, hi)), 3)

        mean_s, med_s, std_s, _ = evaluate_params(
            cand_params, train_seeds, max_steps, deterministic, workers
        )
        tag = ""
        if mean_s > best_mean + 1e-6:
            best_params = cand_params
            best_mean, best_med, best_std = mean_s, med_s, std_s
            tag = "  <= NEW BEST"
        diff_str = ", ".join(f"{k}={cand_params[k]:.2f}" for k in chosen)
        print(f"Iter {it:2d}/{iters} | {diff_str:<50s} | mean={mean_s:6.2f} | med={med_s:5.1f}{tag}")

    return best_params, best_mean


def main():
    parser = argparse.ArgumentParser(description="Gradient-Free Subspace Weight Tuner for ALE Breakout")
    parser.add_argument("--method", choices=["coord", "es"], default="coord")
    parser.add_argument("--rounds", type=int, default=2, help="Coordinate search rounds")
    parser.add_argument("--iters", type=int, default=20, help="ES search iterations")
    parser.add_argument("--train-episodes", type=int, default=25)
    parser.add_argument("--val-episodes", type=int, default=25)
    parser.add_argument("--train-seed-start", type=int, default=1000)
    parser.add_argument("--val-seed-start", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--weights-out", type=str, default="breakout_weights.npz")
    args = parser.parse_args()

    t0 = time.time()
    train_seeds = list(range(args.train_seed_start, args.train_seed_start + args.train_episodes))
    val_seeds = list(range(args.val_seed_start, args.val_seed_start + args.val_episodes))

    start_params = dict(DEFAULT_WEIGHT_PARAMS)
    print(f"Starting {args.method} weight calibration | train={len(train_seeds)} eps, val={len(val_seeds)} eps, workers={args.workers}")

    if args.method == "coord":
        cand_params, cand_train_mean = run_coordinate_search(
            start_params, train_seeds, args.rounds, args.max_steps, args.deterministic, args.workers
        )
    else:
        cand_params, cand_train_mean = run_es_search(
            start_params, train_seeds, args.iters, 123, args.max_steps, args.deterministic, args.workers
        )

    print("\n--- Held-Out Validation Check (Paired Seeds) ---")
    base_val_mean, base_val_med, base_val_std, _ = evaluate_params(
        start_params, val_seeds, args.max_steps, args.deterministic, args.workers
    )
    cand_val_mean, cand_val_med, cand_val_std, _ = evaluate_params(
        cand_params, val_seeds, args.max_steps, args.deterministic, args.workers
    )
    print(f"Baseline Val  | mean={base_val_mean:6.2f} | med={base_val_med:5.1f} | std={base_val_std:5.1f}")
    print(f"Candidate Val | mean={cand_val_mean:6.2f} | med={cand_val_med:5.1f} | std={cand_val_std:5.1f}")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.join(out_dir, args.weights_out)
    params_path = os.path.join(out_dir, "tuned_weight_params.json")

    if cand_val_mean >= base_val_mean:
        if os.path.exists(weights_path):
            shutil.copy2(weights_path, os.path.join(out_dir, "breakout_weights_backup.npz"))
        tuned_weights = build_weights(cand_params)
        np.savez(weights_path, **tuned_weights)
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "params": cand_params,
                    "train_mean": cand_train_mean,
                    "val_mean": cand_val_mean,
                    "baseline_val_mean": base_val_mean,
                },
                f,
                indent=2,
            )
        print(f"\nSAVED improved weights to {weights_path} and params to {params_path} ({time.time() - t0:.1f}s)")
    else:
        print(
            f"\nCandidate did not beat baseline on held-out validation ({cand_val_mean:.2f} < {base_val_mean:.2f}); "
            f"keeping existing {weights_path} ({time.time() - t0:.1f}s)."
        )


if __name__ == "__main__":
    main()
