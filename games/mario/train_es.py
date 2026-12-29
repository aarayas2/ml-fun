# train_es.py
"""
Hybrid Weight-Space + Evolution Strategies (ES) Trainer for NES Super Mario Bros. (Stage 102).

Starts from the verified hand-authored 43 -> 31 -> 5 analytical weights (mario_weights.npz)
and optimizes either:
  1. --mode residual (default): Freezes the analytical 43 -> 31 -> 5 MLP and evolves a
     compact 43 -> 16 -> 5 residual adapter (693 params) initialized at zero output, so
     Generation 0 is bit-for-bit identical to Stage 96.
  2. --mode direct: Directly evolves perturbations on the 43 -> 31 -> 5 weights.

Usage:
  # Train residual adapter on World 3 (with World 3-2 regression guard):
  python train_es.py --stages SuperMarioBros-3-1-v0 SuperMarioBros-3-3-v0 SuperMarioBros-3-4-v0 \
                     --guard-stages SuperMarioBros-3-2-v0 \
                     --pop-size 32 --generations 60 --workers 8 --out mario_weights_es.npz

  # Evaluate the learned weights:
  python evaluate.py --stage SuperMarioBros-3-1-v0 --weights mario_weights_es.npz --episodes 1 --death-trace
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from mario_policy import act, build_weights, extract_features
from evaluate import load_or_build_weights, make_mario_env, _env_reset, _env_step


def init_residual_params(in_dim: int = 43, hid_dim: int = 16, out_dim: int = 5, seed: int = 42, suffix: str = "") -> dict:
    """Initialize a small residual MLP with W2_res=0, b2_res=0 so Gen 0 == analytical base."""
    rng = np.random.default_rng(seed)
    return {
        f"W1_res{suffix}": (rng.standard_normal((in_dim, hid_dim)) * 0.15).astype(np.float32),
        f"b1_res{suffix}": np.zeros((hid_dim,), dtype=np.float32),
        f"W2_res{suffix}": np.zeros((hid_dim, out_dim), dtype=np.float32),
        f"b2_res{suffix}": np.zeros((out_dim,), dtype=np.float32),
        f"res_scale{suffix}": np.array(10.0, dtype=np.float32),
    }


def pack_params(param_dict: dict, keys: tuple) -> tuple:
    shapes = [param_dict[k].shape for k in keys]
    flat = np.concatenate([param_dict[k].ravel() for k in keys]).astype(np.float32)
    return flat, shapes


def unpack_params(flat: np.ndarray, keys: tuple, shapes: list) -> dict:
    out = {}
    idx = 0
    for k, sh in zip(keys, shapes):
        sz = int(np.prod(sh))
        out[k] = flat[idx:idx + sz].reshape(sh).astype(np.float32)
        idx += sz
    return out


def rank_normalize(rewards: np.ndarray) -> np.ndarray:
    """Centered rank transformation in [-0.5, 0.5] (OpenAI ES standard, robust to outliers)."""
    n = len(rewards)
    order = np.argsort(rewards)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32)
    return (ranks / max(1, n - 1)) - 0.5


def eval_stage_once(stage: str, weights: dict, max_steps: int = 2200) -> dict:
    env = make_mario_env(stage)
    try:
        obs, info = _env_reset(env)
        prev_state = None
        max_x = 0
        flag_get = False
        prev_life = int(info.get("life", 2))
        steps = 0
        while steps < max_steps:
            ram = env.unwrapped.ram
            x, prev_state = extract_features(ram, prev_state)
            _, env_action, jumped, b_held = act(x, weights, deterministic=True)
            _, _, terminated, truncated, info = _env_step(env, env_action)
            cur_life = int(info.get("life", prev_life))
            if cur_life < prev_life:
                # Stop on first death so fitness reflects single-life mastery
                break
            prev_state["prev_jump"] = 1.0 if jumped else 0.0
            prev_state["prev_b_held"] = bool(b_held)
            steps += 1
            x_pos = int(info.get("x_pos", prev_state["mario_x"]))
            if x_pos > max_x:
                max_x = x_pos
            if info.get("flag_get", False):
                flag_get = True
                break
            if terminated or truncated:
                break
        return {"stage": stage, "max_x": max_x, "flag": flag_get, "steps": steps}
    finally:
        env.close()


def _worker_eval(args_tuple):
    candidate_w, target_stages, guard_stages, max_steps = args_tuple
    fitness = 0.0
    details = {}
    # Guard stages: heavy penalty if a previously cleared stage regresses
    for stg in guard_stages:
        res = eval_stage_once(stg, candidate_w, max_steps=max_steps)
        details[stg] = res
        fitness += float(res["max_x"]) + (1500.0 if res["flag"] else -1500.0)
    # Target stages: reward forward progress + large castle-clear bonus
    for stg in target_stages:
        res = eval_stage_once(stg, candidate_w, max_steps=max_steps)
        details[stg] = res
        fitness += float(res["max_x"]) + (2000.0 if res["flag"] else 0.0)
    return fitness, details


def build_candidate_weights(base_w: dict, theta: np.ndarray, keys: tuple, shapes: list, mode: str, res_scale: float, scale_key: str = "res_scale") -> dict:
    w = {k: v.copy() for k, v in base_w.items()}
    delta = unpack_params(theta, keys, shapes)
    if mode == "residual":
        for k in keys:
            w[k] = delta[k]
        w[scale_key] = np.array(res_scale, dtype=np.float32)
    else:
        for k in keys:
            w[k] = base_w[k] + delta[k]
    return w


def main():
    parser = argparse.ArgumentParser(description="Hybrid Weight-Space + ES Trainer for Super Mario Bros.")
    parser.add_argument("--base-weights", type=str, default="mario_weights.npz")
    parser.add_argument("--out", type=str, default="mario_weights_es.npz")
    parser.add_argument("--mode", type=str, choices=("residual", "direct"), default="residual")
    parser.add_argument("--expert", type=str, choices=("overworld", "castle", "athletic"), default="overworld", help="Which Area-Routed Residual Expert to train")
    parser.add_argument("--hid-res", type=int, default=16, help="Hidden units for residual adapter")
    parser.add_argument("--res-scale", type=float, default=10.0, help="Logit scale for residual adapter")
    parser.add_argument("--stages", nargs="+", default=["SuperMarioBros-3-1-v0", "SuperMarioBros-3-3-v0", "SuperMarioBros-3-4-v0"])
    parser.add_argument("--guard-stages", nargs="*", default=["SuperMarioBros-3-2-v0"])
    parser.add_argument("--pop-size", type=int, default=24, help="Even population size (antithetic pairs)")
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=0.08, help="ES exploration noise std")
    parser.add_argument("--lr", type=float, default=0.04, help="Adam/ES learning rate")
    parser.add_argument("--max-steps", type=int, default=2200)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--elite-pull", type=float, default=0.30, help="Blend theta toward best_theta when a new best is found")
    parser.add_argument("--sigma-decay", type=float, default=0.985, help="Per-generation sigma decay multiplier")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pop_size = args.pop_size if args.pop_size % 2 == 0 else args.pop_size + 1
    half_pop = pop_size // 2
    rng = np.random.default_rng(args.seed)

    base_w = load_or_build_weights(args.base_weights)
    sfx = "" if args.expert == "overworld" else f"_{args.expert}"
    scale_key = f"res_scale{sfx}"
    if args.mode == "residual":
        keys = (f"W1_res{sfx}", f"b1_res{sfx}", f"W2_res{sfx}", f"b2_res{sfx}")
        if all(k in base_w for k in keys):
            init_dict = {k: base_w[k] for k in keys}
        else:
            init_dict = init_residual_params(43, args.hid_res, 5, seed=args.seed, suffix=sfx)
        theta, shapes = pack_params(init_dict, keys)
    else:
        keys = ("W1", "b1", "W2", "b2")
        init_dict = {k: np.zeros_like(base_w[k]) for k in keys}
        theta, shapes = pack_params(init_dict, keys)

    print(f"=== Hybrid Weight-Space + ES Trainer (mode={args.mode}, expert={args.expert}, params={theta.size}, pop={pop_size}, workers={args.workers}) ===")
    print(f"Target stages: {args.stages} | Guard stages: {args.guard_stages}")

    # Evaluate Generation 0 baseline
    w0 = build_candidate_weights(base_w, theta, keys, shapes, args.mode, args.res_scale, scale_key)
    best_fit, best_det = _worker_eval((w0, args.stages, args.guard_stages, args.max_steps))
    best_theta = theta.copy()
    det_str = " | ".join(f"{s.split('-')[1]}-{s.split('-')[2]}:{d['max_x']}{'*' if d['flag'] else ''}" for s, d in best_det.items())
    print(f"Gen   0 (Baseline) | Fit={best_fit:8.1f} | {det_str}")

    # Adam optimizer state for clean ES updates
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cur_sigma = float(args.sigma)
        for gen in range(1, args.generations + 1):
            t0 = time.time()
            eps_half = rng.standard_normal((half_pop, theta.size)).astype(np.float32)
            eps_all = np.vstack([eps_half, -eps_half])

            tasks = []
            for i in range(pop_size):
                cand_w = build_candidate_weights(base_w, theta + cur_sigma * eps_all[i], keys, shapes, args.mode, args.res_scale, scale_key)
                tasks.append((cand_w, args.stages, args.guard_stages, args.max_steps))

            results = list(pool.map(_worker_eval, tasks))
            fits = np.array([r[0] for r in results], dtype=np.float32)

            # Track best individual seen so far
            gen_best_idx = int(np.argmax(fits))
            if fits[gen_best_idx] > best_fit:
                best_fit = float(fits[gen_best_idx])
                best_det = results[gen_best_idx][1]
                best_theta = (theta + cur_sigma * eps_all[gen_best_idx]).copy()
                best_w = build_candidate_weights(base_w, best_theta, keys, shapes, args.mode, args.res_scale, scale_key)
                np.savez(args.out, **best_w)
                saved_tag = " [SAVED]"
            else:
                saved_tag = ""

            # Rank-normalized NES gradient + Adam ascent
            shaped = rank_normalize(fits)
            grad = np.dot(shaped, eps_all) / (pop_size * cur_sigma)
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1 ** gen)
            v_hat = v / (1.0 - beta2 ** gen)
            theta = theta + args.lr * m_hat / (np.sqrt(v_hat) + eps_adam)
            if args.elite_pull > 0.0:
                theta = (1.0 - args.elite_pull) * theta + args.elite_pull * best_theta
            cur_sigma = max(0.015, cur_sigma * args.sigma_decay)

            det_str = " | ".join(f"{s.split('-')[1]}-{s.split('-')[2]}:{d['max_x']}{'*' if d['flag'] else ''}" for s, d in best_det.items())
            print(
                f"Gen {gen:3d} ({time.time()-t0:4.1f}s) | Mean={fits.mean():7.1f} Max={fits.max():7.1f} "
                f"Best={best_fit:7.1f} | {det_str}{saved_tag}",
                flush=True,
            )


if __name__ == "__main__":
    main()
