# train_ppo.py
"""
Windowed Residual PPO Trainer (PyTorch) for NES Super Mario Bros. (Stage 179).

Trains a small residual MLP (43 -> hid_res -> 5) on top of the frozen analytical
Weight-Space MLP inside the stuck zone (e.g. World 4-4 X >= 1200), then exports the
trained weights directly into mario_weights_all.npz (pure NumPy at inference time!).

Usage:
  python train_ppo.py --base-weights mario_weights_all.npz --out mario_weights_all.npz ^
      --expert w4_castle_win --stage SuperMarioBros-4-4-v0 --window-x 1200 ^
      --num-envs 4 --updates 200 --hid-res 32
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from mario_policy import (
    ACTION_TO_SIMPLE_MOVEMENT,
    act,
    extract_features,
    forward_with_activations,
)
from evaluate import load_or_build_weights, make_mario_env, _env_reset, _env_step


class ResidualActorCritic(nn.Module):
    """
    Actor adds res_scale * (tanh(x @ W1_res + b1_res) @ W2_res + b2_res) to frozen base logits.
    Zero-initialized output head so update 0 matches the analytical base policy.
    """
    def __init__(self, in_dim: int = 43, hid_res: int = 32, out_dim: int = 5, res_scale: float = 10.0):
        super().__init__()
        self.res_scale = float(res_scale)
        self.fc1 = nn.Linear(in_dim, hid_res)
        self.fc2 = nn.Linear(hid_res, out_dim)
        nn.init.orthogonal_(self.fc1.weight, gain=np.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        self.critic = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        for m in self.critic.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def actor_residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_scale * self.fc2(torch.tanh(self.fc1(x)))

    def forward(self, x: torch.Tensor, base_logits: torch.Tensor):
        logits = base_logits + self.actor_residual(x)
        value = self.critic(x).squeeze(-1)
        return logits, value

    def export_to_weights(self, base_w: dict, suffix: str) -> dict:
        w = {k: v.copy() for k, v in base_w.items()}
        with torch.no_grad():
            # PyTorch Linear weight is (out, in); NumPy mario_policy uses x @ W -> (in, out)
            w[f"W1_res{suffix}"] = self.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            w[f"b1_res{suffix}"] = self.fc1.bias.detach().cpu().numpy().astype(np.float32)
            w[f"W2_res{suffix}"] = self.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            w[f"b2_res{suffix}"] = self.fc2.bias.detach().cpu().numpy().astype(np.float32)
            w[f"res_scale{suffix}"] = np.array(self.res_scale, dtype=np.float32)
        return w


def _compute_base_logits(x: np.ndarray, base_w: dict) -> np.ndarray:
    """Compute frozen analytical base MLP logits (without the target windowed expert)."""
    h1 = np.tanh(np.dot(x, base_w["W1"]) + base_w["b1"])
    return (np.dot(h1, base_w["W2"]) + base_w["b2"]).astype(np.float32)


class WindowedMarioEnv:
    """
    Single NES environment that fast-forwards deterministically using the frozen policy
    until Mario reaches window_x, then exposes PPO steps with anti-loop / anti-stall shaping.
    """
    def __init__(self, stage: str, base_w: dict, window_x: int, max_steps: int = 2400):
        self.stage = stage
        self.is_w44 = ("4-4" in stage)
        self.base_w = base_w
        self.window_x = int(window_x)
        self.max_steps = int(max_steps)
        self.env = make_mario_env(stage)
        self.prev_state = None
        self.prev_life = 2
        self.max_x = 0
        self.steps = 0
        self.stall_steps = 0
        self.wrong_tier_frames = 0
        self.cur_x = None
        self.cur_base_logits = None

    def _reset_to_window(self):
        _, info = _env_reset(self.env)
        self.prev_state = None
        self.prev_life = int(info.get("life", 2))
        self.max_x = 0
        self.steps = 0
        self.stall_steps = 0
        self.wrong_tier_frames = 0

        # Fast-forward deterministically to window_x using frozen base + pre-window expert
        while self.steps < self.max_steps:
            ram = self.env.unwrapped.ram
            x, self.prev_state = extract_features(ram, self.prev_state)
            mx = int(self.prev_state["mario_x"])
            if mx > self.max_x:
                self.max_x = mx
            if mx >= self.window_x:
                self.cur_x = x
                self.cur_base_logits = _compute_base_logits(x, self.base_w)
                return self.cur_x, self.cur_base_logits
            _, env_action, jumped, b_held = act(x, self.base_w, deterministic=True)
            _, _, terminated, truncated, info = _env_step(self.env, env_action)
            cur_life = int(info.get("life", self.prev_life))
            if cur_life < self.prev_life or terminated or truncated:
                # Restart if base somehow died before window
                return self._reset_to_window()
            self.prev_state["prev_jump"] = 1.0 if jumped else 0.0
            self.prev_state["prev_b_held"] = bool(b_held)
            self.steps += 1
        return self._reset_to_window()

    def reset(self):
        return self._reset_to_window()

    def step(self, p_idx: int):
        env_action = ACTION_TO_SIMPLE_MOVEMENT[int(p_idx)]
        jumped = (int(p_idx) == 2)
        b_held = int(p_idx) in (1, 2)
        _, _, terminated, truncated, info = _env_step(self.env, env_action)
        self.steps += 1

        cur_life = int(info.get("life", self.prev_life))
        died = (cur_life < self.prev_life)
        flag_get = bool(info.get("flag_get", False))

        self.prev_state["prev_jump"] = 1.0 if jumped else 0.0
        self.prev_state["prev_b_held"] = bool(b_held)

        ram = self.env.unwrapped.ram
        next_x, self.prev_state = extract_features(ram, self.prev_state)
        x_pos = int(info.get("x_pos", self.prev_state["mario_x"]))
        y_pos = int(self.prev_state["mario_y"])

        reward = -0.015  # small step cost to prevent camping
        done = False
        looped = False
        stalled = False

        if x_pos > self.max_x:
            dx = float(x_pos - self.max_x)
            reward += 0.10 * dx
            if self.is_w44 and 1520 <= x_pos <= 1980 and y_pos >= 148:
                # Extra dense reward for advancing along the true Maze-2 Bottom corridor
                reward += 0.15 * dx
            self.max_x = x_pos
            self.stall_steps = 0
        elif self.max_x >= 400 and x_pos < self.max_x - 128:
            looped = True
            done = True
            reward -= 5.0
        else:
            self.stall_steps += 1
            if self.stall_steps >= 240:
                stalled = True
                done = True
                reward -= 4.0

        # Rely solely on the true NES backward-warp loop detector (x_pos < max_x - 128).

        if flag_get:
            done = True
            reward += 50.0
        elif died:
            done = True
            reward -= 5.0
        elif terminated or truncated or self.steps >= self.max_steps:
            done = True

        ep_info = {"max_x": self.max_x, "flag": flag_get, "looped": looped, "stalled": stalled}
        if done:
            next_x, next_base = self._reset_to_window()
        else:
            next_base = _compute_base_logits(next_x, self.base_w)
            self.cur_x = next_x
            self.cur_base_logits = next_base
        return next_x, next_base, float(reward), bool(done), ep_info

    def close(self):
        self.env.close()


def _env_worker(conn, stage, base_w, window_x, max_steps):
    env = WindowedMarioEnv(stage, base_w, window_x, max_steps)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(env.reset())
            elif cmd == "step":
                conn.send(env.step(data))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class SubprocWindowedVecEnv:
    def __init__(self, num_envs: int, stage: str, base_w: dict, window_x: int, max_steps: int):
        self.num_envs = int(num_envs)
        self.parents = []
        self.procs = []
        ctx = mp.get_context("spawn")
        for _ in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_env_worker, args=(child_conn, stage, base_w, window_x, max_steps))
            p.daemon = True
            p.start()
            child_conn.close()
            self.parents.append(parent_conn)
            self.procs.append(p)

    def reset(self):
        for p in self.parents:
            p.send(("reset", None))
        res = [p.recv() for p in self.parents]
        xs = np.stack([r[0] for r in res], axis=0)
        bs = np.stack([r[1] for r in res], axis=0)
        return xs, bs

    def step(self, actions):
        for p, a in zip(self.parents, actions):
            p.send(("step", int(a)))
        res = [p.recv() for p in self.parents]
        xs = np.stack([r[0] for r in res], axis=0)
        bs = np.stack([r[1] for r in res], axis=0)
        rews = np.array([r[2] for r in res], dtype=np.float32)
        dones = np.array([r[3] for r in res], dtype=np.float32)
        infos = [r[4] for r in res]
        return xs, bs, rews, dones, infos

    def close(self):
        for p in self.parents:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=2.0)


def eval_deterministic(stage: str, weights: dict, max_steps: int = 2400) -> dict:
    env = make_mario_env(stage)
    try:
        _, info = _env_reset(env)
        prev_state = None
        prev_life = int(info.get("life", 2))
        max_x = 0
        flag_get = False
        looped = False
        stalled = False
        stall_steps = 0
        wrong_tier_frames = 0
        bottom_max_x = 0
        is_w44 = ("4-4" in stage)
        steps = 0
        while steps < max_steps:
            ram = env.unwrapped.ram
            x, prev_state = extract_features(ram, prev_state)
            _, env_action, jumped, b_held = act(x, weights, deterministic=True)
            _, _, terminated, truncated, info = _env_step(env, env_action)
            cur_life = int(info.get("life", prev_life))
            if cur_life < prev_life:
                break
            prev_state["prev_jump"] = 1.0 if jumped else 0.0
            prev_state["prev_b_held"] = bool(b_held)
            steps += 1
            x_pos = int(info.get("x_pos", prev_state["mario_x"]))
            y_pos = int(prev_state["mario_y"])
            if x_pos > max_x:
                max_x = x_pos
                stall_steps = 0
            elif max_x >= 400 and x_pos < max_x - 128:
                looped = True
                break
            else:
                stall_steps += 1
                if stall_steps >= 300:
                    stalled = True
                    break
            # True NES backward-warp loop detector handles wrong maze paths automatically.
            if info.get("flag_get", False):
                flag_get = True
                break
            if terminated or truncated:
                break
        score = float(max_x) + (float(max(0, bottom_max_x - 1520)) * 1.5) + (2000.0 if flag_get else 0.0)
        if looped:
            score -= 500.0
        if stalled:
            score -= 400.0
        return {"max_x": max_x, "bottom_max_x": bottom_max_x, "flag": flag_get, "looped": looped, "stalled": stalled, "score": score, "steps": steps}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Windowed Residual PPO Trainer for Super Mario Bros. (Stage 179)")
    parser.add_argument("--base-weights", type=str, default="mario_weights_all.npz")
    parser.add_argument("--out", type=str, default="mario_weights_all.npz")
    parser.add_argument("--expert", type=str, default="w4_castle_win")
    parser.add_argument("--stage", type=str, default="SuperMarioBros-4-4-v0")
    parser.add_argument("--window-x", type=int, default=1200)
    parser.add_argument("--hid-res", type=int, default=32)
    parser.add_argument("--res-scale", type=float, default=10.0)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    parser.add_argument("--logit-temp", type=float, default=5.0, help="Softmax temperature for PPO exploration (argmax unchanged at inference)")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_w = load_or_build_weights(args.base_weights)
    sfx = "" if args.expert == "overworld" else f"_{args.expert}"
    # Strip any old target expert from the fast-forward weights so pre-window is clean
    ff_w = {k: v.copy() for k, v in base_w.items() if not k.endswith(sfx)} if sfx else base_w

    model = ResidualActorCritic(43, args.hid_res, 5, res_scale=args.res_scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    n_params = sum(p.numel() for p in model.fc1.parameters()) + sum(p.numel() for p in model.fc2.parameters())
    print(f"=== Windowed Residual PPO Stage 179 (expert={args.expert}, hid={args.hid_res}, actor_params={n_params}, envs={args.num_envs}, device={device}) ===")
    print(f"Stage: {args.stage} | Window X >= {args.window_x} | Rollout: {args.num_envs}x{args.rollout_steps}={args.num_envs*args.rollout_steps} steps/update")

    best_det = eval_deterministic(args.stage, model.export_to_weights(base_w, sfx), max_steps=args.max_steps)
    best_score = best_det["score"]
    print(f"Upd   0 (Baseline) | EvalScore={best_score:7.1f} | MaxX={best_det['max_x']} BotX={best_det['bottom_max_x']} Flag={best_det['flag']}", flush=True)

    vec_env = SubprocWindowedVecEnv(args.num_envs, args.stage, ff_w, args.window_x, args.max_steps)
    try:
        obs_x, obs_base = vec_env.reset()
        T = args.rollout_steps
        N = args.num_envs

        for upd in range(1, args.updates + 1):
            t0 = time.time()
            buf_x = np.zeros((T, N, 43), dtype=np.float32)
            buf_b = np.zeros((T, N, 5), dtype=np.float32)
            buf_a = np.zeros((T, N), dtype=np.int64)
            buf_logp = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)

            ep_max_xs = []
            ep_flags = 0

            model.eval()
            for t in range(T):
                buf_x[t] = obs_x
                buf_b[t] = obs_base
                with torch.no_grad():
                    xt = torch.from_numpy(obs_x).to(device)
                    bt = torch.from_numpy(obs_base).to(device)
                    logits, val = model(xt, bt)
                    dist = Categorical(logits=logits / args.logit_temp)
                    a = dist.sample()
                    logp = dist.log_prob(a)
                a_np = a.cpu().numpy()
                buf_a[t] = a_np
                buf_logp[t] = logp.cpu().numpy()
                buf_val[t] = val.cpu().numpy()

                obs_x, obs_base, rews, dones, infos = vec_env.step(a_np)
                buf_rew[t] = rews
                buf_done[t] = dones
                for d_i, inf in zip(dones, infos):
                    if d_i > 0.5:
                        ep_max_xs.append(inf["max_x"])
                        if inf["flag"]:
                            ep_flags += 1

            with torch.no_grad():
                _, next_val = model(torch.from_numpy(obs_x).to(device), torch.from_numpy(obs_base).to(device))
                next_val = next_val.cpu().numpy()

            # GAE-Lambda advantage estimation
            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                next_non_term = 1.0 - buf_done[t]
                next_v = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * next_v * next_non_term - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_non_term * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            # Flatten batch
            b_x = torch.from_numpy(buf_x.reshape(-1, 43)).to(device)
            b_b = torch.from_numpy(buf_b.reshape(-1, 5)).to(device)
            b_a = torch.from_numpy(buf_a.reshape(-1)).to(device)
            b_logp = torch.from_numpy(buf_logp.reshape(-1)).to(device)
            b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
            b_ret = torch.from_numpy(ret.reshape(-1)).to(device)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # PPO update epochs
            model.train()
            batch_size = T * N
            inds = np.arange(batch_size)
            last_ent = 0.0
            for _ in range(args.ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, args.minibatch_size):
                    mb = inds[start:start + args.minibatch_size]
                    logits, val = model(b_x[mb], b_b[mb])
                    dist = Categorical(logits=logits / args.logit_temp)
                    new_logp = dist.log_prob(b_a[mb])
                    entropy = dist.entropy().mean()
                    ratio = torch.exp(new_logp - b_logp[mb])
                    pg1 = -b_adv[mb] * ratio
                    pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg_loss = torch.max(pg1, pg2).mean()
                    vf_loss = 0.5 * ((val - b_ret[mb]) ** 2).mean()
                    loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    last_ent = float(entropy.item())

            mean_ep_x = float(np.mean(ep_max_xs)) if ep_max_xs else 0.0
            max_ep_x = int(np.max(ep_max_xs)) if ep_max_xs else 0
            eval_tag = ""
            if upd % args.eval_every == 0 or ep_flags > 0:
                cand_w = model.export_to_weights(base_w, sfx)
                ev = eval_deterministic(args.stage, cand_w, max_steps=args.max_steps)
                eval_tag = f" | DetX={ev['max_x']} BotX={ev['bottom_max_x']} Score={ev['score']:.0f}{'*' if ev['flag'] else ''}"
                if ev["score"] > best_score or ev["flag"]:
                    best_score = ev["score"]
                    np.savez(args.out, **cand_w)
                    eval_tag += " [SAVED]"
                    if ev["flag"]:
                        print(f"Upd {upd:3d} ({time.time()-t0:4.1f}s) | EpMeanX={mean_ep_x:6.1f} EpMaxX={max_ep_x:4d} Flags={ep_flags} Ent={last_ent:.2f}{eval_tag}", flush=True)
                        print(f"\n>>> STAGE CLEARED! Saved {args.expert} to {args.out} <<<")
                        break
            print(f"Upd {upd:3d} ({time.time()-t0:4.1f}s) | EpMeanX={mean_ep_x:6.1f} EpMaxX={max_ep_x:4d} Flags={ep_flags} Ent={last_ent:.2f}{eval_tag}", flush=True)
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
