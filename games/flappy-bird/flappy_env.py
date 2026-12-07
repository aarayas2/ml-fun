# flappy_env.py
"""
Pure-Python, zero-dependency Flappy Bird physics simulator for Weight-Space Neural Networks.
Classic 288x512 geometry (playable height 400px above scrolling ground) with deterministic
seeded pipe generation and optional difficulty/sticky-action stress-test knobs.
"""
import numpy as np


class FlappyBirdEnv:
    WIDTH = 288.0
    HEIGHT = 512.0
    GROUND_Y = 400.0

    BIRD_X = 64.0
    BIRD_RADIUS = 11.0

    GRAVITY = 0.55
    FLAP_VEL = -7.6
    MAX_VEL = 10.0

    PIPE_WIDTH = 52.0
    PIPE_SPEED = 3.0
    PIPE_SPACING = 190.0
    MIN_TOP_Y = 55.0
    MAX_BOT_MARGIN = 60.0

    def __init__(
        self,
        pipe_gap: float = 100.0,
        sticky_prob: float = 0.0,
        max_pipes: int = 100,
        max_steps: int = 10000,
    ):
        self.pipe_gap = float(pipe_gap)
        self.sticky_prob = float(sticky_prob)
        self.max_pipes = int(max_pipes)
        self.max_steps = int(max_steps)

        self.rng = np.random.default_rng(0)
        self.bird_y = 0.0
        self.bird_v = 0.0
        self.pipes = []
        self.score = 0
        self.steps = 0
        self.ground_offset = 0.0
        self.last_action = 0

    def _spawn_pipe(self, x: float) -> dict:
        max_top = self.GROUND_Y - self.MAX_BOT_MARGIN - self.pipe_gap
        top_y = float(self.rng.uniform(self.MIN_TOP_Y, max(self.MIN_TOP_Y + 1.0, max_top)))
        return {
            "x": float(x),
            "top_y": top_y,
            "bot_y": top_y + self.pipe_gap,
            "passed": False,
        }

    def reset(self, seed: int = None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.bird_y = self.GROUND_Y * 0.45
        self.bird_v = 0.0
        self.score = 0
        self.steps = 0
        self.ground_offset = 0.0
        self.last_action = 0

        # Spawn 3 initial pipes ahead of the bird
        self.pipes = [
            self._spawn_pipe(self.WIDTH + 40.0 + i * self.PIPE_SPACING)
            for i in range(3)
        ]
        return self._get_obs(), self._get_info()

    def _next_pipe(self) -> dict:
        for p in self.pipes:
            if p["x"] + self.PIPE_WIDTH >= self.BIRD_X - self.BIRD_RADIUS:
                return p
        return self.pipes[0]

    def _get_obs(self) -> dict:
        nxt = self._next_pipe()
        dx_pipe = max(0.0, (nxt["x"] + self.PIPE_WIDTH) - self.BIRD_X)
        return {
            "bird_x": self.BIRD_X,
            "bird_y": self.bird_y,
            "bird_v": self.bird_v,
            "dx_pipe": dx_pipe,
            "pipe_x": nxt["x"],
            "pipe_top_y": nxt["top_y"],
            "pipe_bot_y": nxt["bot_y"],
            "pipe_width": self.PIPE_WIDTH,
            "pipe_gap": self.pipe_gap,
            "ground_y": self.GROUND_Y,
            "width": self.WIDTH,
            "max_vel": self.MAX_VEL,
            "pipes": [dict(p) for p in self.pipes],
            "ground_offset": self.ground_offset,
            "score": self.score,
        }

    def _get_info(self) -> dict:
        return {
            "score": self.score,
            "steps": self.steps,
            "bird_y": self.bird_y,
            "bird_v": self.bird_v,
        }

    def _check_collision(self) -> bool:
        r = self.BIRD_RADIUS
        if self.bird_y + r >= self.GROUND_Y or self.bird_y - r <= 0.0:
            return True
        for p in self.pipes:
            if (self.BIRD_X + r > p["x"]) and (self.BIRD_X - r < p["x"] + self.PIPE_WIDTH):
                if (self.bird_y - r < p["top_y"]) or (self.bird_y + r > p["bot_y"]):
                    return True
        return False

    def step(self, action: int):
        action = int(action)
        if self.sticky_prob > 0.0 and self.rng.random() < self.sticky_prob:
            action = self.last_action
        self.last_action = action

        if action == 1:
            self.bird_v = self.FLAP_VEL
        else:
            self.bird_v = min(self.MAX_VEL, self.bird_v + self.GRAVITY)

        self.bird_y += self.bird_v
        self.ground_offset = (self.ground_offset + self.PIPE_SPEED) % 24.0
        self.steps += 1

        reward = 0.0
        for p in self.pipes:
            p["x"] -= self.PIPE_SPEED
            if (not p["passed"]) and (p["x"] + self.PIPE_WIDTH < self.BIRD_X):
                p["passed"] = True
                self.score += 1
                reward += 1.0

        # Recycle off-screen pipes
        if self.pipes[0]["x"] + self.PIPE_WIDTH < -10.0:
            self.pipes.pop(0)
            rightmost_x = max(p["x"] for p in self.pipes)
            self.pipes.append(self._spawn_pipe(rightmost_x + self.PIPE_SPACING))

        terminated = self._check_collision()
        truncated = (self.score >= self.max_pipes) or (self.steps >= self.max_steps)

        return self._get_obs(), reward, terminated, truncated, self._get_info()
