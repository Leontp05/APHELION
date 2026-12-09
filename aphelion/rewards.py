"""ShapedLander: replaces the LunarLander reward with a modular, logged one."""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np

from .config import RewardConfig

PAD_HALF_WIDTH = 0.2
FUEL_MAIN, FUEL_SIDE = 0.30, 0.03          # used for the *metric*, independent of reward config
TERMS = ("distance", "velocity", "tilt", "legs", "fuel", "time", "proximity", "terminal")


class ShapedLander(gym.Wrapper):
    """Replaces the LunarLander reward with a modular, logged one. Observations are untouched."""

    def __init__(self, env: gym.Env, cfg: RewardConfig):
        super().__init__(env)
        self.cfg = cfg
        self._parts = None
        self._obs = None
        self._t = 0
        self._fuel = 0.0
        self._builtin = 0.0
        self._prev_a = None          # for the action-switch (jitter) metric; executed action
        self._switches = 0
        self._ep_terms = {k: 0.0 for k in TERMS}

    # ---- helpers -------------------------------------------------------
    def _phi_parts(self, obs) -> dict:
        c = self.cfg
        x, y, vx, vy, ang, _, l1, l2 = (float(v) for v in obs[:8])
        s = c.shaping_scale
        return {
            "distance": -s * c.w_distance * math.hypot(x, y),
            "velocity": -s * c.w_velocity * math.hypot(vx, vy),
            "tilt":     -s * c.w_tilt * abs(ang),
            "legs":      c.w_legs * (l1 + l2),
        }

    def _powers(self, action) -> tuple[float, float]:
        """Return (main_power, side_power) in [0, 1]."""
        if isinstance(self.env.action_space, gym.spaces.Discrete):
            a = int(action)
            return (1.0 if a == 2 else 0.0), (1.0 if a in (1, 3) else 0.0)
        a = np.asarray(action, dtype=np.float32).ravel()
        main = (float(np.clip(a[0], 0, 1)) + 1.0) / 2.0 if a[0] > 0 else 0.0
        side = float(np.clip(abs(a[1]), 0.5, 1.0)) if abs(a[1]) > 0.5 else 0.0
        return main, side

    def _is_crash(self, obs, r_orig: float) -> bool:
        go = getattr(self.env.unwrapped, "game_over", None)
        if go is not None:
            return bool(go) or abs(float(obs[0])) >= 1.0
        return r_orig <= -50.0                      # fallback if the attribute ever disappears

    # ---- gym API -------------------------------------------------------
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._parts = self._phi_parts(obs)
        self._obs = obs
        self._t, self._fuel, self._builtin = 0, 0.0, 0.0
        self._prev_a, self._switches = None, 0
        self._ep_terms = {k: 0.0 for k in TERMS}
        return obs, info

    def step(self, action):
        obs, r_orig, terminated, truncated, info = self.env.step(action)
        c = self.cfg
        self._t += 1
        self._builtin += float(r_orig)
        prev_obs, self._obs = self._obs, obs

        if self._prev_a is not None:                     # jitter metric, from the EXECUTED action
            if isinstance(self.env.action_space, gym.spaces.Discrete):
                self._switches += int(int(action) != int(self._prev_a))
            else:
                self._switches += int(np.linalg.norm(np.asarray(action) - np.asarray(self._prev_a)) > 0.5)
        self._prev_a = action

        parts = self._phi_parts(obs)
        terms = {k: parts[k] - self._parts[k] for k in parts}
        self._parts = parts

        main, side = self._powers(action)
        self._fuel += FUEL_MAIN * main + FUEL_SIDE * side
        x, y = float(obs[0]), float(obs[1])
        terms["fuel"] = -(c.fuel_main * main + c.fuel_side * side)
        terms["time"] = -c.time_penalty
        terms["proximity"] = c.w_proximity * max(0.0, 1.0 - math.hypot(x, y))
        terms["terminal"] = 0.0

        crashed = landed = False
        if terminated:
            crashed = self._is_crash(obs, float(r_orig))
            landed = not crashed
            terms["terminal"] = -c.crash_penalty if crashed else c.landing_bonus

        reward = float(r_orig) if c.passthrough else float(sum(terms.values()))
        for k in TERMS:
            self._ep_terms[k] += terms[k]

        info = dict(info)
        info["terms"] = terms
        if terminated or truncated:
            info["episode_terms"] = dict(self._ep_terms)
            info["episode_metrics"] = dict(
                landed=landed,
                crashed=crashed,
                on_pad=bool(landed and abs(x) <= PAD_HALF_WIDTH),
                timed_out=bool(truncated and not terminated),
                out_of_bounds=bool(terminated and abs(x) >= 1.0),
                steps=self._t,
                fuel_used=self._fuel,
                final_x=x,
                final_angle=float(obs[4]),
                touchdown_speed=math.hypot(float(prev_obs[2]), float(prev_obs[3])),
                terms_return=float(sum(self._ep_terms.values())),
                action_switches=self._switches,
                action_switch_rate=self._switches / max(1, self._t),
                builtin_score=self._builtin,
            )
        return obs, reward, terminated, truncated, info
