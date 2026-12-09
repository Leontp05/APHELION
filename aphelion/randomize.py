"""Randomizer: physics randomization, observation noise and the curriculum level."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

import gymnasium.envs.box2d.lunar_lander as ll

from .config import LEVELS

# Read once, at import, before any env can patch them. Reading these in __init__ instead would capture
# a value leaked by another env in the same process and engine multipliers would compound.
PRISTINE = dict(main=ll.MAIN_ENGINE_POWER, side=ll.SIDE_ENGINE_POWER, init=ll.INITIAL_RANDOM)


def restore_constants() -> None:
    """Put the module-level engine/kick constants back to their pristine values."""
    ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER = PRISTINE["main"], PRISTINE["side"]
    ll.INITIAL_RANDOM = PRISTINE["init"]


class Randomizer(gym.Wrapper):
    """Physics randomization + observation noise + curriculum level. The ONLY wrapper exposing set_level()."""

    def __init__(self, env, level=0, fixed=None, seed=None, levels=LEVELS):
        super().__init__(env)
        self.levels, self.fixed = levels, fixed
        self.level = int(level)
        self.rng = np.random.default_rng(seed)
        self._eng = 1.0
        self._noise = 0.0

    def set_level(self, level: int):               # called through VecEnv.env_method("set_level", L)
        self.level = int(np.clip(level, 0, len(self.levels) - 1))

    def get_level(self) -> int:
        return self.level

    def _cfg(self):
        return self.fixed if self.fixed is not None else self.levels[self.level]

    def _patch(self) -> None:
        """Engine power is read by the env DURING step, so patch right before handing control to it."""
        ll.MAIN_ENGINE_POWER = PRISTINE["main"] * self._eng
        ll.SIDE_ENGINE_POWER = PRISTINE["side"] * self._eng

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)  # deterministic evaluation
        cfg = self._cfg()
        u = self.env.unwrapped
        # Engine strength and the initial kick are read by the env DURING reset, so patch first...
        self._eng = float(self.rng.uniform(*cfg["eng"]))
        ll.INITIAL_RANDOM = PRISTINE["init"] * cfg["init_random"]
        self._patch()
        # ...but reset() builds a fresh Box2D world, so gravity can only be set afterwards.
        obs, info = self.env.reset(seed=seed, options=options)
        restore_constants()
        self.gravity = float(self.rng.uniform(*cfg["grav"]))
        u.world.gravity = (0.0, self.gravity)
        u.wind_power, u.turbulence_power = float(cfg["wind"]), float(cfg["turb"])
        self._noise = float(cfg["noise"])
        info = dict(info)
        info["physics"] = dict(gravity=self.gravity, eng=self._eng,
                               wind=float(cfg["wind"]), turb=float(cfg["turb"]))
        info["level"] = self.level
        return self._noisy(obs), info

    def step(self, action):
        # Patch engine power immediately before stepping so several envs in one process cannot interfere.
        self._patch()
        try:
            out = self.env.step(action)
        finally:
            restore_constants()
        obs, r, term, trunc, info = out
        info = dict(info)
        info["level"] = self.level
        return self._noisy(obs), r, term, trunc, info

    def close(self):
        restore_constants()
        return super().close()

    def _noisy(self, obs):
        if self._noise <= 0.0:
            return obs
        obs = obs.copy()
        obs[:6] += self.rng.normal(0.0, self._noise, 6).astype(np.float32)   # never touch leg flags
        return obs
