"""Environment construction. Wrapper order, inner to outer:

    LunarLander -> ShapedLander -> Randomizer -> [ObsStack] -> Monitor

ShapedLander sits inside Randomizer, so it sees TRUE observations and the executed action.
ObsStack (frame stacking) is outside Randomizer and must never define set_level/get_level,
so VecEnv.env_method("set_level") keeps reaching the Randomizer.
"""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .config import LEVELS, LEVEL_SETS, RewardConfig
from .randomize import Randomizer
from .rewards import ShapedLander


class ObsStack(gym.ObservationWrapper):
    """Concatenate the last n observations (oldest first, newest last, zero-padded at reset)."""

    def __init__(self, env, n: int):
        super().__init__(env)
        self.n = n
        lo, hi = env.observation_space.low, env.observation_space.high
        self.observation_space = gym.spaces.Box(np.tile(lo, n), np.tile(hi, n), dtype=np.float32)
        self._buf = np.zeros(8 * n, dtype=np.float32)

    def reset(self, **kw):
        self._buf[:] = 0.0
        obs, info = self.env.reset(**kw)
        return self.observation(obs), info

    def observation(self, obs):
        self._buf = np.concatenate([self._buf[8:], obs.astype(np.float32)])
        return self._buf.copy()


def build_env(cfg: RewardConfig, level: int = 0, fixed=None, render_mode=None, seed=None,
              continuous: bool = False, levels=LEVELS, n_stack: int = 1):
    env = gym.make("LunarLander-v3", continuous=continuous, enable_wind=True,
                   wind_power=0.0, turbulence_power=0.0, render_mode=render_mode)
    env = ShapedLander(env, cfg)
    env = Randomizer(env, level=level, fixed=fixed, seed=seed, levels=levels)
    if n_stack > 1:
        env = ObsStack(env, n_stack)
    return env


def make_env(cfg: RewardConfig, fixed=None, level=0, render_mode=None, seed=None,
             continuous: bool = False, levels=LEVELS, n_stack: int = 1):
    """Return a thunk (env factory) for a VecEnv."""

    def _thunk(seed=None):
        return build_env(cfg, level=level, fixed=fixed, render_mode=render_mode, seed=seed,
                         continuous=continuous, levels=levels, n_stack=n_stack)

    return _thunk


def make_venv(cfg: RewardConfig, n_envs: int = 16, seed=None, level=0, subproc: bool = True,
              n_stack: int = 1, levels=LEVELS):
    cls = SubprocVecEnv if (subproc and n_envs > 1) else DummyVecEnv
    return make_vec_env(make_env(cfg, level=level, n_stack=n_stack, levels=levels),
                        n_envs=n_envs, seed=seed, vec_env_cls=cls)


def rebuild_env_from_run(run_dir, conditions: dict, render_mode=None):
    """Rebuild exactly the env a run was trained on (reward config, levels set, n_stack).

    Used by evaluate/render/apps so a policy always sees the observation space it knows.
    """
    run_dir = Path(run_dir)
    rc = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = RewardConfig(**rc["reward"])
    return build_env(cfg, fixed=conditions, render_mode=render_mode,
                     levels=LEVEL_SETS[rc.get("levels", "base")], n_stack=int(rc.get("n_stack", 1)))
