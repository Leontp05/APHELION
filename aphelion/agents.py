"""One interface for every policy type (MLP PPO, RecurrentPPO), so evaluation,
rendering and the apps never call model.predict directly."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Agent:
    """Wraps an SB3 model; owns the LSTM hidden state so it can be reset per episode."""

    def __init__(self, model, recurrent: bool):
        self.model, self.recurrent = model, recurrent
        self.reset()

    def reset(self):
        self._state, self._start = None, np.array([True])

    def act(self, obs, deterministic: bool = True):
        if not self.recurrent:
            a, _ = self.model.predict(obs, deterministic=deterministic)
            return a
        a, self._state = self.model.predict(obs, state=self._state, episode_start=self._start,
                                            deterministic=deterministic)
        self._start = np.array([False])
        return a

    @property
    def hidden(self):
        """Actor hidden state h, or None (MLP). Layout verified by test_upgrade_assumptions."""
        return None if self._state is None else self._state[0]


def load_agent(path) -> tuple[Agent, dict]:
    """Load a run directory (with final.zip + config.json) or a .zip with a sibling config.json.

    Returns (agent, run_config).
    """
    path = Path(path)
    if path.is_dir():
        zip_path, cfg_path = path / "final.zip", path / "config.json"
    else:
        zip_path = path if path.suffix == ".zip" else path.with_suffix(".zip")
        cfg_path = zip_path.parent / "config.json"
    run_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    algo = run_cfg.get("algo", "ppo")
    if algo == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(zip_path, device="cpu")
        agent = Agent(model, recurrent=True)
    else:
        from stable_baselines3 import PPO
        model = PPO.load(zip_path, device="cpu")
        agent = Agent(model, recurrent=False)
    return agent, run_cfg
