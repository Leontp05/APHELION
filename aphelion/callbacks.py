"""Training callbacks: per-episode metrics, curriculum promotion, checkpoint GIFs."""
from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from .config import EVAL_CONDITIONS


class MetricsCallback(BaseCallback):
    """One row per finished episode -> runs/<id>/metrics.csv; status.json every ~5 s."""

    COLUMNS = ["episode", "timesteps", "wall_s", "level", "terms_return", "distance", "velocity",
               "tilt", "legs", "fuel", "time", "proximity", "terminal", "landed", "crashed",
               "on_pad", "timed_out", "out_of_bounds", "steps", "fuel_used", "final_x",
               "final_angle", "touchdown_speed", "builtin_score", "action_switches"]

    def __init__(self, run_dir, total_timesteps: int, algo: str):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.total_timesteps = int(total_timesteps)
        self.algo = algo
        self.episodes = 0
        self.t0 = None
        self._recent = deque(maxlen=100)
        self._last_status = 0.0
        self._file = None
        self._writer = None

    def _write_status(self, state: str = "running"):
        if not self._recent:
            rates = dict(on_pad_rate_100=0.0, landed_rate_100=0.0, terms_return_100=0.0)
        else:
            rates = dict(
                on_pad_rate_100=sum(e["on_pad"] for e in self._recent) / len(self._recent),
                landed_rate_100=sum(e["landed"] for e in self._recent) / len(self._recent),
                terms_return_100=sum(e["terms_return"] for e in self._recent) / len(self._recent),
            )
        fps = self.num_timesteps / max(1e-9, time.time() - self.t0) if self.t0 else 0.0
        status = dict(run_id=self.run_dir.name, state=state, timesteps=self.num_timesteps,
                      total_timesteps=self.total_timesteps, episodes=self.episodes,
                      level=getattr(self, "last_level", 0), fps=round(fps, 1),
                      algo=self.algo, **rates,
                      updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        (self.run_dir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    def _on_training_start(self):
        self.t0 = time.time()
        f = (self.run_dir / "metrics.csv").open("w", newline="", encoding="utf-8")
        self._file, self._writer = f, csv.DictWriter(f, fieldnames=self.COLUMNS)
        self._writer.writeheader()
        self._write_status()

    def _on_step(self, done_all=False):
        for info in self.locals.get("infos", []):
            if "episode_metrics" not in info:
                continue
            m, terms = info["episode_metrics"], info["episode_terms"]
            self.episodes += 1
            row = dict(episode=self.episodes, timesteps=self.num_timesteps,
                       wall_s=round(time.time() - self.t0, 1),
                       level=info.get("level", 0), terms_return=round(m["terms_return"], 4),
                       **{k: round(terms[k], 4) for k in
                          ("distance", "velocity", "tilt", "legs", "fuel", "time", "proximity", "terminal")},
                       landed=int(m["landed"]), crashed=int(m["crashed"]), on_pad=int(m["on_pad"]),
                       timed_out=int(m["timed_out"]), out_of_bounds=int(m["out_of_bounds"]),
                       steps=m["steps"], fuel_used=round(m["fuel_used"], 3),
                       final_x=round(m["final_x"], 4), final_angle=round(m["final_angle"], 4),
                       touchdown_speed=round(m["touchdown_speed"], 4),
                       builtin_score=round(m["builtin_score"], 2),
                       action_switches=m["action_switches"])
            self._writer.writerow(row)
            self._recent.append(dict(on_pad=bool(m["on_pad"]), landed=bool(m["landed"]),
                                     terms_return=m["terms_return"]))
            self.last_level = info.get("level", getattr(self, "last_level", 0))
            for key, val in (("rollout/on_pad_rate", row["on_pad"]),
                             ("rollout/landed_rate", row["landed"]),
                             ("rollout/terms_return", row["terms_return"])):
                self.logger.record(key, val)
            if self.episodes % 20 == 0:
                self._file.flush()
        if time.time() - self._last_status > 5.0:
            self._last_status = time.time()
            self._write_status()
        return True

    def _on_training_end(self):
        self._write_status("finished")
        if self._file:
            self._file.flush()
            self._file.close()


class CurriculumCallback(BaseCallback):
    """Promote to the next LEVELS index after `window` episodes with on_pad_rate >= threshold."""

    def __init__(self, start_level: int = 0, n_levels: int = 5, threshold: float = 0.85,
                 window: int = 200):
        super().__init__()
        self.level = start_level
        self.n_levels = n_levels
        self.threshold, self.window = threshold, window
        self._on_pad = deque(maxlen=window)

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode_metrics" in info:
                self._on_pad.append(bool(info["episode_metrics"]["on_pad"]))
                self.level = info.get("level", self.level)
        if len(self._on_pad) == self.window and sum(self._on_pad) / self.window >= self.threshold:
            cur = max(self.training_env.env_method("get_level"))
            if cur < self.n_levels - 1:
                self.training_env.env_method("set_level", cur + 1)
                self._on_pad.clear()
                print(f"[curriculum] promoted to level {cur + 1}")
        return True


class CheckpointGifCallback(BaseCallback):
    """Every save_freq timesteps: ckpt/step_<n>.zip + a GIF of one episode on a fixed seed.

    Renders in a separate rgb_array env, never in the training envs.
    """

    def __init__(self, model_cfg, run_dir, save_freq: int = 50_000, seed: int = 12_345,
                 n_stack: int = 1, algo: str = "ppo"):
        super().__init__()
        self.model_cfg = model_cfg
        self.run_dir = Path(run_dir)
        self.save_freq = save_freq
        self.seed = seed
        self.n_stack = n_stack
        self.recurrent = algo == "recurrent_ppo"
        self._render_env = None

    def _make_gif(self, tag: str):
        import numpy as np

        from .agents import Agent
        from .config import EVAL_CONDITIONS
        from .envs import build_env
        from .render import save_gif

        if self._render_env is None:
            self._render_env = build_env(self.model_cfg, fixed=EVAL_CONDITIONS["standard"],
                                         render_mode="rgb_array", n_stack=self.n_stack)
        agent = Agent(self.model, recurrent=self.recurrent)
        obs, _ = self._render_env.reset(seed=self.seed)
        frames = [self._render_env.render()]
        outcome = "timeout"
        for _ in range(1000):
            a = agent.act(obs, deterministic=True)
            obs, r, term, trunc, info = self._render_env.step(int(np.asarray(a).item())
                                                              if np.asarray(a).ndim else a)
            frames.append(self._render_env.render())
            if term or trunc:
                m = info.get("episode_metrics", {})
                outcome = "landed" if m.get("on_pad") else ("crashed" if m.get("crashed") else "off_pad")
                break
        save_gif(frames, self.run_dir / "gifs" / f"{tag}.gif", fps=25, scale=0.5)
        return outcome

    def _on_training_start(self):
        (self.run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
        self.model.save(self.run_dir / "ckpt" / "step_0")
        if self.save_freq > 0:
            self._make_gif("step_0")

    def _on_step(self):
        if self.save_freq > 0 and self.num_timesteps % self.save_freq < self.training_env.num_envs:
            tag = f"step_{self.num_timesteps}"
            self.model.save(self.run_dir / "ckpt" / tag)
            self._make_gif(tag)
        return True

    def _on_training_end(self):
        if self._render_env is not None:
            self._render_env.close()
