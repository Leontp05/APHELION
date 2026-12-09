"""Standard evaluation: fixed seeds, standard metrics, Wilson CI, episodes.csv, both modes.

Every number the project reports comes from this module (never from training reward).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from .agents import Agent
from .config import EVAL_SEEDS_HELDOUT, RewardConfig
from .envs import build_env

EPISODE_COLUMNS = ["run_id", "condition", "deterministic", "episode_seed", "landed", "crashed",
                   "on_pad", "timed_out", "out_of_bounds", "steps", "fuel_used", "final_x",
                   "final_angle", "touchdown_speed", "action_switches", "action_switch_rate",
                   "builtin_score", "category"]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, center - half), min(1.0, center + half))


def failure_category(m: dict) -> str:
    """Classify a finished episode. Order matters; see analyze.py for the table."""
    if m.get("on_pad"):
        return "success"
    if m.get("out_of_bounds"):
        return "out of bounds"
    if m.get("crashed") and m.get("touchdown_speed", 0.0) > 0.5:
        return "too fast"
    if m.get("crashed") and abs(m.get("final_angle", 0.0)) > 0.4:
        return "tipped over"
    if m.get("timed_out"):
        return "timed out"
    if m.get("landed") and not m.get("on_pad"):
        return "landed off pad"
    if m.get("crashed") and m.get("action_switch_rate", 0.0) > 0.5:
        return "oscillating"
    return "other crash"


def _run_episodes(agent: Agent, env, n_episodes: int, seed0: int, deterministic: bool,
                  run_id: str, condition: str) -> list[dict]:
    rows = []
    for i in range(n_episodes):
        seed = seed0 + i
        if not deterministic:
            torch.manual_seed(seed)          # reproducible stochastic action sampling
        obs, _ = env.reset(seed=seed)
        agent.reset()                        # never leak LSTM state between episodes
        for _ in range(1000):
            a = agent.act(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(int(np.asarray(a).item()) if np.asarray(a).ndim else a)
            if term or trunc:
                break
        m = dict(info["episode_metrics"])
        rows.append(dict(run_id=run_id, condition=condition, deterministic=deterministic,
                         episode_seed=seed, category=failure_category(m), **m))
    return rows


def _aggregate(rows: list[dict], n: int) -> dict:
    k = sum(1 for r in rows if r["on_pad"])
    lo, hi = wilson_ci(k, n)
    return dict(
        n=n,
        on_pad_rate=k / n,
        ci95=[lo, hi],
        landed_rate=sum(1 for r in rows if r["landed"]) / n,
        crash_rate=sum(1 for r in rows if r["crashed"]) / n,
        timeout_rate=sum(1 for r in rows if r["timed_out"]) / n,
        mean_steps=float(np.mean([r["steps"] for r in rows])),
        mean_fuel=float(np.mean([r["fuel_used"] for r in rows])),
        mean_touchdown_speed=float(np.mean([r["touchdown_speed"] for r in rows])),
        mean_final_abs_x=float(np.mean([abs(r["final_x"]) for r in rows])),
        builtin_score=float(np.mean([r["builtin_score"] for r in rows])),
    )


def evaluate_agent(agent: Agent, cfg: RewardConfig, conditions: dict, n_episodes: int = 100,
                   seed0: int = next(iter(EVAL_SEEDS_HELDOUT)), deterministic: bool = True,
                   both_modes: bool = False, out_dir=None, run_id: str = "eval",
                   n_stack: int = 1, levels=None) -> dict:
    """Evaluate on every condition; optionally also stochastic (stored as "<condition>__stoch").

    Writes out_dir/episodes.csv (one row per evaluated episode) when out_dir is given.
    """
    all_rows: list[dict] = []
    results: dict[str, dict] = {}
    modes = [(deterministic, "")] + ([(False, "__stoch")] if both_modes else [])
    for name, cond in conditions.items():
        env = build_env(cfg, fixed=cond, n_stack=n_stack, levels=levels)
        for det, suffix in modes:
            rows = _run_episodes(agent, env, n_episodes, seed0, det, run_id, name + suffix)
            all_rows += rows
            results[name + suffix] = _aggregate(rows, len(rows))
        env.close()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=EPISODE_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
    return results


def evaluate_model(model, cfg: RewardConfig, conditions: dict, recurrent: bool = False, **kw) -> dict:
    return evaluate_agent(Agent(model, recurrent=recurrent), cfg, conditions, **kw)
