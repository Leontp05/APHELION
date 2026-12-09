"""Training CLI: python -m aphelion.train --preset full --timesteps 1000000 --seed 0

Windows: this module spawns SubprocVecEnv workers, so it must always be run as __main__.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

from .agents import Agent
from .callbacks import CheckpointGifCallback, CurriculumCallback, MetricsCallback
from .config import EVAL_CONDITIONS, LEVEL_SETS, PRESETS, RewardConfig, TRAIN_SEEDS_FINAL
from .envs import make_venv
from .evaluate import evaluate_agent


def build_model(algo: str, venv, seed: int, run_dir: Path, total_timesteps: int):
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO

    tb = str(run_dir / "tb")
    if algo == "recurrent_ppo":
        return RecurrentPPO(
            "MlpLstmPolicy", venv, n_steps=256, batch_size=256, n_epochs=4,
            gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
            policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1, shared_lstm=False,
                               enable_critic_lstm=True, net_arch=dict(pi=[64], vf=[64])),
            device="cpu", seed=seed, tensorboard_log=tb, verbose=0)
    return PPO(
        "MlpPolicy", venv, n_steps=1024, batch_size=64, n_epochs=4,
        gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
        device="cpu", seed=seed, tensorboard_log=tb, verbose=0)


def train_one(run_dir: Path, cfg: RewardConfig, timesteps: int, seed: int, n_envs: int = 16,
              algo: str = "ppo", n_stack: int = 1, levels: str = "base", start_level: int = 2,
              curriculum: bool = False, gif_freq: int = 50_000) -> dict:
    """Train one run and evaluate it; returns the final_eval.json content."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    config = dict(run_id=run_dir.name, reward=dataclasses.asdict(cfg), algo=algo,
                  n_stack=n_stack, levels=levels, start_level=start_level,
                  curriculum=curriculum, timesteps=timesteps, seed=seed, n_envs=n_envs,
                  train_seed_pool=("final" if seed in TRAIN_SEEDS_FINAL else "search"),
                  versions=dict(python=sys.version.split()[0]))
    try:
        import gymnasium, numpy, stable_baselines3
        config["versions"].update(gymnasium=gymnasium.__version__, numpy=numpy.__version__,
                                  stable_baselines3=stable_baselines3.__version__)
    except Exception:
        pass
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    level_set = LEVEL_SETS[levels]
    venv = make_venv(cfg, n_envs=n_envs, seed=seed, level=start_level, n_stack=n_stack,
                     levels=level_set)
    model = build_model(algo, venv, seed, run_dir, timesteps)

    status = {"state": "running"}

    def _stop(signum, frame):
        status["state"] = "stopped"
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _stop)
    except (ValueError, OSError):
        pass

    callbacks = [
        MetricsCallback(run_dir, timesteps, algo),
        CheckpointGifCallback(cfg, run_dir, save_freq=gif_freq, n_stack=n_stack, algo=algo),
    ]
    if curriculum:
        callbacks.append(CurriculumCallback(start_level=start_level, n_levels=len(level_set)))

    state = "running"
    t0 = time.time()
    try:
        model.learn(total_timesteps=timesteps, callback=callbacks, progress_bar=False)
        state = "finished"
    except KeyboardInterrupt:
        state = "stopped"
    except Exception as e:
        state = "error"
        (run_dir / "error.txt").write_text(repr(e), encoding="utf-8")
        raise
    finally:
        st = run_dir / "status.json"
        if st.exists():
            s = json.loads(st.read_text(encoding="utf-8"))
            s["state"], s["wall_s"] = state, round(time.time() - t0, 1)
            st.write_text(json.dumps(s, indent=2), encoding="utf-8")

    model.save(run_dir / "final.zip")
    st = run_dir / "status.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        s["state"] = "evaluating"
        st.write_text(json.dumps(s, indent=2), encoding="utf-8")
    agent = Agent(model, recurrent=algo == "recurrent_ppo")
    results = evaluate_agent(agent, cfg, EVAL_CONDITIONS, n_episodes=100, seed0=10_000,
                             deterministic=True, out_dir=run_dir, run_id=run_dir.name,
                             n_stack=n_stack, levels=level_set)
    (run_dir / "final_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    venv.close()
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a PPO/recurrent agent to land the rocket.")
    p.add_argument("--preset", default="full", choices=list(PRESETS))
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--algo", choices=["ppo", "recurrent_ppo"], default="ppo")
    p.add_argument("--n-stack", type=int, default=1)
    p.add_argument("--levels", choices=list(LEVEL_SETS), default="base")
    p.add_argument("--curriculum", dest="curriculum", action="store_true")
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.set_defaults(curriculum=False)
    p.add_argument("--randomize", action="store_true",
                   help="pin the hardest level from the start (no curriculum)")
    p.add_argument("--gif-freq", type=int, default=50_000)
    p.add_argument("--out", default=None, help="runs/<run_id>; default derived from preset/seed/time")
    p.add_argument("--no-eval", action="store_true", help="skip the final evaluation (smoke tests)")
    # numeric overrides on top of the preset
    for field in ("w_distance", "w_velocity", "w_tilt", "w_legs", "w_proximity", "fuel_main",
                  "fuel_side", "time_penalty", "landing_bonus", "crash_penalty", "shaping_scale"):
        p.add_argument("--" + field.replace("_", "-"), type=float, default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = dataclasses.replace(PRESETS[args.preset])
    overrides = {f: getattr(args, f) for f in
                 ("w_distance", "w_velocity", "w_tilt", "w_legs", "w_proximity", "fuel_main",
                  "fuel_side", "time_penalty", "landing_bonus", "crash_penalty", "shaping_scale")
                 if getattr(args, f) is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, **overrides)
        cfg = dataclasses.replace(cfg, name=f"{cfg.name}_custom")
    out = args.out or f"runs/{cfg.name}_s{args.seed}_{time.strftime('%Y%m%d_%H%M')}"
    results = train_one(Path(out), cfg, args.timesteps, args.seed, n_envs=args.n_envs,
                        algo=args.algo, n_stack=args.n_stack, levels=args.levels,
                        start_level=(4 if args.randomize else 2),
                        curriculum=args.curriculum, gif_freq=args.gif_freq)
    if not args.no_eval:
        for cond, m in results.items():
            print(f"{cond:14s} on_pad={m['on_pad_rate']:.2f} ci95={m['ci95']} "
                  f"fuel={m['mean_fuel']:.1f} steps={m['mean_steps']:.0f}")


if __name__ == "__main__":
    main()
