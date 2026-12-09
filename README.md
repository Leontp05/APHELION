# APHELION

*Teach a rocket to land with reinforcement learning, reward shaping, curriculum learning and
domain randomization — then probe whether it actually understood anything.*

APHELION implements the [Rocket School build guide](#sources) and its upgrade guide on top of
Gymnasium's `LunarLander-v3` (Box2D), with stable-baselines3 PPO / RecurrentPPO, CPU only.

> Naming fact: the perihelion is the point where a spacecraft is closest to the sun; the
> **aphelion** is where it is farthest. This project is about closing that gap — deliberately,
> with a rocket engine.

## Status

| Piece | State |
|---|---|
| Phase 0 — environment assumption tests | done (46+ tests, incl. two documented findings) |
| Phase 2 — modular reward (`ShapedLander`) | done, telescoping/sum/passthrough tests |
| Phase 3 — training pipeline, callbacks, GIF checkpoints | done |
| Phase 4 — evaluation (`episodes.csv`, `--both-modes`), ablation CLI | done |
| U1 — stats layer (`stats.py`), seed pools, regression snapshot | done |
| U0 — `sb3-contrib` / Streamlit / anthropic / ObsStack assumptions | done |
| Curriculum + domain-randomization experiments | pending (run `ablate`) |
| Streamlit app, pygame modes, probe, reward search, shield, Golf | pending (see upgrade guide U3–U8) |

## Quick start

```bash
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests            # 97 tests
python -m aphelion.train --preset full --timesteps 1000000 --seed 0
python -m aphelion.ablate --presets full no_terminal hover_farm suicide --timesteps 500000
```

## Findings so far (assumption tests, gymnasium 1.4.0 / Box2D 2.3.10)

1. **`enable_wind=True` is not a no-op at `wind_power=0`.** Two envs built with the same seed and
   the same actions diverge from the first step. The wrapped stack therefore builds its reference
   envs with the same flag (`tests/unit/test_env_assumptions.py::test_wind_flag_changes_dynamics_even_at_zero_power`).
2. **`env.reset()` replaces the Box2D world**, so gravity patched *before* reset is silently
   discarded. The `Randomizer` sets gravity after `reset()`, and patches engine power *before*
   (the env reads the module constants during `reset`/`step`).
3. **Module-level engine constants must be read once at import.** Reading them in a wrapper's
   `__init__` captures whatever a previous env in the same process left patched, and multipliers
   compound. `Randomizer` keeps pristine copies and restores them in a `finally` after every step.

## Architecture

```
aphelion/
├── config.py     RewardConfig, PRESETS, LEVELS, EVAL_CONDITIONS, disjoint seed pools
├── rewards.py    ShapedLander: modular, per-term-logged reward; jitter/fuel metrics
├── randomize.py  Randomizer: gravity/engine/wind/noise, set_level (the only one)
├── envs.py       wrapper stack, ObsStack (frame stacking), rebuild_env_from_run
├── agents.py     Agent: one interface for PPO + RecurrentPPO, per-episode LSTM reset
├── callbacks.py  MetricsCallback (metrics.csv/status.json), CurriculumCallback, checkpoint GIFs
├── train.py      CLI + train_one(); algo=ppo|recurrent_ppo, --n-stack, --levels
├── evaluate.py   standard metrics, Wilson CI, episodes.csv, --both-modes (stochastic)
├── stats.py      IQM, hierarchical bootstrap CI, prob_improvement
├── ablate.py     resumable ablation grid → summary.csv
├── analyze.py    bar charts, learning curves, term stacks, failure stacks
└── render.py     episode GIF recording, timelapse grid
```

Wrapper order (inner → outer): `LunarLander → ShapedLander → Randomizer → [ObsStack] → Monitor`.
`ShapedLander` sees true observations and the executed action; only the policy sees noise.

### Disjoint seed pools (never select and report on the same data)

| Pool | Values | Used for |
|---|---|---|
| Training, final | 0–4 | headline comparisons |
| Training, search | 100, 101 | reward search / sweeps |
| Evaluation, held-out | 10000–10099 | every number in README tables |
| Evaluation, search | 20000–20099 | selection inside searches |
| Evaluation, golf | 30000–30049 | Reward Golf scoring |

### Regression snapshot

`tests/data/regression_snapshot.json` stores per-step reward terms for all 11 presets (3 episodes
each, fixed action sequences), generated from pre-upgrade code. `test_regression.py` replays them
to 1e-9; if an upgrade changes semantics, this fails first. Regenerate only deliberately
(`scripts/make_snapshot.py`) after `git diff`-ing the old file.

## Sources

- `rocket-school-build-guide.md` — base specification (phases 0–8).
- `rocket-school-upgrade-guide.md` — sections U0–U14 (statistics, realism layer, recurrent
  policies, LLM reward search, shield, Reward Golf).

Both guides live outside the repo (user's Downloads folder); the upgrade guide is also copied to
`D:\rocket-school-upgrade-guide.md`.
