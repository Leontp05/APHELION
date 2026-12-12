# APHELION

*Teach a rocket to land with reinforcement learning, reward shaping, curriculum learning and
domain randomization — then probe whether it actually understood anything.*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests 97](https://img.shields.io/badge/tests-97%20passed-2EA44F)](#status)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-black?logo=nextdotjs)](https://nextjs.org/)
[![three.js](https://img.shields.io/badge/three.js-WebGL-049EF0)](https://threejs.org/)
[![Vercel](https://img.shields.io/badge/deploy-Vercel-black?logo=vercel)](#deploy-on-vercel-two-services-one-project)

**Live demo:** *paste your `*.vercel.app` deployment URL on this line* — the whole project deploys
from this repo as two Vercel services; see [Deploy on Vercel](#deploy-on-vercel-two-services-one-project).

![APHELION mission control](docs/screenshots/hero.png)

APHELION implements the [Rocket School build guide](docs/rocket-school-build-guide.md) and its
[upgrade guide](docs/rocket-school-upgrade-guide.md) on top of Gymnasium's `LunarLander-v3`
(Box2D), with stable-baselines3 PPO / RecurrentPPO, CPU only — and ships a custom
**mission-control web app** (`web/`, Next.js + three.js) that replays what the trained
policies actually learned.

> Naming fact: the perihelion is the point where a spacecraft is closest to the sun; the
> **aphelion** is where it is farthest. This project is about closing that gap — deliberately,
> with a rocket engine.

## What this is, in 30 seconds

| | |
|---|---|
| **The problem** | land a rocket (Gymnasium `LunarLander-v3`, Box2D) with PPO on CPU, using modular reward shaping, curriculum and domain randomization |
| **The twist** | four trained policies: an honest reference plus **three deliberate reward-hacking demonstrations** (`hover_farm`, `no_fuel`, `suicide`) — what happens when you optimize the metric, not the goal |
| **The rigor** | 97 tests, disjoint train/eval seed pools, Wilson CIs, and a regression snapshot that replays per-step reward terms to 1e-9 |
| **The show** | a deployed mission-control web app (Next.js + three.js, WebAudio sound design) that replays all 84 recorded flights in 3D — every flight was flown by the real policy |
| **Headline** | 0.99 on-pad on standard conditions — collapsing to 0.37 under wind the policy never saw in training |

## Status

| Piece | State |
|---|---|
| Phase 0 — environment assumption tests | done (46+ tests, incl. two documented findings) |
| Phase 2 — modular reward (`ShapedLander`) | done, telescoping/sum/passthrough tests |
| Phase 3 — training pipeline, callbacks, GIF checkpoints | done |
| Phase 4 — evaluation (`episodes.csv`, `--both-modes`), ablation CLI | done |
| Phase 5 — baseline trained: 0.99 on-pad on standard, weak on wind/moon | done |
| U0 — `sb3-contrib` / Streamlit / anthropic / ObsStack assumptions | done |
| U1 — stats layer (`stats.py`), seed pools, regression snapshot | done |
| Mission-control web app — 3D WebGL episode replay + sound design (`web/`) | done |
| Vercel deploy — two services, public `web` + internal Flask `app`, `APP_URL` binding | done |
| Curriculum + domain-randomization experiments | pending (run `ablate`) |
| pygame modes, probe, reward search, shield, Reward Golf | pending (upgrade guide U3–U8; the Streamlit plan was superseded by the web app) |

## Quick start

Python (training / evaluation):

```bash
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests            # 97 tests
python -m aphelion.train --preset full --timesteps 1000000 --seed 0
python -m aphelion.ablate --presets full no_terminal hover_farm suicide --timesteps 500000
```

Web app (mission control — replays real recorded episodes):

```bash
python scripts/record_episodes.py     # needs trained runs/ → writes web/public/data/
cd web && npm install && npm run dev  # http://localhost:3000
```

## Mission control web app (`web/`)

A dark, custom front end — no Streamlit. Every flight in it is a **real episode flown by the
actual trained policy** in the Box2D simulation: `scripts/record_episodes.py` replays the four
trained policies (`full`, `hover_farm`, `no_fuel`, `suicide` — the reference plus three
deliberate reward-hacking demonstrations) across seven conditions (Earth, storm, Mars, Moon,
heavy, weak engines, noisy sensors) and records frame-by-frame state, executed actions,
per-step reward terms and terrain. Output: 84 episodes, a 21-checkpoint training time-lapse,
action-probability maps and a 30-clip failure gallery in `web/public/data/`.

Stack: Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, three.js via
@react-three/fiber + drei, framer-motion. The sound design is **pure WebAudio synthesis** —
filtered-noise engine rumble, RCS hisses, UI ticks and an ambient drone; no audio assets,
unlocked on the first user gesture, mute state persisted.

Screenshots of the real app, running on the committed data bundle:

| Flight deck | Reward lab |
|---|---|
| ![Flight deck — 3D episode replay with telemetry HUD and camera modes](docs/screenshots/flight-deck.png) | ![Reward lab — per-step reward-term bars with live weight sliders](docs/screenshots/reward-lab.png) |
| **Time-lapse** | **Compare** |
| ![Time-lapse — the same seed flown by checkpoints from 0 to 1M steps](docs/screenshots/time-lapse.png) | ![Compare — outcome rates for 4 policies across 7 conditions](docs/screenshots/compare.png) |
| **Policy map** | **Gallery** |
| ![Policy map — action-probability heatmaps](docs/screenshots/policy-map.png) | ![Gallery — failure clips mined from evaluation logs](docs/screenshots/gallery.png) |

| Tab | What it shows |
|---|---|
| Flight deck | 3D WebGL replay with chase / pad / orbit cameras: main + side thruster plumes, legs that light on ground contact, dust and debris particles, telemetry HUD, scrubber, outcome stamp |
| Reward lab | per-step reward-term bars, with weight sliders that recompute the episode's terms live in the browser — a faithful TypeScript mirror of `ShapedLander` |
| Time-lapse | the full policy flying the same seed at 21 checkpoints from 0 → 1M steps — watch it learn to land |
| Compare | on-pad / crash / timeout rates for 4 policies × 7 conditions, straight from each run's `final_eval.json` |
| Policy map | 33×33 action-probability heatmaps of the full policy (burn, steer, horizontal slices) |
| Gallery | failure-taxonomy clips mined from evaluation logs (crashes, timeouts, off-pad landings) |

Honest framing: the browser **replays recorded trajectories**. The physics ran in Python at
record time; nothing is simulated or trained live in the browser.

## Deploy on Vercel (two services, one project)

The root [`vercel.json`](vercel.json) declares a two-service Vercel project ([services docs](https://vercel.com/docs/services)):

| Service | Root | Role | Traffic |
|---|---|---|---|
| `web` | `web/` | Next.js mission control | **public** — the top-level rewrite `/(.*)` sends all paths here |
| `app` | `.` | Python 3 Flask API (`api/index.py`: `/health`, `/registry`) | **internal** — no public routes |

`web` declares a **service binding** to `app`: Vercel injects the internal URL as `APP_URL`, which `web/app/api/sim/route.ts` (route `/api/sim`) calls server-side. Do not set `APP_URL` yourself — bindings resolve at request time only, so the route is `force-dynamic`.

Deploy steps:

1. The repo already contains the **data bundle** (~6 MB: 84 episodes + maps + time-lapse + gallery) under `web/public/data/`. After re-training, regenerate it with `python scripts/record_episodes.py` (needs local `runs/`) and commit the result. Without it the site still builds; the data tabs fetch `/data/*.json` and show their error states.
2. Import the repo on Vercel with the project root at the **repo root** — Vercel reads `vercel.json` from there and builds both services.
3. Local preview of both services together: `vercel dev` (it injects `APP_URL`; plain `npm run dev` will answer 503 on `/api/sim` by design).

The Python service installs only [`requirements-vercel.txt`](requirements-vercel.txt) (Flask): the training `requirements.txt` (torch & co.) exceeds Vercel's 250 MB function limit, so any future live-flight endpoint must stay slim or move off Vercel.

## Baseline result (1M steps, seed 0, CPU ~10 min)

Trained with the `full` preset at curriculum level 2 (no wind in training), evaluated on 100
held-out episodes (seeds 10000–10099) per condition:

| Condition | on-pad rate | crash | timeout | mean fuel | mean steps |
|---|---|---|---|---|---|
| standard | **0.99** | 0.00 | 0.01 | 38.5 | 267 |
| noisy (σ=0.03) | 0.99 | 0.00 | 0.01 | 35.1 | 251 |
| heavy (g=−12) | 0.97 | 0.01 | 0.00 | 42.5 | 249 |
| mars (g=−3.8) | 0.75 | 0.07 | 0.12 | 19.9 | 447 |
| weak_engine (0.8×) | 0.77 | 0.16 | 0.01 | 41.4 | 244 |
| windy (15/1.5) | 0.37 | 0.40 | 0.03 | 33.9 | 302 |
| moon (g=−1.65) | 0.55 | 0.22 | 0.13 | 11.5 | 516 |

Honest reading: one seed, one run — an anecdote, not a claim. The guide's ≥0.9 on-`standard`
target is met (99/100). The policy never saw wind during training, which is exactly why `windy`
collapses to 0.37, the worst condition — the motivation for the domain-randomization experiment
(base phase 5) and the realism layer (upgrade U3). `moon` (g=−1.65) is far outside the training
range and extrapolates poorly (0.55), as hypothesized. Single-seed runs are anecdotes; headline
claims will use 5 seeds.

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

Beyond the package: `tests/`, `scripts/` (`make_snapshot.py`, `random_baseline.py`,
`record_episodes.py` for the web bundle), `docs/` (the two guides), `api/` (the hosted
Flask service) and `web/` (the mission-control app). Trained `runs/`, results and
TensorBoard logs are deliberately **not committed** (`.gitignore` blocks `runs/` and
`*.zip` repo-wide); the generated `web/public/data` bundle is committed separately from
source — regenerate it any time with `python scripts/record_episodes.py` after training
(see *Deploy on Vercel*).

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

- `docs/rocket-school-build-guide.md` — base specification (phases 0–8).
- `docs/rocket-school-upgrade-guide.md` — sections U0–U14 (statistics, realism layer, recurrent
  policies, LLM reward search, shield, Reward Golf).
