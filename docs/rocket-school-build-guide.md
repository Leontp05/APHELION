# Rocket School: Build Guide

*Teach a rocket to land with reinforcement learning, reward shaping, curriculum learning and domain randomization, then let people play with it.*

This document is a build specification. It is written so that an AI coding assistant (or a person) can implement the whole project phase by phase without guessing. Read section 0 before writing any code.

---

## 0. Rules for the implementing AI

1. **Work in phases (section 5 onward). Do not skip ahead.** Each phase ends with a "Done when" checklist. Run it before starting the next phase.
2. **Never guess an API.** This guide states many facts about Gymnasium internals (attribute names, constants). Phase 0 turns each one into an automated test. If a test fails, stop, inspect the installed library, and fix the code and this guide's assumption explicitly. Do not silently work around it.
3. **Pin versions** after Phase 0 passes (`pip freeze > requirements.lock.txt`).
4. **CPU only.** No GPU is needed. Use `device="cpu"` for PPO with an MLP policy.
5. **Windows/macOS multiprocessing:** every script that creates a `SubprocVecEnv` must have an `if __name__ == "__main__":` guard.
6. **Seed everything** and write the full config to `config.json` in every run directory.
7. **Evaluate every model with the standard metrics (section 6.3), never with its own training reward.** Rewards from different configs are not comparable.
8. **Do not change reward semantics without updating `tests/test_rewards.py`.**
9. Keep code typed, small, and commented where behavior is non-obvious. One responsibility per module.
10. If something in this guide contradicts the installed library's behavior, the library wins. Update the guide's note and continue.

---

## 1. Project summary

**Goal:** Train a neural-network policy to land a rocket in Gymnasium's `LunarLander` using PPO and a **custom, modular reward function**. Nobody tells the agent how to fly. It only receives a score each frame and learns over thousands of attempts.

**What makes it more than a tutorial:**

| Feature | What it demonstrates |
|---|---|
| Modular reward with per-term logging | You understand reward design |
| Ablation study (remove one reward term at a time) | Scientific method, not just running a library |
| Deliberate reward-hacking demos | Failure modes of RL |
| Curriculum learning | How robotics teams make hard tasks learnable |
| Domain randomization + out-of-distribution tests | Sim-to-real thinking |
| Interactive app (reward sliders, live training, time-lapse) | Product thinking |
| Human vs AI race and chaos mode | Fun, shareable demo |
| Explainability (policy heatmaps, per-frame reward breakdown) | Interpretability |

**Honest framing about the "Tesla" idea.** Tesla has not published its exact training recipe. The general technique used across modern robotics is: train a policy with reinforcement learning in a physics simulator using a hand-designed reward, randomize the simulation so the policy is robust, then transfer to the real robot (sim-to-real). This project reproduces that *family* of technique at small scale. Describe it that way in the README.

**Naming facts:**
- Gymnasium (by the Farama Foundation) is the maintained successor to OpenAI Gym.
- Use environment id `LunarLander-v3` (older ids `v2` are deprecated).
- The physics engine is Box2D.

---

## 2. Concepts (one paragraph each)

- **Policy:** a neural network mapping observation (8 numbers) to an action (which thruster to fire).
- **PPO (Proximal Policy Optimization):** the RL algorithm. It collects experience, then updates the network with a clipped objective that prevents destructively large changes. It is the standard choice in robotics.
- **Reward shaping:** adding intermediate reward signals ("you're getting closer") so learning does not depend on a rare final success.
- **Potential-based shaping:** a shaping form `F = Phi(s') - Phi(s)` whose total over an episode telescopes to `Phi(final) - Phi(start)`. It cannot be farmed by looping. The distance, velocity, tilt and leg-contact terms in this project are potential-based. (Exact policy-invariance needs the shaping discount to equal the RL discount; with gamma = 0.999 versus 1.0 the difference is negligible here.)
- **Reward hacking:** the agent finds a way to score without doing what you intended. Typical causes: a positive per-step reward (agent stalls forever to farm it) or a net-negative per-step reward (agent ends the episode early, i.e. crashes on purpose).
- **Curriculum learning:** start with an easy version of the task and make it harder as the agent improves.
- **Domain randomization:** vary physics (gravity, engine power, wind) and sensor noise during training so the policy is robust to conditions it never saw exactly.
- **Ablation:** remove one component and measure what changes.

---

## 3. Environment setup

**Recommended:** Python 3.11, Linux/macOS, or Windows via WSL2 or conda. Box2D needs `swig` to build; on native Windows pip builds can fail, so prefer WSL2/conda.

`requirements.txt` (loose pins, then lock in Phase 0):

```
gymnasium[box2d]>=1.0,<2
stable-baselines3>=2.4
torch            # CPU build is fine
numpy
pandas
matplotlib
pillow
pygame
streamlit>=1.37
tensorboard
pytest
```

Setup:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import gymnasium as gym; e=gym.make('LunarLander-v3'); print(e.reset(seed=0)[0])"
```

For headless machines (servers, CI, Streamlit Cloud) set `SDL_VIDEODRIVER=dummy` before rendering with `render_mode="rgb_array"`. On Streamlit Cloud add a `packages.txt` containing `swig`.

---

## 4. Repository layout

```
rocket-school/
├── README.md
├── requirements.txt
├── requirements.lock.txt
├── rocket_school/
│   ├── __init__.py
│   ├── config.py        # RewardConfig, PRESETS, LEVELS, EVAL_CONDITIONS
│   ├── rewards.py       # ShapedLander wrapper (the heart of the project)
│   ├── randomize.py     # Randomizer wrapper: physics, wind, noise, curriculum level
│   ├── envs.py          # make_env(), make_vec_env_for()
│   ├── callbacks.py     # MetricsCallback, CurriculumCallback, CheckpointGifCallback
│   ├── train.py         # CLI: python -m rocket_school.train
│   ├── evaluate.py      # standard evaluation + CSV/JSON output
│   ├── ablate.py        # runs the ablation grid
│   ├── analyze.py       # tables, plots, failure analysis, policy heatmaps
│   ├── render.py        # GIF recording, time-lapse compositing, per-frame reward trace
│   ├── play_vs_ai.py    # pygame: human vs AI race
│   └── watch_ai.py      # pygame: AI flies, human triggers chaos
├── app/
│   └── streamlit_app.py
├── tests/
│   ├── test_env_assumptions.py
│   ├── test_rewards.py
│   └── test_randomize.py
├── runs/                # one folder per training run (git-ignored)
└── results/             # ablation tables, plots, GIFs for the README
```

---

## 5. Phase 0: verify assumptions (do this first)

### 5.1 Reference facts about `LunarLander-v3` (to be verified by tests)

**Observation** (`Box`, shape `(8,)`):

| Index | Meaning | Notes |
|---|---|---|
| 0 | x position | pad center is x = 0; screen edges at ±1 |
| 1 | y position | pad level is y = 0 |
| 2 | x velocity | |
| 3 | y velocity | |
| 4 | angle (radians) | 0 = upright |
| 5 | angular velocity | |
| 6 | left leg touching ground | 0 or 1 |
| 7 | right leg touching ground | 0 or 1 |

**Discrete actions** (default, `continuous=False`): `0` do nothing, `1` fire the left orientation engine, `2` fire the main engine, `3` fire the right orientation engine.

**Continuous actions** (`continuous=True`): `Box(-1, 1, (2,))`. Main engine: values in `[-1, 0]` = off, `(0, 1]` = on with throttle from 50% to 100%. Lateral: `[-0.5, 0.5]` = off, below -0.5 fires one side, above 0.5 fires the other.

**Episode end:**
- `terminated=True` when the lander body touches the ground (crash), when `|x| >= 1` (flew out of bounds), or when the lander is no longer "awake" in Box2D (it came to rest, i.e. landed).
- `truncated=True` after 1000 steps (time limit).

**Built-in reward:** a shaping term based on distance, speed, tilt and leg contact (differenced frame to frame), minus 0.3 per frame for the main engine and 0.03 per frame for side engines, +10 per leg contact, ending with +100 for coming to rest or -100 for a crash. A score of 200 is considered "solved".

**Pad:** the landing pad spans roughly `|x| <= 0.2` in normalized coordinates (verified by test below).

**Constructor options:** `gym.make("LunarLander-v3", continuous=False, gravity=-10.0, enable_wind=False, wind_power=15.0, turbulence_power=1.5)`. Gravity must be between -12 and 0. Recommended wind_power 0 to 20, turbulence_power 0 to 2.

**Internals this project relies on** (all tested below): `env.unwrapped.world` (Box2D world, settable `.gravity`), `.lander`, `.legs`, `.game_over`, `.wind_power`, `.turbulence_power`, `.enable_wind`; module-level constants `MAIN_ENGINE_POWER`, `SIDE_ENGINE_POWER`, `INITIAL_RANDOM` in `gymnasium.envs.box2d.lunar_lander`.

### 5.2 `tests/test_env_assumptions.py`

Implement tests that assert each of the following. Print a clear message on failure.

```python
import numpy as np, gymnasium as gym
import gymnasium.envs.box2d.lunar_lander as ll

def test_basics():
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    assert env.action_space.n == 4
    u = env.unwrapped
    for a in ["world", "lander", "legs", "game_over", "wind_power",
              "turbulence_power", "enable_wind"]:
        assert hasattr(u, a), f"missing attribute {a}"
    for c in ["MAIN_ENGINE_POWER", "SIDE_ENGINE_POWER", "INITIAL_RANDOM"]:
        assert hasattr(ll, c), f"missing constant {c}"
    assert abs(u.world.gravity[1] - (-10.0)) < 1e-6

def test_gravity_is_settable():
    def vy_after(g):
        env = gym.make("LunarLander-v3"); env.reset(seed=1)
        env.unwrapped.world.gravity = (0.0, g)
        for _ in range(20): obs, *_ = env.step(0)
        return obs[3]
    assert abs(vy_after(-5.0)) < abs(vy_after(-10.0))      # weaker gravity -> slower fall

def test_wind_attributes_have_effect():
    # build with enable_wind=True and set wind_power at runtime; lateral drift should grow
    def mean_abs_vx(power):
        vals = []
        for s in range(5):
            env = gym.make("LunarLander-v3", enable_wind=True)
            env.unwrapped.wind_power = power; env.unwrapped.turbulence_power = 0.0
            env.reset(seed=s)
            for _ in range(60): obs, *_ = env.step(0)
            vals.append(abs(obs[2]))
        return float(np.mean(vals))
    assert mean_abs_vx(15.0) > mean_abs_vx(0.0)

def test_pad_half_width():
    # Terrain helipad is centered at x = 0; check by reading env.unwrapped.helipad_x1/x2
    # converted with (x - W/2) / (W/2), where W = 600 / 30 = 20. Expect about +-0.2.
    ...
```

Also add a test that `ll.MAIN_ENGINE_POWER` changes how much a main-engine burn changes `vy` after patching, and then restores the original value.

**Done when:** all assumption tests pass, `requirements.lock.txt` is written.

---

## 6. Phase 1: baseline

### 6.1 Random policy

Write a 20-line script that runs 20 episodes of random actions with the **default** reward and prints mean score. Expect roughly -150 to -200.

### 6.2 Baseline PPO on the default reward

Use these hyperparameters (they are the commonly used tuned values for this environment):

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

venv = make_vec_env("LunarLander-v3", n_envs=16, seed=0, vec_env_cls=SubprocVecEnv)
model = PPO(
    "MlpPolicy", venv,
    n_steps=1024, batch_size=64, n_epochs=4,
    gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
    tensorboard_log="runs/baseline_tb", device="cpu", seed=0, verbose=1,
)
model.learn(total_timesteps=1_000_000)
```

Expected (not guaranteed): mean score near or above 200 on 100 evaluation episodes. If it is far below, check section 17 before touching anything else.

### 6.3 Standard evaluation metrics (used everywhere)

Every evaluation reports, over N episodes (default 100, fixed seeds):

| Metric | Definition |
|---|---|
| `landed_rate` | episode terminated without a crash |
| `on_pad_rate` | landed **and** final `abs(x) <= 0.2` (**primary success metric**) |
| `crash_rate` | crashed or flew out of bounds |
| `timeout_rate` | truncated at 1000 steps |
| `mean_steps` | episode length |
| `mean_fuel` | sum of 0.3 per main-engine frame and 0.03 per side-engine frame (continuous: scaled by throttle) |
| `mean_touchdown_speed` | speed from the observation just before the terminal step |
| `mean_final_abs_x` | distance from pad center at the end |
| `builtin_score` | the environment's own reward (for comparing with outside literature) |

**Done when:** baseline PPO trains, a model file exists, and an evaluation function prints this table.

---

## 7. Phase 2: the reward module

### 7.1 Design

The reward is a sum of named **terms**. Each term can be switched off by setting its weight to zero. Every term is logged separately so you can plot what the agent is actually being paid for.

| Term | Type | Formula | Intent |
|---|---|---|---|
| `distance` | potential-based | `-S * w_d * hypot(x, y)`, differenced | get closer to the pad |
| `velocity` | potential-based | `-S * w_v * hypot(vx, vy)`, differenced | slow down |
| `tilt` | potential-based | `-S * w_a * abs(angle)`, differenced | stay upright |
| `legs` | potential-based | `w_legs * (left_leg + right_leg)`, differenced | gentle touchdown |
| `fuel` | per-step cost | `-(fuel_main * main_power + fuel_side * side_power)` | save fuel |
| `time` | per-step cost | `-time_penalty` | don't hover forever |
| `proximity` | per-step, **not** potential-based | `w_prox * max(0, 1 - hypot(x, y))` | **off by default**, used only for the hacking demo |
| `terminal` | one-time | `+landing_bonus` on rest, `-crash_penalty` on crash | the +100 / -100 |

`S` is `shaping_scale` (default 100). "Differenced" means `phi(s') - phi(s)` between consecutive frames, where `s'` is the observation after the step. At termination the real final observation is used (no special zero potential). The shaping therefore sums to `phi(final) - phi(start)`, i.e. it rewards the *quality of the final state*, and cannot be farmed by hovering.

### 7.2 `rocket_school/config.py`

```python
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class RewardConfig:
    name: str = "full"
    passthrough: bool = False      # True: return env's own reward (baseline), still log terms
    shaping_scale: float = 100.0
    w_distance: float = 1.0
    w_velocity: float = 1.0
    w_tilt: float = 1.0
    w_legs: float = 10.0
    w_proximity: float = 0.0
    fuel_main: float = 0.30
    fuel_side: float = 0.03
    time_penalty: float = 0.10
    landing_bonus: float = 100.0
    crash_penalty: float = 100.0

FULL = RewardConfig()
PRESETS = {
    "full": FULL,
    "builtin": replace(FULL, name="builtin", passthrough=True),
    "no_fuel": replace(FULL, name="no_fuel", fuel_main=0.0, fuel_side=0.0),
    "no_time": replace(FULL, name="no_time", time_penalty=0.0),
    "no_tilt": replace(FULL, name="no_tilt", w_tilt=0.0),
    "no_velocity": replace(FULL, name="no_velocity", w_velocity=0.0),
    "no_distance": replace(FULL, name="no_distance", w_distance=0.0),
    "no_terminal": replace(FULL, name="no_terminal", landing_bonus=0.0, crash_penalty=0.0),
    # Hacking demos. These are hypotheses; record whatever behavior actually appears.
    "hover_farm": replace(FULL, name="hover_farm", w_proximity=1.0, time_penalty=0.0),
    "fuel_heavy": replace(FULL, name="fuel_heavy", fuel_main=3.0, fuel_side=0.3),
    "suicide":    replace(FULL, name="suicide", shaping_scale=10.0, time_penalty=1.0,
                          crash_penalty=10.0),
}

# Curriculum levels and evaluation conditions share one schema.
# grav: (low, high) uniform range; eng: engine-power multiplier range;
# init_random: multiplier on the random initial kick; wind/turb: power values; noise: obs noise sigma
LEVELS = [
    dict(init_random=0.0, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),
    dict(init_random=0.5, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),
    dict(init_random=1.0, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),   # standard
    dict(init_random=1.0, wind=8.0,  turb=0.8, grav=(-11.0, -9.0),  eng=(0.95, 1.05), noise=0.0),
    dict(init_random=1.0, wind=15.0, turb=1.5, grav=(-12.0, -5.0),  eng=(0.85, 1.15), noise=0.01),
]

def fixed(g, wind=0.0, turb=0.0, eng=1.0, noise=0.0, init=1.0):
    return dict(init_random=init, wind=wind, turb=turb, grav=(g, g), eng=(eng, eng), noise=noise)

EVAL_CONDITIONS = {
    "standard": LEVELS[2],
    "windy":    fixed(-10.0, wind=15.0, turb=1.5),
    "mars":     fixed(-3.8),     # about 38% of the default gravity
    "moon":     fixed(-1.65),    # about 16%
    "heavy":    fixed(-12.0),
    "weak_engine": fixed(-10.0, eng=0.8),
    "noisy":    fixed(-10.0, noise=0.03),
}
```

Note: the default gravity of -10 corresponds to "Earth-like" in this environment's units, which is why Mars and Moon values are scaled to 38% and 16% of it.

### 7.3 `rocket_school/rewards.py` (reference implementation)

```python
from __future__ import annotations
import math
import numpy as np
import gymnasium as gym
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
        self._t, self._fuel = 0, 0.0
        self._ep_terms = {k: 0.0 for k in TERMS}
        return obs, info

    def step(self, action):
        obs, r_orig, terminated, truncated, info = self.env.step(action)
        c = self.cfg
        self._t += 1
        prev_obs, self._obs = self._obs, obs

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
                builtin_score_step=float(r_orig),   # final-step builtin reward only; see evaluate.py for total
            )
        return obs, reward, terminated, truncated, info
```

`builtin_score` (the sum of the environment's own rewards) is accumulated in `evaluate.py` by summing the raw `r_orig` the evaluator obtains from an **unwrapped** default environment run with the same actions (simplest: evaluate in a second, default-reward env instance stepped in lockstep, or add a `self._builtin_total` accumulator to the wrapper. Choose the accumulator: add `self._builtin += r_orig` and report it as `builtin_score`).

### 7.4 `tests/test_rewards.py`

1. **Telescoping test:** with fuel, time, proximity and terminal all zero, over a full episode of random actions the sum of rewards equals `phi_total(final_obs) - phi_total(initial_obs)` within 1e-3.
2. **Sum test:** every step, `reward == sum(info["terms"].values())` when `passthrough=False`.
3. **Passthrough test:** with `passthrough=True`, every step's reward equals the unwrapped environment's reward for the same action sequence and seed.
4. **Terminal flags:** across 50 random-policy episodes, every episode that terminates has exactly one of `landed` or `crashed` true, and truncated episodes have `timed_out=True`.
5. **Heuristic sanity:** `from gymnasium.envs.box2d.lunar_lander import heuristic` (signature `heuristic(env, s)`, returns an action) lands with `on_pad_rate >= 0.5` over 20 seeds. If `heuristic` is not available in the installed version, skip this test with a clear reason.
6. **Fuel cost test:** discrete action 2 costs `fuel_main`, action 1 or 3 costs `fuel_side`, action 0 costs 0.
7. **Weights test:** setting `w_tilt=0` makes the `tilt` term exactly 0 every step.

**Done when:** all reward tests pass.

---

## 8. Phase 3: training pipeline

### 8.1 Environment construction (`envs.py`)

Wrapper order **inner to outer** (this order matters):

```
gym.make("LunarLander-v3", enable_wind=True, wind_power=0.0, turbulence_power=0.0, render_mode=...)
  -> ShapedLander(cfg)        # sees TRUE observations
  -> Randomizer(...)          # physics randomization, sensor noise, curriculum level
  -> Monitor                  # added automatically by make_vec_env, so ep_rew_mean is the shaped return
```

The environment is **always** built with `enable_wind=True` and wind power 0 so that wind can be turned on later by changing attributes (no reliance on toggling `enable_wind`).

```python
def make_env(cfg, fixed=None, level=0, render_mode=None, seed=None, continuous=False):
    def _thunk():
        env = gym.make("LunarLander-v3", continuous=continuous, enable_wind=True,
                       wind_power=0.0, turbulence_power=0.0, render_mode=render_mode)
        env = ShapedLander(env, cfg)
        env = Randomizer(env, level=level, fixed=fixed, seed=seed)
        return env
    return _thunk
```

Use `make_vec_env(make_env(...), n_envs=16, seed=seed, vec_env_cls=SubprocVecEnv)`. Because `make_vec_env` accepts an env factory, each worker gets a distinct seed.

### 8.2 `randomize.py`

```python
import numpy as np, gymnasium as gym
import gymnasium.envs.box2d.lunar_lander as ll
from .config import LEVELS

class Randomizer(gym.Wrapper):
    """Physics randomization + observation noise + curriculum level. The ONLY wrapper exposing set_level()."""

    def __init__(self, env, level=0, fixed=None, seed=None, levels=LEVELS):
        super().__init__(env)
        self.levels, self.fixed = levels, fixed
        self.level = int(level)
        self.rng = np.random.default_rng(seed)
        self._d = dict(main=ll.MAIN_ENGINE_POWER, side=ll.SIDE_ENGINE_POWER, init=ll.INITIAL_RANDOM)
        self._eng = 1.0
        self._noise = 0.0

    def set_level(self, level: int):               # called through VecEnv.env_method("set_level", L)
        self.level = int(np.clip(level, 0, len(self.levels) - 1))

    def get_level(self) -> int:
        return self.level

    def _cfg(self):
        return self.fixed if self.fixed is not None else self.levels[self.level]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)  # deterministic evaluation
        cfg = self._cfg()
        u = self.env.unwrapped
        u.world.gravity = (0.0, float(self.rng.uniform(*cfg["grav"])))
        u.wind_power, u.turbulence_power = float(cfg["wind"]), float(cfg["turb"])
        self._eng = float(self.rng.uniform(*cfg["eng"]))
        self._noise = float(cfg["noise"])
        ll.INITIAL_RANDOM = self._d["init"] * cfg["init_random"]
        obs, info = self.env.reset(seed=seed, options=options)
        return self._noisy(obs), info

    def step(self, action):
        # Patch engine power immediately before stepping so several envs in one process cannot interfere.
        ll.MAIN_ENGINE_POWER = self._d["main"] * self._eng
        ll.SIDE_ENGINE_POWER = self._d["side"] * self._eng
        obs, r, term, trunc, info = self.env.step(action)
        return self._noisy(obs), r, term, trunc, info

    def _noisy(self, obs):
        if self._noise <= 0.0:
            return obs
        obs = obs.copy()
        obs[:6] += self.rng.normal(0.0, self._noise, 6).astype(np.float32)   # never touch leg flags
        return obs
```

Why `set_level` lives on exactly one wrapper: `VecEnv.env_method` resolves the method on the first wrapper that has it. If two wrappers defined it, only one would be updated.

Wind is not guaranteed to be perfectly reproducible even with fixed seeds (depends on how the installed version seeds its wind phase). For evaluations with wind, use many episodes and treat results statistically. Race mode (section 12.4) keeps wind off.

`tests/test_randomize.py`: assert that `set_level(4)` via `env_method` on a `SubprocVecEnv` changes the reported level in every worker (`env_method("get_level")`); that gravity in the world matches the sampled value after reset; that noise leaves legs (indices 6, 7) untouched; and that engine power constants are restored/patched as intended.

### 8.3 Callbacks (`callbacks.py`)

- **`MetricsCallback`**: in `_on_step`, loop over `self.locals["infos"]`; when an info contains `"episode_metrics"`, append a row to `runs/<id>/metrics.csv` (schema in 15.1) and push rolling means to the SB3 logger (`rollout/landed_rate`, `rollout/on_pad_rate`, one scalar per reward term). Flush CSV every 20 episodes. Rewrite `status.json` every ~5 seconds (schema in 15.2). Use `self.num_timesteps` for the step count.
- **`CurriculumCallback`**: keeps a deque of the last 200 `on_pad` booleans at the current level. If there are at least 200 samples and the rate is at least 0.85, call `self.training_env.env_method("set_level", new_level)`, clear the deque, log the promotion. Never go beyond the last level. A `--no-curriculum` flag pins the level (default pinned level: 2, the standard environment).
- **`CheckpointGifCallback`**: every `save_freq` timesteps (default 50 000), save `ckpt/step_<n>.zip` and render a GIF of one episode on seed 12345 under `EVAL_CONDITIONS["standard"]` into `gifs/step_<n>.gif`. Also save an untrained `step_0` checkpoint and GIF at the start so the time-lapse shows the random initial policy. Use a separate environment created with `render_mode="rgb_array"`, not the training environments.

### 8.4 `train.py` CLI

```
python -m rocket_school.train \
  --preset full --timesteps 1000000 --seed 0 --n-envs 16 \
  [--curriculum | --no-curriculum] [--randomize] \
  [--w-distance 1 --w-velocity 1 --w-tilt 1 --time-penalty 0.1 ...]   # overrides on top of preset
  --out runs/<run_id>
```

Behavior:
1. Build `RewardConfig` from `--preset`, apply any numeric overrides, rename it to the run's reward name.
2. Create `runs/<run_id>/`, write `config.json` (reward config, hyperparameters, seed, library versions, git commit if available).
3. Build vec env (`SubprocVecEnv`), PPO with the hyperparameters from 6.2, TensorBoard logging into the run folder.
4. Train with the three callbacks. Wrap `learn` in try/except so `status.json` ends with `"state": "finished"`, `"stopped"` (KeyboardInterrupt/SIGTERM) or `"error"`.
5. At the end: save `final.zip`, run the standard evaluation on all `EVAL_CONDITIONS`, write `final_eval.json`.
6. Handle SIGTERM gracefully so the Streamlit "Stop" button leaves a usable checkpoint.

"Thousands of attempts" check: 1M timesteps typically corresponds to a few thousand episodes. Show `episodes` count in the dashboard.

**Done when:** a 200k-step run completes, produces `metrics.csv`, `status.json`, checkpoints, GIFs and `final_eval.json`, and TensorBoard shows curves.

---

## 9. Phase 4: evaluation and ablation study

### 9.1 `evaluate.py`

`evaluate(model_path, reward_cfg, conditions, n_episodes=100, seed0=10_000, deterministic=True) -> dict`

- Build the env with `make_env(cfg, fixed=conditions)` (fixed conditions, no curriculum).
- Episode `i` uses `reset(seed=seed0 + i)`.
- Aggregate the metrics in 6.3. Report the 95% Wilson confidence interval for `on_pad_rate`.
- CLI: `python -m rocket_school.evaluate --run runs/<id> --conditions standard windy mars moon heavy weak_engine noisy`.

### 9.2 `ablate.py`

```
python -m rocket_school.ablate \
  --presets full builtin no_fuel no_time no_tilt no_velocity no_distance no_terminal hover_farm fuel_heavy suicide \
  --seeds 0 1 2 --timesteps 1000000 --out results/ablation
```

- Runs each (preset, seed) sequentially via the same code path as `train.py` (no curriculum, no randomization, level 2 pinned) so differences come only from the reward.
- Evaluates each on `standard` with 100 episodes.
- Writes `results/ablation/summary.csv` (one row per preset × seed) and `episodes.csv`.
- Be resumable: skip runs whose `final_eval.json` already exists.
- Budget: about 10 minutes per run on a laptop CPU, so 33 runs is a few hours. If time is short, use 2 seeds and 500k timesteps, and say so in the write-up.

### 9.3 What to expect (hypotheses, not promises)

| Preset | Hypothesis |
|---|---|
| `full` | high on-pad rate, moderate fuel |
| `builtin` | reaches the standard solved score; may land off-pad more often because the built-in +100 does not require the pad |
| `no_fuel` | lands but burns much more fuel |
| `no_time` | may hover or descend slowly, longer episodes |
| `no_tilt` | tips over more |
| `no_velocity` | crashes at higher speed |
| `no_distance` | lands anywhere |
| `no_terminal` | often lands worse or hesitates, since the shaping alone has no explicit success event |
| `hover_farm` | hovers near the pad until timeout (positive per-step reward) |
| `fuel_heavy` | stops using the engine and falls |
| `suicide` | crashes quickly (net-negative per-step reward) |

If an outcome differs from the hypothesis, **report it honestly** and investigate. A surprising result is better content than a confirmed one.

### 9.4 Plots to produce (`analyze.py`)

1. Bar chart: `on_pad_rate` per preset with confidence intervals, mean across seeds.
2. Bar charts: `mean_fuel`, `mean_steps`, `mean_touchdown_speed`.
3. Learning curves: `on_pad_rate` (rolling 100 episodes) versus timesteps, one line per preset, shaded by seed.
4. Stacked bars: per-term reward totals per episode for `full`, so people see what the agent is being paid for.
5. One GIF per preset on the same seed, stitched into a grid (`results/ablation_grid.gif`).

**Done when:** `summary.csv`, the five plot types and the GIF grid exist.

---

## 10. Phase 5: curriculum and domain randomization

### 10.1 Curriculum experiment

Train `full` with `--curriculum` for 1.5M timesteps (levels in `LEVELS`, promotion rule in 8.3), versus `full` without curriculum pinned to level 4 (the hardest). Plot both learning curves on the **same evaluation condition** (`windy`). Expected (hypothesis): the curriculum run reaches a higher success rate sooner, or the hardest-level run fails to learn at all.

### 10.2 Domain randomization experiment (the headline result)

Train two policies with identical reward:
- **Policy A:** fixed physics (level 2 pinned).
- **Policy B:** randomized physics (level 4 pinned from the start, or via curriculum).

Evaluate both on every condition in `EVAL_CONDITIONS` (100 episodes each) and produce a grouped bar chart of `on_pad_rate`. Include `mars` and `moon`, whose gravity lies outside Policy B's training range (-12 to -5), so they test extrapolation. Report the results whatever they are; do not claim robustness the data does not show.

**Done when:** both experiments have tables and plots in `results/`.

---

## 11. Phase 6: interactivity

Two surfaces: a Streamlit web app for training and analysis, and pygame windows for real-time play (Streamlit cannot capture low-latency keyboard input).

### 11.1 Streamlit app architecture (`app/streamlit_app.py`)

**Key rule:** training never runs inside the Streamlit process. The app launches `python -m rocket_school.train ...` with `subprocess.Popen`, stores the run directory and PID in `st.session_state`, and **polls files** written by the trainer. Use `st.fragment(run_every="3s")` for live updating (Streamlit 1.37 or newer).

Tabs:

1. **Train**
   - Preset dropdown, sliders for `w_distance`, `w_velocity`, `w_tilt`, `w_legs`, `fuel_main`, `time_penalty`, `landing_bonus`, `crash_penalty`, `w_proximity`; timesteps (50k to 1M); seed; toggles for curriculum and randomization.
   - "Start training" and "Stop" buttons (Stop sends SIGTERM and shows the last checkpoint).
   - Live dashboard from `metrics.csv` and `status.json`: progress bar, episodes completed, landed/on-pad rate (rolling 100), line chart of stacked reward terms, and the latest `gifs/step_<n>.gif`.
2. **Time-lapse**
   - Select a run; show GIFs from checkpoints side by side on the same seed with captions (steps and approximate episodes). Provide a generated composite GIF `timelapse.gif`.
3. **Reward Lab**
   - Pick a checkpoint and a seed, run one episode, record frames and per-step `info["terms"]`.
   - A frame slider shows the picture and a bar chart of each reward term for that frame, plus a cumulative line chart. This is the "why did it get this score?" view.
4. **Compare**
   - Leaderboard table built from `runs/*/final_eval.json` and `results/ablation/summary.csv`: on-pad rate, crash rate, mean fuel, mean steps, per condition. Sortable.
5. **Policy Map**
   - Heatmap of the policy's action probabilities (section 13.2).
6. **About**
   - Explanation of the reward terms and the Tesla/robotics framing (honest wording from section 1).

Performance rules: cache loaded models with `st.cache_resource`; downscale GIFs to 300×200 and keep every 2nd frame; never block the UI thread for more than a second or two.

### 11.2 Hosting a public demo

Deploy a read-only version (no training tab) to Streamlit Community Cloud or Hugging Face Spaces, bundling 2 or 3 pretrained checkpoints (about a few hundred KB each). Add `packages.txt` with `swig`, set `SDL_VIDEODRIVER=dummy`.

### 11.3 `render.py`

- `record_episode(model, cfg, conditions, seed, with_terms=True) -> (frames, terms_list, metrics)` using `render_mode="rgb_array"`.
- `save_gif(frames, path, fps=25, scale=0.5)`: use Pillow, `frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000/fps), loop=0)`. Subsample frames if the file exceeds about 2 MB. Open the result once to confirm it animates.
- `make_timelapse(ckpt_paths, seed, out_path)`: record each checkpoint on the same seed, pad shorter episodes by holding the last frame, concatenate horizontally, burn a caption (checkpoint step, outcome) with `PIL.ImageDraw`.

### 11.4 `play_vs_ai.py` (human vs AI race)

- Two environments with `gym.make("LunarLander-v3", render_mode="rgb_array")` and the **default** reward, both reset with the same seed (same terrain and initial kick; wind off).
- One pygame window, 1200×400 plus a HUD strip: human on the left, AI on the right. Convert frames with `pygame.surfarray.make_surface(frame.swapaxes(0, 1))`.
- Controls: **W** main engine (action 2), **A** action 1, **D** action 3, **ESC** quit, **R** new seed. If steering feels reversed, swap A and D after testing.
- AI action: `model.predict(obs, deterministic=True)`.
- Tick at `env.metadata["render_fps"]` (50).
- When both finish, show a scoreboard: built-in score, landed or crashed, fuel used, time. Keep a session win counter.
- Argument: `--model runs/<id>/final.zip`.

### 11.5 `watch_ai.py` (chaos mode)

The AI flies in real time; a human disrupts it. Hotkeys:

| Key | Effect |
|---|---|
| Q / E | gust left / right: `lander.ApplyLinearImpulse((±k, 0), lander.worldCenter, True)`; tune `k` until the lander visibly shifts (start around 20 and adjust) |
| K | main engine failure for 2 seconds (the wrapper maps action 2 to 0) |
| 1 / 2 / 3 | set gravity to standard / Mars / Moon via `world.gravity` (persists until reset) |
| R | reset with a new seed |
| ESC | quit |

On-screen text shows active disruptions and whether the AI recovered or crashed, with a counter of survived disruptions.

**Done when:** the Streamlit app can start, show and stop a training run; `play_vs_ai.py` and `watch_ai.py` run with a trained model.

---

## 12. Phase 7: analysis and explainability

### 12.1 Reward breakdown overlay
Covered by the Reward Lab tab: per-frame bars from `info["terms"]`.

### 12.2 Policy heatmaps (`analyze.py`)

For a discrete policy, get action probabilities with:

```python
obs_t, _ = model.policy.obs_to_tensor(obs_batch)          # obs_batch: (N, 8) float32
probs = model.policy.get_distribution(obs_t).distribution.probs.detach().cpu().numpy()
```

Build at least these maps (leg flags 0, other variables fixed as stated):
- **Burn-timing map:** y on one axis (0 to 1.5), vertical velocity `vy` on the other (-1.5 to 0.5); x = 0, vx = 0, angle = 0. Color = P(main engine).
- **Steering map:** angle versus angular velocity; color = P(left engine) minus P(right engine).
- **Horizontal map:** x versus vx; color = P(left) minus P(right).

Note in the caption that the normalized observation space is used.

### 12.3 Failure analysis

Classify each failed evaluation episode with rules over the stored metrics:

| Category | Rule |
|---|---|
| out of bounds | `out_of_bounds` |
| too fast | crashed and `touchdown_speed > 0.5` |
| tipped over | crashed and `abs(final_angle) > 0.4` |
| timed out | `timed_out` |
| landed off pad | `landed` and not `on_pad` |
| other crash | everything else |

Produce a stacked bar of categories per preset or per condition. Thresholds (0.5, 0.4) are starting values; check them against a few GIFs and adjust.

### 12.4 Algorithm comparison (optional, small)

Same reward and seeds, 500k to 1M timesteps:
- PPO (as above).
- DQN (discrete). Commonly used LunarLander settings: `learning_rate=6.3e-4, batch_size=128, buffer_size=50000, learning_starts=0, gamma=0.99, target_update_interval=250, train_freq=4, gradient_steps=-1, exploration_fraction=0.12, exploration_final_eps=0.1, net_arch=[256, 256]`.
- SAC (needs `continuous=True`). Typical settings: `buffer_size=1_000_000, batch_size=256, ent_coef="auto", gamma=0.99, tau=0.01, learning_starts=10_000, net_arch=[400, 300]`.

Treat these hyperparameters as starting points and verify they run. Plot sample efficiency (success versus timesteps).

---

## 13. Phase 8: stretch goals (pick any)

1. **Continuous control:** train with `continuous=True` for smooth throttle; compare fuel use with the discrete policy.
2. **Imitation warm start:** record a human (via `play_vs_ai.py`) or the built-in `heuristic` flying, pretrain the policy with behavior cloning (cross-entropy on `model.policy`), then fine-tune with PPO. Expect the value function to need extra training; use a lower learning rate for the PPO phase.
3. **Hand-written network:** reimplement the policy as a plain PyTorch `nn.Module` (8 → 64 → 64 → 4) and plug it into SB3 through `policy_kwargs` or a custom features extractor, to show you understand what the library hides.
4. **Policy export:** export the trained network to ONNX and run it with `onnxruntime`. *Running in a browser additionally requires reimplementing the lander physics in JavaScript (for example with planck.js), which is a significant side project; treat it as optional.*
5. **Multi-seed leaderboard** for community-submitted reward configs.
6. **Custom pad position or wider terrain:** requires subclassing the environment, since the terrain and pad are generated internally. Only attempt after everything else.
7. **Booster-style variant:** a custom environment with a tall rocket and a landing-burn objective.

---

## 14. Definition of done

- [ ] All tests pass (`pytest -q`).
- [ ] Baseline PPO and `full` PPO both trained; `full` reaches an on-pad rate of at least 0.9 on `standard` with 100 episodes (target, not guarantee; document the actual number).
- [ ] Ablation grid complete with summary table, plots and GIF grid.
- [ ] At least two reward-hacking behaviors demonstrated and captured as GIFs, or an honest note about what actually happened.
- [ ] Curriculum experiment and domain-randomization experiment with plots.
- [ ] Streamlit app: train, live dashboard, time-lapse, reward lab, compare, policy map.
- [ ] `play_vs_ai.py` and `watch_ai.py` working.
- [ ] README with GIFs, results table, setup instructions, and the "what I learned" section.
- [ ] 1 to 2 minute demo video script and recording.

---

## 15. File and schema specifications

### 15.1 `runs/<id>/metrics.csv` (one row per finished episode)

```
episode,timesteps,wall_s,level,terms_return,distance,velocity,tilt,legs,fuel,time,proximity,terminal,
landed,crashed,on_pad,timed_out,out_of_bounds,steps,fuel_used,final_x,final_angle,touchdown_speed,builtin_score
```

`distance` to `terminal` columns are the per-episode sums of each reward term (from `info["episode_terms"]`).

### 15.2 `runs/<id>/status.json`

```json
{
  "run_id": "full_s0_20261209_1432",
  "state": "running",
  "timesteps": 412000,
  "total_timesteps": 1000000,
  "episodes": 1893,
  "on_pad_rate_100": 0.74,
  "landed_rate_100": 0.81,
  "terms_return_100": 214.3,
  "level": 2,
  "fps": 2400,
  "updated_at": "2026-12-09T14:41:03Z"
}
```

### 15.3 `runs/<id>/` contents

```
config.json  metrics.csv  status.json  final_eval.json  final.zip
ckpt/step_0.zip step_50000.zip ...      gifs/step_0.gif step_50000.gif ...
tb/ (TensorBoard events)
```

### 15.4 `final_eval.json`

```json
{ "standard": {"on_pad_rate": 0.93, "ci95": [0.86, 0.97], "landed_rate": 0.96, "crash_rate": 0.03,
               "timeout_rate": 0.01, "mean_steps": 281, "mean_fuel": 14.2,
               "mean_touchdown_speed": 0.12, "mean_final_abs_x": 0.07, "builtin_score": 255.4},
  "windy": { "...": "..." } }
```

---

## 16. Hyperparameter reference

| Parameter | Value | Note |
|---|---|---|
| Algorithm | PPO (SB3) | CPU |
| Policy | MLP, pi = [64, 64], vf = [64, 64], tanh | defaults |
| n_envs | 16 (`SubprocVecEnv`) | |
| n_steps | 1024 | per env |
| batch_size | 64 | use 256 or 512 for speed at some cost in sample efficiency |
| n_epochs | 4 | |
| gamma | 0.999 | |
| gae_lambda | 0.98 | |
| ent_coef | 0.01 | |
| timesteps | 1M | 500k if short on time |
| Reward scale | `shaping_scale=100`, bonuses ±100 | keep the same scale across presets |
| Eval episodes | 100, seeds 10000 to 10099 | |
| Seeds per config | 3 | |

---

## 17. Troubleshooting and common mistakes

**Environment won't install:** Box2D needs swig. Use Python 3.11, conda or WSL2. On Linux: `sudo apt install swig build-essential`.

**`Wrapper` has no attribute X (Gymnasium 1.x):** wrappers no longer forward arbitrary attributes. Use `env.unwrapped.<attr>` or `env.get_wrapper_attr("<attr>")`.

**`set_level` seems to do nothing:** only one wrapper may define it; confirm with `venv.env_method("get_level")` that all workers changed.

**Agent never learns with the custom reward:**
1. Run `passthrough` preset: if that learns, the problem is your reward, not the pipeline.
2. Check the telescoping and sum tests.
3. Print the per-term totals for an average episode. If one term dominates (for example 10× larger than the rest), rescale it.
4. Confirm `gamma` and `n_steps` match the table.
5. Confirm the policy sees the true 8-D observation and that noise is off at level 2.

**Agent hovers forever:** a positive per-step reward exists (`proximity`) or `time_penalty` is zero.

**Agent crashes on purpose:** net per-step reward is negative and crash is cheap. Raise `crash_penalty` or lower per-step costs.

**Reward curves not comparable between presets:** expected. Compare standard metrics only.

**Evaluation results change between runs with wind:** wind phase may not be seeded; use more episodes.

**Windows hangs at `SubprocVecEnv`:** missing `if __name__ == "__main__":` guard.

**GIF too large or not animating:** subsample frames, scale to 50%, and verify `duration` is in milliseconds.

**Streamlit freezes while training:** training must be a subprocess; the app only reads files.

**Engine-power randomization has no effect:** patching must happen on the module (`gymnasium.envs.box2d.lunar_lander`), not on the env instance, and must run before each step (as in `Randomizer.step`).

---

## 18. Deliverables and presentation

**README structure:**
1. Hero GIF (time-lapse: random → wobbly → smooth landing).
2. One-paragraph pitch with the honest Tesla/robotics framing.
3. Quick start (3 commands) and link to the demo.
4. The reward function table and formula.
5. Results: ablation table and chart, curriculum chart, domain-randomization chart.
6. "Reward hacking gallery": the hover-farming and suicide GIFs, with explanations.
7. Interactive features overview (screenshots).
8. What I learned and limitations (small simulator, one environment, 3 seeds, results are statistical).
9. How to reproduce every figure (commands).

**Blog or LinkedIn write-up outline:** "I taught a rocket to land without telling it how", then the idea, the reward design, the three surprising failures, the robustness experiment, and the demo link.

**Demo video (60 to 90 seconds):** random rocket crashing → reward sliders → live training → time-lapse → human vs AI race → chaos mode → one-line takeaway.

---

## 19. Suggested build order and time estimate

| Phase | Work | Rough time |
|---|---|---|
| 0 | Setup and assumption tests | 1 hour |
| 1 | Baseline PPO and evaluation | 2 hours |
| 2 | Reward module and tests | 3 hours |
| 3 | Training pipeline and callbacks | 4 hours |
| 4 | Ablation runs and analysis | 1 day, mostly waiting for runs |
| 5 | Curriculum and randomization | 1 day |
| 6 | Streamlit and pygame apps | 2 days |
| 7 | Explainability | 1 day |
| 8 | README, video, deployment | 1 day |
