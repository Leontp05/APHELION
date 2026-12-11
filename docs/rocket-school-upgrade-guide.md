# Rocket School: Upgrade Guide (Addendum to the Build Guide)

*Adds an LLM-driven reward-design loop, a recurrent-policy robustness experiment, sim-to-real imperfections, rigorous statistics, a reward sensitivity sweep, a gated landing bonus, "Reward Golf", automatic failure-GIF mining and a safety shield.*

This document extends `rocket-school-build-guide.md` (called "the base guide" below). It uses the same conventions: phases, "Done when" checklists, tests before trust. Section numbers are prefixed with **U** so they never collide with the base guide's numbering. Read section U0 before writing code.

---

## U0. Rules for the implementing AI

1. **Finish base-guide Phases 0 to 4 first** (assumption tests, baseline, reward module, training pipeline, evaluation and ablation). Every upgrade below reuses `evaluate.py`, `analyze.py`, `render.py`, `ablate.py` and the metrics schema. If something here contradicts the base guide, this document wins for the upgraded feature only, and the base guide's tests must still pass.
2. **All base-guide rules still apply** (never guess an API, pin versions, CPU only, `if __name__ == "__main__":` guards, seed everything, evaluate with standard metrics only, update `test_rewards.py` when reward semantics change).
3. **New APIs are verified by tests first** (section U1). `sb3-contrib`, `anthropic`, Streamlit query params and Gymnasium wrapper behavior are all assumptions until Phase U0 tests pass. If a test fails, inspect the installed library, fix the code, and note the change in this document. The library wins.
4. **Backward compatibility is mandatory.** Every new config field has a default that reproduces the old behavior exactly. A regression test must prove that `full`, `builtin` and the ablation presets produce identical rewards before and after the upgrade (test U2.4).
5. **Never select and report on the same data.** Three disjoint seed pools are used (section U2.1). Search code may only touch the search pool. Final reported numbers use the held-out pool.
6. **Honest reporting.** Single-run comparisons are anecdotes. Charts must show the number of seeds. A surprising or negative result goes into the README as it is.
7. **LLM-generated content is data, not code.** The reward search (U7) validates and clips every proposed config. Never `exec` model output without the sandbox rules in U7.6.
8. **Cache everything that costs money or time** (LLM responses, trained runs, evaluations), so every figure can be regenerated without re-calling the API.

---

## U1. Phase U0: verify the new assumptions

### U1.1 New dependencies

Add to `requirements.txt` (then re-run `pip freeze > requirements.lock.txt` once the tests pass):

```
sb3-contrib          # RecurrentPPO; install together with stable-baselines3 and run `pip check`
scikit-learn         # ridge regression for the hidden-state probe
optuna               # reward-weight search baseline
anthropic            # optional: only for the LLM reward-design loop
```

`sb3-contrib` is released in step with `stable-baselines3`. If `pip check` reports a conflict, install the matching versions of both rather than forcing one.

### U1.2 `tests/test_upgrade_assumptions.py`

Implement tests for each of the following. Print a clear message on failure.

```python
import numpy as np, gymnasium as gym, pytest

def test_recurrent_ppo_api():
    sb3c = pytest.importorskip("sb3_contrib")
    from sb3_contrib import RecurrentPPO
    env = gym.make("LunarLander-v3")
    model = RecurrentPPO("MlpLstmPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0)
    obs, _ = env.reset(seed=0)
    state, start = None, np.array([True])
    for _ in range(5):
        action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
        start = np.array([False])
        obs, *_ = env.step(int(action))
    # Hidden state layout (verify, do not assume): tuple of two arrays (h, c)
    assert isinstance(state, tuple) and len(state) == 2, f"unexpected LSTM state type: {type(state)}"
    print("LSTM h shape:", state[0].shape)            # expected (n_layers, n_envs=1, hidden)

def test_wrapper_attr_through_stack():
    # A custom outer ObservationWrapper must not hide set_level / get_level from VecEnv.env_method.
    # Build Randomizer -> ObsStack, wrap in SubprocVecEnv (2 envs), call env_method("set_level", 3),
    # then assert env_method("get_level") == [3, 3].
    ...

def test_streamlit_query_params():
    st = pytest.importorskip("streamlit")
    assert hasattr(st, "query_params"), "Streamlit too old for shareable challenge links"

def test_anthropic_sdk_optional():
    anthropic = pytest.importorskip("anthropic")
    assert hasattr(anthropic, "Anthropic")

def test_heuristic_signature():
    from gymnasium.envs.box2d.lunar_lander import heuristic     # heuristic(env, s) -> action
    env = gym.make("LunarLander-v3"); obs, _ = env.reset(seed=0)
    a = heuristic(env.unwrapped, obs)
    assert env.action_space.contains(a)
```

**Done when:** all tests pass or are skipped with a stated reason, and `requirements.lock.txt` is updated.

---

## U2. Phase U1: statistics layer and shared pools

This phase comes first because every later experiment reports through it.

### U2.1 Seed pools (write these as constants in `config.py`)

| Pool | Values | Used for |
|---|---|---|
| Training seeds, final | 0 to 4 | final reported runs (5 for headline comparisons, 3 elsewhere) |
| Training seeds, search | 100, 101 | candidate evaluation inside the reward search and sweeps |
| Evaluation seeds, held-out | 10000 to 10099 | all numbers in README tables (as in the base guide) |
| Evaluation seeds, search | 20000 to 200099 | selection inside searches only |
| Evaluation seeds, golf | 30000 to 30049 | Reward Golf scoring |

```python
EVAL_SEEDS_HELDOUT = range(10_000, 10_100)
EVAL_SEEDS_SEARCH  = range(20_000, 20_100)
EVAL_SEEDS_GOLF    = range(30_000, 30_050)
TRAIN_SEEDS_FINAL  = (0, 1, 2, 3, 4)
TRAIN_SEEDS_SEARCH = (100, 101)
```

**Why:** choosing the best of 20 candidates on the same seeds you later report on inflates the result (winner's curse). Selecting on the search pool and reporting on the held-out pool, with fresh training seeds, removes that bias.

### U2.2 `rocket_school/stats.py`

Provide these functions with docstrings and tests:

```python
import numpy as np

def iqm(x) -> float:
    """Interquartile mean. Only meaningful with >= 5 values; with fewer it degrades to the mean."""
    x = np.sort(np.asarray(x, dtype=float)); n = len(x); k = int(np.floor(0.25 * n))
    return float(x[k:n - k].mean())

def hier_bootstrap_ci(outcomes_by_seed, n_boot=5000, alpha=0.05, seed=0):
    """Hierarchical bootstrap of a success rate.
    outcomes_by_seed: list of 0/1 arrays, one per TRAINING seed (each = per-episode on_pad outcomes).
    Resamples training seeds, then episodes within each chosen seed. Captures both training variance
    and evaluation noise. Returns (mean, lo, hi)."""
    rng = np.random.default_rng(seed)
    S = len(outcomes_by_seed); boots = []
    for _ in range(n_boot):
        picks = rng.integers(0, S, S)
        rates = [rng.choice(outcomes_by_seed[i], size=len(outcomes_by_seed[i]), replace=True).mean()
                 for i in picks]
        boots.append(np.mean(rates))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(np.mean([o.mean() for o in outcomes_by_seed])), float(lo), float(hi)

def prob_improvement(a_rates, b_rates) -> float:
    """P(a > b) over all pairs of per-seed rates, ties count half. 0.5 = indistinguishable."""
    a = np.asarray(a_rates)[:, None]; b = np.asarray(b_rates)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())
```

Rules for plots and tables:
- **Always plot per-seed dots** next to the bar or line, and put "n = k seeds" in the title or caption.
- With **fewer than 5 training seeds** the bootstrap over seeds is very coarse (three seeds allow only 10 distinct resamples). Show mean plus min to max range and say so. Do not call it a 95% interval.
- Use **5 seeds** for headline comparisons (domain randomization, reward search winners). 3 seeds is fine for the ablation grid.
- Pairwise claims ("A beats B") use `prob_improvement` plus the difference in means, never "looks higher".

### U2.3 Deterministic and stochastic evaluation

Deterministic discrete policies sometimes hover or oscillate where a stochastic one would not, and vice versa. Extend `evaluate.py`:

- New argument `deterministic: bool` is already in the base signature. Add CLI flag `--both-modes`, which runs every condition twice and stores the stochastic results under the key `"<condition>__stoch"` in `final_eval.json`.
- For stochastic evaluation set `torch.manual_seed(seed0 + i)` before each episode so results are reproducible.
- Write a per-episode file `episodes.csv` next to `final_eval.json` (schema in U10.2). Every later analysis (failure mining, bootstrap, probes) reads it instead of re-running episodes.

### U2.4 Backward-compatibility regression test

`tests/test_regression.py`: for each preset in the base guide, run 3 episodes with a fixed action sequence and seed, and compare the per-step `info["terms"]` against a stored JSON snapshot taken **before** you start the upgrade (take the snapshot now, commit it to `tests/data/`). All upgraded code must reproduce it to 1e-9.

**Done when:** `stats.py` has tests (known inputs, known outputs, bootstrap CI contains the true rate for synthetic data), the snapshot test passes, and `evaluate.py --both-modes` writes `episodes.csv`.

---

## U3. Phase U2: reward and metric extensions

### U3.1 Gated landing bonus

**Motivation.** The built-in +100 (and your `landing_bonus`) pays the same whether the lander rests in the middle of the pad or 0.6 away from it. The distance shaping term is the only thing pulling the agent toward the pad. Gating the bonus on the pad makes "land on the pad" an explicit success event.

Add to `RewardConfig` (defaults reproduce the old behavior):

```python
    gate_mode: str = "off"            # "off" | "step" | "ramp"
    off_pad_bonus_frac: float = 0.25  # fraction of landing_bonus paid when landed off the pad
```

New presets:

```python
"gated":        replace(FULL, name="gated",        gate_mode="step", off_pad_bonus_frac=0.25),
"gated_strict": replace(FULL, name="gated_strict", gate_mode="step", off_pad_bonus_frac=0.0),
"gated_ramp":   replace(FULL, name="gated_ramp",   gate_mode="ramp", off_pad_bonus_frac=0.0),
```

In `rewards.py`:

```python
RAMP_END = 0.5   # |x| at which a "ramp" bonus has fallen to its minimum

def landing_bonus_for(cfg, x: float) -> float:
    ax = abs(x)
    if cfg.gate_mode == "off" or ax <= PAD_HALF_WIDTH:
        return cfg.landing_bonus
    f = cfg.off_pad_bonus_frac
    if cfg.gate_mode == "step":
        return cfg.landing_bonus * f
    t = min(1.0, (ax - PAD_HALF_WIDTH) / (RAMP_END - PAD_HALF_WIDTH))     # "ramp"
    return cfg.landing_bonus * (1.0 - t * (1.0 - f))
```

and in `ShapedLander.step`: `terms["terminal"] = -c.crash_penalty if crashed else landing_bonus_for(c, x)`.

Design notes to put in the README:
- A hard step at `|x| = 0.2` creates a cliff, so the agent may aim for the pad *edge*. The distance potential still pulls toward the center, and the `ramp` variant removes the cliff. Compare them.
- Is the bonus gating still compatible with the telescoping test? Yes: the telescoping test disables the terminal term, and the new code only changes the terminal term.

Tests to add to `test_rewards.py`:
1. `gate_mode="off"` gives identical rewards to the pre-upgrade code (covered by U2.4).
2. For a landed episode forced to rest off-pad (construct via a stub observation, or find a seed), `terminal == landing_bonus * off_pad_bonus_frac` under `step`; on pad `terminal == landing_bonus`.
3. Under `ramp`, the bonus is monotonically non-increasing in `|x|` and continuous at `0.2` and `RAMP_END`.
4. Crash penalty is unaffected by gating.

**Experiment:** add `gated`, `gated_strict`, `gated_ramp` to the ablation grid (base guide 9.2). Hypotheses (record whatever actually happens): off-pad landings drop; learning may be slightly slower; `step` may bias landings toward the pad edge; `ramp` should fix that.

### U3.2 Extra per-episode metrics

Add to `ShapedLander` (it sees the executed action, which matters after U4):

```python
# in __init__ / reset
self._prev_a, self._switches = None, 0
# in step, before computing terms
if self._prev_a is not None:
    if isinstance(self.env.action_space, gym.spaces.Discrete):
        self._switches += int(int(action) != int(self._prev_a))
    else:
        self._switches += int(np.linalg.norm(np.asarray(action) - np.asarray(self._prev_a)) > 0.5)
self._prev_a = action
# in episode_metrics
action_switches=self._switches, action_switch_rate=self._switches / max(1, self._t)
```

Add `action_switches` to `metrics.csv` (schema in U10.1). It captures jitter and oscillation, which becomes important once actions are delayed.

### U3.3 Failure classification update (`analyze.py`)

Extend the base guide's table (12.3). Keep the original order and insert one row before "other crash":

| Category | Rule |
|---|---|
| oscillating | crashed and `action_switch_rate > 0.5` (starting threshold; check against GIFs) |

### U3.4 Automatic failure-GIF mining

Command: `python -m rocket_school.analyze mine --run runs/<id> --condition windy --out results/failures`

Algorithm:
1. Read `episodes.csv` for the run and condition. Classify every non-success with the failure table.
2. For each category pick **two** episodes:
   - the **representative**: closest to the category's median `steps`;
   - the **extreme**: highest severity (`touchdown_speed` for "too fast", `abs(final_angle)` for "tipped over", `abs(final_x)` for "landed off pad", `fuel_used` for "timed out" and "out of bounds", `action_switch_rate` for "oscillating").
3. Re-record each with `record_episode(agent, cfg, conditions, seed)` and **check that the re-recorded outcome falls in the same category**. Wind and stochastic actions can break exact reproducibility. If it does not match, try the next candidate (up to 5), then skip with a logged warning.
4. Save `results/failures/<run_id>/<condition>/<category>_{rep|extreme}_seed<seed>.gif` and write `index.md`, a table linking each GIF with its category, seed, metrics and the number of episodes in that category.

The README "reward hacking gallery" and the failure stacked bars are built from this output, so nobody hunts GIFs by hand.

**Done when:** the new presets train, the new tests pass, `mine` produces GIFs and `index.md` for at least two presets, and the regression snapshot test still passes.

---

## U4. Phase U3: sim-to-real realism layer

Real robots have latency, sloppy actuators, dropped sensor readings and miscalibrated sensors. All four are cheap to simulate and make the domain-randomization story much stronger.

### U4.1 New schema keys

Every key is optional. Missing keys mean "off", so old `LEVELS` and `EVAL_CONDITIONS` still work.

| Key | Type | Meaning |
|---|---|---|
| `delay` | `(lo, hi)` ints | action delay in frames, sampled per episode (inclusive) |
| `sticky` | float 0 to 1 | probability per step that the actuator ignores the new command and repeats the previous executed action |
| `dropout` | float 0 to 1 | probability per step that the observation for indices 0 to 5 is stale (repeats the previous reading); leg flags are never dropped |
| `bias` | float | standard deviation of a constant per-episode additive error on the angle reading (index 4) |

```python
# config.py
def fixed(g, wind=0.0, turb=0.0, eng=1.0, noise=0.0, init=1.0, **real):
    base = dict(init_random=init, wind=wind, turb=turb, grav=(g, g), eng=(eng, eng), noise=noise)
    return {**base, **real}

EVAL_CONDITIONS.update({
    "laggy":    fixed(-10.0, delay=(2, 2)),
    "sticky":   fixed(-10.0, sticky=0.2),
    "blind":    fixed(-10.0, dropout=0.15),
    "biased":   fixed(-10.0, bias=0.05),
    "real_ish": fixed(-10.0, wind=8.0, turb=0.8, noise=0.02,
                      delay=(1, 2), sticky=0.1, dropout=0.05, bias=0.03),
})

LEVELS_REAL = LEVELS + [dict(init_random=1.0, wind=10.0, turb=1.0, grav=(-12.0, -5.0), eng=(0.85, 1.15),
                             noise=0.02, delay=(0, 2), sticky=0.1, dropout=0.05, bias=0.03)]
```

`LEVELS_REAL` has a sixth level (index 5). Select it with `train.py --levels real`; the default stays `--levels base` so the base-guide curriculum is unchanged. The curriculum callback must read the number of levels from the active list.

### U4.2 `Randomizer` changes

Add state in `__init__`:

```python
from collections import deque
self._buf: deque = deque()
self._prev_exec = None
self._last_obs = None
self._bias = 0.0
self._delay = 0
self._sticky = 0.0
self._dropout = 0.0
```

Add helpers and modify `reset` / `step`:

```python
def _noop(self):
    return 0 if isinstance(self.env.action_space, gym.spaces.Discrete) else np.zeros(2, np.float32)

def _sample_real(self, cfg):
    lo, hi = cfg.get("delay", (0, 0))
    self._delay = int(self.rng.integers(lo, hi + 1))
    self._sticky = float(cfg.get("sticky", 0.0))
    self._dropout = float(cfg.get("dropout", 0.0))
    self._bias = float(self.rng.normal(0.0, cfg["bias"])) if cfg.get("bias", 0.0) > 0 else 0.0
    self._buf = deque([self._noop()] * self._delay)
    self._prev_exec, self._last_obs = None, None

def _executed(self, action):
    self._buf.append(action)
    a = self._buf.popleft()                              # with delay 0 this is `action` itself
    if self._prev_exec is not None and self._sticky > 0 and self.rng.random() < self._sticky:
        a = self._prev_exec
    self._prev_exec = a
    return a

def _observe(self, obs):
    out = obs.copy()
    out[4] += self._bias                                # miscalibrated angle sensor
    if self._noise > 0:
        out[:6] += self.rng.normal(0.0, self._noise, 6).astype(np.float32)
    if self._dropout > 0 and self._last_obs is not None and self.rng.random() < self._dropout:
        out[:6] = self._last_obs[:6]                    # stale reading; legs stay live
    self._last_obs = out
    return out
```

In `reset`, after sampling physics, call `self._sample_real(cfg)`; return `self._observe(obs)` and add `info["physics"] = dict(gravity=..., eng=..., wind=..., delay=self._delay, sticky=..., dropout=..., bias=self._bias)`. In `step`:

```python
a = self._executed(action)
ll.MAIN_ENGINE_POWER = ...; ll.SIDE_ENGINE_POWER = ...        # unchanged
obs, r, term, trunc, info = self.env.step(a)                  # the INNER env sees the executed action
info = dict(info); info["requested_action"] = action; info["executed_action"] = a
info["raw_obs"] = obs
return self._observe(obs), r, term, trunc, info
```

Important consequences, to document in code comments:
- `ShapedLander` sits **inside** `Randomizer`, so fuel and `action_switches` are computed from the **executed** action, which is physically correct.
- Rewards still use the **true** observation. Only the policy sees noisy, biased, stale readings.
- Draw order from `self.rng` changes with these features, so results under old settings stay identical only if no new key is active. The regression test (U2.4) covers this: when all new keys are absent, no extra random numbers may be drawn. Guard each draw with its key.

### U4.3 Tests (`tests/test_randomize.py`, additions)

1. **Delay:** `delay=(2,2)`, action sequence `[2, 0, 0, 0, ...]`. `info["executed_action"]` is `0, 0, 2, 0, ...`.
2. **Sticky = 1.0:** after the first executed action, every executed action equals it.
3. **Dropout = 1.0:** after step 1, `obs[:6]` is constant across steps while `obs[6:]` still changes when the legs touch.
4. **Bias:** with noise 0, `obs[4] - info["raw_obs"][4]` is constant within an episode and differs between episodes; indices other than 4 equal the raw values.
5. **Absent keys draw nothing:** with the old `LEVELS[2]`, observations and rewards equal the pre-upgrade snapshot.
6. **Continuous mode:** the no-op for delay is `zeros(2)` and does not fire any engine.

**Done when:** tests pass, a policy trained on `LEVELS[2]` is evaluated on `laggy`, `sticky`, `blind`, `biased`, `real_ish` and the numbers are plotted next to `standard`. Expect a large drop on `laggy`; that gap is the motivation for section U5.

---

## U5. Phase U4: recurrent and frame-stacked policies (the headline experiment)

### U5.1 Why

An MLP policy sees one observation and cannot observe gravity, engine strength or delay. It can only learn an average-case compromise. A policy with memory can infer hidden physics from how the lander responds to its own actions, which is the idea behind adaptation methods such as RMA. The question this experiment answers: **does memory help under randomization, especially for conditions outside the training range?**

### U5.2 Code changes

**`ObsStack` wrapper (`envs.py`).** Implement frame stacking as an `ObservationWrapper` inside the env instead of using SB3's `VecFrameStack`. Then evaluation, rendering and the pygame apps get identical behavior with no special cases.

```python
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
```

Wrapper order becomes (inner to outer): `LunarLander -> ShapedLander -> Randomizer -> ObsStack -> Monitor`. `make_env` gains `n_stack: int = 1` (skip the wrapper when 1). Test: `set_level` and `get_level` still reach every worker through `ObsStack` (test in U1.2).

**`agents.py` (new).** One interface for every policy type:

```python
class Agent:
    def __init__(self, model, recurrent: bool):
        self.model, self.recurrent = model, recurrent
        self.reset()
    def reset(self):
        self._state, self._start = None, np.array([True])
    def act(self, obs, deterministic: bool = True):
        if not self.recurrent:
            a, _ = self.model.predict(obs, deterministic=deterministic); return a
        a, self._state = self.model.predict(obs, state=self._state, episode_start=self._start,
                                            deterministic=deterministic)
        self._start = np.array([False])
        return a
    @property
    def hidden(self):          # actor hidden state h, or None. Verify layout with the U1.2 test.
        return None if self._state is None else self._state[0]

def load_agent(run_dir_or_zip) -> tuple[Agent, dict]:
    """Reads the sibling config.json ('algo', 'n_stack', reward config) and returns (agent, run_config)."""
```

Call `agent.reset()` at the start of **every** episode. Forgetting this leaks hidden state between episodes. Add `rebuild_env_from_run(run_dir, conditions, render_mode)` so Streamlit, `render.py`, `play_vs_ai.py` and `watch_ai.py` all construct the same environment the policy was trained on.

Update every place that calls `model.predict` directly (`evaluate.py`, `render.py`, `play_vs_ai.py`, `watch_ai.py`, Reward Lab) to use `Agent`.

**`train.py`:** new flags `--algo {ppo,recurrent_ppo}`, `--n-stack N`, `--levels {base,real}`. Write `algo`, `n_stack` and `levels` to `config.json`, and `algo` to `status.json`.

**Recurrent hyperparameters (starting values; verify they run and learn):**

```python
from sb3_contrib import RecurrentPPO
model = RecurrentPPO(
    "MlpLstmPolicy", venv,
    n_steps=256, batch_size=256, n_epochs=4,
    gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
    policy_kwargs=dict(lstm_hidden_size=64, n_lstm_layers=1,
                       shared_lstm=False, enable_critic_lstm=True,
                       net_arch=dict(pi=[64], vf=[64])),
    device="cpu", seed=seed, tensorboard_log=run_dir / "tb", verbose=1,
)
```

Notes:
- Recurrent PPO is several times slower per timestep than MLP PPO on CPU. Measure FPS in a 50k smoke test, then set the budget (probably 1.5M to 2M steps for the LSTM runs). If it does not learn the plain level-2 task at all, fix that before any randomization.
- Update `status.json`/dashboard FPS expectations and the base guide's hyperparameter table with the measured values.
- The Policy Map heatmaps (base 12.2) require a feedforward policy. For recurrent policies the tab shows the probe results (U5.4) instead.
- For `--n-stack` policies, heatmaps feed the same observation repeated `n` times (static assumption). State this in the caption.

### U5.3 Experiment matrix

| Run | Policy | Training level | Notes |
|---|---|---|---|
| A | MLP | 2 (fixed physics) | base guide's Policy A |
| B | MLP | 4 | base guide's Policy B |
| C | LSTM | 4 | memory, same physics randomization |
| D | MLP + 4-frame stack | 4 | cheap memory baseline |
| B5 | MLP | 5 (`--levels real`) | randomized, with delay/sticky/dropout/bias |
| C5 | LSTM | 5 (`--levels real`) | memory, with the realism layer |

Same reward preset (`full`) for all. 5 seeds for A, B, C (headline) and 3 for D, B5, C5. If time is short, drop D or B5/C5 first and say so.

Evaluate every run on every condition in `EVAL_CONDITIONS` (now including `laggy`, `sticky`, `blind`, `biased`, `real_ish`), 100 held-out episodes, deterministic and stochastic.

**Outputs:**
1. Grouped bar chart of `on_pad_rate` per condition per run, with per-seed dots (U2.2 rules).
2. **Extrapolation table:** for each run, `gap = on_pad(standard) - on_pad(condition)` for `mars`, `moon`, `heavy`, `weak_engine` and `laggy`. Smaller is more robust. Include `prob_improvement` of C versus B for each condition.
3. Failure-category stacked bars for A, B, C on `laggy` and `moon` (the interesting failures).
4. GIF grid of A, B, C on the same seed under `moon`.

**Hypotheses (not promises):** C and D beat B on `laggy`, `weak_engine` and `real_ish`; `moon` (outside the training range of -12 to -5) is hard for all; C costs more training time than B. If the LSTM does not help, investigate (is it learning at all? is `agent.reset()` called? is the batch size reasonable?) and report it plainly. A null result with a careful check is still a good result.

### U5.4 Hidden-state probe: does the LSTM know the gravity?

`rocket_school/probe.py`, CLI: `python -m rocket_school.probe --run runs/<lstm_run> --controls runs/<mlp_run> --episodes 300`.

1. Create a condition with randomized gravity only: `grav=(-12, -3)`, everything else fixed, wind off.
2. Roll the agent for 300 episodes (different seeds from the held-out pool). `Randomizer` puts the sampled gravity in `info["physics"]`; record it.
3. At timesteps `t in {5, 15, 30, 60, 100}` (skip episodes that ended earlier), record:
   - the LSTM actor hidden state `h` (flattened);
   - **control features:** the raw current observation (8 numbers); the last-`k` observations concatenated (`k = 4`); and for the MLP run, the activations of the last hidden layer of its policy network.
4. For each feature set and each `t`, fit `RidgeCV` with 5-fold cross-validated predictions of gravity and report out-of-fold R². Add a **shuffled-label control** (R² should be near 0).
5. Plot R² versus `t`, one line per feature set.

Expected reading: raw observation alone cannot reveal gravity at small `t` (it needs the history), the stacked observations can, and if the LSTM state encodes it, its R² rises with `t`. Describe the result as "linearly decodable information about gravity", not as proof the policy "understands physics".

**Done when:** all six runs trained (or the dropped ones are documented), the grouped bar chart, extrapolation table and probe plot exist in `results/recurrent/`, and the base guide's Policy A/B experiment (10.2) is updated to refer to this matrix.

---

## U6. Phase U5: reward sensitivity sweep

### U6.1 What it answers

The ablation removes a term entirely. The sweep asks the more useful design question: **how carefully must each weight be tuned?** A wide plateau means the term is forgiving; a narrow peak means it needs care.

### U6.2 `rocket_school/sweep.py`

```
python -m rocket_school.sweep --terms w_distance w_velocity w_tilt time_penalty fuel_main landing_bonus crash_penalty \
  --seeds 100 101 --timesteps 500000 --out results/sweep
```

Grid (default `full` value marked):

| Term | Values |
|---|---|
| `w_distance` | 0, 0.25, **1**, 2, 3 |
| `w_velocity` | 0, 0.25, **1**, 2, 3 |
| `w_tilt` | 0, 0.25, **1**, 2, 3 |
| `time_penalty` | 0, 0.03, **0.1**, 0.3, 1.0 |
| `fuel_main` | 0, 0.1, **0.3**, 1.0, 3.0 |
| `landing_bonus` | 0, 50, **100**, 200, 300 |
| `crash_penalty` | 0, 50, **100**, 200, 300 |

Rules:
- One term varies at a time, all others at the `full` defaults. The default point is shared across terms: train it once per seed and reuse it. That leaves 7 terms × 4 non-default values × 2 seeds = **56 runs**, roughly 4 to 5 hours at 500k steps. Offer `--quick` (1 seed, 300k steps) for a first look.
- Use the **search** training seeds (100, 101) and **search** evaluation seeds (U2.1) so the sweep never touches the held-out pool.
- Resumable: skip runs whose `final_eval.json` exists.
- Output `results/sweep/summary.csv` with columns `term,value,seed,on_pad_rate,landed_rate,crash_rate,timeout_rate,mean_fuel,mean_steps,mean_touchdown_speed`.

### U6.3 Plots (`analyze.py sweep`)

1. **Small multiples:** one panel per term. x = weight value (log-like spacing, mark the default with a vertical line); y = `on_pad_rate` (line, per-seed dots); secondary axis = `mean_fuel` (dashed).
2. **Sensitivity table:** for each term, the *plateau width* = the range of tested values whose mean `on_pad_rate` is within 5 percentage points of the best, and the *cliff* = the first value on each side where it falls more than 20 points below the best.
3. **Takeaways box** for the README: "The agent is forgiving about X, brittle about Y."

Caveat for the write-up: 2 seeds and a coarse grid show *shape*, not exact optima. Say so.

**Done when:** `summary.csv`, the small-multiples figure and the sensitivity table exist.

---

## U7. Phase U6: automated reward design (LLM loop vs Optuna vs random vs human)

### U7.1 Question

Can a language model, shown only evaluation feedback, design a reward as good as a human-tuned one, and how does it compare with a standard black-box optimizer given the same training budget? Related published work (for example NVIDIA's "Eureka") uses LLM-written reward code; this project uses a smaller, safer version that proposes **validated reward configs** and judges them with the project's own metrics. Describe it as "Eureka-style", not as a reproduction.

### U7.2 Search space and validation (`reward_search/space.py`)

```python
SEARCH_SPACE = {                       # (low, high); shaping_scale is fixed at 100
    "w_distance": (0.0, 3.0), "w_velocity": (0.0, 3.0), "w_tilt": (0.0, 3.0), "w_legs": (0.0, 30.0),
    "fuel_main": (0.0, 3.0), "fuel_side": (0.0, 0.3), "time_penalty": (0.0, 1.0),
    "landing_bonus": (0.0, 300.0), "crash_penalty": (0.0, 300.0), "w_proximity": (0.0, 2.0),
    "off_pad_bonus_frac": (0.0, 1.0),
}
CATEGORICAL = {"gate_mode": ("off", "step", "ramp")}

def validate_candidate(d: dict, name: str) -> RewardConfig:
    """Reject unknown keys, coerce types, clip to bounds, return a frozen RewardConfig."""
```

`w_proximity` is deliberately allowed. It is the hackable term, and the metric-based selection should punish it if a method tries it. Log whether any method proposes it.

Single scoring rule used by **every** method and every iteration:

```
score = on_pad_rate - 0.001 * mean_fuel        (computed on the search evaluation pool, mean over search training seeds)
```

### U7.3 Budget and calibration

- **Trial** = train one config on the 2 search training seeds for `search_timesteps = 400_000`, evaluate 100 search-pool episodes each, average. About 7 minutes per trial on a laptop (measure it).
- **Per method**: 20 trials (LLM: 5 rounds × 4 candidates). Total for LLM + Optuna + random ≈ 60 trials ≈ 7 hours. Run overnight.
- **Calibration first:** train `full` at the search budget. If its `on_pad_rate` is below about 0.5, raise `search_timesteps` or the signal will be pure noise and every candidate will score near zero.
- The human baseline is the `full` preset (and optionally your best ablation-informed variant), scored with the same procedure.

### U7.4 The LLM loop (`reward_search/llm_loop.py`)

```
export ANTHROPIC_API_KEY=...
python -m rocket_school.reward_search.llm_loop --rounds 5 --per-round 4 --model <model-id> --out results/reward_search/llm
```

Use the model id from the Anthropic documentation for the model you choose (the current Sonnet-class id is fine); make it a CLI argument and do not hard-code it. Call (verify against the installed SDK):

```python
import anthropic
client = anthropic.Anthropic()                      # reads ANTHROPIC_API_KEY
resp = client.messages.create(model=args.model, max_tokens=2000, system=SYSTEM,
                              messages=[{"role": "user", "content": build_prompt(history)}])
text = "".join(b.text for b in resp.content if b.type == "text")
```

**System prompt (outline):** you are tuning the reward of a PPO agent landing a rocket in a Box2D lander; describe the observation, the four discrete actions, each reward term and its meaning, the allowed parameter ranges, the success metric `on_pad_rate` and the scoring rule; the agent is judged only by metrics, not by its training reward; reward hacking is possible (hovering, crashing early) and will show up as poor metrics.

**Per-round user prompt:** a table of all trials so far with columns `id, changed parameters vs default, score, on_pad, landed, crash, timeout, mean_fuel, mean_steps, top failure category, mean per-term reward totals`, then: *"Propose 4 new configs as JSON: `{\"candidates\": [{\"hypothesis\": \"...\", \"config\": {...}}]}`. Explore as well as exploit. At least one candidate must change 3 or more parameters. Do not repeat a config already tried. Use only the allowed keys and ranges."*

Pipeline per round:
1. Call the model; **cache the raw response** to `llm_cache/round_<k>.json`. When a cached file exists, never call the API again.
2. Parse JSON (strip code fences), validate every candidate with `validate_candidate`, drop invalid or duplicate ones and log why.
3. Train and evaluate valid candidates, append to `trials.jsonl`.
4. After the round, log whether each hypothesis matched the outcome (a human labels this later, or use a simple rule such as "predicted improvement vs actual score change").

The model never sees the held-out seeds, the seed values, or the final-comparison results.

### U7.5 The baselines

- **Optuna TPE** (`reward_search/optuna_search.py`): `optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))`, same bounds via `trial.suggest_float`, `gate_mode` via `suggest_categorical`, same trial budget (20) and the same scoring function.
- **Random search**: sample uniformly from the same space, 20 trials, same scoring. This is the sanity floor.
- **Human**: the `full` preset, scored once with the same procedure.

All methods write the same `trials.jsonl` schema (U10.3).

### U7.6 Code-writing mode (optional stretch, read the warning)

Letting the model write a Python reward function is more expressive and much riskier. Only attempt it after the config mode works, and only with all of the following:
- parse with `ast`, whitelist node types (arithmetic, comparisons, `if` expressions, calls to `math.sqrt`, `math.hypot`, `abs`, `min`, `max`), reject imports, attribute access other than `math.<name>`, loops, comprehensions, and names other than the documented inputs;
- run evaluation in a subprocess with a timeout and no network;
- enforce a finite-reward check (`NaN` or `inf` rejects the candidate) and a per-step magnitude cap;
- never run it in the Streamlit process.

If you cannot make those guarantees, skip this mode.

### U7.7 Final comparison (honest protocol)

1. Pick each method's best config **by search score only**.
2. Retrain each winner (and `full`) on **fresh training seeds 0 to 4** for 1M steps.
3. Evaluate on the **held-out** pool (10000 to 10099), all standard conditions, deterministic and stochastic.
4. Report `on_pad_rate` with per-seed dots and `prob_improvement` versus `full`.

The gap between a winner's search score and its held-out score is the **winner's curse** and is worth showing explicitly.

### U7.8 Outputs

1. **Search curve:** best-so-far score versus number of trained runs, one line per method (LLM, Optuna, random), with `full` as a horizontal line.
2. **Final table:** held-out `on_pad_rate`, fuel, steps for each method's winner versus `full`.
3. **What the LLM proposed:** a table of its hypotheses, which ones helped, which were wrong, and whether it ever proposed hacks (`w_proximity > 0`, zero time penalty).
4. Winner configs saved as new presets (`llm_best`, `optuna_best`) so the Streamlit app can load them.

Honest limits to state: one search run per method is an anecdote; the LLM's randomness means a different run could differ; repeating the whole search with 3 different LLM seeds is the proper test if you have the compute.

**Done when:** all three searches finished (or the reduced budget is stated), the final held-out comparison is done, and the four outputs exist.

---

## U8. Phase U7: safety shield, chaos-mode integration and Reward Golf

### U8.1 Safety shield (`shield.py`)

**Idea.** Wrap any agent with a monitor that takes over only when the descent is unsafe. It demonstrates a standard robotics pattern: a learned policy plus a simple verified fallback.

**Calibrate without guessing units.** The observation's units are normalized and easy to get wrong, so derive the safe envelope from data:
1. Roll out a good policy (`full`) for 200 episodes on `standard`. Keep successful landings only.
2. For observations with `y < 0.8`, collect `(y, -vy)` pairs. Fit a line `v_safe(y) = a*y + b` through the 95th percentile of `-vy` per height bin (quantile regression or binned quantiles).
3. Save `a`, `b` to `shield.json` with the policy name.

**Triggers:** descending faster than `v_safe(y) * margin` (default margin 1.1) **or** `abs(angle) > 0.6`.

**Two variants:**
- `brake`: when triggered, override the action with the main engine (action 2) unless the angle trigger is active.
- `handover`: when triggered, call `heuristic(env.unwrapped, obs)` for `hold = 15` steps (latched), then return control to the agent.

```python
class ShieldedAgent:
    def __init__(self, agent, mode="brake", a=..., b=..., margin=1.1, hold=15): ...
    def reset(self): self.agent.reset(); self._hold = 0; self.interventions = 0
    def act(self, obs, env, deterministic=True): ...
```

Note: with `--n-stack > 1` the current observation is the **last 8 numbers**, `obs[-8:]`.

**Evaluate paired:** run every seed with and without the shield under `standard`, `windy`, `weak_engine`, `laggy` and `real_ish`. Report:
- `on_pad_rate` and `crash_rate` with and without the shield;
- **saved:** episodes that crashed unshielded but landed shielded; **induced:** episodes that landed unshielded but failed shielded;
- interventions per episode.

A shield that induces as many failures as it saves is a negative result; report it.

Tests: the shield never changes actions when the trigger is off (identical trajectories to the bare agent on 10 seeds); the `handover` mode alone achieves the same `on_pad_rate >= 0.5` as the heuristic test in the base guide.

### U8.2 Chaos mode updates (`watch_ai.py`)

- New hotkey **S**: toggle the shield (cycle `off` → `brake` → `handover`).
- HUD shows shield mode, interventions this episode, and a counter of "disruptions survived with / without shield".
- Optional hotkey **L**: add 2 frames of action delay for the current episode (uses the U4 buffer logic).

### U8.3 Reward Golf (Streamlit tab 7)

A game on top of the Reward Lab: *"Design a reward that reaches 90% on-pad in the fewest training steps."*

**Rules shown in the UI:**
- Sliders are bounded by `SEARCH_SPACE`; `shaping_scale` is fixed; optional `gate_mode` selector.
- Fixed budget: 300k steps maximum, 8 environments, training seed 0.
- Scoring uses the **golf evaluation pool** (30000 to 30049), never the held-out pool.
- **Strokes** = first timestep at which the rolling-100 `on_pad_rate` in `metrics.csv` reaches 0.9, rounded up to the next 25k. If it never does, "DNF", ranked below all finishers by final `on_pad_rate`.
- Tie-break: lower `mean_fuel`.
- A top-10 entry must pass **verification**: automatically re-run with training seed 1 (button "Verify"); the leaderboard shows both results and flags entries where they disagree.

**Implementation:**
- Training runs in a subprocess as always. Only one job at a time; extra requests queue (write `golf/queue.json`; the app polls).
- `results/golf_leaderboard.csv`: `name,config_hash,config_json,strokes_seed0,final_on_pad_seed0,mean_fuel_seed0,strokes_seed1,verified,date`.
- Dedupe by `config_hash` (hash of the validated config).
- **Shareable challenge links:** encode the validated config as base64 JSON in `st.query_params["cfg"]`; opening the link pre-fills the sliders. Show a "Copy challenge link" button.
- Seed `golf_leaderboard.csv` with `full`, `llm_best`, `optuna_best` and the best sweep point, so the board has par values.

**Public demo caveat:** training inside a free hosted Space is slow and abusable. In the hosted read-only version, show the leaderboard, the par entries and "load this config into the Reward Lab with a pretrained checkpoint". Keep live Golf for local or a private deployment.

**Done when:** shield evaluation table exists, chaos mode toggles the shield, and the Golf tab runs a job end to end locally and writes a leaderboard row.

---

## U9. Phase U8: documentation, demo and README updates

### U9.1 README additions (insert into base guide section 18)

After "Results", add:
- **Robustness under realism:** extrapolation table and grouped bar chart (U5.3), probe plot (U5.4).
- **Reward design: human vs LLM vs Optuna vs random** with the search curve and the final held-out table (U7.8).
- **How sensitive is the reward?** small multiples and the plateau-width table (U6.3).
- **Failure gallery** auto-generated from `results/failures/` (U3.4).
- **Shield results:** saved versus induced failures (U8.1).
- **Reward Golf:** challenge link and the leaderboard top 5.

Under "What I learned and limitations", add: single-search anecdotes, 2 to 5 seeds, coarse sweep grid, one environment, results are statistical, the LLM loop depends on a proprietary model so cached responses are included for reproducibility.

### U9.2 Demo video additions (still 60 to 90 seconds)

Keep the base script and add two beats: (1) a split screen of MLP versus LSTM under `laggy`; (2) "an LLM designed this reward" with the search curve, then a Reward Golf challenge link on screen. Cut anything else to stay inside the time.

### U9.3 Reproduce-every-figure commands

List a command for each new figure in the README, for example:

```
python -m rocket_school.sweep ...                 # sensitivity
python -m rocket_school.reward_search.llm_loop ...  # uses cache if present
python -m rocket_school.probe ...                 # gravity decodability
python -m rocket_school.analyze mine ...          # failure GIFs
```

---

## U10. Schema updates

### U10.1 `metrics.csv` (training)

Append columns: `action_switches`. Everything else as in base 15.1.

### U10.2 `runs/<id>/episodes.csv` (evaluation, one row per evaluated episode)

```
run_id,condition,deterministic,episode_seed,landed,crashed,on_pad,timed_out,out_of_bounds,steps,
fuel_used,final_x,final_angle,touchdown_speed,action_switches,action_switch_rate,builtin_score,category
```

### U10.3 `results/reward_search/<method>/trials.jsonl` (one JSON object per line)

```json
{ "trial": 7, "method": "llm", "round": 2, "hypothesis": "raise velocity weight to cut touchdown speed",
  "config": {"name": "llm_2_3", "w_velocity": 2.0, "...": "..."},
  "search_timesteps": 400000, "train_seeds": [100, 101],
  "score": 0.78, "on_pad_rate": 0.81, "mean_fuel": 24.1, "landed_rate": 0.9, "crash_rate": 0.08,
  "timeout_rate": 0.02, "top_failure": "landed off pad", "term_totals": {"distance": -12.1, "...": 0.0},
  "wall_s": 412, "valid": true }
```

### U10.4 `config.json` (per run), new keys

`algo` (`ppo` or `recurrent_ppo`), `n_stack`, `levels` (`base` or `real`), `train_seed_pool`.

### U10.5 `final_eval.json`, new keys

Conditions gain `laggy`, `sticky`, `blind`, `biased`, `real_ish`. With `--both-modes`, each condition also has a `"<condition>__stoch"` entry.

---

## U11. Hyperparameter additions

| Parameter | Value | Note |
|---|---|---|
| RecurrentPPO policy | `MlpLstmPolicy`, LSTM 64 × 1 layer, pi/vf heads `[64]` | actor and critic both recurrent |
| RecurrentPPO `n_steps` / `batch_size` | 256 / 256 | starting values; verify, then record the tuned numbers |
| RecurrentPPO timesteps | 1.5M to 2M | measure FPS first |
| `n_stack` for the stacking baseline | 4 | oldest first, zero padded |
| Search trial | 400k steps × 2 seeds | calibrate with `full` first |
| Search budget per method | 20 trials | LLM: 5 rounds × 4 |
| Sweep | 500k steps × 2 seeds (`--quick`: 300k × 1) | |
| Golf | 300k steps max, 8 envs, seed 0 | verification on seed 1 |

---

## U12. Troubleshooting additions

**LSTM policy does not learn:** first check the plain level-2 task. Verify that `agent.reset()` runs at the start of every episode, that `episode_start` is `True` on the first step, and that the batch size and `n_steps` suit sequence training. Reduce randomization until it learns, then add it back.

**LSTM evaluation gives different results than training suggests:** the hidden state leaked between episodes (missing reset) or you evaluated with an MLP code path. Use `Agent` everywhere.

**`set_level` does nothing after adding `ObsStack`:** run the wrapper-attribute test. Only `Randomizer` may define `set_level`/`get_level`; `ObsStack` must not.

**Delay makes everything fail:** expected for a policy that never saw delay. It is the point of the `laggy` condition. Check that the realism keys are active only when intended (print `info["physics"]`).

**Old results changed after the upgrade:** the regression snapshot (U2.4) should have caught it. Usually a random draw happens even though a new key is absent. Guard every draw with its key.

**LLM returns invalid JSON or out-of-range values:** that is normal. The validator clips or drops; keep a count of invalid proposals as a result. Never relax the validator to accept them.

**All search trials score about zero:** the search budget is too small for the policy to learn. Re-run the calibration (U7.3).

**Winner looks great in search, mediocre on held-out seeds:** winner's curse. Report both numbers.

**Probe R² is high for every feature set:** check that gravity is not leaking through the observation at step `t` (for example, a very late `t` where the lander has fallen far); use earlier timesteps and the shuffled-label control.

**Shield induces many failures:** the safe envelope was fit on a different condition than the one evaluated, or the margin is too tight. Refit on the evaluation condition, or loosen the margin, and report that sensitivity.

**Golf results differ between seed 0 and seed 1:** expected. That is why the board shows both and flags disagreements.

---

## U13. Build order and time estimate

| Phase | Work | Rough time |
|---|---|---|
| U0 | New dependencies and assumption tests | 1 to 2 hours |
| U1 | Seed pools, `stats.py`, regression snapshot, `episodes.csv` | 0.5 day |
| U2 | Gated bonus, new metrics, failure classes, failure-GIF mining | 0.5 day |
| U3 | Realism layer and its tests | 0.5 to 1 day |
| U4 | `ObsStack`, `Agent`, recurrent training, 6-run matrix, probe | 2 days, mostly waiting |
| U5 | Sensitivity sweep | 1 day, mostly waiting |
| U6 | Reward search (LLM, Optuna, random, final comparison) | 2 days, mostly waiting |
| U7 | Shield, chaos-mode update, Reward Golf | 1 day |
| U8 | README, video, reproduce commands | 0.5 day |

About 8 to 9 working days on top of the base plan, much of it unattended compute.

**If time is short, do these in this order and stop wherever you run out:**
1. U1 and U2 (cheap, improves every later chart).
2. U3 and U4 (the headline robustness result).
3. U6 (the most original result).
4. U5, then U7.

---

## U14. Definition of done (upgrade)

- [ ] `pytest -q` passes, including the regression snapshot and all new tests.
- [ ] `stats.py` used for every new plot; per-seed dots and seed counts shown everywhere.
- [ ] Gated-bonus presets trained and added to the ablation table.
- [ ] Failure-GIF mining produced `results/failures/` with `index.md`.
- [ ] Realism conditions evaluated for at least one MLP policy.
- [ ] Recurrent matrix finished (or reduced matrix documented): grouped bar chart, extrapolation table, probe plot.
- [ ] Sensitivity sweep: small multiples and plateau-width table.
- [ ] Reward search: three methods plus `full`, held-out final comparison, search curve, LLM hypothesis table, cached LLM responses committed.
- [ ] Shield evaluation with saved-versus-induced counts; chaos mode toggles the shield.
- [ ] Reward Golf runs locally end to end; leaderboard seeded with par entries; shareable link works.
- [ ] README and demo script updated; every new figure has a reproduce command.
- [ ] Limitations section states what the results can and cannot support.
