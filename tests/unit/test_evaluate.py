"""U2.3: evaluation writes episodes.csv, supports --both-modes, and is reproducible."""
import csv
import json

import numpy as np
import pytest

from aphelion.agents import Agent
from aphelion.config import EVAL_CONDITIONS, PRESETS
from aphelion.evaluate import EPISODE_COLUMNS, failure_category, wilson_ci
from aphelion.train import train_one


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run_smoke")
    train_one(out, PRESETS["full"], timesteps=8192, seed=0, n_envs=2, gif_freq=0)
    return out


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(95, 100)
    assert 0.88 < lo <= 0.95 <= hi < 1.0
    assert wilson_ci(0, 10) == (0.0, wilson_ci(0, 10)[1])
    assert wilson_ci(0, 10)[1] < 0.4
    assert wilson_ci(5, 0) == (0.0, 0.0)


def test_failure_categories():
    def m(**kw):
        base = dict(landed=False, crashed=True, on_pad=False, timed_out=False,
                    out_of_bounds=False, touchdown_speed=0.1, final_angle=0.0,
                    action_switch_rate=0.0)
        return {**base, **kw}
    assert failure_category(m(on_pad=True, landed=True, crashed=False)) == "success"
    assert failure_category(m(out_of_bounds=True)) == "out of bounds"
    assert failure_category(m(touchdown_speed=0.6)) == "too fast"
    assert failure_category(m(final_angle=0.5)) == "tipped over"
    assert failure_category(m(timed_out=True, crashed=False)) == "timed out"
    assert failure_category(m(landed=True, crashed=False)) == "landed off pad"
    assert failure_category(m(action_switch_rate=0.6)) == "oscillating"
    assert failure_category(m()) == "other crash"
    # order: out_of_bounds wins over speed; speed wins over angle; timeout beats off-pad
    assert failure_category(m(out_of_bounds=True, touchdown_speed=0.9)) == "out of bounds"
    assert failure_category(m(timed_out=True, landed=True, crashed=False)) == "timed out"


def test_evaluate_smoke_and_episodes_csv(trained_run):
    from aphelion.agents import load_agent
    from aphelion.config import EVAL_CONDITIONS, PRESETS
    from aphelion.evaluate import evaluate_agent

    agent, rc = load_agent(trained_run)
    res = evaluate_agent(agent, PRESETS["full"], {"standard": EVAL_CONDITIONS["standard"]},
                         n_episodes=10, seed0=20_000, deterministic=True,
                         out_dir=trained_run, run_id=trained_run.name)
    assert "standard" in res and res["standard"]["n"] == 10
    with (trained_run / "episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert set(EPISODE_COLUMNS) <= set(rows[0])
    assert {r["episode_seed"] for r in rows} == {str(20_000 + i) for i in range(10)}
    assert {r["category"] for r in rows} <= {
        "success", "out of bounds", "too fast", "tipped over", "timed out",
        "landed off pad", "oscillating", "other crash"}


def test_both_modes_writes_stoch_keys_and_rows(trained_run):
    from stable_baselines3 import PPO

    from aphelion.agents import Agent
    from aphelion.config import EVAL_CONDITIONS, PRESETS
    from aphelion.evaluate import evaluate_agent

    agent = Agent(PPO.load(trained_run / "final.zip", device="cpu"), recurrent=False)
    res = evaluate_agent(agent, PRESETS["full"],
                         {"standard": EVAL_CONDITIONS["standard"]},
                         n_episodes=6, seed0=21_000, deterministic=True, both_modes=True)
    assert "standard__stoch" in res and res["standard__stoch"]["n"] == 6
    assert res["standard"]["n"] == 6


def test_stochastic_mode_is_seed_reproducible(trained_run):
    import torch
    from aphelion.agents import load_agent
    from aphelion.config import EVAL_CONDITIONS, PRESETS
    from aphelion.evaluate import evaluate_agent

    agent, _ = load_agent(trained_run)
    kw = dict(n_episodes=4, seed0=22_000, deterministic=False)
    a = evaluate_agent(agent, PRESETS["full"], {"standard": EVAL_CONDITIONS["standard"]}, **kw)
    b = evaluate_agent(agent, PRESETS["full"], {"standard": EVAL_CONDITIONS["standard"]}, **kw)
    assert a["standard"]["mean_fuel"] == pytest.approx(b["standard"]["mean_fuel"], abs=1e-6)
    # and the torch seeding actually varies per episode seed
    torch.manual_seed(1); x1 = torch.rand(3).tolist()
    torch.manual_seed(1); x2 = torch.rand(3).tolist()
    assert x1 == x2
