"""Phase 2: reward semantics. Change these tests whenever reward semantics change."""
import math

import gymnasium as gym
import numpy as np
import pytest

from aphelion.config import PRESETS, RewardConfig, replace
from aphelion.envs import build_env
from aphelion.rewards import FUEL_MAIN, FUEL_SIDE, PAD_HALF_WIDTH, TERMS

SHAPING_ONLY = replace(PRESETS["full"], fuel_main=0.0, fuel_side=0.0, time_penalty=0.0,
                       landing_bonus=0.0, crash_penalty=0.0)


def phi_total(cfg, obs):
    x, y, vx, vy, ang, _, l1, l2 = (float(v) for v in obs[:8])
    s = cfg.shaping_scale
    return (-s * cfg.w_distance * math.hypot(x, y) - s * cfg.w_velocity * math.hypot(vx, vy)
            - s * cfg.w_tilt * abs(ang) + cfg.w_legs * (l1 + l2))


def rollout(env, seed, n=1000, policy=None):
    obs, _ = env.reset(seed=seed)
    total, first = 0.0, obs
    for _ in range(n):
        a = env.action_space.sample() if policy is None else policy(obs)
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            break
    return total, first, obs, info, (term, trunc)

def test_telescoping():
    env = build_env(SHAPING_ONLY, level=2)
    env.action_space.seed(0)
    for seed in range(5):
        total, first, last, *_ = rollout(env, seed)
        assert abs(total - (phi_total(SHAPING_ONLY, last) - phi_total(SHAPING_ONLY, first))) < 1e-3
    env.close()


def test_sum_and_term_keys():
    env = build_env(PRESETS["full"], level=2)
    env.action_space.seed(1)
    obs, _ = env.reset(seed=0)
    for _ in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert set(info["terms"]) == set(TERMS)
        assert abs(r - sum(info["terms"].values())) < 1e-9
        if term or trunc:
            assert "episode_metrics" in info and "episode_terms" in info
            break
    env.close()


@pytest.mark.parametrize("seed", [0, 1, 2])
def raw_reference():
    """A default env built exactly like build_env builds it (wind flag on, power 0), with no wrappers."""
    return gym.make("LunarLander-v3", enable_wind=True, wind_power=0.0, turbulence_power=0.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_passthrough_equals_unwrapped(seed):
    """With LEVELS[2] (wind 0, eng 1, gravity -10) the wrapper stack is transparent.

    The reference env needs the wind flag too: see test_wind_flag_changes_dynamics_even_at_zero_power.
    """
    env = build_env(PRESETS["builtin"], level=2)
    env.action_space.seed(seed)
    raw = raw_reference()
    raw.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    robs, _ = raw.reset(seed=seed)
    assert np.allclose(obs, robs)
    for _ in range(300):
        a = int(env.action_space.sample())
        raw.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        robs, rr, rterm, rtrunc, _ = raw.step(a)
        assert abs(r - rr) < 1e-9
        assert np.allclose(obs, robs)
        assert (term, trunc) == (rterm, rtrunc)
        if term or trunc:
            break
    env.close(); raw.close()


def test_terminal_flags():
    env = build_env(PRESETS["full"], level=2)
    env.action_space.seed(2)
    for seed in range(50):
        *_, info, (term, trunc) = rollout(env, seed)
        m = info["episode_metrics"]
        assert (m["landed"] + m["crashed"]) == (1 if term else 0)
        assert m["timed_out"] == (trunc and not term)
        assert m["on_pad"] == bool(m["landed"] and abs(m["final_x"]) <= PAD_HALF_WIDTH)
    env.close()


def test_heuristic_lands_on_pad():
    from gymnasium.envs.box2d.lunar_lander import heuristic
    env = build_env(PRESETS["full"], level=2)
    on_pad = 0
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        for _ in range(1000):
            obs, r, term, trunc, info = env.step(heuristic(env, obs))
            if term or trunc:
                break
        on_pad += int(info["episode_metrics"]["on_pad"])
    env.close()
    assert on_pad / 20 >= 0.5, f"heuristic on_pad_rate = {on_pad / 20}"


def test_fuel_costs():
    env = build_env(PRESETS["full"], level=2)
    env.reset(seed=0)
    for a, cost in [(2, PRESETS["full"].fuel_main), (1, PRESETS["full"].fuel_side),
                    (3, PRESETS["full"].fuel_side), (0, 0.0)]:
        *_, info = env.step(a)
        assert info["terms"]["fuel"] == -cost
        assert info["terms"]["time"] == -PRESETS["full"].time_penalty
    assert FUEL_MAIN == 0.30 and FUEL_SIDE == 0.03
    env.close()


def test_zero_weight_kills_term():
    env = build_env(replace(PRESETS["full"], w_tilt=0.0, w_proximity=0.0), level=2)
    env.action_space.seed(1)
    env.reset(seed=0)
    for _ in range(60):
        *_, info = env.step(env.action_space.sample())
        assert info["terms"]["tilt"] == 0.0 and info["terms"]["proximity"] == 0.0
    env.close()


def test_proximity_term():
    cfg = replace(PRESETS["full"], w_proximity=1.0)
    env = build_env(cfg, level=2)
    obs, _ = env.reset(seed=0)
    *_, info = env.step(0)
    assert abs(info["terms"]["proximity"] - max(0.0, 1.0 - math.hypot(obs[0], obs[1]))) < 1e-9
    env.close()


def test_builtin_score_accumulates():
    """The heuristic flies the env; builtin_score must equal the same env's own reward sum."""
    from gymnasium.envs.box2d.lunar_lander import heuristic
    env = build_env(PRESETS["full"], level=2)
    raw = raw_reference()
    obs, _ = env.reset(seed=0)
    raw.reset(seed=0)
    acc = 0.0
    for _ in range(1000):
        a = heuristic(env, obs)
        obs, _, term, trunc, info = env.step(a)
        _, r, *_ = raw.step(a)
        acc += r
        if term or trunc:
            break
    assert abs(info["episode_metrics"]["builtin_score"] - acc) < 1e-6
    env.close(); raw.close()


def test_reward_config_is_frozen():
    with pytest.raises(Exception):
        RewardConfig().time_penalty = 0.0
