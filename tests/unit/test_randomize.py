"""Phase 3: Randomizer transparency, determinism and VecEnv access."""
import numpy as np
import pytest
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

import gymnasium.envs.box2d.lunar_lander as ll

from aphelion.config import EVAL_CONDITIONS, LEVELS, PRESETS, fixed
from aphelion.envs import build_env, make_env
from aphelion.randomize import PRISTINE


def build(fixed_cond=None, **kw):
    env = build_env(PRESETS["full"], fixed=fixed_cond, **kw)
    env.reset(seed=0)
    return env


def spy_inner_step(env):
    """Record the engine constants the inner env sees each time it is stepped."""
    inner, seen = env.unwrapped, []
    orig = inner.step

    def spy(action):
        seen.append((ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER, ll.INITIAL_RANDOM))
        return orig(action)

    inner.step = spy
    return seen


def assert_pristine():
    assert ll.MAIN_ENGINE_POWER == PRISTINE["main"]
    assert ll.SIDE_ENGINE_POWER == PRISTINE["side"]
    assert ll.INITIAL_RANDOM == PRISTINE["init"]


def test_set_level_reaches_every_worker():
    venv = make_vec_env(make_env(PRESETS["full"]), n_envs=2, seed=0, vec_env_cls=SubprocVecEnv)
    try:
        venv.env_method("set_level", 3)
        assert venv.env_method("get_level") == [3, 3]
        venv.env_method("set_level", 99)
        assert venv.env_method("get_level") == [4, 4], "level must clip to the last level"
        assert venv.reset().shape == (2, 8)
    finally:
        venv.close()


def test_workers_get_distinct_seeds_and_roll_out():
    venv = make_vec_env(make_env(PRESETS["full"], level=4), n_envs=4, seed=5, vec_env_cls=SubprocVecEnv)
    try:
        obs = venv.reset()
        for _ in range(5):
            obs, rew, done, infos = venv.step([venv.action_space.sample() for _ in range(4)])
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(rew))
        assert len({round(float(o[2]), 5) for o in obs}) == 4, "workers must not share a trajectory"
    finally:
        venv.close()


@pytest.mark.parametrize("name", list(EVAL_CONDITIONS))
def test_conditions_apply(name):
    cond = EVAL_CONDITIONS[name]
    env = build(cond)
    p = env.reset(seed=0)[1]["physics"]
    assert env.unwrapped.world.gravity == (0.0, p["gravity"])
    lo, hi = sorted(cond["grav"])
    assert lo - 1e-9 <= p["gravity"] <= hi + 1e-9
    assert env.unwrapped.wind_power == cond["wind"] and env.unwrapped.turbulence_power == cond["turb"]
    assert p["eng"] == pytest.approx(cond["eng"][0])
    assert env.get_wrapper_attr("get_level")() == 0
    env.close()


def test_level_ranges_are_sampled():
    env = build_env(PRESETS["full"], level=4)
    physics = [env.reset(seed=s)[1]["physics"] for s in range(30)]
    gravs = {round(p["gravity"], 3) for p in physics}
    engs = {round(p["eng"], 3) for p in physics}
    assert min(gravs) < -11.5 and max(gravs) > -5.5 and len(gravs) > 20
    assert min(engs) < 0.90 and max(engs) > 1.10
    env.close()


def trajectory(seed):
    env = build_env(PRESETS["full"], level=4)
    obs, info = env.reset(seed=seed)
    out = [np.append(obs, [0.0, info["physics"]["gravity"]])]
    for _ in range(40):
        obs, r, *_ = env.step(2)
        out.append(np.append(obs, [r, 0.0]))
    env.close()
    return np.array(out)


def test_fixed_seed_is_reproducible():
    assert np.array_equal(trajectory(11), trajectory(11))


def test_fixed_seed_differs_across_seeds():
    env = build_env(PRESETS["full"], level=4)
    a, _ = env.reset(seed=11)
    b, _ = env.reset(seed=12)
    env.close()
    assert not np.allclose(a, b)


def test_noise_leaves_legs_untouched():
    noisy = build(fixed(-10.0, noise=0.05))
    clean = build(fixed(-10.0))
    a, _ = noisy.reset(seed=4)
    b, _ = clean.reset(seed=4)
    assert 0.01 < float(np.abs(a[:6] - b[:6]).max()) < 0.5
    assert np.array_equal(a[6:], b[6:])
    noisy.close(); clean.close()


def test_engine_multiplier_changes_thrust():
    def burn(eng):
        env = build(fixed(-10.0, eng=eng))
        env.reset(seed=3)
        for _ in range(4):                       # short: the lander must stay in bounds
            obs, *_ = env.step(2)
        env.close()
        return float(obs[3])
    assert burn(0.8) < burn(1.0) < burn(1.2)


def test_init_kick_scales():
    def drift(init):
        env = build(fixed(-10.0, init=init))
        env.reset(seed=2)
        for _ in range(5):
            obs, *_ = env.step(0)
        env.close()
        return abs(float(obs[0]))
    assert drift(0.0) * 5 < drift(1.0)


def test_constants_are_pristine_outside_step_and_patched_inside():
    env = build_env(PRESETS["full"], fixed=fixed(-10.0, eng=1.15))
    seen = spy_inner_step(env)
    env.reset(seed=0)
    assert_pristine()
    env.step(2)
    assert seen[-1][:2] == (pytest.approx(13.0 * 1.15), pytest.approx(0.6 * 1.15))
    assert_pristine()
    env.close()


def test_leaked_constant_does_not_become_the_new_default():
    """Regression: the pristine constants must be read at import, not in __init__.

    Before the fix an env constructed while another env had left its multiplier patched in place
    recorded that patched value as its base, and engine multipliers compounded.
    """
    a = build(fixed(-10.0, eng=1.2))
    orig = a.unwrapped.step

    def leak(action):                            # simulates an env that never restores the constant
        ll.MAIN_ENGINE_POWER, ll.SIDE_ENGINE_POWER = 99.0, 7.0
        return orig(action)

    a.unwrapped.step = leak
    a.step(0)
    a.unwrapped.step = orig
    a.close()
    assert_pristine()
    b = build(fixed(-10.0, eng=1.0))
    seen = spy_inner_step(b)
    b.step(2)
    assert seen[-1][0] == pytest.approx(13.0)
    b.close()


def test_reset_steps_with_the_right_engine_power_and_kick():
    """reset() itself advances the physics by one step; it must do so with this env's settings."""
    env = build_env(PRESETS["full"], fixed=fixed(-10.0, eng=1.15, init=0.5))
    seen = spy_inner_step(env)
    env.reset(seed=0)
    assert seen == [(pytest.approx(13.0 * 1.15), pytest.approx(0.6 * 1.15), pytest.approx(500.0))]
    assert_pristine()
    env.close()


def test_exception_inside_step_still_restores_constants():
    env = build(fixed(-10.0, eng=1.15))

    def boom(action):
        raise RuntimeError("boom")

    env.unwrapped.step = boom
    try:
        env.step(0)
    except RuntimeError:
        pass
    assert_pristine()
    env.close()


def test_close_restores_constants():
    env = build(fixed(-10.0, eng=1.15))
    env.close()
    assert_pristine()


def test_level_persists_across_resets():
    env = build_env(PRESETS["full"], level=4)
    env.reset(seed=0)
    assert env.get_wrapper_attr("get_level")() == 4
    env.get_wrapper_attr("set_level")(7)
    env.reset(seed=0)
    assert env.get_wrapper_attr("get_level")() == 4
    env.close()


def test_moon_gravity_is_outside_training_range():
    lo, hi = LEVELS[4]["grav"]
    assert not (lo <= EVAL_CONDITIONS["moon"]["grav"][0] <= hi)
    assert not (lo <= EVAL_CONDITIONS["mars"]["grav"][0] <= hi)
