"""Phase 0: every fact about LunarLander-v3 that the project relies on, as a test."""
import gymnasium as gym
import numpy as np

import gymnasium.envs.box2d.lunar_lander as ll

ATTRS = ["world", "lander", "legs", "game_over", "wind_power", "turbulence_power", "enable_wind"]
CONSTS = ["MAIN_ENGINE_POWER", "SIDE_ENGINE_POWER", "INITIAL_RANDOM"]


def test_basics():
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,) and obs.dtype == np.float32, f"unexpected observation {obs.shape} {obs.dtype}"
    assert env.action_space.n == 4
    u = env.unwrapped
    for a in ATTRS:
        assert hasattr(u, a), f"missing attribute {a}"
    for c in CONSTS:
        assert hasattr(ll, c), f"missing constant {c}"
    assert abs(u.world.gravity[1] - (-10.0)) < 1e-6
    assert env.spec.max_episode_steps == 1000, "the time limit must come from the TimeLimit wrapper"
    env.close()


def test_gravity_is_settable():
    def vy_after(g):
        env = gym.make("LunarLander-v3"); env.reset(seed=1)
        env.unwrapped.world.gravity = (0.0, g)
        for _ in range(20): obs, *_ = env.step(0)
        env.close()
        return obs[3]
    assert abs(vy_after(-5.0)) < abs(vy_after(-10.0))      # weaker gravity -> slower fall


def test_reset_builds_a_new_world_and_discards_gravity():
    """Why Randomizer sets gravity AFTER reset: reset() replaces the Box2D world."""
    env = gym.make("LunarLander-v3"); env.reset(seed=1)
    env.unwrapped.world.gravity = (0.0, -3.0)
    env.reset(seed=1)
    assert env.unwrapped.world.gravity[1] == -10.0
    env.close()


def test_wind_attributes_have_effect():
    def mean_abs_vx(power):
        vals = []
        for s in range(5):
            env = gym.make("LunarLander-v3", enable_wind=True)
            env.unwrapped.wind_power = power; env.unwrapped.turbulence_power = 0.0
            env.reset(seed=s)
            for _ in range(60): obs, *_ = env.step(0)
            vals.append(abs(obs[2]))
            env.close()
        return float(np.mean(vals))
    assert mean_abs_vx(15.0) > mean_abs_vx(0.0)


def test_wind_is_seeded():
    """Evaluation assumes fixed seeds reproduce a wind trajectory."""
    def run():
        env = gym.make("LunarLander-v3", enable_wind=True)
        env.unwrapped.wind_power = 10.0
        env.reset(seed=7)
        xs = [env.step(0)[0][2] for _ in range(30)]
        env.close()
        return xs
    assert run() == run()


def test_wind_flag_changes_dynamics_even_at_zero_power():
    """Finding (gymnasium 1.4.0 / Box2D 2.3.10): enable_wind=True is not a no-op when wind_power == 0.

    Two envs built with the same seed and the same action diverge from the first step. So a wind-enabled
    env at power 0 is a slightly different simulator from the default one, and anything that must match
    a wrapped env (transparency tests, builtin_score references) has to build its reference with the
    same flag.
    """
    kw = dict(enable_wind=True, wind_power=0.0, turbulence_power=0.0)
    a = gym.make("LunarLander-v3", **kw)
    b = gym.make("LunarLander-v3")
    a.reset(seed=0); b.reset(seed=0)
    oa = a.step(3)[0]; ob = b.step(3)[0]
    a.close(); b.close()
    assert 0.0 < float(np.abs(oa - ob).max()) < 1e-2, "expected a small but non-zero divergence"


def test_pad_half_width():
    # Terrain helipad is centered at x = 0; read env.unwrapped.helipad_x1/x2
    # converted with (x - W/2) / (W/2), where W = 600 / 30 = 20. Expect about +-0.2.
    from aphelion.rewards import PAD_HALF_WIDTH
    env = gym.make("LunarLander-v3"); env.reset(seed=0)
    u = env.unwrapped
    W = ll.VIEWPORT_W / ll.SCALE
    x1 = (u.helipad_x1 - W / 2) / (W / 2)
    x2 = (u.helipad_x2 - W / 2) / (W / 2)
    env.close()
    assert abs(x1 + PAD_HALF_WIDTH) < 1e-6 and abs(x2 - PAD_HALF_WIDTH) < 1e-6, f"pad is [{x1}, {x2}]"


def test_main_engine_power_constant_has_effect():
    def burn(power):
        before = ll.MAIN_ENGINE_POWER
        ll.MAIN_ENGINE_POWER = power
        try:
            env = gym.make("LunarLander-v3"); env.reset(seed=3)
            for _ in range(4): obs, *_ = env.step(2)     # short: the lander must stay in bounds
            env.close()
        finally:
            ll.MAIN_ENGINE_POWER = before
        return float(obs[3])
    assert burn(6.5) < burn(13.0), "halved main-engine power should give a smaller upward velocity"
    assert ll.MAIN_ENGINE_POWER == 13.0, "constant must be restored"


def test_initial_random_constant_has_effect():
    # only the horizontal velocity is checked: gravity acts on vy even with a zero kick
    def kick(init):
        before = ll.INITIAL_RANDOM
        ll.INITIAL_RANDOM = init
        try:
            out = []
            for s in range(6):
                env = gym.make("LunarLander-v3")
                out.append(abs(float(env.reset(seed=s)[0][2])))
                env.close()
        finally:
            ll.INITIAL_RANDOM = before
        return float(np.mean(out))
    assert kick(0.0) * 5 < kick(1000.0)   # leg joints add a small kick of their own


def test_continuous_noop_is_zeros():
    env = gym.make("LunarLander-v3", continuous=True)
    assert isinstance(env.action_space, gym.spaces.Box) and env.action_space.shape == (2,)
    assert env.action_space.contains(np.zeros(2, np.float32))
    env.close()


def test_wrappers_do_not_forward_attributes():
    """Gymnasium 1.x: internals must be reached through env.unwrapped / get_wrapper_attr."""
    env = gym.make("LunarLander-v3")
    try:
        env.world
    except AttributeError:
        pass
    else:
        raise AssertionError("TimeLimit unexpectedly forwards .world")
    assert env.get_wrapper_attr("render_mode") is None
    env.close()


def test_heuristic_signature():
    from gymnasium.envs.box2d.lunar_lander import heuristic     # heuristic(env, s) -> action
    env = gym.make("LunarLander-v3"); obs, _ = env.reset(seed=0)
    a = heuristic(env, obs)
    assert env.action_space.contains(a), f"heuristic returned {a!r}"
    a = heuristic(env.unwrapped, obs)                            # unwrapped works too
    assert env.action_space.contains(a)
    env.close()
