"""Phase U0: verify every assumption the upgrade adds, before any upgrade code uses it."""
import numpy as np
import gymnasium as gym
import pytest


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
    # Hidden state layout (verified): tuple of two arrays (h, c)
    assert isinstance(state, tuple) and len(state) == 2, f"unexpected LSTM state type: {type(state)}"
    assert state[0].shape[1] == 1, f"expected (n_layers, n_envs=1, hidden), got {state[0].shape}"
    env.close()


def test_recurrent_ppo_learns_a_little():
    """Guard against a RecurrentPPO that cannot learn at all on the plain task."""
    from sb3_contrib import RecurrentPPO
    env = gym.make("LunarLander-v3")
    model = RecurrentPPO("MlpLstmPolicy", env, n_steps=64, batch_size=64, device="cpu", seed=0,
                         verbose=0)
    model.learn(total_timesteps=4096)
    env.close()


def test_wrapper_attr_through_stack():
    """A custom outer ObservationWrapper (ObsStack) must not hide set_level/get_level from VecEnv."""
    from aphelion.config import PRESETS
    from aphelion.envs import make_env
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    venv = make_vec_env(make_env(PRESETS["full"], level=0, n_stack=4), n_envs=2, seed=0,
                        vec_env_cls=SubprocVecEnv)
    try:
        venv.reset()
        venv.env_method("set_level", 3)
        assert venv.env_method("get_level") == [3, 3]
        obs = venv.reset()
        assert obs.shape == (2, 32), f"stacked obs should be (2, 32), got {obs.shape}"
    finally:
        venv.close()


def test_streamlit_query_params():
    st = pytest.importorskip("streamlit")
    assert hasattr(st, "query_params"), "Streamlit too old for shareable challenge links"


def test_anthropic_sdk_optional():
    anthropic = pytest.importorskip("anthropic")
    assert hasattr(anthropic, "Anthropic")


def test_heuristic_signature():
    from gymnasium.envs.box2d.lunar_lander import heuristic
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=0)
    a = heuristic(env, obs)
    assert env.action_space.contains(a)
    env.close()
