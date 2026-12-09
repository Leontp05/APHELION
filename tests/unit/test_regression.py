"""U2.4: the pre-upgrade regression snapshot must reproduce exactly after any upgrade.

Regenerate the snapshot ONLY deliberately (scripts/make_snapshot.py), git-diff it first.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from aphelion.config import PRESETS
from aphelion.envs import build_env
from aphelion.rewards import TERMS

SNAP = Path(__file__).resolve().parents[1] / "data" / "regression_snapshot.json"

pytestmark = pytest.mark.skipif(not SNAP.exists(), reason="snapshot not generated yet")


@pytest.fixture(scope="module")
def snapshot():
    return json.loads(SNAP.read_text(encoding="utf-8"))


def test_snapshot_covers_all_presets(snapshot):
    presets = {e["preset"] for e in snapshot["episodes"]}
    assert presets == set(PRESETS)
    assert len(snapshot["episodes"]) == len(PRESETS) * 3


@pytest.mark.parametrize("idx", list(range(len(PRESETS) * 3)))
def test_replay_matches_snapshot(snapshot, idx):
    ep = snapshot["episodes"][idx]
    cfg = PRESETS[ep["preset"]]
    env = build_env(cfg, level=2)
    obs, _ = env.reset(seed=ep["seed"])
    rng = np.random.default_rng(ep["episode"])
    for t, expected in enumerate(ep["steps"]):
        a = int(rng.integers(0, 4))
        obs, r, term, trunc, info = env.step(a)
        got = [round(float(info["terms"][k]), 9) for k in TERMS] + [round(float(r), 9)]
        assert got == expected, (
            f"{ep['preset']} ep{ep['episode']} step {t} diverged:\n"
            f"  got      {got}\n  expected {expected}")
        if term or trunc:
            break
    assert term or trunc, f"{ep['preset']} ep{ep['episode']} did not end"
    em = info["episode_metrics"]
    for k, v in ep["episode_metrics"].items():
        got = round(float(em[k]), 9) if isinstance(v, float) else em[k]
        assert got == v, f"{ep['preset']} ep{ep['episode']} metric {k}: {got} != {v}"
    env.close()
