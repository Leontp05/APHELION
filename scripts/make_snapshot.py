"""U2.4: snapshot pre-upgrade reward behavior so regressions are caught mechanically.

Run BEFORE changing reward/Randomizer semantics; commit tests/data/regression_snapshot.json.
Re-run only to refresh the snapshot deliberately (git-diff it first!).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aphelion.config import PRESETS
from aphelion.envs import build_env
from aphelion.rewards import TERMS

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "regression_snapshot.json"


def main():
    snap = {"format": 1, "note": "pre-upgrade semantics; regenerate only deliberately",
            "episodes": []}
    for preset, cfg in PRESETS.items():
        for ep in range(3):
            env = build_env(cfg, level=2)
            obs, _ = env.reset(seed=1000 + ep)
            rng = np.random.default_rng(ep)          # same action sequence for every preset
            steps, done = [], False
            while not done:
                a = int(rng.integers(0, 4))
                obs, r, term, trunc, info = env.step(a)
                steps.append([round(float(info["terms"][k]), 9) for k in TERMS]
                             + [round(float(r), 9)])
                done = term or trunc
            em = info.get("episode_metrics", {})
            snap["episodes"].append(dict(
                preset=preset, episode=ep, seed=1000 + ep, steps=steps,
                episode_metrics={k: round(float(v), 9) if isinstance(v, float) else v
                                 for k, v in em.items()}))
            env.close()
            print(f"{preset} ep{ep}: {len(steps)} steps")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(snap), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
