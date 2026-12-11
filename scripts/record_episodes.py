"""Record real episodes from the trained checkpoints into compact JSON for the web app.

Everything here is genuine: frames come from the actual Box2D simulation driven by the
actual trained policy, per-step reward terms come from ShapedLander, terrain comes from
the env's sky_polys, and compare numbers come from final_eval.json.

Usage (from the repo root, with trained runs/ present):

    python scripts/record_episodes.py

Writes the whole data bundle to web/public/data/ (84 episodes across 4 policies x 7
conditions x 3 seeds, a 21-checkpoint time-lapse, policy maps and a failure gallery).
"""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)  # determinism: single-threaded inference is bit-reproducible

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from stable_baselines3 import PPO  # noqa: E402

from aphelion.config import EVAL_CONDITIONS, RewardConfig  # noqa: E402
from aphelion.envs import build_env  # noqa: E402
from aphelion.evaluate import failure_category  # noqa: E402

OUT = REPO / "web" / "public" / "data"
(OUT / "episodes").mkdir(parents=True, exist_ok=True)

POLICIES = {
    "full": dict(label="Full reward", run="full_s0", note="the reference policy"),
    "hover_farm": dict(label="Hover farm", run="hover_farm_s0", note="paid for proximity, farms the sky"),
    "no_fuel": dict(label="No fuel term", run="no_fuel_s0", note="never charged for burning"),
    "suicide": dict(label="Suicide", run="suicide_s0", note="crash penalty slashed"),
}
CONDITIONS = ["standard", "windy", "moon", "mars", "heavy", "weak_engine", "noisy"]
SEEDS = [42, 7, 1234]

TERM_ORDER = ("distance", "velocity", "tilt", "legs", "fuel", "time", "proximity", "terminal")


def terrain_of(env):
    u = env.unwrapped
    pts = []
    for poly in u.sky_polys:
        pts.append([round(poly[0][0], 4), round(poly[0][1], 4)])
    pts.append([round(u.sky_polys[-1][1][0], 4), round(u.sky_polys[-1][1][1], 4)])
    return dict(points=pts, pad=[u.helipad_x1, u.helipad_x2, u.helipad_y])


def record(model, cfg, cond_name, seed, deterministic=True):
    env = build_env(cfg, fixed=EVAL_CONDITIONS[cond_name], seed=seed)
    obs, info = env.reset(seed=seed)
    terrain = terrain_of(env)
    o0 = np.asarray(obs, dtype=np.float64).ravel()
    obs0 = [round(float(v), 4) for v in o0]
    frames, terms, actions, cum = [], {k: [] for k in TERM_ORDER}, [], []
    total = 0.0
    done = False
    for _ in range(1000):
        a, _ = model.predict(obs, deterministic=deterministic)
        a = int(np.asarray(a).item())
        obs, r, term, trunc, info = env.step(a)
        o = np.asarray(obs, dtype=np.float64).ravel()
        t = {k: float(v) for k, v in info.get("terms", {}).items()}
        total += float(r)
        frames.append([round(float(o[0]), 4), round(float(o[1]), 4), round(float(o[2]), 4),
                       round(float(o[3]), 4), round(float(o[4]), 4), float(o[6]), float(o[7])])
        actions.append(a)
        for k in TERM_ORDER:
            terms[k].append(round(t.get(k, 0.0), 4))
        cum.append(round(total, 3))
        if term or trunc:
            done = True
            break
    env.close()
    m = dict(info.get("episode_metrics", {})) if done else {}
    return dict(
        policy=None, condition=cond_name, seed=seed,
        outcome=("on_pad" if m.get("on_pad") else "crashed" if m.get("crashed")
                 else "off_pad" if m.get("landed") else "timeout" if m.get("timed_out") else "unknown"),
        category=failure_category(m), metrics=m,
        steps=len(frames), terrain=terrain, obs0=obs0,
        physics=dict(info.get("physics", {})),
        frames=frames, actions=actions, terms=terms, cum=cum,
    )


def main():
    registry = dict(policies=[], conditions=[], generated=date.today().isoformat())
    cond_meta = {
        "standard": dict(tag="Earth", gravity=-10.0, blurb="the training condition"),
        "windy": dict(tag="Storm", gravity=-10.0, blurb="15 wind / 1.5 turbulence"),
        "mars": dict(tag="Mars", gravity=-3.8, blurb="38% of Earth gravity"),
        "moon": dict(tag="Moon", gravity=-1.65, blurb="16% of Earth gravity"),
        "heavy": dict(tag="Heavy", gravity=-12.0, blurb="20% heavier than training"),
        "weak_engine": dict(tag="Weak engine", gravity=-10.0, blurb="engines at 80% thrust"),
        "noisy": dict(tag="Noisy", gravity=-10.0, blurb="sensor noise sigma 0.03"),
    }
    for c in CONDITIONS:
        registry["conditions"].append(dict(id=c, **cond_meta[c]))

    for pid, meta in POLICIES.items():
        run = REPO / "runs" / meta["run"]
        rc = json.loads((run / "config.json").read_text())
        cfg = RewardConfig(**rc["reward"])
        model = PPO.load(run / "final.zip", device="cpu")
        for cond in CONDITIONS:
            for seed in SEEDS:
                ep = record(model, cfg, cond, seed)
                ep["policy"] = pid
                p = OUT / "episodes" / f"{pid}__{cond}__{seed}.json"
                p.write_text(json.dumps(ep, separators=(",", ":")))
        ev = json.loads((run / "final_eval.json").read_text())
        registry["policies"].append(dict(
            id=pid, label=meta["label"], note=meta["note"], run=meta["run"],
            steps=rc.get("timesteps"), eval={k: v for k, v in ev.items() if not k.endswith("__stoch")},
        ))
        print("recorded", pid)

    # ---- time-lapse: one seed flown by every checkpoint --------------------
    run = REPO / "runs/full_s0"
    rc = json.loads((run / "config.json").read_text())
    cfg = RewardConfig(**rc["reward"])
    lapse = []
    for z in sorted((run / "ckpt").glob("step_*.zip"), key=lambda p: int(p.stem.split("_")[1])):
        step = int(z.stem.split("_")[1])
        m = PPO.load(z, device="cpu")
        ep = record(m, cfg, "standard", 42)
        lapse.append(dict(step=step, outcome=ep["outcome"], steps=ep["steps"],
                          terrain=ep["terrain"],
                          frames=ep["frames"][::2], actions=ep["actions"][::2]))
        print("timelapse", step, ep["outcome"], ep["steps"])
    (OUT / "timelapse.json").write_text(json.dumps(dict(seed=42, terrain=lapse[-1]["terrain"] if lapse else None,
                                                        episodes=lapse), separators=(",", ":")))

    # ---- policy maps (action probabilities) --------------------------------
    model = PPO.load(run / "final.zip", device="cpu")

    def probs(grid, name):
        obs = np.array(grid, dtype=np.float32)
        with torch.no_grad():
            t, _ = model.policy.obs_to_tensor(obs)
            d = model.policy.get_distribution(t).distribution.probs.cpu().numpy()
        return np.round(d, 4).tolist()

    def grid_for(kind, n=33):
        if kind == "burn":
            ys = np.linspace(0.05, 1.4, n)
            vys = np.linspace(-1.6, 0.4, n)
            g, ax1, ax2 = [], ys.tolist(), vys.tolist()
            for y in ys:
                for vy in vys:
                    g.append([0, y, 0, vy, 0, 0, 0, 0])
        elif kind == "steer":
            angs = np.linspace(-0.5, 0.5, n)
            avs = np.linspace(-1.2, 1.2, n)
            g, ax1, ax2 = [], angs.tolist(), avs.tolist()
            for a in angs:
                for av in avs:
                    g.append([0, 0.8, 0, -0.5, a, av, 0, 0])
        else:
            xs = np.linspace(-0.8, 0.8, n)
            vxs = np.linspace(-1.0, 1.0, n)
            g, ax1, ax2 = [], xs.tolist(), vxs.tolist()
            for x in xs:
                for vx in vxs:
                    g.append([x, 0.8, vx, -0.5, 0, 0, 0, 0])
        return probs(g, kind), ax1, ax2

    maps = {}
    for kind in ["burn", "steer", "horizontal"]:
        p, a1, a2 = grid_for(kind)
        maps[kind] = dict(probs=p, ax1=a1, ax2=a2)
    (OUT / "maps.json").write_text(json.dumps(maps, separators=(",", ":")))
    print("maps done")

    # ---- failure gallery ---------------------------------------------------
    gallery = []
    for pid, meta in POLICIES.items():
        run = REPO / "runs" / meta["run"]
        rows = list(csv.DictReader((run / "episodes.csv").open()))
        rc = json.loads((run / "config.json").read_text())
        cfg = RewardConfig(**rc["reward"])
        model = PPO.load(run / "final.zip", device="cpu")
        by_cat = {}
        for r in rows:
            if r["deterministic"] != "True":
                continue
            by_cat.setdefault(r["category"], []).append(r)
        for cat, rs in by_cat.items():
            if cat == "success":
                continue
            rs = sorted(rs, key=lambda r: int(r["steps"]))
            picks = [rs[len(rs) // 2]]
            if len(rs) > 2:
                picks.append(rs[-1])
            for r in picks[:2]:
                try:
                    ep = record(model, cfg, r["condition"], int(r["episode_seed"]))
                except Exception as e:  # noqa: BLE001
                    print("skip", pid, cat, e)
                    continue
                if ep["category"] != cat:
                    continue
                ep["policy"] = pid
                gallery.append(dict(policy=pid, condition=r["condition"], seed=int(r["episode_seed"]),
                                    category=cat, outcome=ep["outcome"], steps=ep["steps"],
                                    terrain=ep["terrain"], frames=ep["frames"], actions=ep["actions"]))
    (OUT / "gallery.json").write_text(json.dumps(gallery, separators=(",", ":")))
    print("gallery", len(gallery))

    (OUT / "registry.json").write_text(json.dumps(registry, separators=(",", ":")))
    print("registry done")


if __name__ == "__main__":
    main()
