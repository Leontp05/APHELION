"""Ablation grid: train each preset x seed and summarize. Resumable (skips finished runs).

    python -m aphelion.ablate --presets full builtin ... --seeds 0 1 2 --timesteps 1000000 \
        --out results/ablation
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import PRESETS
from .train import train_one


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--presets", nargs="+", default=list(PRESETS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--out", default="results/ablation")
    p.add_argument("--levels", default="base")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for preset in args.presets:
        for seed in args.seeds:
            run_dir = out / f"{preset}_s{seed}"
            if (run_dir / "final_eval.json").exists():
                print(f"skip {run_dir} (final_eval.json exists)")
                continue
            print(f"=== {preset} seed {seed} ===")
            try:
                train_one(run_dir, PRESETS[preset], args.timesteps, seed, n_envs=args.n_envs,
                          levels=args.levels, start_level=2, curriculum=False, gif_freq=0)
            except Exception as e:
                print(f"FAILED {preset} s{seed}: {e!r}")

    rows = []
    for d in sorted(out.iterdir()):
        f = d / "final_eval.json"
        if not f.exists():
            continue
        ev = json.loads(f.read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        s = ev["standard"]
        rows.append(dict(preset=cfg["reward"]["name"], seed=cfg["seed"],
                         on_pad_rate=s["on_pad_rate"], ci_lo=s["ci95"][0], ci_hi=s["ci95"][1],
                         landed_rate=s["landed_rate"], crash_rate=s["crash_rate"],
                         timeout_rate=s["timeout_rate"], mean_steps=round(s["mean_steps"], 1),
                         mean_fuel=round(s["mean_fuel"], 2),
                         mean_touchdown_speed=round(s["mean_touchdown_speed"], 3)))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["preset", "seed"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'summary.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
