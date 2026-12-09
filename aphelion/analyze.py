"""Tables and plots for the ablation, learning curves, per-term breakdowns and failures."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate import failure_category


def ablation_bars(summary_csv, out_dir):
    """Bar chart of on_pad_rate per preset with Wilson CIs, mean across seeds."""
    df = pd.read_csv(summary_csv)
    g = df.groupby("preset").agg(on_pad=("on_pad_rate", "mean"),
                                 lo=("ci_lo", "max"), hi=("ci_hi", "min"),
                                 fuel=("mean_fuel", "mean"), steps=("mean_steps", "mean"),
                                 speed=("mean_touchdown_speed", "mean"))
    order = ["full", "builtin", "no_fuel", "no_time", "no_tilt", "no_velocity", "no_distance",
             "no_terminal", "hover_farm", "fuel_heavy", "suicide"]
    order = [p for p in order if p in g.index] + [p for p in g.index if p not in order]
    g = g.loc[order]
    x = np.arange(len(g))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for col, label, fname in [("on_pad", "on-pad rate (100 held-out episodes)", "on_pad_rate.png"),
                              ("fuel", "mean fuel used", "mean_fuel.png"),
                              ("steps", "mean episode length", "mean_steps.png"),
                              ("speed", "mean touchdown speed", "touchdown_speed.png")]:
        plt.figure(figsize=(10, 4))
        lo = g[col] - g["lo"] if col == "on_pad" else None
        hi = g["hi"] - g[col] if col == "on_pad" else None
        err = [lo, hi] if col == "on_pad" else None
        plt.bar(x, g[col], yerr=err, capsize=3, color="#4c78a8")
        plt.xticks(x, g.index, rotation=45, ha="right")
        plt.ylabel(label)
        plt.title(f"{label} per reward preset (mean over seeds, n={df.seed.nunique()})")
        plt.tight_layout()
        plt.savefig(out / fname, dpi=150)
        plt.close()
    return out


def learning_curves(run_dirs, out_path, window: int = 100, metric: str = "on_pad"):
    """Rolling on_pad_rate (or terms_return) versus timesteps, one line per run."""
    plt.figure(figsize=(9, 5))
    for rd in run_dirs:
        f = Path(rd) / "metrics.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        y = df[metric].rolling(window).mean() if metric in ("on_pad", "landed", "crashed") \
            else df[metric]
        plt.plot(df.timesteps / 1000, y, label=Path(rd).name, alpha=0.85)
    plt.xlabel("timesteps (k)")
    plt.ylabel(f"{metric} (rolling {window})")
    plt.legend(fontsize=8)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def term_stack(metrics_csv, out_path):
    """Stacked per-term reward totals per episode for one run."""
    df = pd.read_csv(metrics_csv)
    terms = ["distance", "velocity", "tilt", "legs", "fuel", "time", "proximity", "terminal"]
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(df))
    for t in terms:
        ax.bar(df.episode, df[t], bottom=bottom, label=t, width=1.0)
        bottom += df[t].to_numpy()
    ax.set_xlabel("episode")
    ax.set_ylabel("per-term reward totals")
    ax.legend(ncol=4, fontsize=8)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def failure_stack(episodes_csvs, out_path, by: str = "condition"):
    """Stacked bars of failure categories per condition (or preset)."""
    rows = []
    for f in episodes_csvs:
        df = pd.read_csv(f)
        df["source"] = Path(f).parent.name
        rows.append(df)
    if not rows:
        return
    df = pd.concat(rows)
    cats = ["out of bounds", "too fast", "tipped over", "timed out", "landed off pad",
            "oscillating", "other crash", "success"]
    groups = sorted(df[by].unique())
    counts = {g: Counter(df[df[by] == g]["category"]) for g in groups}
    bottom = np.zeros(len(groups))
    plt.figure(figsize=(9, 5))
    for c in cats:
        vals = np.array([counts[g].get(c, 0) for g in groups], dtype=float)
        if vals.sum() == 0:
            continue
        plt.bar(groups, vals, bottom=bottom, label=c)
        bottom += vals
    plt.ylabel("episodes")
    plt.xticks(rotation=30, ha="right")
    plt.legend(fontsize=8)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bars"); b.add_argument("--summary", default="results/ablation/summary.csv"); b.add_argument("--out", default="results/ablation")
    c = sub.add_parser("curves"); c.add_argument("--runs", nargs="+", required=True); c.add_argument("--out", default="results/curves.png"); c.add_argument("--metric", default="on_pad")
    t = sub.add_parser("terms"); t.add_argument("--run", required=True); t.add_argument("--out", default=None)
    f = sub.add_parser("failures"); f.add_argument("--episodes", nargs="+", required=True); f.add_argument("--out", default="results/failures.png")
    args = p.parse_args(argv)
    if args.cmd == "bars":
        ablation_bars(args.summary, args.out)
    elif args.cmd == "curves":
        learning_curves(args.runs, args.out, metric=args.metric)
    elif args.cmd == "terms":
        term_stack(Path(args.run) / "metrics.csv", args.out or Path(args.run).parent / "term_stack.png")
    elif args.cmd == "failures":
        failure_stack(args.episodes, args.out)


if __name__ == "__main__":
    main()
