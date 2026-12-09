"""Statistics layer: every reported number goes through here.

Rules: always plot per-seed dots and state "n = k seeds". With fewer than 5 training seeds a
bootstrap over seeds is very coarse - show mean plus min-to-max range instead, never call it 95%.
"""
from __future__ import annotations

import numpy as np


def iqm(x) -> float:
    """Interquartile mean. Only meaningful with >= 5 values; with fewer it degrades to the mean."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    k = int(np.floor(0.25 * n))
    return float(x[k:n - k].mean())


def hier_bootstrap_ci(outcomes_by_seed, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    """Hierarchical bootstrap of a success rate.

    outcomes_by_seed: list of 0/1 arrays, one per TRAINING seed (each = per-episode on_pad outcomes).
    Resamples training seeds, then episodes within each chosen seed; captures both training variance
    and evaluation noise. Returns (mean, lo, hi).
    """
    rng = np.random.default_rng(seed)
    S = len(outcomes_by_seed)
    boots = []
    for _ in range(n_boot):
        picks = rng.integers(0, S, S)
        rates = [rng.choice(outcomes_by_seed[i], size=len(outcomes_by_seed[i]), replace=True).mean()
                 for i in picks]
        boots.append(np.mean(rates))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(np.mean([o.mean() for o in outcomes_by_seed])), float(lo), float(hi)


def prob_improvement(a_rates, b_rates) -> float:
    """P(a > b) over all pairs of per-seed rates, ties count half. 0.5 = indistinguishable."""
    a = np.asarray(a_rates)[:, None]
    b = np.asarray(b_rates)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())
