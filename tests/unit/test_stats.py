"""U2.2: the stats layer must be right before anything reports through it."""
import numpy as np
import pytest

from aphelion.stats import hier_bootstrap_ci, iqm, prob_improvement


def test_iqm_known_inputs():
    assert iqm([1, 2, 3, 4, 5]) == pytest.approx(3.0)          # middle 50%: 2,3,4 -> 3
    assert iqm([0, 0, 0, 0, 1]) == pytest.approx(0.0)
    assert iqm([10]) == pytest.approx(10.0)                     # degrades to the mean
    assert iqm([2, 4]) == pytest.approx(3.0)                    # fewer than 5: plain mean


def test_iqm_large_sample():
    x = list(range(100))
    assert iqm(x) == pytest.approx(np.mean(x[25:75]))


def test_bootstrap_ci_contains_true_rate():
    rng = np.random.default_rng(0)
    # 5 training seeds x 100 episodes at a true rate of 0.7
    data = [(rng.random(100) < 0.7).astype(int) for _ in range(5)]
    emp = float(np.mean([d.mean() for d in data]))
    mean, lo, hi = hier_bootstrap_ci(data, n_boot=2000, seed=0)
    assert mean == pytest.approx(emp), "the point estimate IS the empirical mean"
    assert lo <= mean <= hi
    assert 0.6 <= lo and hi <= 0.8, f"CI too wide for 5x100 episodes: {lo:.2f}-{hi:.2f}"


def test_bootstrap_ci_is_deterministic_and_seeded():
    rng = np.random.default_rng(1)
    data = [(rng.random(50) < 0.5).astype(int) for _ in range(3)]
    assert hier_bootstrap_ci(data, seed=0) == hier_bootstrap_ci(data, seed=0)
    # different data -> different interval (not a seed test: with 3 seeds the bootstrap
    # distribution is so coarse that different RNG seeds can legitimately agree)
    other = [(rng.random(50) < 0.9).astype(int) for _ in range(3)]
    m1, l1, h1 = hier_bootstrap_ci(data, seed=0)
    m2, l2, h2 = hier_bootstrap_ci(other, seed=0)
    assert (m2, l2, h2) != (m1, l1, h1)


def test_bootstrap_ci_degenerate_data():
    data = [np.ones(10, dtype=int) for _ in range(3)]
    mean, lo, hi = hier_bootstrap_ci(data, n_boot=500)
    assert mean == 1.0 and lo == 1.0 and hi == 1.0


def test_prob_improvement_known_cases():
    assert prob_improvement([0.9, 0.8], [0.5, 0.4]) == 1.0        # every pair a > b
    assert prob_improvement([0.5], [0.5]) == 0.5                  # ties count half
    assert prob_improvement([0.3], [0.7]) == 0.0
    assert prob_improvement([0.9, 0.4], [0.6, 0.6]) == 0.5        # one win, one loss
    assert prob_improvement([0.9, 0.6], [0.6, 0.6]) == pytest.approx(0.75)  # 1 win + 2 half-ties / 4
