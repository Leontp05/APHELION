"""Reward configs, curriculum levels and evaluation conditions."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RewardConfig:
    name: str = "full"
    passthrough: bool = False      # True: return env's own reward (baseline), still log terms
    shaping_scale: float = 100.0
    w_distance: float = 1.0
    w_velocity: float = 1.0
    w_tilt: float = 1.0
    w_legs: float = 10.0
    w_proximity: float = 0.0
    fuel_main: float = 0.30
    fuel_side: float = 0.03
    time_penalty: float = 0.10
    landing_bonus: float = 100.0
    crash_penalty: float = 100.0


FULL = RewardConfig()
PRESETS = {
    "full": FULL,
    "builtin": replace(FULL, name="builtin", passthrough=True),
    "no_fuel": replace(FULL, name="no_fuel", fuel_main=0.0, fuel_side=0.0),
    "no_time": replace(FULL, name="no_time", time_penalty=0.0),
    "no_tilt": replace(FULL, name="no_tilt", w_tilt=0.0),
    "no_velocity": replace(FULL, name="no_velocity", w_velocity=0.0),
    "no_distance": replace(FULL, name="no_distance", w_distance=0.0),
    "no_terminal": replace(FULL, name="no_terminal", landing_bonus=0.0, crash_penalty=0.0),
    # Hacking demos. These are hypotheses; record whatever behavior actually appears.
    "hover_farm": replace(FULL, name="hover_farm", w_proximity=1.0, time_penalty=0.0),
    "fuel_heavy": replace(FULL, name="fuel_heavy", fuel_main=3.0, fuel_side=0.3),
    "suicide":    replace(FULL, name="suicide", shaping_scale=10.0, time_penalty=1.0,
                          crash_penalty=10.0),
}

# Curriculum levels and evaluation conditions share one schema.
# grav: (low, high) uniform range; eng: engine-power multiplier range;
# init_random: multiplier on the random initial kick; wind/turb: power values; noise: obs noise sigma
LEVELS = [
    dict(init_random=0.0, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),
    dict(init_random=0.5, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),
    dict(init_random=1.0, wind=0.0,  turb=0.0, grav=(-10.0, -10.0), eng=(1.0, 1.0),   noise=0.0),   # standard
    dict(init_random=1.0, wind=8.0,  turb=0.8, grav=(-11.0, -9.0),  eng=(0.95, 1.05), noise=0.0),
    dict(init_random=1.0, wind=15.0, turb=1.5, grav=(-12.0, -5.0),  eng=(0.85, 1.15), noise=0.01),
]
STANDARD_LEVEL = 2


def fixed(g, wind=0.0, turb=0.0, eng=1.0, noise=0.0, init=1.0):
    return dict(init_random=init, wind=wind, turb=turb, grav=(g, g), eng=(eng, eng), noise=noise)


EVAL_CONDITIONS = {
    "standard": LEVELS[STANDARD_LEVEL],
    "windy":    fixed(-10.0, wind=15.0, turb=1.5),
    "mars":     fixed(-3.8),     # about 38% of the default gravity
    "moon":     fixed(-1.65),    # about 16%
    "heavy":    fixed(-12.0),
    "weak_engine": fixed(-10.0, eng=0.8),
    "noisy":    fixed(-10.0, noise=0.03),
}

LEVEL_SETS = {"base": LEVELS}

# Disjoint seed pools: never select and report on the same data.
# Search code may only touch the search pools; final reported numbers use the held-out pool.
EVAL_SEEDS_HELDOUT = range(10_000, 10_100)
EVAL_SEEDS_SEARCH = range(20_000, 20_100)
EVAL_SEEDS_GOLF = range(30_000, 30_050)
TRAIN_SEEDS_FINAL = (0, 1, 2, 3, 4)
TRAIN_SEEDS_SEARCH = (100, 101)
