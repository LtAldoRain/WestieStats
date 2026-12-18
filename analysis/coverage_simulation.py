"""Checks how often each interval in judge_intervals.py covers the truth, on simulated finals.

Real results can't tell us the truth, so this makes finals whose truth is known: couples with a hidden
quality, judges who rank them with their own amount of noise, rounds that are harder or easier to judge,
and a result from the median of the judges' places (close to relative placement). Distances are a percent
of the field, as in the app's _pct views. A good 95% interval should cover the truth in about 95% of runs.

    python analysis/coverage_simulation.py [runs]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge_intervals as ji   # noqa: E402

RNG = np.random.default_rng(2026)
TARGET_NOISE = 0.6     # the judge followed in the one-judge scenario


def final(rng, judge_noise):
    """One final: every judge's distance (percent of the field) for every couple."""
    n = rng.integers(5, 13)
    quality = rng.normal(size=n)
    hard = rng.lognormal(0, 0.4)                       # some rounds are harder to judge than others
    seen = quality + rng.normal(size=(len(judge_noise), n)) * (judge_noise[:, None] * hard)
    places = (-seen).argsort(axis=1).argsort(axis=1) + 1
    score = np.median(places, axis=0) + 1e-3 * places.mean(axis=0)
    result = score.argsort().argsort() + 1
    return 100 * np.abs(places - result) / n          # judges x couples


def one_judge(rng, rounds):
    """Marks by one judge (row 0) over some rounds, with 4-6 other judges drawn each round."""
    values, groups = [], []
    for r in range(rounds):
        others = rng.lognormal(np.log(0.6), 0.3, size=rng.integers(4, 7))
        d = final(rng, np.r_[TARGET_NOISE, others])[0]
        values.append(d)
        groups.append(np.full(len(d), r))
    return np.concatenate(values), np.concatenate(groups)


POOL = RNG.lognormal(np.log(0.6), 0.3, size=60)


def pooled(rng, rounds):
    """Every judge's marks over some rounds, judges drawn from a fixed pool of 60."""
    values, groups = [], []
    for r in range(rounds):
        d = final(rng, rng.choice(POOL, size=rng.integers(5, 8), replace=False)).ravel()
        values.append(d)
        groups.append(np.full(len(d), r))
    return np.concatenate(values), np.concatenate(groups)


def truth(make, rounds=20000):
    x, _ = make(np.random.default_rng(1), rounds)
    return {"Mean": x.mean(), "Median": ji._quantile(x, 0.5), "90th percentile": ji._quantile(x, 0.9)}


def coverage(make, rounds, runs, true):
    hits = []
    for i in range(runs):
        x, g = make(RNG, rounds)
        table = ji.intervals(x, g, reps=1000, seed=i)
        t = table.target.map(true)
        low = table.low.fillna(-np.inf)
        table["covered"] = (low <= t + 1e-9) & (t <= table.high + 1e-9)
        table["width"] = table.high - table.low
        hits.append(table)
    out = pd.concat(hits).groupby(["target", "method", "level"], sort=False).agg(
        coverage=("covered", "mean"), width=("width", "mean")).reset_index()
    return out


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    scenarios = [("One judge, 10 finals", one_judge, 10), ("One judge, 40 finals", one_judge, 40),
                 ("All judges, 100 finals", pooled, 100)]
    results = []
    for name, make, rounds in scenarios:
        true = truth(make)
        x, g = make(np.random.default_rng(7), rounds)
        info = ji.describe(x, g)
        print(f"\n== {name}: truth {', '.join(f'{k} {v:.1f}%' for k, v in true.items())}; "
              f"example dataset: {info['marks']} marks, ICC {info['icc']:.2f}, "
              f"design effect {info['design_effect']:.2f}, {100 * info['exact']:.0f}% exact, "
              f"skewness {info['skewness']:.2f}")
        table = coverage(make, rounds, runs, true).assign(scenario=name)
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        results.append(table)
    pd.concat(results).to_csv(Path(__file__).with_name("coverage_results.csv"), index=False)


if __name__ == "__main__":
    main()
