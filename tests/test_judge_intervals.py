import numpy as np
import pytest
from scipy import stats

import judge_intervals as ji


def test_cluster_t_matches_t_when_every_mark_is_its_own_round():
    x = np.random.default_rng(0).exponential(10, 200)
    g = np.arange(200)
    assert ji.cluster_t_interval(x, g, 0.95) == pytest.approx(ji.t_interval(x, 0.95))


def test_quantile_ci_covers_at_least_the_level():
    n, q, level = 50, 0.5, 0.95
    x = np.arange(1, n + 1, dtype=float)          # the k-th smallest is k
    lo, hi = ji.quantile_ci(x, q, level)
    covered = stats.binom.cdf(hi - 1, n, q) - stats.binom.cdf(lo - 1, n, q)
    assert covered >= level
    assert lo < 25.5 < hi


def test_wilks_needs_29_marks_for_90_percent_at_95_percent():
    assert ji.wilks_minimum_n(0.90, 0.95) == 29
    assert np.isnan(ji.tolerance_upper(np.arange(28.0), 0.90, 0.95))
    assert ji.tolerance_upper(np.arange(29.0), 0.90, 0.95) == 28.0


def test_bca_and_percentile_agree_on_symmetric_data():
    x = np.random.default_rng(1).normal(50, 5, 2000)
    table = ji.intervals(x, levels=(0.95,), reps=2000).set_index("key")
    assert table.loc["boot_bca", "low"] == pytest.approx(table.loc["boot_pct", "low"], abs=0.05)
    assert table.loc["boot_pct", "low"] == pytest.approx(table.loc["t", "low"], abs=0.05)


def test_clustered_data_gives_wider_intervals_and_a_design_effect():
    rng = np.random.default_rng(2)
    rounds = rng.normal(10, 4, 60)                # each round has its own level
    x = np.repeat(rounds, 8) + rng.normal(0, 2, 480)
    g = np.repeat(np.arange(60), 8)
    naive = np.diff(ji.t_interval(x, 0.95))[0]
    robust = np.diff(ji.cluster_t_interval(x, g, 0.95))[0]
    assert robust > 2 * naive
    assert ji.design_effect(x, g) > 4


def test_intervals_table_has_every_method_and_level():
    x = np.random.default_rng(3).integers(0, 5, 400) * 12.5
    g = np.repeat(np.arange(50), 8)
    table = ji.intervals(x, g, reps=500)
    assert len(table) == len(ji.METHODS) * len(ji.LEVELS)
    assert (table.high >= table.estimate - 1e-9).all()
    assert (table.low.dropna() >= 0).all()


def test_describe_counts_exact_marks():
    info = ji.describe([0, 0, 10, 20], ["a", "a", "b", "b"])
    assert info["marks"] == 4 and info["rounds"] == 2 and info["exact"] == 0.5
