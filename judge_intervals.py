"""Confidence intervals for how far judges' marks are from the result, built for data that isn't normal.

The distances (judge_marks.distance, or the _pct views' percent of the round) are never negative, skewed
right, lumpy (whole places), and clustered: marks in the same round share couples and the same final
result, and marks by the same judge share that judge's habits. So every interval here can resample whole
rounds (a cluster bootstrap) rather than single marks, and the methods that assume independent marks are
kept only as a baseline to compare against.

Two kinds of interval, which answer different questions:
  - the typical error: a confidence interval for the mean or the median distance;
  - a single mark: an upper bound that, with the given confidence, at least `coverage` of marks fall under
    (a one-sided tolerance bound, which is an upper confidence limit for that percentile).

See METHODS for what each method assumes, and the methods doc linked from the app for sources.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

LEVELS = (0.90, 0.95, 0.99)
REPS = 2000          # bootstrap resamples: enough for 99% intervals (Efron & Tibshirani recommend >= 1000)
CELLS = 2_000_000    # most resample weights held at once (16 MB), so big datasets fit in a small server


@dataclass(frozen=True)
class Method:
    name: str
    target: str        # what the interval is for: "Mean", "Median", "90th percentile"
    assumes: str


METHODS = {
    "t": Method("t-interval", "Mean", "Marks are independent and the mean is close to normal (CLT)."),
    "cluster_t": Method("Cluster-robust t", "Mean", "Rounds are independent; marks within a round may not be."),
    "boot_pct": Method("Bootstrap, percentile", "Mean", "Rounds are independent. Resamples whole rounds."),
    "boot_bca": Method("Bootstrap, BCa", "Mean", "Rounds are independent. Corrects the percentile "
                                                  "bootstrap for bias and skew."),
    "median_os": Method("Order statistics", "Median", "Marks are independent. No assumption about shape."),
    "median_boot": Method("Bootstrap, percentile", "Median", "Rounds are independent. Resamples whole rounds."),
    "wilks": Method("Wilks tolerance bound", "90th percentile", "Marks are independent. No assumption about "
                                                               "shape. One-sided: an upper bound."),
    "p90_boot": Method("Bootstrap upper bound", "90th percentile", "Rounds are independent. One-sided: an "
                                                                    "upper bound."),
}


# ---------------------------------------------------------------- inputs

def _prepare(values, clusters=None):
    """Values as floats with their cluster numbers (0..G-1), dropping missing values.

    Without clusters, every mark is its own cluster, so the bootstrap resamples single marks.
    """
    x = np.asarray(values, dtype=float)
    if clusters is None:
        g = np.arange(len(x))
    else:
        g = pd.factorize(pd.Series(np.asarray(clusters)).astype(str))[0]
    keep = ~np.isnan(x)
    x, g = x[keep], g[keep]
    g = pd.factorize(g)[0]          # renumber after dropping
    return x, g


def _cluster_sums(x, g):
    groups = g.max() + 1 if len(g) else 0
    return np.bincount(g, weights=x, minlength=groups), np.bincount(g, minlength=groups).astype(float)


# ---------------------------------------------------------------- the mean

def t_interval(x, level):
    """Student's t interval for the mean, treating every mark as independent."""
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return x.mean() - half, x.mean() + half


def cluster_t_interval(x, g, level):
    """t interval for the mean with a cluster-robust (sandwich) standard error and G - 1 degrees of freedom.

    The standard error comes from each round's total distance from the overall mean, so marks inside a
    round may be as correlated as they like (Cameron & Miller 2015, section 2).
    """
    sums, sizes = _cluster_sums(x, g)
    groups, n = len(sums), sizes.sum()
    if groups < 2:
        return np.nan, np.nan
    mean = sums.sum() / n
    resid = sums - mean * sizes                     # each round's total distance from the mean
    se = np.sqrt(groups / (groups - 1) * np.sum(resid ** 2)) / n
    half = stats.t.ppf(0.5 + level / 2, groups - 1) * se
    return mean - half, mean + half


# ---------------------------------------------------------------- weighted quantiles (for the bootstrap)

def _weighted_quantiles(sorted_x, weights, q):
    """The q-quantile of sorted_x for each row of weights (resample counts per mark): the smallest value
    with at least a share q of the weight at or below it (the inverse of the empirical CDF)."""
    cum = np.cumsum(weights, axis=1)
    cut = q * cum[:, -1:]
    idx = (cum < cut - 1e-9).sum(axis=1)
    return sorted_x[np.minimum(idx, len(sorted_x) - 1)]


def _quantile(x, q):
    """The same quantile definition as _weighted_quantiles, on plain values."""
    s = np.sort(x)
    return _weighted_quantiles(s, np.ones((1, len(s))), q)[0]


# ---------------------------------------------------------------- the bootstrap

def _chunk(marks):
    """How many resamples to weigh at once: at most CELLS weights in memory."""
    return max(1, min(200, CELLS // max(marks, 1)))


def _bootstrap_stats(x, g, stat, reps, rng):
    """reps values of stat over resamples of whole clusters.

    stat is "mean" or a quantile (a float in 0..1). Each resample draws G clusters with replacement; a
    cluster drawn k times counts k times. Done with resample counts rather than copies, so it is fast.
    """
    sums, sizes = _cluster_sums(x, g)
    groups = len(sums)
    out = np.empty(reps)
    # Quantiles: weigh each distinct value rather than each mark when that is smaller. Percent distances
    # take few distinct values (places / entries), so a cluster x value table turns 300,000 marks into a
    # few hundred columns.
    values, which = np.unique(x, return_inverse=True)
    if stat != "mean" and groups * len(values) <= CELLS * 5:
        table = np.zeros((groups, len(values)))
        np.add.at(table, (g, which), 1)
        sorted_x, expand, chunk = values, None, 200
    else:
        order = np.argsort(x, kind="stable")
        sorted_x, expand, chunk = x[order], g[order], _chunk(len(x))
    for start in range(0, reps, chunk):
        k = min(chunk, reps - start)
        counts = rng.multinomial(groups, np.full(groups, 1 / groups), size=k).astype(float)
        if stat == "mean":
            out[start:start + k] = (counts @ sums) / np.maximum(counts @ sizes, 1)
        elif expand is None:
            out[start:start + k] = _weighted_quantiles(sorted_x, counts @ table, stat)
        else:
            out[start:start + k] = _weighted_quantiles(sorted_x, counts[:, expand], stat)
    return out


def _jackknife(x, g, stat):
    """stat with each cluster left out in turn (for the BCa acceleration)."""
    sums, sizes = _cluster_sums(x, g)
    if stat == "mean":
        return (sums.sum() - sums) / np.maximum(sizes.sum() - sizes, 1)
    order = np.argsort(x, kind="stable")
    sorted_x, sorted_g = x[order], g[order]
    groups, out = len(sums), np.empty(len(sums))
    chunk = _chunk(len(x))
    for start in range(0, groups, chunk):
        rows = np.arange(start, min(start + chunk, groups))
        weights = (sorted_g[None, :] != rows[:, None]).astype(float)
        out[rows] = _weighted_quantiles(sorted_x, weights, stat)
    return out


def _percentile_interval(boot, level):
    return tuple(np.quantile(boot, [0.5 - level / 2, 0.5 + level / 2]))


def _bca_interval(boot, theta, jack, level):
    """Bias-corrected and accelerated interval (Efron 1987; DiCiccio & Efron 1996, eq. 2.3-2.10)."""
    # Bias correction: how far the bootstrap distribution's middle sits from the estimate (ties count half)
    share = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / len(boot)
    if share <= 0 or share >= 1:
        return np.nan, np.nan
    z0 = stats.norm.ppf(share)
    # Acceleration: the skew of the jackknife values
    d = jack.mean() - jack
    denom = 6 * np.sum(d ** 2) ** 1.5
    a = np.sum(d ** 3) / denom if denom > 0 else 0.0
    ends = []
    for alpha in (0.5 - level / 2, 0.5 + level / 2):
        z = stats.norm.ppf(alpha)
        ends.append(stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))
    return tuple(np.quantile(boot, ends))


# ---------------------------------------------------------------- distribution-free (order statistics)

def quantile_ci(x, q, level):
    """Distribution-free interval for the q-quantile from order statistics, treating marks as independent.

    The number of marks below the true q-quantile is Binomial(n, q), so the interval runs between the
    order statistics that cover at least `level` of that binomial (Conover 1999, section 3.2; Hahn,
    Meeker & Escobar 2017, ch. 5). With many tied values the coverage is at least `level`.
    """
    s, n = np.sort(x), len(x)
    if n == 0:
        return np.nan, np.nan
    # Symmetric choice: r-th and s-th smallest, 1-based, from the binomial's tails
    lo = int(stats.binom.ppf(0.5 - level / 2, n, q))           # P(B <= lo) >= alpha/2
    hi = int(stats.binom.ppf(0.5 + level / 2, n, q)) + 1
    if lo < 1 or hi > n:
        return (s[0] if lo < 1 else s[lo - 1]), (np.nan if hi > n else s[hi - 1])
    return s[lo - 1], s[hi - 1]


def tolerance_upper(x, coverage, level):
    """Wilks' distribution-free upper tolerance bound: with confidence `level`, at least `coverage` of all
    marks are at or below it (Wilks 1941). It is the k-th smallest mark for the smallest k with
    P(Binomial(n, coverage) <= k - 1) >= level. NaN when there are too few marks (n < 29 for 90% / 95%).
    """
    s, n = np.sort(x), len(x)
    if n == 0:
        return np.nan
    k = int(stats.binom.ppf(level, n, coverage)) + 1            # smallest k with binom.cdf(k-1) >= level
    return s[k - 1] if k <= n else np.nan


def wilks_minimum_n(coverage, level):
    """The fewest marks that give a Wilks bound at all: the largest mark works once coverage^n <= 1 - level."""
    return int(np.ceil(np.log(1 - level) / np.log(coverage)))


# ---------------------------------------------------------------- clustering

def icc(x, g):
    """One-way ANOVA intraclass correlation, ICC(1): the share of the variance that lies between rounds.

    Uses the adjusted mean round size n0 for unequal rounds (Donner 1986). Clipped at 0.
    """
    sums, sizes = _cluster_sums(x, g)
    groups, n = len(sums), sizes.sum()
    if groups < 2 or n <= groups:
        return np.nan
    means = sums / sizes
    grand = x.mean()
    msb = np.sum(sizes * (means - grand) ** 2) / (groups - 1)
    msw = np.sum((x - means[g]) ** 2) / (n - groups)
    n0 = (n - np.sum(sizes ** 2) / n) / (groups - 1)
    value = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else np.nan
    return max(value, 0.0)


def design_effect(x, g):
    """Kish's design effect 1 + (m - 1) * ICC, with m the average round size: how many times wider than
    the naive one the variance of the mean really is. n / design effect is the effective number of marks."""
    _, sizes = _cluster_sums(x, g)
    rho = icc(x, g)
    return 1 + (sizes.mean() - 1) * rho if not np.isnan(rho) else np.nan


# ---------------------------------------------------------------- what the app shows

def describe(values, clusters=None):
    """The stats to read beside the intervals: how much data, where the middle is, how wide and how skewed."""
    x, g = _prepare(values, clusters)
    if len(x) == 0:
        return {}
    deff = design_effect(x, g)
    return {
        "marks": len(x),
        "rounds": int(g.max() + 1),
        "mean": x.mean(),
        "median": _quantile(x, 0.5),
        "trimmed_mean": stats.trim_mean(x, 0.2),
        "sd": x.std(ddof=1) if len(x) > 1 else np.nan,
        "iqr": _quantile(x, 0.75) - _quantile(x, 0.25),
        "mad": stats.median_abs_deviation(x, scale="normal"),
        "p90": _quantile(x, 0.90),
        "p95": _quantile(x, 0.95),
        "exact": float(np.mean(x == 0)),
        "skewness": stats.skew(x) if len(x) > 2 else np.nan,
        "icc": icc(x, g),
        "design_effect": deff,
        "effective_marks": len(x) / deff if deff and not np.isnan(deff) else np.nan,
    }


def intervals(values, clusters=None, levels=LEVELS, reps=REPS, seed=0, coverage=0.90):
    """Every method's interval at every level, as a table: method, target, level, estimate, low, high.

    clusters: the round each value came from (full_code). Without it, marks are resampled one by one.
    One-sided bounds (the 90th percentile rows) leave low empty.
    """
    x, g = _prepare(values, clusters)
    if len(x) < 2:
        return pd.DataFrame(columns=["key", "method", "target", "level", "estimate", "low", "high", "assumes"])
    rng = np.random.default_rng(seed)
    mean, median, upper = x.mean(), _quantile(x, 0.5), _quantile(x, coverage)
    boot_mean = _bootstrap_stats(x, g, "mean", reps, rng)
    jack_mean = _jackknife(x, g, "mean")
    boot_median = _bootstrap_stats(x, g, 0.5, reps, rng)
    boot_upper = _bootstrap_stats(x, g, coverage, reps, rng)

    rows = []
    for level in levels:
        found = {
            "t": (mean, *t_interval(x, level)),
            "cluster_t": (mean, *cluster_t_interval(x, g, level)),
            "boot_pct": (mean, *_percentile_interval(boot_mean, level)),
            "boot_bca": (mean, *_bca_interval(boot_mean, mean, jack_mean, level)),
            "median_os": (median, *quantile_ci(x, 0.5, level)),
            "median_boot": (median, *_percentile_interval(boot_median, level)),
            "wilks": (upper, np.nan, tolerance_upper(x, coverage, level)),
            "p90_boot": (upper, np.nan, np.quantile(boot_upper, level)),
        }
        for key, (estimate, low, high) in found.items():
            method = METHODS[key]
            target = method.target.replace("90th", f"{coverage * 100:.0f}th")
            rows.append({"key": key, "method": method.name, "target": target, "level": level,
                         "estimate": estimate, "low": max(low, 0.0) if not np.isnan(low) else np.nan,
                         "high": high, "assumes": method.assumes})
    return pd.DataFrame(rows)
