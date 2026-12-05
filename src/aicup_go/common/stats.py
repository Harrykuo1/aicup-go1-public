"""Paired comparisons for the benchmark.

Always compare two methods on the same questions. When questions share a player or a candidate
pool they are not independent, so resample whole groups (``groups``) rather than questions.
``strata`` (e.g. the player's level) keeps each stratum's number of groups fixed.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    mean_diff: float  # mean of (b - a): positive means b is better
    low: float
    high: float
    n_units: int  # number of resampled units (questions or groups)
    se: float = float("nan")  # standard deviation of the bootstrap means


def paired_bootstrap(a, b, groups=None, n_boot: int = 10_000, seed: int = 0,
                     ci: float = 0.95, chunk: int = 1_000, strata=None) -> BootstrapResult:
    """Percentile bootstrap CI for the mean per-question difference ``b - a``.

    ``strata`` gives one label per question; every group must lie in a single stratum, and each
    replicate draws, within each stratum, as many groups as it has.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("a and b must be non-empty 1-D arrays of the same length")
    diff = b - a
    if groups is None:
        groups = np.arange(len(diff))
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse).astype(np.float64)
    n_units = len(sums)
    if strata is None:
        members = [np.arange(n_units)]
    else:
        labels, s_inv = np.unique(np.asarray(strata), return_inverse=True)
        group_stratum = np.full(n_units, -1)
        group_stratum[inverse] = s_inv
        if np.any(np.bincount(inverse * len(labels) + s_inv, minlength=n_units * len(labels))
                  .reshape(n_units, len(labels)).astype(bool).sum(axis=1) != 1):
            raise ValueError("every group must lie in exactly one stratum")
        members = [np.flatnonzero(group_stratum == k) for k in range(len(labels))]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        m = min(start + chunk, n_boot) - start
        tot_s = np.zeros(m)
        tot_c = np.zeros(m)
        for mem in members:
            idx = mem[rng.integers(0, len(mem), size=(m, len(mem)))]
            tot_s += sums[idx].sum(axis=1)
            tot_c += counts[idx].sum(axis=1)
        boot[start:start + m] = tot_s / tot_c
    tail = (1 - ci) / 2
    low, high = np.quantile(boot, [tail, 1 - tail])
    return BootstrapResult(float(diff.mean()), float(low), float(high), n_units,
                           float(boot.std(ddof=1)))


def minimum_detectable_effect(sd_diff: float, n: int, alpha: float = 0.05,
                              power: float = 0.8) -> float:
    """Smallest true mean difference a two-sided paired test detects with the given power.

    Assumes ``n`` independent units; with grouped data use the number of groups and the SD of
    group-level differences.
    """
    z = NormalDist()
    return (z.inv_cdf(1 - alpha / 2) + z.inv_cdf(power)) * sd_diff / n ** 0.5
