import os

import numpy as np
import pytest

from aicup_go.common.repro import (
    derive_seed,
    env_snapshot,
    git_state,
    require_hash_seed,
    seed_everything,
)
from aicup_go.common.stats import minimum_detectable_effect, paired_bootstrap


def test_derive_seed_is_stable_and_distinct():
    assert derive_seed(7, "bench-v1", 3) == derive_seed(7, "bench-v1", 3)
    assert derive_seed(7, "bench-v1", 3) != derive_seed(7, "bench-v1", 4)
    assert derive_seed(7, "a", "bc") != derive_seed(7, "ab", "c")
    # Pinned value: changing the derivation would silently change every benchmark.
    assert derive_seed(0, "x") == 3152018757
    assert 0 <= derive_seed(123, "y") < 2**32


def test_seed_everything_repeats_numpy_and_python():
    import random

    seed_everything(5)
    first = (random.random(), np.random.rand())
    seed_everything(5)
    assert (random.random(), np.random.rand()) == first


def test_require_hash_seed(monkeypatch):
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    with pytest.raises(RuntimeError):
        require_hash_seed()
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    require_hash_seed()


def test_snapshots():
    snap = env_snapshot()
    assert {"time", "host", "python", "numpy", "gpus", "env"} <= snap.keys()
    state = git_state(os.path.dirname(__file__))
    assert set(state) == {"commit", "branch", "dirty", "untracked"}


def test_bootstrap_identical_methods():
    a = np.random.default_rng(0).random(500)
    r = paired_bootstrap(a, a, n_boot=2000)
    assert r.mean_diff == 0 and r.low == 0 and r.high == 0


def test_bootstrap_detects_shift_and_is_deterministic():
    rng = np.random.default_rng(1)
    a = rng.random(2000)
    b = a + 0.05 + rng.normal(0, 0.1, 2000)
    r1 = paired_bootstrap(a, b, n_boot=3000, seed=3)
    r2 = paired_bootstrap(a, b, n_boot=3000, seed=3)
    assert r1 == r2
    assert r1.low < 0.05 < r1.high
    assert r1.low > 0


def test_group_bootstrap_is_wider_for_correlated_questions():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(100), 20)
    group_effect = rng.normal(0, 0.2, 100)[groups]
    a = np.zeros(2000)
    b = group_effect + rng.normal(0, 0.02, 2000)
    naive = paired_bootstrap(a, b, n_boot=3000)
    grouped = paired_bootstrap(a, b, groups=groups, n_boot=3000)
    assert grouped.n_units == 100
    assert (grouped.high - grouped.low) > 2 * (naive.high - naive.low)


def test_minimum_detectable_effect():
    # (1.96 + 0.84) * 0.2 / sqrt(400) = 0.028
    assert minimum_detectable_effect(0.2, 400) == pytest.approx(0.028, abs=5e-4)


def test_stratified_bootstrap_keeps_strata_and_rejects_mixed_groups():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(60), 5)
    strata = np.repeat(np.arange(60) % 3, 5)  # stratum means differ a lot
    b = strata * 1.0 + rng.normal(0, 0.1, 300)
    a = np.zeros(300)
    plain = paired_bootstrap(a, b, groups=groups, n_boot=2000)
    strat = paired_bootstrap(a, b, groups=groups, strata=strata, n_boot=2000)
    assert strat.mean_diff == plain.mean_diff
    assert strat.se < plain.se / 3
    bad = strata.copy()
    bad[0] = 2
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, groups=groups, strata=bad, n_boot=10)
