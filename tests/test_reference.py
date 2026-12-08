"""Synthetic checks of the REM reference. Run: python tests/test_reference.py"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rem import reference as R  # noqa: E402

L, H = 24, 12


def backbone(z, s, lookback, horizon):
    """A deterministic 'frozen backbone' that only reads z[s-lookback:s]."""
    window = z[s - lookback:s]
    return 0.9 * window.mean() + 0.1 * np.resize(window[::-1], horizon)


def make_cache(z, lookback=L, horizon=H):
    first, last = lookback, len(z) - horizon
    f = np.stack([backbone(z, s, lookback, horizon) for s in range(first, last + 1)])
    return R.Cache(z=z, f=f, first=first, lookback=lookback)


def all_corrections(cache, queries, train_end):
    rng = lambda: np.random.default_rng(7)
    diag = lambda s: R.diagonal_key(cache, s)
    lowd = cache.first + cache.horizon
    out = {
        "static": [R.retrieval_correction(cache, t, 4, high=train_end) for t in queries],
        "stream": [R.retrieval_correction(cache, t, 4) for t in queries],
        "random": [R.retrieval_correction(cache, t, 4, rng=rng()) for t in queries],
        "stepwise": [R.retrieval_correction(cache, t, 4, stepwise=True, min_gap=1)
                     for t in queries],
        "diag_key": [R.retrieval_correction(cache, t, 4, key_of=diag, low=lowd)
                     for t in queries],
        "ridge": list(R.ridge_corrections(cache, queries)),
    }
    return {name: np.stack(rows) for name, rows in out.items()}


def test_no_dependence_on_the_future():
    """Rewriting z[t0:] must not change any correction issued at t <= t0.

    Run with H <= L and with H > L: the binding constraint differs.
    """
    for lookback, horizon in ((L, H), (8, 20)):
        rng = np.random.default_rng(0)
        z = np.cumsum(rng.normal(size=400)) * 0.1 + np.sin(np.arange(400) / 5)
        t0, train_end = 300, 200
        queries = list(range(260, t0 + 1))
        before = all_corrections(make_cache(z, lookback, horizon), queries, train_end)
        poisoned = z.copy()
        poisoned[t0:] = rng.normal(scale=50, size=len(z) - t0)
        after = all_corrections(make_cache(poisoned, lookback, horizon), queries, train_end)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name],
                                          err_msg=f"{name} L={lookback} H={horizon}")


def test_pool_boundaries():
    """The newest admissible origin is exactly t - max(L, H); step pools add
    only origins whose lead h is revealed."""
    rng = np.random.default_rng(8)
    for lookback, horizon in ((L, H), (8, 20)):
        cache = make_cache(rng.normal(size=300), lookback, horizon)
        t = 200
        pool = R.full_pool(cache, t)
        assert pool[0] == cache.first and pool[-1] == t - max(lookback, horizon)
        assert all(np.isfinite(R.residual(cache, s, t)).all() for s in pool[-3:])
        assert np.isnan(R.residual(cache, t - horizon + 1, t)[-1])
        for h in (0, horizon // 2, horizon - 1):
            step = R.step_pool(cache, t, h, min_gap=1)
            assert step[-1] == t - 1 - h
            assert R.revealed(step[-1], h, t) and not R.revealed(step[-1] + 1, h, t)
        assert R.full_pool(cache, t, high=150)[-1] == 149


def test_error_diagonal_definition():
    rng = np.random.default_rng(1)
    cache = make_cache(rng.normal(size=200))
    t = 150
    d = R.error_diagonal(cache, t)
    for h in range(H):
        s = t - 1 - h
        assert s + h == t - 1 and R.revealed(s, h, t) and not R.revealed(s, h, t - 1)
        np.testing.assert_allclose(d[h], R.true_residual(cache, s)[h])


def test_residual_reveals_one_lead_per_step():
    rng = np.random.default_rng(2)
    cache = make_cache(rng.normal(size=200))
    s = 100
    for t in range(s, s + H + 3):
        seen = R.residual(cache, s, t)
        assert np.isfinite(seen).sum() == min(H, t - s)
        np.testing.assert_allclose(seen[:min(H, t - s)],
                                   R.true_residual(cache, s)[:min(H, t - s)])


def test_stepwise_equals_full_when_horizon_not_longer_than_lookback():
    """With min_gap = L and H <= L the two write rules coincide."""
    rng = np.random.default_rng(3)
    cache = make_cache(rng.normal(size=300))
    for t in (200, 250):
        np.testing.assert_allclose(
            R.retrieval_correction(cache, t, 4),
            R.retrieval_correction(cache, t, 4, stepwise=True, min_gap=L))


def test_ridge_matches_direct_solution():
    rng = np.random.default_rng(4)
    cache = make_cache(rng.normal(size=300))
    t, lam = 250, 1.0
    pairs = range(cache.first + H, t - H + 1)
    D = np.stack([R.error_diagonal(cache, s) for s in pairs])
    E = np.stack([R.true_residual(cache, s) for s in pairs])
    W = np.linalg.solve(lam * np.eye(H) + D.T @ D, D.T @ E)
    np.testing.assert_allclose(R.ridge_corrections(cache, [t], lam)[0],
                               R.error_diagonal(cache, t) @ W, atol=1e-9)


def test_stream_fixes_a_recurring_error_that_static_memory_never_saw():
    """A new regime appears after training; only the streaming memory learns it."""
    n, period, train_end = 1400, 24, 500
    time = np.arange(n)
    base = np.sin(2 * np.pi * time / period)
    extra = 0.8 * np.sin(4 * np.pi * time / period + 0.5)
    day = time // period
    new_regime = (time >= train_end) & (day % 2 == 0)
    rng = np.random.default_rng(5)
    z = base + new_regime * extra + 0.01 * rng.normal(size=n)

    first, last = L, n - H
    # The frozen backbone knows the base cycle only.
    f = np.stack([base[s:s + H] for s in range(first, last + 1)])
    cache = R.Cache(z=z, f=f, first=first, lookback=L)

    queries = list(range(1000, 1300, 7))
    e = np.stack([R.true_residual(cache, t) for t in queries])
    mse = {"S0": float((e ** 2).mean())}
    draws = np.random.default_rng(6)
    variants = {
        "static": lambda t: R.retrieval_correction(cache, t, 8, high=train_end - H),
        "stream": lambda t: R.retrieval_correction(cache, t, 8),
        "random": lambda t: R.retrieval_correction(cache, t, 8, rng=draws),
    }
    for name, fn in variants.items():
        d = np.stack([fn(t) for t in queries])
        lam = R.closed_form_lambda(d, e)
        mse[name] = float(((e - lam * d) ** 2).mean())
    assert mse["stream"] < 0.3 * mse["S0"], mse
    assert mse["static"] > 0.9 * mse["S0"], mse
    assert mse["random"] > 0.6 * mse["S0"], mse


def test_closed_form_lambda_is_clipped():
    d = np.array([1.0, -2.0, 0.5])
    assert R.closed_form_lambda(d, 3 * d) == 1.0
    assert R.closed_form_lambda(d, -d) == 0.0
    assert abs(R.closed_form_lambda(d, 0.4 * d) - 0.4) < 1e-12
    assert R.closed_form_lambda(np.zeros(3), d) == 0.0


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok ", test.__name__)
    print(f"{len(tests)} passed")
