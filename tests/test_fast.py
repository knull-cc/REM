"""The fast engine must reproduce the reference. Run: python tests/test_fast.py

Runs on the NumPy backend, and also on PyTorch (CUDA if present) when torch is
installed. Run this on the experiment machine before any experiment.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rem import fast, reference as R, xp as backends  # noqa: E402

K_GRID = (2, 4)
REFIT = 16
CONFIGS = ((24, 12), (8, 20))   # (lookback, horizon): H <= L and H > L


def backend_list():
    found = [backends.NumpyBackend()]
    if backends.torch is not None:
        found.append(backends.get_backend("torch"))
    return found


def series(seed, n=420):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (np.sin(2 * np.pi * t / 17) + 0.5 * np.sin(2 * np.pi * t / 5 + 1)
            + 0.05 * np.cumsum(rng.normal(size=n)) + 0.3 * rng.normal(size=n))


def backbone(z, s, lookback, horizon):
    """Deterministic stand-in for a frozen backbone; reads z[s-lookback:s] only."""
    window = z[s - lookback:s]
    return 0.8 * window.mean() + 0.2 * np.resize(window[::-1], horizon)


def build(z, lookback, horizon, query_start=300, query_stop=360, train_stop=230):
    first, last = lookback, len(z) - horizon
    f = np.stack([backbone(z, s, lookback, horizon) for s in range(first, last + 1)])
    cache = R.Cache(z=z, f=f, first=first, lookback=lookback)
    layout = fast.Layout(first, train_stop, query_start, query_stop, lookback, horizon)
    return cache, layout


def reference_corrections(cache, layout, queries):
    """{(variant, K): (len(queries), H)} from the slow reference; NaN rows where
    the memory holds fewer than K entries (the fast engine returns zeros there)."""
    L, H, first = layout.lookback, layout.horizon, cache.first
    lowd = first + H
    history = list(range(lowd, layout.query_stop))
    ridge_all = dict(zip(history, R.ridge_corrections(cache, history, refit=REFIT)))
    stream_low = max(layout.query_start, lowd)
    stream_queries = [t for t in queries if t >= stream_low]
    ridge_stream = dict(zip(stream_queries, R.ridge_corrections(
        cache, stream_queries, low=stream_low, refit=REFIT, anchor=stream_low)))

    def both(s):
        return np.concatenate([R.input_key(cache, s), R.diagonal_key(cache, s)])

    def after_ridge(s, now):
        return R.residual(cache, s, now) - ridge_all[s]

    specs = {
        "static": dict(high=layout.train_stop),
        "stream-only": dict(low=layout.query_start),
        "stream": dict(),
        "key-forecast": dict(key_of=lambda s: R.forecast_key(cache, s)),
        "key-diagonal": dict(key_of=lambda s: R.diagonal_key(cache, s), low=lowd),
        "key-input+diagonal": dict(key_of=both, low=lowd),
        "key-oracle": dict(key_of=lambda s: R.true_residual(cache, s) / R.scale(cache, s)),
        "stream-post-ridge": dict(value_of=after_ridge, low=lowd),
    }
    if H > L:
        specs["stream-stepwise"] = dict(stepwise=True, min_gap=L, block=L)
    out = {}
    for name, options in specs.items():
        for k in K_GRID:
            rows = []
            for t in queries:
                try:
                    rows.append(R.retrieval_correction(cache, t, k, **options))
                except AssertionError:
                    rows.append(np.full(H, np.nan))
            out[(name, k)] = np.stack(rows)
    out[("ridge", 1)] = np.stack([ridge_all[t] for t in queries])
    out[("ridge-stream-only", 1)] = np.stack(
        [ridge_stream.get(t, np.zeros(H)) for t in queries])
    out[("diagonal-direct", 1)] = np.stack([R.error_diagonal(cache, t) for t in queries])
    out[("revision", 1)] = np.stack([R.forecast_revision(cache, t) for t in queries])
    return out


def fast_corrections(xp, cache, layout, batch=13):
    state = fast.VariableState(xp, cache.z, cache.f, layout, refit=REFIT)
    a0, b0 = layout.query_start - layout.first, layout.query_stop - layout.first
    parts = {}
    for a in range(a0, b0, batch):
        for name, d in state.corrections(a, min(a + batch, b0), K_GRID, seed=3).items():
            parts.setdefault(name, []).append(xp.to_numpy(d))
    return {name: np.concatenate(rows) for name, rows in parts.items()}


def test_fast_matches_reference():
    for xp in backend_list():
        for lookback, horizon in CONFIGS:
            cache, layout = build(series(11), lookback, horizon)
            queries = list(range(layout.query_start, layout.query_stop))
            want = reference_corrections(cache, layout, queries)
            got = fast_corrections(xp, cache, layout)
            assert set(want) <= set(got), set(want) - set(got)
            for name, expected in want.items():
                short = np.isnan(expected).any(axis=1)
                tag = f"{xp.name} L={lookback} H={horizon} {name}"
                assert not got[name][short].any(), tag
                np.testing.assert_allclose(got[name][~short], expected[~short],
                                           rtol=2e-3, atol=2e-4, err_msg=tag)
            assert np.isnan(want[("stream-only", 4)]).any(), "test must cover short memories"
            assert (("stream-stepwise", 2) in got) == (horizon > lookback)


def test_fast_does_not_depend_on_the_future():
    """Rewrite everything after the last query's origin: nothing may change,
    except the oracle key, which uses the answer by design."""
    for xp in backend_list():
        for lookback, horizon in CONFIGS:
            z = series(12)
            cache, layout = build(z, lookback, horizon)
            t0 = layout.query_stop - 1
            before = fast_corrections(xp, cache, layout)
            poisoned = z.copy()
            poisoned[t0:] = np.random.default_rng(0).normal(scale=30, size=len(z) - t0)
            cache2, _ = build(poisoned, lookback, horizon)
            np.testing.assert_array_equal(cache.f[:t0 - cache.first + 1],
                                          cache2.f[:t0 - cache.first + 1])
            after = fast_corrections(xp, cache2, layout)
            last = layout.query_stop - layout.query_start - 1
            for name in before:
                same = np.array_equal(before[name][last], after[name][last])
                assert same != (name[0] == "key-oracle"), (xp.name, lookback, horizon, name)


def test_random_control_stays_inside_the_memory():
    """A random draw must only ever read admissible records."""
    xp = backends.NumpyBackend()
    for lookback, horizon in CONFIGS:
        cache, layout = build(series(13), lookback, horizon)
        state = fast.VariableState(xp, cache.z, cache.f, layout, refit=REFIT)
        gap = max(lookback, horizon)
        a, b = layout.query_start - layout.first, layout.query_stop - layout.first
        marker = np.arange(state.n, dtype=np.float32)[:, None] * state.sigma
        state.normalized = np.repeat(marker, horizon, axis=1)   # value = origin offset
        got = state.corrections(a, b, (1,), seed=5)
        newest = got[("stream-random", 1)][:, 0] / state.sigma[a:b, 0]
        assert (np.round(newest) <= np.arange(a, b) - gap).all()
        static = got[("static-random", 1)][:, 0] / state.sigma[a:b, 0]
        assert (np.round(static) < layout.train_stop - layout.first).all()


def test_closed_form_pair():
    rng = np.random.default_rng(1)
    q, d = rng.normal(size=500), rng.normal(size=500)
    for a_true, b_true in ((0.3, 0.6), (1.7, 0.2), (-0.5, 0.4)):
        e = a_true * q + b_true * d + 0.01 * rng.normal(size=500)
        a, b = fast.closed_form_pair(q @ q, d @ d, q @ d, q @ e, d @ e)
        grid = np.linspace(0, 1, 101)
        best = min(((e - x * q - y * d) ** 2).sum() for x in grid for y in grid)
        assert ((e - a * q - b * d) ** 2).sum() <= best + 1e-9
        assert 0 <= a <= 1 and 0 <= b <= 1


if __name__ == "__main__":
    print("backends:", [xp.name for xp in backend_list()])
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok ", test.__name__)
    print(f"{len(tests)} passed")
