"""The fast engine must reproduce the reference. Run: python tests/test_fast.py

Runs on the NumPy backend, and also on PyTorch (CUDA if present) when torch is
installed. Run this on the experiment machine before any experiment.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rem import fast, reference as R, xp as backends  # noqa: E402
from rem.fast import Variant  # noqa: E402

K_GRID = (2, 4)
REFIT = 16
CONFIGS = ((24, 12), (8, 20))   # (lookback, horizon): H <= L and H > L
TRAIN_STOP, VAL = 200, (230, 290)
SEGMENTS = {"validation": VAL, "test": (310, 360)}

VARIANTS = (
    Variant("static", memory="train"),
    Variant("static-random", key="random", memory="train"),
    Variant("val-frozen", memory="val"),
    Variant("trainval-frozen", memory="trainval"),
    Variant("oos", memory="oos"),
    Variant("stream"),
    Variant("stream-random", key="random"),
    Variant("stream-lead-weights", weight="lead"),          # shares the retrieval above
    Variant("window", window=40),
    Variant("unscaled", scaled=False),
    Variant("future", value="future"),
    Variant("future-unscaled", value="future", scaled=False),
    Variant("latest-tie", latest=True),
    Variant("key-raw", key="input-raw"),
    Variant("key-forecast", key="forecast"),
    Variant("key-diagonal", key="diagonal"),
    Variant("key-input+diagonal", key="input+diagonal"),
    Variant("key-oracle", key="oracle"),
    Variant("stepwise", stepwise=True),
    Variant("post-ridge", value="post-ridge"),
)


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


def build(z, lookback, horizon, segment="validation"):
    first, last = lookback, len(z) - horizon
    f = np.stack([backbone(z, s, lookback, horizon) for s in range(first, last + 1)])
    cache = R.Cache(z=z, f=f, first=first, lookback=lookback)
    layout = fast.Layout(first, TRAIN_STOP, VAL[0], VAL[1], *SEGMENTS[segment],
                         lookback, horizon)
    return cache, layout


def reference_corrections(cache, layout, queries):
    """{(variant, K): (len(queries), H)} from the slow reference; NaN rows where
    the memory holds fewer than K entries (the fast engine returns zeros there)."""
    L, H, first = layout.lookback, layout.horizon, cache.first
    lowd = first + H
    history = list(range(lowd, layout.query_stop))
    ridge_all = dict(zip(history, R.ridge_corrections(cache, history, refit=REFIT)))
    oos_low = max(layout.val_start, lowd)
    oos_history = list(range(oos_low, layout.query_stop))
    ridge_oos = dict(zip(oos_history, R.ridge_corrections(
        cache, oos_history, low=oos_low, refit=REFIT, anchor=oos_low)))

    def both(s):
        return np.concatenate([R.input_key(cache, s), R.diagonal_key(cache, s)])

    def after_ridge(s, now):
        return R.residual(cache, s, now) - ridge_all[s]

    v0, v1 = layout.val_start, layout.val_stop
    specs = {
        "static": dict(high=layout.train_stop),
        "val-frozen": dict(low=v0, high=v1),
        "trainval-frozen": dict(high=v1),
        "oos": dict(low=v0),
        "stream": dict(),
        "stream-lead-weights": dict(),
        "window": dict(window=40),
        "unscaled": dict(scaled=False),
        "future": dict(future=True),
        "future-unscaled": dict(future=True, scaled=False),
        "latest-tie": dict(latest=True),
        "key-raw": dict(key_of=lambda s: R.raw_input_key(cache, s)),
        "key-forecast": dict(key_of=lambda s: R.forecast_key(cache, s)),
        "key-diagonal": dict(key_of=lambda s: R.diagonal_key(cache, s), low=lowd),
        "key-input+diagonal": dict(key_of=both, low=lowd),
        "key-oracle": dict(key_of=lambda s: R.true_residual(cache, s) / R.scale(cache, s)),
        "post-ridge": dict(value_of=after_ridge, low=lowd),
    }
    if H > L:
        specs["stepwise"] = dict(stepwise=True, min_gap=L, block=L)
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
    out[("ridge-oos", 1)] = np.stack([ridge_oos[t] for t in queries])
    out[("diagonal-direct", 1)] = np.stack([R.error_diagonal(cache, t) for t in queries])
    out[("revision", 1)] = np.stack([R.forecast_revision(cache, t) for t in queries])
    return out


def fast_corrections(xp, cache, layout, batch=13, variants=VARIANTS):
    state = fast.VariableState(xp, cache.z, cache.f, layout, variants,
                               singles=fast.SINGLES, refit=REFIT)
    a0, b0 = layout.query_start - layout.first, layout.query_stop - layout.first
    parts = {}
    for a in range(a0, b0, batch):
        for name, d in state.corrections(a, min(a + batch, b0), K_GRID, seed=3).items():
            parts.setdefault(name, []).append(xp.to_numpy(d))
    return {name: np.concatenate(rows) for name, rows in parts.items()}


def test_fast_matches_reference():
    saw_short_memory = False
    for xp in backend_list():
        for lookback, horizon in CONFIGS:
            for segment in SEGMENTS:
                cache, layout = build(series(11), lookback, horizon, segment)
                queries = list(range(layout.query_start, layout.query_stop))
                want = reference_corrections(cache, layout, queries)
                got = fast_corrections(xp, cache, layout)
                assert set(want) <= set(got), set(want) - set(got)
                for name, expected in want.items():
                    short = np.isnan(expected).any(axis=1)
                    saw_short_memory |= bool(short.any())
                    tag = f"{xp.name} L={lookback} H={horizon} {segment} {name}"
                    assert not got[name][short].any(), tag
                    np.testing.assert_allclose(got[name][~short], expected[~short],
                                               rtol=2e-3, atol=2e-4, err_msg=tag)
                assert (("stepwise", 2) in got) == (horizon > lookback)
                np.testing.assert_array_equal(got[("stream", 2)],
                                              got[("stream-lead-weights", 2)])
    assert saw_short_memory, "the test must cover queries with too little memory"


def test_ablation_options_change_the_result():
    """Guards against an option that is silently ignored."""
    xp = backends.NumpyBackend()
    cache, layout = build(series(11), 8, 20, "test")
    got = fast_corrections(xp, cache, layout)
    base = got[("stream", 4)]
    for name in ("static", "val-frozen", "trainval-frozen", "oos", "window", "unscaled",
                 "future", "key-raw", "key-forecast", "key-diagonal", "stepwise",
                 "post-ridge", "stream-random"):
        assert not np.allclose(got[(name, 4)], base), name


def test_latest_tie_break_picks_the_newest_duplicate():
    """Identical keys: the default keeps the oldest records, `latest` the newest."""
    xp = backends.NumpyBackend()
    lookback, horizon, n = 8, 4, 200
    z = np.tile(np.arange(4.0), n // 4)                # period 4: many identical inputs
    first = lookback
    f = np.zeros((n - horizon - first + 1, horizon))
    layout = fast.Layout(first, 100, 110, 150, 160, 190, lookback, horizon)
    state = fast.VariableState(xp, z, f, layout, (Variant("old"), Variant("new", latest=True)))
    state.values[("residual", True)] = (
        np.arange(state.n, dtype=np.float32)[:, None] * np.ones((1, horizon), np.float32))
    a = layout.query_start - first
    got = state.corrections(a, a + 1, (1,))
    old = got[("old", 1)][0, 0] / state.sigma[a, 0]
    new = got[("new", 1)][0, 0] / state.sigma[a, 0]
    assert round(float(old)) == a % 4 and round(float(new)) == a - lookback


def test_fast_does_not_depend_on_the_future():
    """Rewrite everything after the last query's origin: nothing may change,
    except the oracle key, which uses the answer by design."""
    for xp in backend_list():
        for lookback, horizon in CONFIGS:
            for segment in SEGMENTS:
                z = series(12)
                cache, layout = build(z, lookback, horizon, segment)
                t0 = layout.query_stop - 1
                before = fast_corrections(xp, cache, layout)
                poisoned = z.copy()
                poisoned[t0:] = np.random.default_rng(0).normal(scale=30, size=len(z) - t0)
                cache2, _ = build(poisoned, lookback, horizon, segment)
                np.testing.assert_array_equal(cache.f[:t0 - cache.first + 1],
                                              cache2.f[:t0 - cache.first + 1])
                after = fast_corrections(xp, cache2, layout)
                last = layout.query_stop - layout.query_start - 1
                for name in before:
                    same = np.array_equal(before[name][last], after[name][last])
                    assert same != (name[0] == "key-oracle"), \
                        (xp.name, lookback, horizon, segment, name)


def test_random_control_stays_inside_the_memory():
    """A random draw must only ever read admissible records."""
    xp = backends.NumpyBackend()
    for lookback, horizon in CONFIGS:
        cache, layout = build(series(13), lookback, horizon, "test")
        state = fast.VariableState(xp, cache.z, cache.f, layout, VARIANTS)
        gap = max(lookback, horizon)
        a, b = layout.query_start - layout.first, layout.query_stop - layout.first
        marker = np.arange(state.n, dtype=np.float32)[:, None]   # stored value = offset
        state.values[("residual", True)] = np.repeat(marker, horizon, axis=1)
        got = state.corrections(a, b, (1,), seed=5)
        newest = got[("stream-random", 1)][:, 0] / state.sigma[a:b, 0]
        assert (np.round(newest) <= np.arange(a, b) - gap).all()
        static = got[("static-random", 1)][:, 0] / state.sigma[a:b, 0]
        assert (np.round(static) < layout.train_stop - layout.first).all()
        frozen = got[("val-frozen", 1)][:, 0] / state.sigma[a:b, 0]
        assert ((np.round(frozen) >= layout.val_start - layout.first)
                & (np.round(frozen) < layout.val_stop - layout.first)).all()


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
