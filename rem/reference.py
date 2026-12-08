"""Slow NumPy reference for REM (Residual Error Memory).

This file is the specification. It handles one variable at a time, uses plain
loops, and is meant to be obviously causal rather than fast. Any GPU
implementation must reproduce its numbers on the synthetic cases in
``tests/test_reference.py`` before it is used for an experiment.

Indexing convention (same as the cached official GTR layout)
-----------------------------------------------------------
``z``      standardized timeline of one variable, shape (T,)
origin t   index of the FIRST target value. The backbone input is z[t-L:t],
           the target is z[t:t+H], the frozen forecast is f[t - first].
``f``      forecasts for the contiguous origins first, first+1, ...,
           shape (n_origins, H)
e[s][h]    z[s+h] - f[s][h], the residual of origin s at lead h (0-based)

Causality rule
--------------
A query at origin t may use z[:t] only. Hence e[s][h] is revealed at t iff
``s + h <= t - 1``; a whole record s is revealed iff ``s <= t - H``.
"""
from dataclasses import dataclass

import numpy as np

EPS = 1e-5


@dataclass(frozen=True)
class Cache:
    """Frozen forecasts of one variable."""

    z: np.ndarray       # (T,)
    f: np.ndarray       # (n_origins, H)
    first: int          # origin of f[0]
    lookback: int       # L

    def __post_init__(self):
        assert self.z.ndim == 1 and self.f.ndim == 2
        assert self.first >= self.lookback
        assert self.first + len(self.f) - 1 + self.horizon <= len(self.z)

    @property
    def horizon(self):
        return self.f.shape[1]

    @property
    def last(self):
        """Last origin that has a forecast."""
        return self.first + len(self.f) - 1

    def forecast(self, s):
        assert self.first <= s <= self.last
        return self.f[s - self.first]


def revealed(s, h, t):
    """True iff residual e[s][h] is known when predicting at origin t."""
    return s + h <= t - 1


def residual(cache, s, t):
    """Residual of origin s as seen at query origin t. Unrevealed leads are NaN."""
    out = np.full(cache.horizon, np.nan)
    known = max(0, min(cache.horizon, t - s))
    if known:
        out[:known] = cache.z[s:s + known] - cache.forecast(s)[:known]
    return out


def scale(cache, s):
    window = cache.z[s - cache.lookback:s]
    return float(np.sqrt(window.var() + EPS))


def input_key(cache, s):
    """z-normalized input window of origin s. Uses z[s-L:s] only."""
    window = cache.z[s - cache.lookback:s]
    return (window - window.mean()) / np.sqrt(window.var() + EPS)


def error_diagonal(cache, t):
    """Error diagonal at origin t (the CED of the EFC paper, arXiv 2610.22872).

    D[h] = z[t-1] - f[t-1-h][h]: every earlier forecast scored on the single
    newest observation z[t-1]. Uses z[:t] and forecasts of origins < t only.
    """
    H = cache.horizon
    assert t - H >= cache.first, "not enough earlier origins for a full diagonal"
    return np.array([cache.z[t - 1] - cache.forecast(t - 1 - h)[h] for h in range(H)])


def diagonal_key(cache, s):
    """Error diagonal divided by the input scale of origin s."""
    return error_diagonal(cache, s) / scale(cache, s)


def full_pool(cache, t, low=None, high=None):
    """Origins whose whole record is revealed and whose input does not overlap.

    low/high optionally restrict the memory (high is exclusive), e.g. to the
    training segment for a static memory.
    """
    gap = max(cache.lookback, cache.horizon)
    lo = cache.first if low is None else max(low, cache.first)
    hi = t - gap + 1 if high is None else min(high, t - gap + 1)
    return np.arange(lo, max(lo, hi))


def step_pool(cache, t, h, min_gap, low=None, high=None, block=1):
    """Origins usable for lead h under step-wise writing.

    A record may be used for lead h as soon as e[s][h] is revealed, i.e.
    s <= t-1-h. min_gap keeps the usual input-overlap exclusion (s <= t-min_gap).
    With block > 1 the leads are grouped into blocks of that many steps and a
    record is used for a block only once the block's LAST lead is revealed
    (coarser, still causal, and much cheaper to compute).
    Note: with min_gap = L and H <= L this equals the full pool, so step-wise
    writing can only matter when H > L or when min_gap < L.
    """
    lo = cache.first if low is None else max(low, cache.first)
    needed = min((h // block + 1) * block, cache.horizon)   # leads that must be revealed
    hi = t - max(min_gap, needed) + 1
    if high is not None:
        hi = min(hi, high)
    return np.arange(lo, max(lo, hi))


def raw_input_key(cache, s):
    """Input window without normalisation (keeps the absolute level)."""
    return cache.z[s - cache.lookback:s].copy()


def nearest(query_key, pool, key_of, k, latest=False):
    """K nearest origins in pool by squared Euclidean distance.

    Ties go to the earlier origin, or to the later one if latest is True.
    """
    assert len(pool) >= k, "memory smaller than K"
    keys = np.stack([key_of(s) for s in pool])
    distance = ((keys - query_key) ** 2).sum(axis=1)
    order = np.lexsort((-pool if latest else pool, distance))
    return pool[order[:k]]


def future_value(cache, s, t):
    """The revealed future of origin s, centred on its own input mean."""
    assert s + cache.horizon <= t, "the whole future of s must be revealed"
    return cache.z[s:s + cache.horizon] - cache.z[s - cache.lookback:s].mean()


def retrieval_correction(cache, t, k, key_of=None, low=None, high=None,
                         rng=None, stepwise=False, min_gap=None, block=1,
                         value_of=None, window=0, scaled=True, future=False,
                         latest=False):
    """Correction d for origin t: scaled mean of K neighbours' residuals.

    key_of   callable origin -> key vector (default: input_key).
    low/high restrict the memory to origins in [low, high).
    window   if > 0, keep only the newest `window` admissible origins.
    rng      if given, neighbours are drawn uniformly from the pool (control).
    stepwise if True, each lead h uses the pool revealed for that lead
             (see step_pool for min_gap and block).
    value_of callable (origin, t) -> residual to store instead of the raw one,
             e.g. the residual left after another correction.
    scaled   divide each stored value by its record's input scale and multiply
             the mean by the query's input scale. False: no rescaling.
    future   store the neighbours' FUTURES instead of their residuals (the
             retrieve-the-future baseline). The retrieved future r is moved to
             the query's level and the correction is d = r - f[t].
    latest   break distance ties towards the newest origin.
    """
    if key_of is None:
        key_of = lambda s: input_key(cache, s)
    if value_of is None:
        value_of = lambda s, now: residual(cache, s, now)
    if future:
        assert not stepwise
        value_of = (lambda s, now: future_value(cache, s, now)) if scaled else \
            (lambda s, now: cache.z[s:s + cache.horizon].copy())
    H = cache.horizon
    sigma_t = scale(cache, t) if scaled else 1.0
    unit = (lambda s: scale(cache, s)) if scaled else (lambda s: 1.0)

    def pick(pool):
        if window:
            pool = pool[-window:]
        if rng is not None:
            return rng.choice(pool, size=k, replace=False)
        return nearest(key_of(t), pool, key_of, k, latest)

    if not stepwise:
        chosen = pick(full_pool(cache, t, low, high))
        rows = np.stack([value_of(s, t) / unit(s) for s in chosen])
        assert np.isfinite(rows).all()
        d = sigma_t * rows.mean(axis=0)
        if future:
            level = cache.z[t - cache.lookback:t].mean() if scaled else 0.0
            d = d + level - cache.forecast(t)
        return d

    gap = cache.lookback if min_gap is None else min_gap
    d = np.empty(H)
    for h in range(H):
        chosen = pick(step_pool(cache, t, h, gap, low, high, block))
        values = np.array([value_of(s, t)[h] / unit(s) for s in chosen])
        assert np.isfinite(values).all()
        d[h] = sigma_t * values.mean()
    return d


def closed_form_lambda(d, e):
    """lambda = clip(sum(d*e) / sum(d*d), 0, 1). d, e: any matching shapes."""
    dd = float(np.sum(d * d))
    return float(np.clip(np.sum(d * e) / dd, 0.0, 1.0)) if dd > 0 else 0.0


class CumulativeRidge:
    """Closed-form cumulative ridge from error diagonal to full residual.

    This is the transport step of EFC WITHOUT its EMA-smoothed reliability and
    WITHOUT its GRU stage. It is a baseline here, not part of REM.
    W = (lam * I + sum D^T D)^-1 (sum D^T E)
    """

    def __init__(self, horizon, lam=1.0):
        self.s = lam * np.eye(horizon)
        self.t = np.zeros((horizon, horizon))
        self.count = 0

    def update(self, diagonal, full_residual):
        assert np.isfinite(full_residual).all(), "only matured pairs may be added"
        self.s += np.outer(diagonal, diagonal)
        self.t += np.outer(diagonal, full_residual)
        self.count += 1

    def predict(self, diagonal):
        if self.count == 0:
            return np.zeros(len(diagonal))
        return diagonal @ np.linalg.solve(self.s, self.t)


def ridge_corrections(cache, queries, lam=1.0, low=None, refit=1, anchor=None):
    """Streaming ridge corrections for increasing query origins.

    With refit = 1 the model used at origin t has been fit on every pair
    (D_s, e_s) with s <= t - H, i.e. on fully matured origins only.
    With refit = R the model is refit only at origins anchor, anchor+R, ...;
    a query uses the model of its block start b <= t, fit on s <= b - H.
    low is the first origin whose pair may be used (default: the first origin
    that has a full error diagonal).
    """
    H = cache.horizon
    start = cache.first + H if low is None else max(low, cache.first + H)
    anchor = start if anchor is None else anchor
    model, nxt, out = CumulativeRidge(H, lam), start, []
    assert list(queries) == sorted(queries) and queries[0] >= anchor
    for t in queries:
        block_start = anchor + (t - anchor) // refit * refit
        while nxt <= block_start - H:
            model.update(error_diagonal(cache, nxt), residual(cache, nxt, block_start))
            nxt += 1
        out.append(model.predict(error_diagonal(cache, t)))
    return np.stack(out)


def forecast_revision(cache, t):
    """f[t][h] - f[t-1][h+1]: how the forecast of z[t+h] changed in one step.

    Needs no ground truth at all. The last lead has no earlier forecast: 0.
    """
    out = np.zeros(cache.horizon)
    out[:-1] = cache.forecast(t)[:-1] - cache.forecast(t - 1)[1:]
    return out


def forecast_key(cache, s):
    """z-normalized forecast of origin s."""
    f = cache.forecast(s)
    return (f - f.mean()) / np.sqrt(f.var() + EPS)


def true_residual(cache, t):
    """Evaluation only: the full residual of origin t (needs z[t:t+H])."""
    return cache.z[t:t + cache.horizon] - cache.forecast(t)
