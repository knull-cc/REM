"""Batched REM engine for one variable. Runs on NumPy or PyTorch via rem/xp.py.

Everything here must agree with rem/reference.py; tests/test_fast.py checks it
on synthetic data, including the "rewrite the future" causality test.

Coordinates: arrays are indexed by origin offset i = t - first. A query batch
is the offset range [a, b). Every memory is a range of offsets [low, high)
further cut, per query row, at the newest admissible offset i - gap.
"""
from dataclasses import dataclass, fields

import numpy as np

from .reference import EPS

KEYS = ("input", "input-raw", "forecast", "diagonal", "input+diagonal", "oracle")
MEMORIES = ("train", "val", "trainval", "oos", "all")
VALUES = ("residual", "future", "post-ridge")
SINGLES = ("ridge", "ridge-oos", "diagonal-direct", "revision")


@dataclass(frozen=True)
class Layout:
    """Origins in absolute timeline coordinates (origin = first target index)."""

    first: int        # first origin with a forecast (>= lookback)
    train_stop: int   # one past the last origin whose target lies in training
    val_start: int    # first validation origin
    val_stop: int     # one past the last validation origin
    query_start: int  # first query origin of the evaluated segment
    query_stop: int   # one past its last query origin; nothing later is read
    lookback: int
    horizon: int


@dataclass(frozen=True)
class Variant:
    """One row of an experiment table.

    The first block of fields decides what is retrieved (used by the engine);
    `weight` and `stack` decide how the correction is applied (used by
    rem/evaluate.py). Two variants that differ only in the second block share
    one retrieval.
    """

    name: str
    key: str = "input"        # one of KEYS, or "random"
    memory: str = "all"       # train: training origins only (static)
    #                           val: validation origins only, frozen afterwards
    #                           trainval: training + validation, frozen afterwards
    #                           oos: validation onwards, streaming (out-of-sample only)
    #                           all: everything revealed so far, streaming
    window: int = 0           # > 0: only the newest `window` admissible origins
    value: str = "residual"   # residual | future | post-ridge
    scaled: bool = True       # rescale by the input std of record and query
    stepwise: bool = False    # block-wise writing with blocks of `lookback` leads
    latest: bool = False      # distance ties go to the newest origin
    weight: str = "closed"    # closed: one closed-form weight | one: weight 1
    #                           lead: one closed-form weight per lead bucket
    stack: bool = False       # apply together with the ridge correction

    def retrieval(self):
        """The fields that determine the retrieved correction."""
        return tuple(getattr(self, f.name) for f in fields(self)
                     if f.name not in ("name", "weight", "stack"))


class VariableState:
    """Device arrays of one variable, restricted to origins < layout.query_stop."""

    def __init__(self, xp, z, f, layout, variants, singles=(), ridge_lam=1.0,
                 refit=256, eps=EPS):
        self.xp, self.layout = xp, layout
        self.variants, self.singles = tuple(variants), tuple(singles)
        L, H = layout.lookback, layout.horizon
        n = layout.query_stop - layout.first
        assert layout.first >= L and n > 0 and f.shape[1] == H and len(f) >= n
        assert all(s in SINGLES for s in self.singles)
        self.n = n
        # The last value read is z[query_stop - 1 + H - 1]: the final target of
        # the last query. Nothing after the evaluated segment is touched.
        zt = xp.array(z[:layout.query_stop - 1 + H], "float32")
        self.forecast = xp.array(f[:n], "float32")
        inputs = xp.windows(zt, L)[layout.first - L:layout.first - L + n]
        self.mean, self.sigma = xp.mean_std(inputs, eps)
        target = xp.windows(zt, H)[layout.first:layout.first + n]
        self.error = target - self.forecast

        used_keys = {v.key for v in self.variants}
        used_values = {(v.value, v.scaled) for v in self.variants}
        need_ridge = ("post-ridge" in {v.value for v in self.variants}
                      or any(v.stack for v in self.variants) or "ridge" in self.singles)
        need_diagonal = (need_ridge or "ridge-oos" in self.singles
                         or "diagonal-direct" in self.singles
                         or any("diagonal" in k for k in used_keys))

        self.diagonal = self.revision = self.ridge_all = self.ridge_oos = None
        if need_diagonal:
            # Error diagonal D[i][h] = z[t-1] - f[t-1-h][h]; defined for i >= H.
            offsets, leads = xp.arange(n), xp.arange(H)
            rows = xp.clamp_min(offsets[:, None] - 1 - leads[None, :], 0)
            newest = zt[layout.first - 1:layout.first - 1 + n]
            self.diagonal = newest[:, None] - self.forecast[rows, leads[None, :]]
            self.diagonal[:H] = 0.0
        if "revision" in self.singles:
            # Forecast revision f[t][h] - f[t-1][h+1]; needs no ground truth.
            self.revision = xp.zeros((n, H), "float32")
            if H > 1 and n > 1:
                self.revision[1:, :H - 1] = self.forecast[1:, :H - 1] - self.forecast[:-1, 1:]
        if need_ridge:
            self.ridge_all = self._ridge(H, n, H, ridge_lam, refit)
        if "ridge-oos" in self.singles:
            v0 = layout.val_start - layout.first
            self.ridge_oos = self._ridge(v0, n, max(v0, H), ridge_lam, refit)

        self.values = {}
        for value, scaled in used_values:
            if value == "residual":
                stored = self.error
            elif value == "post-ridge":
                stored = self.error - self.ridge_all
            else:                                   # the record's own future
                stored = target - self.mean if scaled else target
            self.values[(value, scaled)] = stored / self.sigma if scaled else stored * 1.0

        self.keys = {}
        if "input" in used_keys or "input+diagonal" in used_keys:
            self.keys["input"] = (inputs - self.mean) / self.sigma
        if "input-raw" in used_keys:
            self.keys["input-raw"] = inputs * 1.0
        if "forecast" in used_keys:
            f_mean, f_std = xp.mean_std(self.forecast, eps)
            self.keys["forecast"] = (self.forecast - f_mean) / f_std
        if "diagonal" in used_keys or "input+diagonal" in used_keys:
            self.keys["diagonal"] = self.diagonal / self.sigma
        if "input+diagonal" in used_keys:
            self.keys["input+diagonal"] = xp.cat([self.keys["input"], self.keys["diagonal"]])
        if "oracle" in used_keys:                   # diagnostic ceiling: uses the answer
            self.keys["oracle"] = self.error / self.sigma
        if xp.name == "numpy":
            # Single-precision BLAS can round duplicate dot products differently
            # in its vectorized loop and its tail. Widen the key arithmetic so
            # identical candidates reach the same float32 score for tie-breaking.
            self.keys = {name: xp.f64(key) for name, key in self.keys.items()}
        self.norms = {name: (k * k).sum(1) for name, k in self.keys.items()}

    def _ridge(self, start, stop, low, lam, refit):
        """Block-refit cumulative ridge; see reference.ridge_corrections."""
        xp, H = self.xp, self.layout.horizon
        out = xp.zeros((self.n, H), "float32")
        s, t, nxt = lam * xp.eye(H), xp.zeros((H, H), "float64"), low
        for a in range(max(start, low), stop, refit):
            b = min(a + refit, stop)
            upto = a - H + 1                      # pairs j <= a - H are matured
            if upto > nxt:
                d = xp.f64(self.diagonal[nxt:upto])
                s = s + d.T @ d
                t = t + d.T @ xp.f64(self.error[nxt:upto])
                nxt = upto
            if nxt > low:
                out[a:b] = xp.f32(xp.f64(self.diagonal[a:b]) @ xp.solve(s, t))
        return out

    def _bounds(self, variant):
        lay = self.layout
        train, v0, v1 = (x - lay.first for x in (lay.train_stop, lay.val_start, lay.val_stop))
        low, high = {"train": (0, train), "val": (v0, v1), "trainval": (0, v1),
                     "oos": (v0, self.n), "all": (0, self.n)}[variant.memory]
        if variant.value == "post-ridge" or "diagonal" in variant.key:
            low = max(low, lay.horizon)           # the diagonal needs H earlier origins
        return low, min(high, self.n)

    def _blocks(self, variant):
        """(first lead, last lead + 1, gap) groups sharing one neighbour set."""
        L, H = self.layout.lookback, self.layout.horizon
        if not variant.stepwise:
            return [(0, H, max(L, H))]
        return [(h, min(h + L, H), max(L, min(h + L, H))) for h in range(0, H, L)]

    def skipped(self, variant):
        """Step-wise writing equals full writing when H <= L (see step_pool)."""
        return variant.stepwise and self.layout.horizon <= self.layout.lookback

    def single(self, name, a, b):
        return {"ridge": self.ridge_all, "ridge-oos": self.ridge_oos,
                "diagonal-direct": self.diagonal, "revision": self.revision}[name][a:b]

    def corrections(self, a, b, k_grid, seed=0):
        """Corrections for query offsets [a, b).

        Returns {(variant name, K): array (b - a, H)} plus the requested single
        corrections under K = 1. A query with fewer than K admissible memory
        entries gets a zero correction for that K.
        """
        xp, lay = self.xp, self.layout
        H, kmax = lay.horizon, max(k_grid)
        rows = np.arange(a, b)
        sigma_q = self.sigma[a:b]
        order, done = {}, {}
        out = {(name, 1): self.single(name, a, b) for name in self.singles}
        for variant in self.variants:
            if self.skipped(variant):
                continue
            signature = variant.retrieval()
            if signature in done:                  # same retrieval, other weighting
                for k in k_grid:
                    out[(variant.name, k)] = done[signature][k]
                continue
            values = self.values[(variant.value, variant.scaled)]
            low, high = self._bounds(variant)
            result = {k: xp.zeros((b - a, H), "float32") for k in k_grid}
            for h0, h1, gap in self._blocks(variant):
                cutoff = np.minimum(rows - gap, high - 1)   # newest admissible offset
                floor = np.full(b - a, low)
                if variant.window:
                    floor = np.maximum(floor, cutoff - variant.window + 1)
                count = np.clip(cutoff + 1 - floor, 0, None)
                width = int(cutoff.max()) + 1      # candidates are offsets [0, width)
                if width <= low or count.max() == 0:
                    continue
                if variant.key == "random":
                    stream = [seed, sum(map(ord, variant.name)), a, h0]
                    draw = np.random.default_rng(stream).random((b - a, kmax))
                    draw = floor[:, None] + np.floor(draw * np.maximum(count, 1)[:, None])
                    chosen = xp.array(draw, "int64")
                else:
                    slot = (variant.key, variant.latest)
                    if slot not in order:          # shared by variants with this key
                        full = b - lay.lookback
                        q = self.keys[variant.key][a:b]
                        distance = (self.norms[variant.key][None, :full]
                                    - 2.0 * (q @ self.keys[variant.key][:full].T))
                        index = xp.arange(full)
                        order[slot] = xp.order_key(
                            distance, full - 1 - index if variant.latest else index)
                    candidate = xp.arange(width)[None, :]
                    blocked = ((candidate < xp.array(floor, "int64")[:, None])
                               | (candidate > xp.array(cutoff, "int64")[:, None]))
                    key = xp.mask_fill(order[slot][:, :width], blocked)
                    chosen = xp.smallest(key, min(kmax, width))
                cumulative = values[:, h0:h1][chosen].cumsum(1)
                for k in k_grid:
                    if k > cumulative.shape[1]:
                        continue
                    enough = xp.array(count >= k, "float32")[:, None]
                    mean = cumulative[:, k - 1] / k
                    if variant.scaled:
                        mean = mean * sigma_q
                    if variant.value == "future":   # retrieved future -> correction
                        level = self.mean[a:b] if variant.scaled else 0.0
                        mean = mean + level - self.forecast[a:b, h0:h1]
                    result[k][:, h0:h1] = mean * enough
            done[signature] = result
            for k in k_grid:
                out[(variant.name, k)] = result[k]
        return out


def closed_form_pair(qq, dd, qd, qe, de):
    """(a, b) in [0, 1]^2 minimising |e - a*q - b*d|^2 from the five inner products."""
    def loss(a, b):
        return -2 * a * qe - 2 * b * de + a * a * qq + b * b * dd + 2 * a * b * qd

    def clip(x):
        return float(min(1.0, max(0.0, x)))

    candidates = []
    det = qq * dd - qd * qd
    if det > 1e-12 * max(qq * dd, 1e-300):
        a, b = (qe * dd - de * qd) / det, (de * qq - qe * qd) / det
        if 0 <= a <= 1 and 0 <= b <= 1:
            return float(a), float(b)
    for a in (0.0, 1.0):
        candidates.append((a, clip((de - a * qd) / dd) if dd > 0 else 0.0))
    for b in (0.0, 1.0):
        candidates.append((clip((qe - b * qd) / qq) if qq > 0 else 0.0, b))
    return min(candidates, key=lambda pair: loss(*pair))
