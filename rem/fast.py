"""Batched REM engine for one variable. Runs on NumPy or PyTorch via rem/xp.py.

Everything here must agree with rem/reference.py; tests/test_fast.py checks it
on synthetic data, including the "rewrite the future" causality test.

Coordinates: arrays are indexed by origin offset i = t - first. A query batch
is the offset range [a, b). All memories are prefixes of the offset axis, so a
memory is described by [low, high) plus a per-row cutoff i - gap.
"""
from dataclasses import dataclass

import numpy as np

from .reference import EPS

KEY_NAMES = ("input", "forecast", "diagonal", "input+diagonal", "oracle")


@dataclass(frozen=True)
class Layout:
    """Origins in absolute timeline coordinates (origin = first target index)."""

    first: int        # first origin with a forecast (>= lookback)
    train_stop: int   # one past the last origin whose target lies in training
    query_start: int  # first query origin of the evaluated segment
    query_stop: int   # one past its last query origin; nothing later is read
    lookback: int
    horizon: int


@dataclass(frozen=True)
class Variant:
    name: str
    key: str                 # one of KEY_NAMES or "random"
    memory: str              # "train", "stream" or "all"
    stepwise: bool = False   # block-wise writing with blocks of `lookback` leads
    post_ridge: bool = False  # store and retrieve residuals left after the ridge


VARIANTS = (
    Variant("static", "input", "train"),
    Variant("static-random", "random", "train"),
    Variant("stream-only", "input", "stream"),
    Variant("stream", "input", "all"),
    Variant("stream-random", "random", "all"),
    Variant("key-forecast", "forecast", "all"),
    Variant("key-diagonal", "diagonal", "all"),
    Variant("key-input+diagonal", "input+diagonal", "all"),
    Variant("key-oracle", "oracle", "all"),
    Variant("stream-stepwise", "input", "all", stepwise=True),
    Variant("stream-post-ridge", "input", "all", post_ridge=True),
)
SINGLES = ("ridge", "ridge-stream-only", "diagonal-direct", "revision")


class VariableState:
    """Device arrays of one variable, restricted to origins < layout.query_stop."""

    def __init__(self, xp, z, f, layout, ridge_lam=1.0, refit=256, eps=EPS,
                 variants=VARIANTS):
        self.xp, self.layout, self.variants = xp, layout, variants
        L, H = layout.lookback, layout.horizon
        n = layout.query_stop - layout.first
        assert layout.first >= L and n > 0 and f.shape[1] == H and len(f) >= n
        self.n = n
        # The last value read is z[query_stop - 1 + H - 1]: the final target of
        # the last query. Nothing after the evaluated segment is touched.
        zt = xp.array(z[:layout.query_stop - 1 + H], "float32")
        forecast = xp.array(f[:n], "float32")
        inputs = xp.windows(zt, L)[layout.first - L:layout.first - L + n]
        mean, self.sigma = xp.mean_std(inputs, eps)
        target = xp.windows(zt, H)[layout.first:layout.first + n]
        self.error = target - forecast
        self.normalized = self.error / self.sigma

        # Error diagonal D[i][h] = z[t-1] - f[t-1-h][h]; defined for i >= H.
        offsets, leads = xp.arange(n), xp.arange(H)
        rows = xp.clamp_min(offsets[:, None] - 1 - leads[None, :], 0)
        newest = zt[layout.first - 1:layout.first - 1 + n]
        self.diagonal = newest[:, None] - forecast[rows, leads[None, :]]
        self.diagonal[:H] = 0.0

        # Forecast revision f[t][h] - f[t-1][h+1]; needs no ground truth.
        self.revision = xp.zeros((n, H), "float32")
        if H > 1 and n > 1:
            self.revision[1:, :H - 1] = forecast[1:, :H - 1] - forecast[:-1, 1:]

        q0 = layout.query_start - layout.first
        self.ridge_all = self._ridge(H, n, H, ridge_lam, refit)
        self.ridge_stream = self._ridge(q0, n, max(q0, H), ridge_lam, refit)
        self.normalized_post = (self.error - self.ridge_all) / self.sigma

        f_mean, f_std = xp.mean_std(forecast, eps)
        keys = {
            "input": (inputs - mean) / self.sigma,
            "forecast": (forecast - f_mean) / f_std,
            "diagonal": self.diagonal / self.sigma,
            "oracle": self.normalized,   # diagnostic ceiling only: uses the answer
        }
        keys["input+diagonal"] = xp.cat([keys["input"], keys["diagonal"]])
        used = {v.key for v in variants if v.key != "random"}
        self.keys = {name: keys[name] for name in used}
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
        low = lay.query_start - lay.first if variant.memory == "stream" else 0
        high = lay.train_stop - lay.first if variant.memory == "train" else self.n
        if variant.post_ridge or "diagonal" in variant.key:
            low = max(low, lay.horizon)           # the diagonal needs H earlier origins
        return low, high

    def _blocks(self, variant):
        """(first lead, last lead + 1, gap) groups sharing one neighbour set."""
        L, H = self.layout.lookback, self.layout.horizon
        if not variant.stepwise:
            return [(0, H, max(L, H))]
        return [(h, min(h + L, H), max(L, min(h + L, H))) for h in range(0, H, L)]

    def corrections(self, a, b, k_grid, seed=0):
        """Corrections for query offsets [a, b).

        Returns {(variant name, K): array (b - a, H)} plus the single
        corrections under K = 1. A query with fewer than K admissible memory
        entries gets a zero correction for that K.
        """
        xp, lay = self.xp, self.layout
        H, kmax = lay.horizon, max(k_grid)
        rows = np.arange(a, b)
        sigma_q = self.sigma[a:b]
        order = {}
        out = {
            ("ridge", 1): self.ridge_all[a:b],
            ("ridge-stream-only", 1): self.ridge_stream[a:b],
            ("diagonal-direct", 1): self.diagonal[a:b],
            ("revision", 1): self.revision[a:b],
        }
        for number, variant in enumerate(self.variants):
            if variant.stepwise and H <= lay.lookback:
                continue                           # identical to full writing
            values = self.normalized_post if variant.post_ridge else self.normalized
            low, high = self._bounds(variant)
            result = {k: xp.zeros((b - a, H), "float32") for k in k_grid}
            for h0, h1, gap in self._blocks(variant):
                cutoff = rows - gap                # newest admissible offset per row
                count = np.clip(np.minimum(cutoff + 1, high) - low, 0, None)
                width = min(b - gap, high)         # candidates are offsets [0, width)
                if width <= low or count.max() == 0:
                    continue
                if variant.key == "random":
                    rng = np.random.default_rng([seed, number, a, h0])
                    draw = rng.random((b - a, kmax)) * np.maximum(count, 1)[:, None]
                    chosen = xp.array(low + np.floor(draw), "int64")
                else:
                    if variant.key not in order:   # shared by variants with this key
                        full = b - lay.lookback
                        q = self.keys[variant.key][a:b]
                        distance = (self.norms[variant.key][None, :full]
                                    - 2.0 * (q @ self.keys[variant.key][:full].T))
                        order[variant.key] = xp.order_key(distance, xp.arange(full))
                    candidate = xp.arange(width)[None, :]
                    limit = xp.array(cutoff, "int64")[:, None]
                    blocked = (candidate < low) | (candidate > limit)
                    key = xp.mask_fill(order[variant.key][:, :width], blocked)
                    chosen = xp.smallest(key, min(kmax, width))
                cumulative = values[:, h0:h1][chosen].cumsum(1)
                for k in k_grid:
                    if k > cumulative.shape[1]:
                        continue
                    enough = xp.array(count >= k, "float32")[:, None]
                    result[k][:, h0:h1] = cumulative[:, k - 1] / k * sigma_q * enough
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
