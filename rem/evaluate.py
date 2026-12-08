"""Select on validation, report on test.

Two separate passes over the cached forecasts:

  validation_sums  loads data up to the end of the validation split only and
                   returns inner products of every correction with the error;
  select           turns them into K and weights, with no access to any array;
  test_metrics     loads the test split and applies the frozen selection.

Nothing computed in the test pass can flow back into the selection.
"""
import json
from pathlib import Path
import time

import numpy as np

from . import fast
from .xp import get_backend

LEAD_EDGES = (0, 24, 96, 336, 720)
QUARTERS = 4


def lead_buckets(horizon):
    edges = [e for e in LEAD_EDGES if e < horizon] + [horizon]
    return list(zip(edges[:-1], edges[1:]))


def load(cache_dir):
    cache_dir = Path(cache_dir)
    info = json.loads((cache_dir / "info.json").read_text())
    timeline = np.load(cache_dir / "timeline.npy", mmap_mode="r")
    forecasts = np.load(cache_dir / "f.npy", mmap_mode="r")
    return info, timeline, forecasts


def layout_for(info, segment):
    spans = info["spans"]
    return fast.Layout(first=info["first"], train_stop=spans["train"][1],
                       val_start=spans["val"][0], val_stop=spans["val"][1],
                       query_start=spans[segment][0], query_stop=spans[segment][1],
                       lookback=info["lookback"], horizon=info["horizon"])


def variable_list(info, variables):
    chosen = list(range(info["variables"]))
    if variables is not None:
        chosen = chosen[::max(1, len(chosen) // variables)][:variables]
    return chosen


def _with_ridge(variants, singles):
    """The ridge correction is needed whenever something is stacked on it."""
    singles = tuple(singles)
    if any(v.stack for v in variants) and "ridge" not in singles:
        singles += ("ridge",)
    return singles


def _states(cache_dir, segment, variants, singles, backend, ridge_lam, refit, variables):
    info, timeline, forecasts = load(cache_dir)
    xp = get_backend(backend)
    layout = layout_for(info, segment)
    used = layout.query_stop - layout.first
    last_value = layout.query_stop - 1 + layout.horizon     # exclusive
    limit = info["val_end"] if segment == "val" else info["total"]
    assert last_value <= limit, f"the {segment} pass would read past its split"
    for var in variable_list(info, variables):
        z = np.ascontiguousarray(timeline[:last_value, var])
        yield var, xp, layout, fast.VariableState(
            xp, z, forecasts[var, :used], layout, variants, singles, ridge_lam, refit)


def validation_sums(cache_dir, variants, singles=(), k_grid=(8, 32, 128, 512),
                    backend="auto", batch=256, refit=256, ridge_lam=1.0,
                    variables=None, seed=2024, log=print):
    """Per-lead sums over the validation queries.

    Returns (ee, sums): ee[h] = sum e^2, and sums[(name, K)] = array (3, H) with
    rows sum d*e, sum d*d and sum d*q, q being the ridge correction (zeros if
    the ridge is not part of the run).
    """
    singles = _with_ridge(variants, singles)
    sums, ee, started, count = {}, None, time.monotonic(), 0
    for var, xp, layout, state in _states(cache_dir, "val", variants, singles, backend,
                                          ridge_lam, refit, variables):
        H = layout.horizon
        a0, b0 = layout.query_start - layout.first, state.n
        local, local_ee = {}, xp.zeros((H,), "float64")
        for a in range(a0, b0, batch):
            b = min(a + batch, b0)
            out = state.corrections(a, b, k_grid, seed=seed + var)
            e = xp.f64(state.error[a:b])
            q = xp.f64(out[("ridge", 1)]) if ("ridge", 1) in out else None
            local_ee = local_ee + (e * e).sum(0)
            for name, d in out.items():
                d = xp.f64(d)
                part = local.setdefault(name, [xp.zeros((H,), "float64") for _ in range(3)])
                part[0] = part[0] + (d * e).sum(0)
                part[1] = part[1] + (d * d).sum(0)
                if q is not None:
                    part[2] = part[2] + (d * q).sum(0)
        ee = xp.to_numpy(local_ee) if ee is None else ee + xp.to_numpy(local_ee)
        for name, part in local.items():
            total = sums.setdefault(name, np.zeros((3, H)))
            total += np.stack([xp.to_numpy(p) for p in part])
        count += 1
        if count % 8 == 0:
            log(f"validation pass: {count} variables, {time.monotonic() - started:.0f}s",
                flush=True)
    return ee, sums


def _clip(x):
    return float(min(1.0, max(0.0, x)))


def select(variants, singles, ee, sums, k_grid, horizon):
    """Choose K and the weights of every row from the validation sums alone.

    Returns {name: {"k": K, "per_k": {K: {"weight": [one value per lead bucket],
    "ridge_weight": a, "val_gain_pct": g}}}}.
    """
    parts = lead_buckets(horizon)
    EE = float(ee.sum())
    ridge = sums.get(("ridge", 1))
    qe, qq = (float(ridge[0].sum()), float(ridge[1].sum())) if ridge is not None else (0.0, 0.0)

    def one(de, dd, dq, weight, stack):
        DE, DD, DQ = float(de.sum()), float(dd.sum()), float(dq.sum())
        a = 0.0
        if stack:
            a, b = fast.closed_form_pair(qq, DD, DQ, qe, DE)
            w = [b] * len(parts)
        elif weight == "one":
            w = [1.0] * len(parts)
        elif weight == "lead":
            w = [_clip(de[s:t].sum() / dd[s:t].sum()) if dd[s:t].sum() > 0 else 0.0
                 for s, t in parts]
        else:
            w = [_clip(DE / DD) if DD > 0 else 0.0] * len(parts)
        drop = 2 * a * qe - a * a * qq
        for (s, t), x in zip(parts, w):
            drop += (2 * x * de[s:t].sum() - x * x * dd[s:t].sum()
                     - 2 * a * x * dq[s:t].sum())
        return {"weight": w, "ridge_weight": a, "val_gain_pct": 100.0 * float(drop) / EE}

    rows = [(v.name, v.weight, v.stack, k_grid) for v in variants]
    rows += [(name, "closed", False, (1,)) for name in _with_ridge(variants, singles)]
    selection = {}
    for name, weight, stack, grid in rows:
        per_k = {k: one(*sums[(name, k)], weight, stack) for k in grid if (name, k) in sums}
        if per_k:                                   # absent: skipped by the engine
            best = max(per_k, key=lambda k: (per_k[k]["val_gain_pct"], -k))
            selection[name] = {"k": best, "per_k": per_k}
    return selection


def test_metrics(cache_dir, variants, singles, selection, k_grid=(8, 32, 128, 512),
                 backend="auto", batch=256, refit=256, ridge_lam=1.0, variables=None,
                 seed=2024, log=print):
    """Apply a frozen selection to the test queries.

    Returns {"S0": cell, name: {K: cell}} where a cell holds the squared and
    absolute error sums per lead (H,) and per quarter of the test period (4,),
    plus the number of scalars behind them.
    """
    singles = _with_ridge(variants, singles)
    info = json.loads((Path(cache_dir) / "info.json").read_text())
    H, parts = info["horizon"], lead_buckets(info["horizon"])
    blank = lambda: {"sse": np.zeros(H), "sae": np.zeros(H),
                     "sse_quarter": np.zeros(QUARTERS), "sae_quarter": np.zeros(QUARTERS)}
    cells, scalars, quarter_scalars = {"S0": blank()}, 0, np.zeros(QUARTERS)
    started, count = time.monotonic(), 0
    for var, xp, layout, state in _states(cache_dir, "test", variants, singles, backend,
                                          ridge_lam, refit, variables):
        a0, b0 = layout.query_start - layout.first, state.n
        weights = {}
        for name, chosen in selection.items():
            for k, choice in chosen["per_k"].items():
                per_lead = np.zeros(H)
                for (s, t), x in zip(parts, choice["weight"]):
                    per_lead[s:t] = x
                weights[(name, int(k))] = (xp.array(per_lead, "float64"),
                                           choice["ridge_weight"])

        def add(cell, r, quarter):
            cell["sse"] += xp.to_numpy((r * r).sum(0))
            cell["sae"] += xp.to_numpy(abs(r).sum(0))
            np.add.at(cell["sse_quarter"], quarter, xp.to_numpy((r * r).sum(1)))
            np.add.at(cell["sae_quarter"], quarter, xp.to_numpy(abs(r).sum(1)))

        for a in range(a0, b0, batch):
            b = min(a + batch, b0)
            out = state.corrections(a, b, k_grid, seed=seed + var)
            e = xp.f64(state.error[a:b])
            q = xp.f64(out[("ridge", 1)]) if ("ridge", 1) in out else None
            quarter = (np.arange(a, b) - a0) * QUARTERS // (b0 - a0)
            add(cells["S0"], e, quarter)
            scalars += (b - a) * H
            np.add.at(quarter_scalars, quarter, H)
            for (name, k), d in out.items():
                if (name, k) not in weights:
                    continue
                w, ridge_weight = weights[(name, k)]
                r = e - xp.f64(d) * w[None, :]
                if ridge_weight:
                    r = r - ridge_weight * q
                add(cells.setdefault(name, {}).setdefault(k, blank()), r, quarter)
        count += 1
        if count % 8 == 0:
            log(f"test pass: {count} variables, {time.monotonic() - started:.0f}s", flush=True)
    return {"cells": cells, "scalars": scalars, "quarter_scalars": quarter_scalars,
            "variables": count}


def tables(info, selection, measured):
    """MSE and MAE overall, by lead bucket and by quarter of the test period."""
    H, parts = info["horizon"], lead_buckets(info["horizon"])
    per_lead = measured["scalars"] / H               # scalars behind each lead
    quarter_scalars = measured["quarter_scalars"]

    def metrics(cell):
        return {
            "mse": float(cell["sse"].sum() / measured["scalars"]),
            "mae": float(cell["sae"].sum() / measured["scalars"]),
            "mse_by_lead": [float(cell["sse"][s:t].sum() / (per_lead * (t - s))) for s, t in parts],
            "mae_by_lead": [float(cell["sae"][s:t].sum() / (per_lead * (t - s))) for s, t in parts],
            "mse_by_quarter": (cell["sse_quarter"] / quarter_scalars).tolist(),
            "mae_by_quarter": (cell["sae_quarter"] / quarter_scalars).tolist(),
        }

    s0 = metrics(measured["cells"]["S0"])
    rows = {}
    for name, chosen in selection.items():           # the method first, baselines last
        by_k = measured["cells"].get(name)
        if by_k is None:
            continue
        row = metrics(by_k[chosen["k"]])
        row["k"] = chosen["k"]
        row["weight"] = chosen["per_k"][chosen["k"]]["weight"]
        row["ridge_weight"] = chosen["per_k"][chosen["k"]]["ridge_weight"]
        row["mse_change_pct"] = 100.0 * (row["mse"] / s0["mse"] - 1)
        row["mae_change_pct"] = 100.0 * (row["mae"] / s0["mae"] - 1)
        row["by_k"] = {int(k): {"mse": float(c["sse"].sum() / measured["scalars"]),
                                "mae": float(c["sae"].sum() / measured["scalars"])}
                       for k, c in sorted(by_k.items())}
        rows[name] = row
    return {"S0": s0, "rows": rows, "lead_buckets": parts}
