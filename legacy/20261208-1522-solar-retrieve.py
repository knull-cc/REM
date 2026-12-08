"""Evaluate the pre-specified Solar-96 residual retrieval ladder."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

H = 96
DAY = 144
EPS = 1e-5
SEED = 2024
K_GRID = (8, 32, 128)
MODES = ("S1", "S1r", "S2", "S2r", "S3")
CANDIDATES = {mode: K_GRID if mode != "S3" else (1,) for mode in MODES}
BATCH = 256


def read_variable(cache, var, device):
    x = torch.from_numpy(cache["x"][var].copy()).to(device)
    f = torch.from_numpy(cache["f"][var].copy()).to(device)
    y = torch.from_numpy(cache["y"][var].copy()).to(device)
    variance, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
    sigma = torch.sqrt(variance + EPS)
    keys = (x - mean) / sigma
    error = y - f
    return keys, sigma, error, error / sigma


def sample_without_replacement(prefix, k, rng):
    """Draw a uniform ordered k-tuple from each row's eligible prefix."""
    if np.any(prefix < k):
        raise ValueError("Eligible memory smaller than requested random control")
    draws = rng.integers(0, prefix[:, None], size=(len(prefix), k + 16))
    order = np.argsort(draws, axis=1, kind="stable")
    sorted_draws = np.take_along_axis(draws, order, axis=1)
    first_sorted = np.ones_like(draws, dtype=bool)
    first_sorted[:, 1:] = sorted_draws[:, 1:] != sorted_draws[:, :-1]
    first = np.empty_like(first_sorted)
    np.put_along_axis(first, order, first_sorted, axis=1)
    take = first & (np.cumsum(first, axis=1) <= k)
    complete = take.sum(axis=1) == k
    chosen = np.empty((len(prefix), k), dtype=np.int64)
    chosen[complete] = draws[complete][take[complete]].reshape(-1, k)
    for row in np.flatnonzero(~complete):
        chosen[row] = rng.choice(prefix[row], size=k, replace=False)
    return chosen


def nearest(keys, norms, columns, start, stop, static_stop, k_static, k_stream):
    # Memory rows map one-to-one to absolute t. The left-closed prefix admits
    # exactly t' <= t - H, so the query/candidate input windows cannot overlap.
    prefix_max = stop - H
    query_rows = columns[start:stop]
    candidates = columns[:prefix_max]
    cutoff = query_rows - H + 1
    q = keys[start:stop]
    # Squared Euclidean distance with the query-only additive norm omitted.
    distance = torch.addmm(
        norms[:prefix_max].expand(len(q), -1), q, keys[:prefix_max].T, alpha=-2
    )
    # Sort first by the computed float32 distance, then by earliest t' for ties.
    bits = distance.view(torch.int32)
    ascending = bits ^ ((bits >> 31) & 0x7fffffff)
    order = (ascending.to(torch.int64) << 32) + candidates
    order.masked_fill_(candidates >= cutoff[:, None], torch.iinfo(torch.int64).max)
    static = order[:, :static_stop].topk(k_static, largest=False, sorted=True).indices
    stream = order.topk(k_stream, largest=False, sorted=True).indices
    return static, stream


def corrections(keys, norms, sigma, normalized, columns, start, stop, static_stop, ks, rngs):
    stream_prefix = np.arange(start, stop, dtype=np.int64) - H + 1
    static_prefix = np.minimum(static_stop, stream_prefix)
    assert static_prefix.min() >= max(ks["S1"][-1], ks["S1r"][-1])
    assert stream_prefix.min() >= max(ks["S2"][-1], ks["S2r"][-1])
    assert start >= DAY >= H
    idx_static, idx_stream = nearest(
        keys, norms, columns, start, stop, static_stop, ks["S1"][-1], ks["S2"][-1]
    )
    idx_random_static = sample_without_replacement(static_prefix, ks["S1r"][-1], rngs[0])
    idx_random_stream = sample_without_replacement(stream_prefix, ks["S2r"][-1], rngs[1])
    neighbors = {
        "S1": idx_static,
        "S1r": torch.from_numpy(idx_random_static).to(keys.device),
        "S2": idx_stream,
        "S2r": torch.from_numpy(idx_random_stream).to(keys.device),
    }
    scale = sigma[start:stop]
    for mode, indices in neighbors.items():
        cumulative = normalized[indices].cumsum(dim=1)
        for k in ks[mode]:
            yield (mode, k), cumulative[:, k - 1] * (scale / k)
        del cumulative
    yield ("S3", 1), normalized[start - DAY:stop - DAY] * scale


def evaluate_fold(cache, meta, fold, device, selections=None):
    variables, total_windows, horizon = meta["shape"]
    assert horizon == H
    first_t = meta["first_t"]
    begin, end = (t - first_t for t in meta["spans"][fold])
    static_stop = meta["spans"]["train"][1] - first_t
    assert meta["spans"]["train"][0] == first_t
    assert begin - H + 1 >= static_stop
    n = (end - begin) * variables * H
    cols = torch.arange(total_windows, device=device)
    choices = CANDIDATES if selections is None else {
        mode: (selections[mode]["k"],) for mode in MODES
    }
    configs = [(mode, k) for mode, neighbors in choices.items() for k in neighbors]
    totals = torch.zeros((len(configs) + 1, 2), dtype=torch.float64, device=device)
    for var in range(variables):
        keys, sigma, e, normalized = read_variable(cache, var, device)
        norms = keys.square().sum(dim=1)
        seed = [SEED, int(fold == "test"), var]
        rngs = [np.random.default_rng(np.random.SeedSequence(seed)) for _ in range(2)]
        for start in range(begin, end, BATCH):
            stop = min(start + BATCH, end)
            truth_error = e[start:stop].to(torch.float64)
            totals[0, 0] += truth_error.square().sum()
            totals[0, 1] += truth_error.abs().sum()
            for i, (label, d) in enumerate(corrections(
                keys, norms, sigma, normalized, cols, start, stop, static_stop, choices, rngs
            ), 1):
                assert label == configs[i - 1]
                d = d.to(torch.float64)
                if selections is None:
                    totals[i, 0] += (truth_error * d).sum()
                    totals[i, 1] += d.square().sum()
                else:
                    weight = selections[label[0]]["lambda"]
                    corrected = truth_error - weight * d
                    totals[i, 0] += corrected.square().sum()
                    totals[i, 1] += corrected.abs().sum()
        if (var + 1) % 32 == 0 or var + 1 == variables:
            print(f"{meta['backbone']} {fold}: {var + 1}/{variables} variables", flush=True)
    aggregate = totals.cpu().numpy()
    assert np.isfinite(aggregate).all()
    return n, configs, aggregate


def select_on_validation(n, configs, aggregate):
    baseline_sse, baseline_sae = map(float, aggregate[0])
    candidates = {mode: [] for mode in MODES}
    for (mode, k), (de, dd) in zip(configs, aggregate[1:], strict=True):
        weight = float(np.clip(de / dd, 0.0, 1.0)) if dd > 0 else 0.0
        mse = float((baseline_sse - 2 * weight * de + weight**2 * dd) / n)
        candidates[mode].append({"k": k, "lambda": weight, "mse": mse,
                                 "sum_d_e": float(de), "sum_d_squared": float(dd)})
    chosen = {mode: min(candidates[mode], key=lambda item: (item["mse"], item["k"]))
              for mode in MODES}
    return chosen, {
        "s0": {"mse": baseline_sse / n, "mae": baseline_sae / n},
        "candidates": candidates,
        "chosen": chosen,
    }


def improvement(candidate, reference):
    return 100.0 * (reference - candidate) / reference


def test_summary(meta, configs, aggregate, count):
    modes = ("S0", *(mode for mode, _ in configs))
    metrics = {
        mode: {"mse": float(pair[0] / count), "mae": float(pair[1] / count)}
        for mode, pair in zip(modes, aggregate, strict=True)
    }
    for metric in ("mse", "mae"):
        np.testing.assert_allclose(metrics["S0"][metric], meta["test_s0_cached"][metric],
                                   rtol=0, atol=1e-6)
    for mode, row in metrics.items():
        row["mse_change_pct"] = -improvement(row["mse"], metrics["S0"]["mse"])
        row["mae_change_pct"] = -improvement(row["mae"], metrics["S0"]["mae"])
    comparisons = {}
    for mode, reference in (("S1", "S1r"), ("S2", "S2r"), ("S2", "S3"), ("S2", "S1"), ("S1", "S3")):
        row, control = metrics[mode], metrics[reference]
        comparisons[f"{mode}-{reference}"] = {
            "mse_delta": row["mse"] - control["mse"],
            "mse_improvement_pct": improvement(row["mse"], control["mse"]),
            "mae_delta": row["mae"] - control["mae"],
        }
    gate = {}
    for mode, random in (("S1", "S1r"), ("S2", "S2r")):
        row = metrics[mode]
        gains = {
            reference: improvement(row["mse"], metrics[reference]["mse"])
            for reference in ("S0", random, "S3")
        }
        gate[mode] = {
            "mse_improvement_pct": gains,
            "passes": gains["S0"] >= 2 and gains[random] >= 1 and gains["S3"] >= 1,
        }
    return {"backbone": meta["backbone"], "test": metrics, "comparisons": comparisons,
            "gate": gate, "paper": meta["paper"], "s0_paper_gap_pct": meta["baseline_paper_gap_pct"]}


def write_json(path, document):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def run(root, backbone):
    start = time.monotonic()
    cache_path = root / "cache" / backbone
    meta = json.loads((cache_path / "info.json").read_text())
    cache = {name: np.load(cache_path / f"{name}.npy", mmap_mode="r") for name in ("x", "f", "y")}
    assert all(a.shape == tuple(meta["shape"]) and a.dtype == np.float32 for a in cache.values())
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name()
    torch.set_float32_matmul_precision("highest")
    n_val, val_configs, val_totals = evaluate_fold(cache, meta, "val", device)
    selections, internal = select_on_validation(n_val, val_configs, val_totals)
    internal["cache"] = meta
    internal["validation_scalar_count"] = n_val
    write_json(root / f"{backbone}-internal.json", internal)
    n_test, test_configs, test_totals = evaluate_fold(cache, meta, "test", device, selections)
    summary = test_summary(meta, test_configs, test_totals, n_test)
    summary["seconds"] = round(time.monotonic() - start, 2)
    write_json(root / f"{backbone}-test.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("backbone", choices=("GTR", "iTransformer"))
    cli = parser.parse_args()
    run(cli.root, cli.backbone)
