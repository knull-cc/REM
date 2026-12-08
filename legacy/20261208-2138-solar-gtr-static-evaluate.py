"""Score S0 and static, same-variable S1 for the official frozen Solar GTR."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
from numpy.lib.stride_tricks import sliding_window_view
import torch
from torch.utils.data import DataLoader

LOOKBACK = 96
HORIZONS = (192, 336, 720)
K_GRID = (8, 32, 128)
EPS = 1e-5
BATCH = 256
SPLITS = ("train", "val", "test")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def official_layout(datasets, horizon):
    train, val, test = (datasets[split] for split in SPLITS)
    timeline = np.concatenate((train.data_x, val.data_x[LOOKBACK:], test.data_x[LOOKBACK:]))
    total = len(timeline)
    train_end, val_end = len(train.data_x), len(train.data_x) + len(val.data_x) - LOOKBACK
    assert (train_end, val_end) == (int(total * 0.7), total - int(total * 0.2))
    assert val_end == train_end + int(total * 0.1)
    bounds = {
        "train": (0, train_end),
        "val": (train_end - LOOKBACK, val_end),
        "test": (val_end - LOOKBACK, total),
    }
    spans = {}
    for split, (left, right) in bounds.items():
        data = datasets[split]
        assert data.scale
        np.testing.assert_array_equal(data.scaler.mean_, train.scaler.mean_)
        np.testing.assert_array_equal(data.scaler.scale_, train.scaler.scale_)
        np.testing.assert_array_equal(data.data_x, timeline[left:right])
        np.testing.assert_array_equal(data.data_y, data.data_x)
        start, stop = left + LOOKBACK, right - horizon + 1
        assert len(data) == stop - start
        spans[split] = (start, stop)
    # By the first validation or test origin, all static residuals have fully
    # resolved and their input windows are disjoint from all query inputs.
    eligible_gap = max(LOOKBACK, horizon)
    assert all(spans["train"][1] - 1 <= spans[s][0] - eligible_gap for s in ("val", "test"))
    return timeline.astype(np.float32), spans


@torch.inference_mode()
def cache_frozen(root, cache_dir, horizon, training):
    repo = root / "GTR"
    args = argparse.Namespace(**training["args"])
    assert args.model == "GTR" and args.data == "Solar" and args.features == "M"
    assert args.seq_len == LOOKBACK and args.pred_len == horizon and args.enc_in == 137
    assert not args.use_amp and not args.output_attention
    assert args.use_gpu and not args.use_multi_gpu
    checkpoint = root / training["checkpoint"]
    with checkpoint.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == training["checkpoint_sha256"]

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from exp.exp_main import Exp_Main

    experiment = Exp_Main(args)
    checkpoint_state = torch.load(checkpoint, map_location=experiment.device, weights_only=True)
    experiment.model.load_state_dict(checkpoint_state)
    experiment.model.requires_grad_(False).eval()
    assert "T4" in torch.cuda.get_device_name(experiment.device)
    datasets = {split: experiment._get_data(split)[0] for split in SPLITS}
    timeline, spans = official_layout(datasets, horizon)
    pending = cache_dir.with_name(cache_dir.name + ".partial")
    pending.mkdir(parents=True)
    np.save(pending / "timeline.npy", timeline, allow_pickle=False)
    s0 = {}
    for split in SPLITS:
        dataset = datasets[split]
        start, stop = spans[split]
        forecast = open_memmap(pending / f"{split}-f.npy", mode="w+", dtype=np.float32,
                               shape=(args.enc_in, stop - start, horizon))
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0,
                            shuffle=False, drop_last=False)
        offset = 0
        sse = sae = 0.0
        for bx, by, _, _, cycle in loader:
            x = bx.float()
            y = by[:, -horizon:].float().numpy()
            prediction = experiment.model(x.to(experiment.device),
                                          cycle.int().to(experiment.device))
            f = prediction[:, -horizon:].float().cpu().numpy()
            n = x.shape[0]
            assert f.shape == y.shape == (n, horizon, args.enc_in) and np.isfinite(f).all()
            if offset == 0 or offset + n == len(dataset):
                for i in (0, n - 1):
                    t = start + offset + i
                    np.testing.assert_array_equal(x[i].numpy(), timeline[t - LOOKBACK:t])
                    np.testing.assert_array_equal(y[i], timeline[t:t + horizon])
            forecast[:, offset:offset + n] = f.transpose(2, 0, 1)
            if split == "test":
                error = y.astype(np.float64) - f
                sse += np.square(error).sum()
                sae += np.abs(error).sum()
            offset += n
        assert offset == len(dataset)
        forecast.flush()
        del forecast
        if split == "test":
            count = offset * horizon * args.enc_in
            s0 = {"mse": sse / count, "mae": sae / count}
        print(f"H={horizon} cached {split}: {offset} windows", flush=True)
    meta = {"spans": spans, "variables": args.enc_in, "horizon": horizon, "s0_batch": s0,
            "checkpoint_sha256": training["checkpoint_sha256"]}
    write_json(pending / "info.json", meta)
    pending.rename(cache_dir)
    return meta


def read_variable(timeline, span, forecasts, horizon, device):
    start, stop = span
    x = sliding_window_view(timeline, LOOKBACK)[start - LOOKBACK:stop - LOOKBACK]
    x = torch.from_numpy(x.copy()).to(device)
    variance, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
    sigma = torch.sqrt(variance + EPS)
    keys = (x - mean) / sigma
    y = sliding_window_view(timeline, horizon)[start:stop]
    y = torch.from_numpy(y.copy()).to(device)
    f = torch.from_numpy(forecasts.copy()).to(device)
    error = y - f
    return keys, sigma, error


def static_nearest(q, memory, norms, columns, k):
    # Exact exhaustive ranking, with the query-only squared norm omitted.
    score = torch.addmm(norms.expand(len(q), -1), q, memory.T, alpha=-2)
    bits = score.view(torch.int32)
    ascending = bits ^ ((bits >> 31) & 0x7fffffff)
    order = (ascending.to(torch.int64) << 32) + columns
    return order.topk(k, largest=False, sorted=True).indices


def evaluate_fold(cache, meta, fold, device, selection=None):
    timeline = np.load(cache / "timeline.npy", mmap_mode="r")
    train = np.load(cache / "train-f.npy", mmap_mode="r")
    current = np.load(cache / f"{fold}-f.npy", mmap_mode="r")
    spans, horizon, variables = meta["spans"], meta["horizon"], meta["variables"]
    n_train = spans["train"][1] - spans["train"][0]
    n_queries = spans[fold][1] - spans[fold][0]
    assert train.shape == (variables, n_train, horizon)
    assert current.shape == (variables, n_queries, horizon)
    assert n_train >= K_GRID[-1]
    columns = torch.arange(n_train, device=device)
    neighbors = K_GRID if selection is None else (selection["k"],)
    sums = torch.zeros((1 + len(neighbors), 2), device=device, dtype=torch.float64)
    for var in range(variables):
        memory, memory_sigma, memory_error = read_variable(timeline[:, var], spans["train"],
                                                            train[var], horizon, device)
        norms = memory.square().sum(dim=1)
        memory_error.div_(memory_sigma)
        query, query_sigma, error = read_variable(timeline[:, var], spans[fold],
                                                 current[var], horizon, device)
        for left in range(0, n_queries, BATCH):
            right = min(left + BATCH, n_queries)
            nearest = static_nearest(query[left:right], memory, norms, columns, neighbors[-1])
            residuals = memory_error[nearest].cumsum(dim=1)
            base = error[left:right].to(torch.float64)
            scale = query_sigma[left:right]
            sums[0, 0] += base.square().sum()
            sums[0, 1] += base.abs().sum()
            for row, k in enumerate(neighbors, 1):
                correction = (residuals[:, k - 1] * (scale / k)).to(torch.float64)
                if selection is None:
                    sums[row, 0] += (base * correction).sum()
                    sums[row, 1] += correction.square().sum()
                else:
                    residual = base - selection["lambda"] * correction
                    sums[row, 0] += residual.square().sum()
                    sums[row, 1] += residual.abs().sum()
        if (var + 1) % 32 == 0 or var + 1 == variables:
            print(f"H={horizon} {fold}: {var + 1}/{variables} variables", flush=True)
    aggregate = sums.cpu().numpy()
    assert np.isfinite(aggregate).all()
    return n_queries * variables * horizon, aggregate


def select_on_validation(count, totals):
    baseline_sse, baseline_sae = map(float, totals[0])
    grid = []
    for k, (de, dd) in zip(K_GRID, totals[1:], strict=True):
        weight = float(np.clip(de / dd, 0.0, 1.0)) if dd > 0 else 0.0
        mse = float((baseline_sse - 2 * weight * de + weight**2 * dd) / count)
        grid.append({"k": k, "lambda": weight, "mse": mse})
    chosen = min(grid, key=lambda row: (row["mse"], row["k"]))
    return chosen, {"s0": {"mse": baseline_sse / count, "mae": baseline_sae / count},
                    "grid": grid, "chosen": chosen, "scalar_count": count}


@torch.inference_mode()
def run(root, horizon):
    start = time.monotonic()
    root = root.resolve()
    training = json.loads((root / f"GTR-{horizon}-training.json").read_text())
    cache = root / "cache" / str(horizon)
    if (cache / "info.json").is_file():
        meta = json.loads((cache / "info.json").read_text())
        assert meta["checkpoint_sha256"] == training["checkpoint_sha256"]
    else:
        meta = cache_frozen(root, cache, horizon, training)
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(device)
    torch.set_float32_matmul_precision("highest")

    if training["official_test_in_training"]:
        lines = (root / f"GTR-{horizon}-train.log").read_text()
        matches = re.findall(r"^mse:([^,]+), mae:([^\s]+)", lines, re.MULTILINE)
        assert len(matches) == 1
        official = list(map(float, matches[0]))
        np.testing.assert_allclose(list(meta["s0_batch"].values()), official, rtol=0, atol=5e-6)
    else:
        official = None
    n_val, val_totals = evaluate_fold(cache, meta, "val", device)
    selected, val = select_on_validation(n_val, val_totals)
    write_json(root / f"GTR-{horizon}-validation.json", val)
    n_test, test_totals = evaluate_fold(cache, meta, "test", device, selected)
    metrics = {name: {"mse": float(sse / n_test), "mae": float(sae / n_test)}
               for name, (sse, sae) in zip(("S0", "S1"), test_totals, strict=True)}
    np.testing.assert_allclose(list(metrics["S0"].values()), list(meta["s0_batch"].values()),
                               rtol=0, atol=1e-6)
    changed = {key: 100 * (metrics["S1"][key] / metrics["S0"][key] - 1) for key in ("mse", "mae")}
    summary = {"horizon": horizon, "test": metrics, "relative_pct": changed,
               "spans": meta["spans"], "official_s0_audit": official,
               "seconds": round(time.monotonic() - start, 2)}
    write_json(root / f"GTR-{horizon}-test.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("horizon", type=int, choices=HORIZONS)
    cli = parser.parse_args()
    run(cli.root, cli.horizon)
