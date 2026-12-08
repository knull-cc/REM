"""Cache the frozen backbone's forecast for EVERY origin of the timeline.

    python -m rem.backbone.cache ROOT/runs/<tag>

Writes into ROOT/runs/<tag>/cache/:
    timeline.npy  (T, V) float32, the standardized series the backbone sees
    f.npy         (V, n, H) float32, forecast of origin first + i at row i
    info.json     layout, spans and the bare-backbone test metrics

An origin t is the index of the first target value: the input is
timeline[t-L:t] and the target is timeline[t:t+H]. Origins are contiguous from
first = L to T - H, so the windows between the official train, validation and
test splits are included; the streaming memory needs them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap

BATCH = 256


def forward(experiment, x, origin):
    """One forward pass, with the same dispatch as the repository's exp_main."""
    args = experiment.args
    if any(part in args.model for part in ("CycleNet", "GTR")):
        return experiment.model(x, (origin % args.cycle).int())
    if any(part in args.model for part in ("Linear", "MLP", "SegRNN", "TST")):
        return experiment.model(x)
    raise NotImplementedError(
        f"{args.model} needs time marks and a decoder input; add them to the cache first")


def chronology(datasets, lookback, horizon, cycle):
    """Rebuild the full timeline from the three official splits and check it."""
    train, val, test = (datasets[name] for name in ("train", "val", "test"))
    np.testing.assert_array_equal(val.data_x[:lookback], train.data_x[-lookback:])
    np.testing.assert_array_equal(test.data_x[:lookback], val.data_x[-lookback:])
    timeline = np.concatenate((train.data_x, val.data_x[lookback:], test.data_x[lookback:]))
    total, train_end = len(timeline), len(train.data_x)
    val_end = train_end + len(val.data_x) - lookback
    bounds = {"train": (0, train_end), "val": (train_end - lookback, val_end),
              "test": (val_end - lookback, total)}
    spans = {}
    for name, (left, right) in bounds.items():
        data = datasets[name]
        assert data.scale and data.seq_len == lookback and data.pred_len == horizon
        np.testing.assert_array_equal(data.scaler.mean_, train.scaler.mean_)
        np.testing.assert_array_equal(data.scaler.scale_, train.scaler.scale_)
        np.testing.assert_array_equal(data.data_x, timeline[left:right])
        np.testing.assert_array_equal(data.data_y, data.data_x)
        start, stop = left + lookback, right - horizon + 1
        assert len(data) == stop - start, name
        for index in (0, len(data) - 1):         # the loader and the timeline agree
            x, y, _, _, phase = data[index]
            t = start + index
            np.testing.assert_array_equal(x, timeline[t - lookback:t])
            np.testing.assert_array_equal(y[-horizon:], timeline[t:t + horizon])
            assert int(phase) == t % cycle, (name, index, int(phase), t % cycle)
        spans[name] = (start, stop)
    return timeline.astype(np.float32), spans, train_end, val_end


def build(run_dir, batch=BATCH):
    import torch

    started = time.monotonic()
    run_dir = Path(run_dir).resolve()
    root = run_dir.parents[1]
    manifest = json.loads((run_dir / "training.json").read_text())
    args = argparse.Namespace(**manifest["args"])
    lookback, horizon = manifest["lookback"], manifest["horizon"]
    assert args.features == "M" and not args.use_amp and not args.output_attention
    checkpoint = root / manifest["checkpoint"]
    with checkpoint.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == manifest["checkpoint_sha256"]

    repo = root / manifest["repo_dir"]
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from exp.exp_main import Exp_Main

    args.num_workers = 0
    experiment = Exp_Main(args)
    state = torch.load(checkpoint, map_location=experiment.device, weights_only=True)
    experiment.model.load_state_dict(state)
    experiment.model.requires_grad_(False).eval()
    datasets = {name: experiment._get_data(name)[0] for name in ("train", "val", "test")}
    timeline, spans, train_end, val_end = chronology(datasets, lookback, horizon, args.cycle)
    total, variables = timeline.shape
    first, stop = lookback, total - horizon + 1
    count = stop - first

    target = run_dir / "cache"
    assert not target.exists(), f"{target} already exists"
    pending = run_dir / "cache.partial"
    pending.mkdir()
    np.save(pending / "timeline.npy", timeline, allow_pickle=False)
    store = open_memmap(pending / "f.npy", mode="w+", dtype=np.float32,
                        shape=(variables, count, horizon))
    series = torch.from_numpy(timeline).to(experiment.device)
    inputs = series.unfold(0, lookback, 1)        # (T - L + 1, V, L); row r is timeline[r:r+L]
    test_start, test_stop = spans["test"]
    sse = sae = 0.0
    with torch.inference_mode():
        for t0 in range(first, stop, batch):
            t1 = min(t0 + batch, stop)
            origin = torch.arange(t0, t1, device=experiment.device)
            x = inputs[t0 - lookback:t1 - lookback].permute(0, 2, 1).contiguous()
            f = forward(experiment, x, origin)[:, -horizon:].float()
            assert f.shape == (t1 - t0, horizon, variables) and torch.isfinite(f).all()
            store[:, t0 - first:t1 - first] = f.permute(2, 0, 1).cpu().numpy()
            lo, hi = max(t0, test_start), min(t1, test_stop)
            if lo < hi:                           # score the official test origins
                y = series.unfold(0, horizon, 1)[lo:hi].permute(0, 2, 1)
                error = (y - f[lo - t0:hi - t0]).double()
                sse += float(error.square().sum())
                sae += float(error.abs().sum())
            if (t0 - first) // batch % 20 == 0:
                print(f"cached origins up to {t1} / {stop}", flush=True)
    store.flush()
    del store
    scalars = (test_stop - test_start) * horizon * variables
    test_s0 = {"mse": sse / scalars, "mae": sae / scalars}
    official = manifest["official_test"]
    if official is not None:                      # must reproduce the official test line
        np.testing.assert_allclose([test_s0["mse"], test_s0["mae"]],
                                   [official["mse"], official["mae"]], rtol=0, atol=5e-6)
    info = {
        "tag": manifest["tag"], "model": manifest["model"], "dataset": manifest["dataset"],
        "lookback": lookback, "horizon": horizon, "variables": variables,
        "total": total, "first": first, "origins": count,
        "train_end": train_end, "val_end": val_end, "spans": spans,
        "cycle": args.cycle, "test_s0": test_s0, "official_test": official,
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "cache_seconds": round(time.monotonic() - started, 2),
    }
    (pending / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    pending.rename(target)
    print(json.dumps(info), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--batch", type=int, default=BATCH)
    cli = parser.parse_args()
    build(cli.run_dir, cli.batch)
