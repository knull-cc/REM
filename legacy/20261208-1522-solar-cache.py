"""Cache fixed official Solar-96 predictions, truths, and standardized input windows."""
import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from numpy.lib.format import open_memmap
import torch
from torch.utils.data import DataLoader

H = 96
PAPER = {"GTR": (0.176, 0.235), "iTransformer": (0.203, 0.237)}


def chronology(datasets):
    train, val, test = (datasets[name] for name in ("train", "val", "test"))
    train_end = len(train.data_x)
    val_end = train_end + len(val.data_x) - H
    timeline = np.concatenate((train.data_x, val.data_x[H:], test.data_x[H:]))
    total = len(timeline)
    assert (train_end, val_end) == (int(total * 0.7), total - int(total * 0.2))
    assert val_end == train_end + int(total * 0.1)
    for name, dataset, left, right in (
        ("train", train, 0, train_end),
        ("val", val, train_end - H, val_end),
        ("test", test, val_end - H, total),
    ):
        np.testing.assert_array_equal(dataset.data_x, timeline[left:right])
        np.testing.assert_array_equal(dataset.data_y, dataset.data_x)
        np.testing.assert_array_equal(dataset.scaler.mean_, train.scaler.mean_)
        np.testing.assert_array_equal(dataset.scaler.scale_, train.scaler.scale_)
        assert len(dataset) == right - left - 2 * H + 1, name

    # t is the first target coordinate on the original timeline.
    spans = {
        "train": (H, train_end - H + 1),
        "train_val_bridge": (train_end - H + 1, train_end),
        "val": (train_end, val_end - H + 1),
        "val_test_bridge": (val_end - H + 1, val_end),
        "test": (val_end, total - H + 1),
    }
    return timeline, spans


def bridge_dataset(template, timeline, start, stop):
    left, right = start - H, stop - 1 + H
    dataset = copy(template)
    dataset.data_x = timeline[left:right]
    dataset.data_y = dataset.data_x
    if hasattr(dataset, "cycle_index"):
        dataset.cycle_index = np.arange(left, right) % dataset.cycle
    assert len(dataset) == stop - start
    return dataset


def inference(exp, batch, model):
    x = batch[0].float()
    y_full = batch[1].float()
    y = y_full[:, -H:]
    gpu_x = x.to(exp.device)
    assert not exp.args.use_amp and not exp.args.output_attention
    if model == "GTR":
        cycle = batch[4].int().to(exp.device)
        f = exp.model(gpu_x, cycle)
    else:
        past = y_full[:, :exp.args.label_len]
        decoder = torch.cat((past, torch.zeros_like(y)), dim=1).to(exp.device)
        f = exp.model(gpu_x, None, decoder, None)
    return x.numpy(), f[:, -H:].float().cpu().numpy(), y.numpy()


def run_cache(root, model):
    start_time = time.monotonic()
    root = root.resolve()
    repo = root / model
    config = json.loads((root / f"{model}-training.json").read_text())
    args = argparse.Namespace(**config["args"])
    assert args.data == "Solar" and args.model == model and args.features == "M"
    assert not getattr(args, "inverse", False)
    assert args.seq_len == args.pred_len == H
    assert args.use_gpu and not args.use_multi_gpu

    checkpoint = root / config["checkpoint"]
    with checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == config["checkpoint_sha256"]
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    if model == "GTR":
        from exp.exp_main import Exp_Main as Experiment
    else:
        from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast as Experiment
    exp = Experiment(args)
    exp.model.load_state_dict(torch.load(checkpoint, map_location=exp.device, weights_only=True))
    exp.model.requires_grad_(False).eval()
    datasets = {name: exp._get_data(name)[0] for name in ("train", "val", "test")}
    assert all(dataset.scale for dataset in datasets.values())
    timeline, spans = chronology(datasets)
    cache_root = root / "cache"
    cache_root.mkdir(exist_ok=True)
    destination = cache_root / model
    if destination.exists():
        raise FileExistsError(destination)
    staging = cache_root / f"{model}.partial"
    staging.mkdir()
    first_t = spans["train"][0]
    last_stop = spans["test"][1]
    shape = (timeline.shape[1], last_stop - first_t, H)
    stores = {
        name: open_memmap(staging / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)
        for name in ("x", "f", "y")
    }
    counts = {}
    baseline_test = None
    with torch.inference_mode():
        for name, (start, stop) in spans.items():
            dataset = datasets.get(name)
            if dataset is None:
                dataset = bridge_dataset(datasets["train"], timeline, start, stop)
            load = DataLoader(
                dataset, batch_size=args.batch_size, num_workers=0,
                shuffle=False, drop_last=False,
            )
            count = 0
            sse, sae = 0.0, 0.0
            for batch in load:
                x, f, y = inference(exp, batch, model)
                n = len(x)
                assert x.shape == f.shape == y.shape == (n, H, shape[0])
                assert np.isfinite(f).all()
                target = slice(start + count - first_t, start + count + n - first_t)
                for key, a in zip(("x", "f", "y"), (x, f, y), strict=True):
                    stores[key][:, target] = a.transpose(2, 0, 1)
                if name == "test":
                    e = y.astype(np.float64) - f
                    sse += np.square(e).sum()
                    sae += np.abs(e).sum()
                count += n
            assert count == stop - start == len(dataset)
            counts[name] = count
            if name == "test":
                denominator = count * H * shape[0]
                baseline_test = [sse / denominator, sae / denominator]
            print(f"{model} cached {name}: {count} windows", flush=True)
    for data in stores.values():
        data.flush()
    log = (root / f"{model}-train.log").read_text()
    matches = re.findall(r"^mse:([^,]+), mae:([^\s]+)", log, flags=re.MULTILINE)
    assert len(matches) == 1, "Expected exactly one final official test metric line"
    official = list(map(float, matches[0]))
    np.testing.assert_allclose(baseline_test, official, rtol=0, atol=5e-6)
    paper = dict(zip(("mse", "mae"), PAPER[model], strict=True))
    meta = {
        "backbone": model,
        "shape": shape,
        "first_t": first_t,
        "spans": spans,
        "counts": counts,
        "shuffle": False,
        "drop_last": False,
        "test_s0_cached": dict(zip(("mse", "mae"), baseline_test, strict=True)),
        "test_s0_official": dict(zip(("mse", "mae"), official, strict=True)),
        "paper": paper,
        "baseline_paper_gap_pct": {
            name: 100 * (baseline_test[i] / paper[name] - 1)
            for i, name in enumerate(("mse", "mae"))
        },
        "seconds": round(time.monotonic() - start_time, 2),
    }
    (staging / "info.json").write_text(json.dumps(meta, indent=2) + "\n")
    staging.rename(destination)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=PAPER)
    cli = parser.parse_args()
    run_cache(cli.root, cli.model)
