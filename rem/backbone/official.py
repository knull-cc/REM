"""Train a backbone exactly as its official script does and record a manifest.

The backbone repository is used as it is: this module only finds the command
the official shell script would run for one (lookback, horizon, seed), runs the
repository's own run.py with those arguments, and writes down what happened.

    python -m rem.backbone.official ROOT --dataset Solar --horizon 96

ROOT must contain the backbone repository (default folder name: GTR) with the
dataset already in the place its official script expects.
Adapted from legacy/20261208-2138-solar-gtr-static-train.py.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import time

# Official scripts of github.com/knull-cc/GTR (a copy of macovaseas/GTR whose only
# changes are dataset paths, the seed lists and np.Inf -> np.inf for NumPy 2).
SCRIPTS = {
    "Solar": "scripts/GTR/solar.sh",
    "ETTh1": "scripts/GTR/etth1.sh",
    "ETTh2": "scripts/GTR/etth2.sh",
    "ETTm1": "scripts/GTR/ettm1.sh",
    "ETTm2": "scripts/GTR/ettm2.sh",
    "Electricity": "scripts/GTR/electricity.sh",
    "Traffic": "scripts/GTR/traffic.sh",
    "Weather": "scripts/GTR/weather.sh",
}
DEFER_TEST_FROM = 336   # the official test() keeps every forecast in RAM


def run_tag(model, dataset, lookback, horizon, seed):
    return f"{model}-{dataset}-L{lookback}-H{horizon}-seed{seed}"


def _record_invocation():
    with open(os.environ["REM_CAPTURE"], "a", encoding="utf-8") as stream:
        print(json.dumps(sys.argv[2:]), file=stream)


def official_argv(repo, script, lookback, horizon, seed):
    """The single `python -u run.py ...` call the script makes for this setting.

    The script is executed with a stand-in `python` that only records its
    arguments, so nothing is trained here and the script is not parsed by hand.
    """
    with tempfile.TemporaryDirectory(prefix="rem-capture-") as temporary:
        temp = Path(temporary)
        capture, shim = temp / "calls.jsonl", temp / "python"
        shim.write_text('#!/bin/sh\nexec "$REM_PYTHON" "$REM_SELF" --capture "$@"\n',
                        encoding="utf-8")
        shim.chmod(0o700)
        env = dict(os.environ, PATH=str(temp) + os.pathsep + os.environ["PATH"],
                   REM_PYTHON=sys.executable, REM_SELF=str(Path(__file__).resolve()),
                   REM_CAPTURE=str(capture))
        subprocess.run(["bash", script], cwd=repo, env=env, check=True)
        calls = [json.loads(line) for line in capture.read_text().splitlines()]
    chosen = []
    for argv in calls:
        assert argv[:2] == ["-u", "run.py"], argv
        options = dict(zip(argv[2::2], argv[3::2], strict=True))
        if (int(options["--seq_len"]), int(options["--pred_len"]),
                int(options.get("--random_seed", -1))) == (lookback, horizon, seed):
            chosen.append(argv)
    assert len(chosen) == 1, f"expected one official call, found {len(chosen)}"
    return chosen[0]


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _skip_official_test(experiment, setting, test=0):
    experiment.model.eval()
    print(f"Official test() skipped for {setting}; the cache step scores the test split.",
          flush=True)


def train(root, dataset, horizon, lookback=96, seed=2024, repo_dir="GTR",
          script=None, num_workers=None):
    root = Path(root).resolve()
    repo = root / repo_dir
    script = script or SCRIPTS[dataset]
    argv = official_argv(repo, script, lookback, horizon, seed)
    deviations = []
    if num_workers is not None:
        assert "--num_workers" not in argv
        argv = [*argv, "--num_workers", str(num_workers)]
        deviations.append(f"--num_workers {num_workers} (data loading only)")
    options = dict(zip(argv[2::2], argv[3::2], strict=True))
    model = options["--model"]
    out = root / "runs" / run_tag(model, dataset, lookback, horizon, seed)
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                     text=True).strip()
    remote = subprocess.check_output(
        ["git", "-C", str(repo), "config", "--get", "remote.origin.url"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain",
                                     "--untracked-files=no"], text=True).strip()
    assert not dirty, f"backbone repository has local changes:\n{dirty}"

    os.environ.update(CUDA_VISIBLE_DEVICES="0", MPLBACKEND="Agg")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = argv[1:]
    import numpy as np
    import torch

    assert torch.cuda.is_available(), "a CUDA GPU is required"
    defer_test = horizon >= DEFER_TEST_FROM
    if defer_test:
        from exp.exp_main import Exp_Main
        Exp_Main.test = _skip_official_test
        deviations.append("official test() skipped to save RAM; test split scored by the cache step")
    started = time.monotonic()
    log_path = out / "train.log"
    with log_path.open("w", encoding="utf-8") as log, \
            contextlib.redirect_stdout(_Tee(sys.__stdout__, log)):
        namespace = runpy.run_path(str(repo / "run.py"), run_name="__main__")
    setting, args = namespace["setting"], namespace["args"]
    assert args.use_gpu and args.seq_len == lookback and args.pred_len == horizon
    assert args.random_seed == seed and args.itr == 1 and args.features == "M"
    checkpoint = repo / args.checkpoints / setting / "checkpoint.pth"
    with checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    log_text = log_path.read_text(encoding="utf-8")
    official_test = None
    if not defer_test:
        found = re.findall(r"^mse:([^,]+), mae:([^\s,]+)", log_text, re.MULTILINE)
        assert len(found) == 1, "expected exactly one official test line in the log"
        official_test = dict(zip(("mse", "mae"), map(float, found[0])))
    data_file = Path(args.root_path) / args.data_path
    with data_file.open("rb") as stream:
        data_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "tag": out.name, "model": model, "dataset": dataset,
        "lookback": lookback, "horizon": horizon, "seed": seed,
        "repo_dir": repo_dir, "repo_remote": remote, "repo_commit": commit,
        "official_script": script,
        "official_script_sha256": hashlib.sha256((repo / script).read_bytes()).hexdigest(),
        "official_argv": argv, "deviations": deviations,
        "data_file": str(data_file), "data_sha256": data_sha,
        "epochs_run": len(re.findall(r"^Epoch: \d+ cost time", log_text, re.MULTILINE)),
        "official_test": official_test,
        "setting": setting, "args": vars(args),
        "checkpoint": str(checkpoint.relative_to(root)), "checkpoint_sha256": checkpoint_sha,
        "python": sys.version.split()[0], "torch": torch.__version__,
        "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0),
        "train_seconds": round(time.monotonic() - started, 2),
    }
    temporary = out / "training.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out / "training.json")
    print(f"Saved {out / 'training.json'}", flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        _record_invocation()
    else:
        parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
        parser.add_argument("root", type=Path)
        parser.add_argument("--dataset", required=True)
        parser.add_argument("--horizon", type=int, required=True)
        parser.add_argument("--lookback", type=int, default=96)
        parser.add_argument("--seed", type=int, default=2024)
        parser.add_argument("--repo-dir", default="GTR")
        parser.add_argument("--script", help="official script, relative to the repository")
        parser.add_argument("--num-workers", type=int,
                            help="override data-loader workers (recorded as a deviation)")
        cli = parser.parse_args()
        train(cli.root, cli.dataset, cli.horizon, cli.lookback, cli.seed,
              cli.repo_dir, cli.script, cli.num_workers)
