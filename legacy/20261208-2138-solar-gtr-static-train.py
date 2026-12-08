"""Run one of the official GTR Solar horizons above 96 with seed 2024."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

SCRIPT = "scripts/GTR/solar.sh"
SEED = 2024
HORIZONS = (192, 336, 720)


def write_invocation():
    with open(os.environ["SOLAR_COMMANDS"], "a", encoding="utf-8") as stream:
        print(json.dumps(sys.argv[2:]), file=stream)


def official_argv(repo, horizon):
    with tempfile.TemporaryDirectory(prefix="solar-gtr-") as temporary:
        temp = Path(temporary)
        commands = temp / "commands.jsonl"
        shim = temp / "python"
        shim.write_text(
            '#!/bin/sh\nexec "$SOLAR_PYTHON" "$SOLAR_WRAPPER" --capture "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o700)
        env = dict(
            os.environ,
            PATH=str(temp) + os.pathsep + os.environ["PATH"],
            SOLAR_PYTHON=sys.executable,
            SOLAR_WRAPPER=str(Path(__file__).resolve()),
            SOLAR_COMMANDS=str(commands),
        )
        subprocess.run(["bash", SCRIPT], cwd=repo, env=env, check=True)
        calls = [json.loads(line) for line in commands.read_text().splitlines()]
    chosen = []
    for argv in calls:
        assert argv[:2] == ["-u", "run.py"], argv
        options = dict(zip(argv[2::2], argv[3::2], strict=True))
        if options["--seq_len"] == "96" and int(options["--pred_len"]) == horizon:
            assert options["--data"] == "Solar" and options["--itr"] == "1"
            assert options["--random_seed"] == str(SEED)
            chosen.append(argv)
    assert len(chosen) == 1
    return chosen[0]


def defer_large_test(experiment, setting, test=0):
    if test:
        raise ValueError("The training entry point must use its selected checkpoint")
    experiment.model.eval()
    print(f"Frozen test scoring is delegated to the batch evaluator for {setting}", flush=True)


def run_training(root, horizon):
    root = root.resolve()
    repo = root / "GTR"
    argv = official_argv(repo, horizon)
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    os.environ.update(CUDA_VISIBLE_DEVICES="0", MPLBACKEND="Agg")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = argv[1:]
    import numpy as np
    import torch

    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    if horizon >= 336:
        from exp.exp_main import Exp_Main

        Exp_Main.test = defer_large_test
    started = time.monotonic()
    namespace = runpy.run_path(str(repo / "run.py"), run_name="__main__")
    setting, args = namespace["setting"], namespace["args"]
    assert args.use_gpu and args.model == "GTR" and args.features == "M"
    assert args.seq_len == 96 and args.pred_len == horizon and args.itr == 1
    checkpoint = repo / args.checkpoints / setting / "checkpoint.pth"
    with checkpoint.open("rb") as stream:
        checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    record = {
        "commit": commit,
        "official_script": SCRIPT,
        "official_script_sha256": hashlib.sha256((repo / SCRIPT).read_bytes()).hexdigest(),
        "official_argv": argv,
        "seed": SEED,
        "official_test_in_training": horizon == 192,
        "setting": setting,
        "args": vars(args),
        "checkpoint": str(checkpoint.relative_to(root)),
        "checkpoint_sha256": checkpoint_sha,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seconds": round(time.monotonic() - started, 2),
    }
    destination = root / f"GTR-{horizon}-training.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        write_invocation()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("root", type=Path)
        parser.add_argument("horizon", type=int, choices=HORIZONS)
        cli = parser.parse_args()
        run_training(cli.root, cli.horizon)
