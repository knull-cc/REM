"""Run one official Solar-96 training command and record its best checkpoint."""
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

SEED = 2024
SCRIPT = {
    "GTR": "scripts/GTR/solar.sh",
    "iTransformer": "scripts/multivariate_forecasting/SolarEnergy/iTransformer.sh",
}


def capture_python_call():
    call = {
        "argv": sys.argv[2:],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with open(os.environ["SOLAR_CAPTURE"], "a", encoding="utf-8") as f:
        print(json.dumps(call), file=f)


def script_command(repo, script):
    with tempfile.TemporaryDirectory(prefix="solar-command-") as tmp:
        tmp = Path(tmp)
        capture = tmp / "python-calls.jsonl"
        shim = tmp / "python"
        shim.write_text(
            '#!/bin/sh\nexec "$SOLAR_PYTHON" "$SOLAR_RUNNER" --capture "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o700)
        env = dict(
            os.environ,
            PATH=str(tmp) + os.pathsep + os.environ["PATH"],
            SOLAR_PYTHON=sys.executable,
            SOLAR_RUNNER=str(Path(__file__).resolve()),
            SOLAR_CAPTURE=str(capture),
        )
        subprocess.run(["bash", script], cwd=repo, env=env, check=True)
        calls = [json.loads(line) for line in capture.read_text().splitlines()]
    selected = []
    for call in calls:
        argv = call["argv"]
        if argv[:2] != ["-u", "run.py"]:
            raise ValueError(f"Unexpected official invocation: {argv}")
        options = dict(zip(argv[2::2], argv[3::2], strict=True))
        if options["--seq_len"] == options["--pred_len"] == "96":
            assert options["--data"] == "Solar" and options["--itr"] == "1"
            selected.append(call)
    if len(selected) != 1:
        raise ValueError(f"Expected one official Solar-96 run, found {len(selected)}")
    return selected[0]


def run_training(root, model):
    root = root.resolve()
    repo = root / model
    script = SCRIPT[model]
    official = script_command(repo, script)
    argv = official["argv"][1:]
    run_file = repo / argv[0]
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    config = {
        "backbone": model,
        "commit": commit,
        "official_script": script,
        "official_script_sha256": hashlib.sha256((repo / script).read_bytes()).hexdigest(),
        "official_argv": official["argv"],
        "official_cuda_visible_devices": official["cuda_visible_devices"],
        "cuda_visible_devices": "0",
        "seed": SEED,
        "runtime_compatibility": [],
    }
    if model == "GTR":
        assert argv[argv.index("--random_seed") + 1] == str(SEED)

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = argv
    import numpy as np
    import torch

    assert torch.cuda.is_available()
    assert "T4" in torch.cuda.get_device_name(0)
    config["python"] = sys.version.split()[0]
    config["torch"] = torch.__version__
    config["numpy"] = np.__version__
    print(json.dumps(config), flush=True)
    started = time.monotonic()
    if model == "GTR":
        namespace = runpy.run_path(str(run_file), run_name="__main__")
    else:
        old_seed = "\n    fix_seed = 2023\n"
        source = run_file.read_text(encoding="utf-8")
        assert source.count(old_seed) == 1
        if not hasattr(np, "Inf"):
            np.Inf = np.inf
            config["runtime_compatibility"].append("NumPy 2 np.Inf alias to np.inf")
        config["runtime_compatibility"].append("official fixed seed 2023 set to 2024 in memory")
        namespace = {"__name__": "__main__", "__file__": str(run_file)}
        exec(compile(source.replace(old_seed, f"\n    fix_seed = {SEED}\n"), str(run_file), "exec"), namespace)

    args = namespace["args"]
    setting = namespace["setting"]
    checkpoint = repo / args.checkpoints / setting / "checkpoint.pth"
    assert checkpoint.is_file() and checkpoint.stat().st_size > 0
    assert args.use_gpu and args.seq_len == args.pred_len == 96
    assert args.model == model and args.features == "M" and args.itr == 1
    config.update(
        args=vars(args),
        setting=setting,
        checkpoint=str(checkpoint.relative_to(root)),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        seconds=round(time.monotonic() - started, 2),
    )
    destination = root / f"{model}-training.json"
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temp.replace(destination)
    print(f"Saved official checkpoint manifest for {model}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture_python_call()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("root", type=Path)
        parser.add_argument("model", choices=SCRIPT)
        cli = parser.parse_args()
        run_training(cli.root, cli.model)
