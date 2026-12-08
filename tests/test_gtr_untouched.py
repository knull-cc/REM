"""The GTR code in this repository is an unmodified copy.

Run: python tests/test_gtr_untouched.py

docs/gtr_manifest.json lists the SHA-256 of every file of
github.com/knull-cc/GTR at the recorded commit. REM only adds files.
"""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ADDED = {"README.md", ".gitignore", "run_rem.py", "run_rem.sh", "result_rem.txt", "result.txt", "nohup.out"}
ADDED_DIRS = {"rem", "tests", "docs", "legacy", "reports", "scripts/REM", ".git",
              "dataset", "checkpoints", "rem_cache", "rem_results", "results",
              "test_results", "_to_delete"}


def test_every_gtr_file_is_byte_identical():
    manifest = json.loads((ROOT / "docs" / "gtr_manifest.json").read_text())
    assert len(manifest["sha256"]) == 71
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, f"{name} differs from GTR at {manifest['commit'][:7]}"


def test_rem_adds_files_but_replaces_none():
    manifest = json.loads((ROOT / "docs" / "gtr_manifest.json").read_text())
    ours = {"exp/exp_rem.py"}
    for path in ROOT.rglob("*"):
        name = path.relative_to(ROOT).as_posix()
        if (not path.is_file() or "__pycache__" in name or name.endswith(".DS_Store")
                or any(name == d or name.startswith(d + "/") for d in ADDED_DIRS)):
            continue
        assert name in manifest["sha256"] or name in ADDED or name in ours, \
            f"unexpected file outside the REM folders: {name}"


def test_run_rem_keeps_the_backbone_arguments_verbatim():
    def block(text):
        start = text.index("parser = argparse.ArgumentParser(")
        return text[start:]

    official = block((ROOT / "run.py").read_text())
    official = official[:official.index("args = parser.parse_args()")].rstrip()
    ours = block((ROOT / "run_rem.py").read_text())
    assert ours.startswith(official), "run_rem.py must start from run.py's argument list"
    for line in ("random.seed(fix_seed)", "torch.manual_seed(fix_seed)", "np.random.seed(fix_seed)"):
        assert line in ours


def _flags(text):
    return dict(re.findall(r"--(\w+) (\S+)", text[text.index("python -u"):]))


def test_rem_scripts_use_the_official_backbone_settings():
    for script in sorted((ROOT / "scripts" / "REM").glob("*.sh")):
        dataset = script.stem.split("_")[0]
        official = _flags((ROOT / "scripts" / "GTR" / f"{dataset}.sh").read_text())
        ours = _flags(script.read_text())
        for flag, value in official.items():
            if flag != "is_training":
                assert ours.get(flag) == value, (script.name, flag, value, ours.get(flag))
        extra = set(ours) - set(official)
        assert all(flag.startswith("rem_") for flag in extra), (script.name, extra)


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok ", test.__name__)
    print(f"{len(tests)} passed")
