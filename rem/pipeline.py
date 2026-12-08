"""The two stages that follow the cache: select on validation, then test.

The selection is written to disk together with the exact list of rows it was
made for; the test stage reads that file and adds nothing of its own. Both
stages work from the cache alone and need neither the backbone nor a GPU.
"""
from dataclasses import asdict
import json
from pathlib import Path
import time

from . import evaluate, report, suite
from .fast import Variant

PURPOSE = {
    "main": "报告方法本身，以及三个最接近的对照：静态记忆、随机检索、误差反馈基线。",
    "ablation": "每次只改动方法的一个因素，看这个因素对测试结果的影响。",
}
TITLE = {"main": "主结果", "ablation": "消融实验"}


def rows_for(suite_name, base, cycle):
    if suite_name == "main":
        return suite.main(base)
    if suite_name == "ablation":
        return suite.ablation(base, cycle)
    raise ValueError(f"unknown suite {suite_name!r}")


def select_stage(cache_dir, out_dir, suite_name, base, k_grid=(8, 32, 128, 512),
                 ridge_lam=1.0, refit=256, seed=2024, **options):
    """Validation pass -> <out_dir>/<suite>-selection.json. Reads no test data."""
    info, _, _ = evaluate.load(cache_dir)
    variants, singles = rows_for(suite_name, base, info.get("cycle", 24))
    started = time.monotonic()
    ee, sums = evaluate.validation_sums(cache_dir, variants, singles, k_grid=k_grid,
                                        ridge_lam=ridge_lam, refit=refit, seed=seed, **options)
    chosen = evaluate.select(variants, singles, ee, sums, k_grid, info["horizon"])
    document = {
        "suite": suite_name, "base": base.name, "k_grid": list(k_grid),
        "ridge_lambda": ridge_lam, "refit": refit, "seed": seed,
        "variants": [asdict(v) for v in variants], "singles": list(singles),
        "selection": chosen, "seconds_validation": round(time.monotonic() - started, 2),
    }
    path = Path(out_dir) / f"{suite_name}-selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    return path


def read_selection(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    for chosen in document["selection"].values():       # JSON turned K into text
        chosen["per_k"] = {int(k): v for k, v in chosen["per_k"].items()}
    document["variants"] = tuple(Variant(**fields) for fields in document["variants"])
    return document


def test_stage(cache_dir, out_dir, suite_name, deviations="", **options):
    """Apply the frozen selection to the test split and write the report."""
    out_dir = Path(out_dir)
    frozen = read_selection(out_dir / f"{suite_name}-selection.json")
    info, _, _ = evaluate.load(cache_dir)
    started = time.monotonic()
    measured = evaluate.test_metrics(
        cache_dir, frozen["variants"], frozen["singles"], frozen["selection"],
        k_grid=tuple(frozen["k_grid"]), ridge_lam=frozen["ridge_lambda"],
        refit=frozen["refit"], seed=frozen["seed"], **options)
    result = evaluate.tables(info, frozen["selection"], measured)
    base = next(v for v in frozen["variants"] if v.name == frozen["base"])
    run = {
        "title": TITLE[suite_name], "purpose": PURPOSE[suite_name], "base": base.name,
        "config": asdict(base), "k_grid": frozen["k_grid"],
        "ridge_lambda": frozen["ridge_lambda"], "refit": frozen["refit"],
        "variables_used": measured["variables"],
        "seconds_validation": frozen["seconds_validation"],
        "seconds_test": round(time.monotonic() - started, 2), "deviations": deviations,
    }
    (out_dir / f"{suite_name}-results.json").write_text(
        json.dumps({"run": run, "result": result}, indent=1) + "\n", encoding="utf-8")
    text = report.markdown(info, run, frozen["selection"], result)
    (out_dir / f"{suite_name}-results.md").write_text(text, encoding="utf-8")
    return result, text
