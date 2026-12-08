"""End-to-end checks of diagnose -> select -> test on a tiny synthetic cache.

Run: python tests/test_pipeline.py
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rem import diagnose, evaluate, pipeline, reference as R, xp as backends  # noqa: E402
from rem.fast import Variant  # noqa: E402
from test_fast import backbone, series  # noqa: E402

L, H, V, T = 8, 20, 3, 420
TRAIN_END, VAL_END = 250, 340
K_GRID = (2, 4)
BASE = Variant("REM")
# Every stage is exercised on NumPy and, where installed, on PyTorch as well.
BACKENDS = ["numpy"] + (["torch"] if backends.torch is not None else [])


def quiet(backend):
    return dict(backend=backend, batch=11, log=lambda *a, **k: None)


def write_cache(folder):
    timeline = np.stack([series(20 + v, T) for v in range(V)], axis=1).astype(np.float32)
    first, stop = L, T - H + 1
    f = np.stack([[backbone(timeline[:, v].astype(np.float64), s, L, H)
                   for s in range(first, stop)] for v in range(V)]).astype(np.float32)
    info = {"setting": "synthetic", "model": "toy", "dataset": "toy", "lookback": L,
            "horizon": H, "variables": V, "total": T, "first": first, "cycle": 5,
            "origins": stop - first, "train_end": TRAIN_END, "val_end": VAL_END,
            "spans": {"train": [L, TRAIN_END - H + 1], "val": [TRAIN_END, VAL_END - H + 1],
                      "test": [VAL_END, T - H + 1]}}
    np.save(folder / "timeline.npy", timeline)
    np.save(folder / "f.npy", f)
    (folder / "info.json").write_text(json.dumps(info))
    return timeline, f, info


def caches(timeline, f):
    return [R.Cache(z=timeline[:, v].astype(np.float64), f=f[v].astype(np.float64),
                    first=L, lookback=L) for v in range(V)]


def test_diagnose_runs_and_matches_reference():
    for backend in BACKENDS:
        _diagnose(quiet(backend))


def _diagnose(QUIET):
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        timeline, f, info = write_cache(folder)
        summary = diagnose.run(folder, folder / "diagnose", k_grid=K_GRID, refit=16, **QUIET)
        saved = json.loads((folder / "diagnose.json").read_text())
        assert (folder / "diagnose.md").read_text().startswith("# 阶段一诊断")
    de = dd = ee = 0.0
    for cache in caches(timeline, f):
        for t in range(*info["spans"]["val"]):
            d, e = R.retrieval_correction(cache, t, 2), R.true_residual(cache, t)
            de, dd, ee = de + d @ e, dd + d @ d, ee + e @ e
    got = np.array(saved["raw"]["sums"]["stream|2"])
    np.testing.assert_allclose([got[0].sum(), got[1].sum()], [de, dd], rtol=2e-3)
    np.testing.assert_allclose(sum(saved["raw"]["ee"]), ee, rtol=1e-4)
    rows = summary["rows"]
    assert rows["key-oracle"]["gain_pct"] >= rows["stream"]["gain_pct"] - 1e-9
    assert set(rows) >= {"static", "oos", "stream", "ridge", "ridge-oos", "revision", "stepwise"}
    for row in rows.values():
        assert 0.0 <= row["lambda"] <= 1.0 and row["gain_pct"] >= -1e-9
        assert row["with_ridge"]["extra_over_ridge_pp"] >= -1e-6


def test_selection_never_reads_the_test_split():
    """Overwrite everything after the validation split: the selection file and
    the stage-1 sums must come out byte for byte the same."""
    for backend in BACKENDS:
        _selection_is_blind(quiet(backend))


def _selection_is_blind(QUIET):
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        timeline, f, info = write_cache(folder)
        options = dict(k_grid=K_GRID, refit=16, **QUIET)

        def snapshot():
            path = pipeline.select_stage(folder, folder / "out", "ablation", BASE, **options)
            document = json.loads(path.read_text())
            document.pop("seconds_validation")
            _, sums = evaluate.validation_sums(
                folder, diagnose.DIAGNOSE, diagnose.DIAGNOSE_SINGLES, **options)
            return document, sums

        before, sums1 = snapshot()
        timeline[VAL_END:] = 1e6
        f[:, info["spans"]["val"][1] - L:] = -1e6
        np.save(folder / "timeline.npy", timeline)
        np.save(folder / "f.npy", f)
        after, sums2 = snapshot()
    assert before == after
    for name in sums1:
        np.testing.assert_array_equal(sums1[name], sums2[name], err_msg=str(name))


def test_reported_test_metrics_match_reference():
    """Recompute several rows of the ablation table with the slow reference."""
    for backend in BACKENDS:
        _metrics(quiet(backend))


def _metrics(QUIET):
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        timeline, f, info = write_cache(folder)
        out = folder / "out"
        pipeline.select_stage(folder, out, "ablation", BASE, k_grid=K_GRID, refit=16, **QUIET)
        result, text = pipeline.test_stage(folder, out, "ablation", **QUIET)
        frozen = pipeline.read_selection(out / "ablation-selection.json")
        assert (out / "ablation-results.md").read_text() == text and "## 4. 结果" in text

    rows, selection = result["rows"], frozen["selection"]
    for needed in ("REM", "mem-train", "mem-val", "mem-oos", "mem-trainval", "random",
                   "key-diagonal", "value-future", "unscaled", "stepwise", "tie-latest",
                   "weight-one", "weight-lead", "REM+ridge", "post-ridge+ridge", "ridge",
                   "ridge-oos", "diagonal-direct", "mem-recent-7-cycles"):
        assert needed in rows, needed
    assert "mem-all" not in rows and "key-input" not in rows   # identical to the base

    v0, v1 = info["spans"]["val"]
    queries = range(*info["spans"]["test"])
    parts = evaluate.lead_buckets(H)
    members = caches(timeline, f)
    history = list(range(L + H, T - H + 1))
    ridges = [dict(zip(history, R.ridge_corrections(c, history, refit=16))) for c in members]
    options = {
        "REM": {}, "mem-val": dict(low=v0, high=v1), "value-future": dict(future=True),
        "weight-lead": {}, "REM+ridge": {}, "mem-recent-7-cycles": dict(window=35),
    }
    sse = {name: 0.0 for name in ("S0", *options)}
    sae = dict(sse)
    for cache, ridge in zip(members, ridges):
        for t in queries:
            e = R.true_residual(cache, t)
            sse["S0"] += e @ e
            sae["S0"] += np.abs(e).sum()
            for name, extra in options.items():
                choice = selection[name]["per_k"][selection[name]["k"]]
                weight = np.zeros(H)
                for (s, u), x in zip(parts, choice["weight"]):
                    weight[s:u] = x
                d = R.retrieval_correction(cache, t, selection[name]["k"], **extra)
                r = e - weight * d - choice["ridge_weight"] * ridge[t]
                sse[name] += r @ r
                sae[name] += np.abs(r).sum()
    scalars = len(queries) * V * H
    np.testing.assert_allclose(result["S0"]["mse"], sse["S0"] / scalars, rtol=1e-5)
    np.testing.assert_allclose(result["S0"]["mae"], sae["S0"] / scalars, rtol=1e-5)
    for name in options:
        np.testing.assert_allclose(rows[name]["mse"], sse[name] / scalars, rtol=2e-3, err_msg=name)
        np.testing.assert_allclose(rows[name]["mae"], sae[name] / scalars, rtol=2e-3, err_msg=name)
    assert selection["REM+ridge"]["per_k"][selection["REM+ridge"]["k"]]["ridge_weight"] > 0
    assert len(set(selection["weight-lead"]["per_k"][2]["weight"])) >= 1
    for row in rows.values():                 # by-lead and by-quarter tables are complete
        assert len(row["mse_by_lead"]) == len(parts) and len(row["mse_by_quarter"]) == 4
    # Averages of the breakdowns reproduce the overall number.
    widths = np.array([u - s for s, u in parts])
    np.testing.assert_allclose((np.array(rows["REM"]["mse_by_lead"]) * widths).sum() / H,
                               rows["REM"]["mse"], rtol=1e-9)


if __name__ == "__main__":
    print("backends:", BACKENDS)
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok ", test.__name__)
    print(f"{len(tests)} passed")
