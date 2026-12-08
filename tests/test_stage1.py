"""End-to-end check of the stage-1 script on a tiny synthetic cache.

Run: python tests/test_stage1.py
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rem import reference as R  # noqa: E402
from rem.experiments import stage1  # noqa: E402
from test_fast import backbone, series  # noqa: E402

L, H, V, T = 8, 20, 3, 420
TRAIN_END, VAL_END = 250, 340


def write_cache(folder):
    timeline = np.stack([series(20 + v, T) for v in range(V)], axis=1).astype(np.float32)
    first, stop = L, T - H + 1
    f = np.stack([[backbone(timeline[:, v].astype(np.float64), s, L, H)
                   for s in range(first, stop)] for v in range(V)]).astype(np.float32)
    info = {"tag": "synthetic", "model": "toy", "dataset": "toy", "lookback": L,
            "horizon": H, "variables": V, "total": T, "first": first,
            "origins": stop - first, "train_end": TRAIN_END, "val_end": VAL_END,
            "spans": {"train": [L, TRAIN_END - H + 1], "val": [TRAIN_END, VAL_END - H + 1],
                      "test": [VAL_END, T - H + 1]}}
    np.save(folder / "timeline.npy", timeline)
    np.save(folder / "f.npy", f)
    (folder / "info.json").write_text(json.dumps(info))
    return timeline, f, info


def test_stage1_runs_and_matches_reference():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        timeline, f, info = write_cache(folder)
        summary = stage1.run(folder, folder / "report", backend="numpy",
                             k_grid=(2, 4), batch=11, refit=16, log=lambda *a, **k: None)
        saved = json.loads((folder / "report.json").read_text())
        assert (folder / "report.md").read_text().startswith("# 阶段一诊断")

    # The validation sums of the plain streaming retrieval equal the reference's.
    queries = range(*info["spans"]["val"])
    de = dd = ee = 0.0
    for v in range(V):
        cache = R.Cache(z=timeline[:, v].astype(np.float64), f=f[v].astype(np.float64),
                        first=L, lookback=L)
        for t in queries:
            d = R.retrieval_correction(cache, t, 2)
            e = R.true_residual(cache, t)
            de, dd, ee = de + d @ e, dd + d @ d, ee + e @ e
    got = np.array(saved["raw"]["sums"]["stream|2"])
    np.testing.assert_allclose([got[0].sum(), got[1].sum()], [de, dd], rtol=2e-3)
    np.testing.assert_allclose(sum(saved["raw"]["ee"]), ee, rtol=1e-4)

    rows = summary["rows"]
    assert rows["key-oracle"]["gain_pct"] >= rows["stream"]["gain_pct"] - 1e-9
    assert set(rows) >= {"static", "stream", "ridge", "revision", "stream-stepwise"}
    for row in rows.values():
        assert 0.0 <= row["lambda"] <= 1.0 and row["gain_pct"] >= -1e-9
        assert row["with_ridge"]["extra_over_ridge_pp"] >= -1e-6


def test_stage1_never_reads_the_test_split():
    """Overwriting everything after the validation split must change nothing."""
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        timeline, f, info = write_cache(folder)
        quiet = dict(backend="numpy", k_grid=(2, 4), batch=11, refit=16,
                     log=lambda *a, **k: None)
        _, ee1, sums1 = stage1.accumulate(folder, **quiet)
        timeline[VAL_END:] = 1e6
        f[:, info["spans"]["val"][1] - L:] = -1e6
        np.save(folder / "timeline.npy", timeline)
        np.save(folder / "f.npy", f)
        _, ee2, sums2 = stage1.accumulate(folder, **quiet)
    np.testing.assert_array_equal(ee1, ee2)
    for name in sums1:
        np.testing.assert_array_equal(sums1[name], sums2[name], err_msg=str(name))


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok ", test.__name__)
    print(f"{len(tests)} passed")
