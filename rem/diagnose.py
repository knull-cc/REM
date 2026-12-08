"""Stage 1: validation-only diagnostics D1-D7 (see docs/EXPERIMENTS.md).

Built on evaluate.validation_sums, which loads the cached forecasts up to the
last validation origin and nothing after it: no test value, no test forecast
and no test metric exists anywhere in this stage. Every number printed is a
correlation or a relative gain on the validation segment.
"""
import json
from pathlib import Path
import time

import numpy as np

from .evaluate import lead_buckets, load, validation_sums
from .fast import SINGLES, closed_form_pair
from .suite import DIAGNOSE, DIAGNOSE_SINGLES


def gain(de, dd, ee, lam=None):
    """Relative reduction (%) of squared error with weight lam (closed form if None)."""
    if lam is None:
        lam = float(np.clip(de / dd, 0.0, 1.0)) if dd > 0 else 0.0
    return lam, 100.0 * (2 * lam * de - lam * lam * dd) / ee


def summarize(meta, ee, sums):
    """Turn the sums into per-correction rows, the ridge stacking table and verdicts."""
    H = meta["horizon"]
    parts = lead_buckets(H)
    EE = float(ee.sum())
    qe, qq = float(sums[("ridge", 1)][0].sum()), float(sums[("ridge", 1)][1].sum())
    ridge_lam, ridge_gain = gain(qe, qq, EE)
    rows = {}
    for (name, k), (de, dd, dq) in sums.items():
        DE, DD, DQ = float(de.sum()), float(dd.sum()), float(dq.sum())
        lam, total = gain(DE, DD, EE)
        a, b = closed_form_pair(qq, DD, DQ, qe, DE)
        joint = 100.0 * (2 * a * qe + 2 * b * DE - a * a * qq - b * b * DD - 2 * a * b * DQ) / EE
        row = {
            "k": k, "lambda": lam, "gain_pct": total,
            "cosine": DE / np.sqrt(DD * EE) if DD > 0 else 0.0,
            "gain_pct_by_lead": [gain(float(de[s:t].sum()), float(dd[s:t].sum()),
                                      float(ee[s:t].sum()), lam)[1] for s, t in parts],
            "with_ridge": {"ridge_weight": a, "weight": b, "gain_pct": joint,
                           "extra_over_ridge_pp": joint - ridge_gain},
        }
        if name not in rows or total > rows[name]["gain_pct"]:
            rows[name] = row
    g = lambda name: rows[name]["gain_pct"] if name in rows else float("nan")
    verdicts = {
        "D1": {"static_gain_pct": g("static"), "random_gain_pct": g("static-random"),
               "random_share": g("static-random") / g("static") if g("static") > 0 else None,
               "rule": "随机检索的增益达到相似检索的 80% 以上，说明静态增益主要是整体偏差修正"},
        "D4": {"oracle_minus_input_pp": g("key-oracle") - g("stream"),
               "diagonal_minus_input_pp": g("key-diagonal") - g("stream"),
               "input+diagonal_minus_input_pp": g("key-input+diagonal") - g("stream"),
               "rule": "上限与输入形态差距小于 1 个百分点则不改 key；误差对角线领先 1 个百分点以上则采用"},
        "D5": {"ridge_gain_pct": ridge_gain,
               "extra_pp": {name: rows[name]["with_ridge"]["extra_over_ridge_pp"]
                            for name in rows if name not in SINGLES
                            and name != "key-oracle" and "random" not in name},
               "rule": "最好的一项也多不出 1 个百分点，说明检索在误差反馈之上没有补充"},
        "D7": {"revision_cosine": rows["revision"]["cosine"],
               "rule": "相关性绝对值低于 0.05 则放弃预测修订"},
    }
    return {"meta": meta, "lead_buckets": parts,
            "ridge": {"lambda": ridge_lam, "gain_pct": ridge_gain},
            "rows": rows, "verdicts": verdicts}


ORDER = ("static", "static-random", "oos", "stream", "stream-random", "stepwise",
         "key-forecast", "key-diagonal", "key-input+diagonal", "key-oracle",
         "ridge", "ridge-oos", "diagonal-direct", "revision", "post-ridge")


def _rounded(value):
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return round(float(value), 3) if isinstance(value, (float, np.floating)) else value


def markdown(summary):
    meta, parts, rows = summary["meta"], summary["lead_buckets"], summary["rows"]
    heads = " | ".join(f"{a + 1}–{b}" for a, b in parts)
    lines = [
        f"# 阶段一诊断：{meta['dataset']} · {meta['model']} · L={meta['lookback']} · H={meta['horizon']}",
        "",
        "只使用验证段。表中的增益是验证段平方误差的相对下降（%），不含任何测试指标。",
        "",
        "## 设定",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 设定名 | {meta['setting']} |",
        f"| 使用的变量数 | {meta['variables_used']} / {meta['variables_total']} |",
        f"| 验证起点区间 | {meta['validation_origins']} |",
        f"| 静态记忆的起点区间 | {meta['static_memory_origins']} |",
        f"| K 的候选 | {meta['k_grid']} |",
        f"| 岭回归 | 正则系数 {meta['ridge_lambda']}，每 {meta['refit']} 个起点重估一次 |",
        f"| 随机种子 | {meta['seed']} |",
        f"| 耗时 | {meta['seconds']} 秒 |",
        "",
        "## 各纠正量",
        "",
        "λ 是验证段闭式解（截断到 0–1）。相关性是纠正量与真实残差的夹角余弦。",
        "",
        f"| 纠正量 | 选中的 K | λ | 相关性 | 总增益 | {heads} |",
        "|---|---:|---:|---:|---:|" + "---:|" * len(parts),
    ]
    for name in ORDER:
        if name not in rows:
            continue
        r = rows[name]
        by_lead = " | ".join(f"{x:.2f}" for x in r["gain_pct_by_lead"])
        k = "—" if name in SINGLES else str(r["k"])
        lines.append(f"| {name} | {k} | {r['lambda']:.3f} | {r['cosine']:.3f} | "
                     f"{r['gain_pct']:.2f} | {by_lead} |")
    lines += [
        "",
        "## 与误差反馈（岭回归）叠加",
        "",
        f"只用岭回归的增益：{summary['ridge']['gain_pct']:.2f}%。"
        "下表是岭回归与每个检索纠正量联合求两个系数后的增益。",
        "",
        "| 纠正量 | 岭回归系数 | 检索系数 | 联合增益 | 比只用岭回归多（百分点） |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ORDER:
        if name in rows and name not in SINGLES:
            w = rows[name]["with_ridge"]
            lines.append(f"| {name} | {w['ridge_weight']:.3f} | {w['weight']:.3f} | "
                         f"{w['gain_pct']:.2f} | {w['extra_over_ridge_pp']:.2f} |")
    lines += ["", "## 判定", ""]
    for key, verdict in summary["verdicts"].items():
        facts = json.dumps(_rounded({k: v for k, v in verdict.items() if k != "rule"}),
                           ensure_ascii=False)
        lines.append(f"- **{key}**：{facts}。规则：{verdict['rule']}。")
    lines += [
        "",
        "## 读表说明",
        "",
        "- key-oracle 用真实残差找近邻，只是上限参照，不能作为方法。",
        "- post-ridge 的记忆里存的是岭回归纠正之后剩下的残差，"
        "它单独的总增益没有意义，只看叠加表里的那一行。",
        "- static 只用训练段的记忆；oos 只用验证段开始之后流式写入的记忆；stream 两者都用。",
        "- ridge 从时间轴开头流式累积样本；ridge-oos 只用验证段开始之后成熟的样本。",
        "- 随机检索是有放回抽样。记忆条数不足 K 的查询，纠正量记为 0。",
        "- 距离相同时取较早的起点，和之前的脚本一致。",
        "",
    ]
    return "\n".join(lines)


def run(cache_dir, out, setting="", k_grid=(8, 32, 128, 512), refit=256, ridge_lam=1.0,
        seed=2024, variables=None, **options):
    """Run the diagnostics and write <out>.md and <out>.json."""
    info, _, _ = load(cache_dir)
    started = time.monotonic()
    ee, sums = validation_sums(cache_dir, DIAGNOSE, DIAGNOSE_SINGLES, k_grid=k_grid,
                               refit=refit, ridge_lam=ridge_lam, seed=seed,
                               variables=variables, **options)
    used = info["variables"] if variables is None else min(variables, info["variables"])
    meta = {
        "setting": setting or info.get("setting", ""), "model": info["model"],
        "dataset": info["dataset"], "lookback": info["lookback"], "horizon": info["horizon"],
        "k_grid": list(k_grid), "refit": refit, "ridge_lambda": ridge_lam, "seed": seed,
        "variables_used": used, "variables_total": info["variables"],
        "validation_origins": info["spans"]["val"],
        "static_memory_origins": info["spans"]["train"],
        "seconds": round(time.monotonic() - started, 2),
    }
    summary = summarize(meta, ee, sums)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = {"ee": ee.tolist(),
           "sums": {f"{name}|{k}": value.tolist() for (name, k), value in sums.items()}}
    out.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "raw": raw}, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    return summary
