"""Markdown report of a test run (sections follow docs/REPORT_TEMPLATE.md)."""

MEANING = {
    "static": "记忆只含训练段，测试期间不更新",
    "random": "同一记忆库，随机取 K 条",
    "mem-train": "记忆只含训练段（静态）",
    "mem-val": "记忆只含验证段，测试期间不更新（样本外但不新鲜）",
    "mem-trainval": "记忆含训练段和验证段，测试期间不更新",
    "mem-oos": "记忆从验证段开始流式写入（只有样本外残差）",
    "mem-all": "记忆含全部已揭晓的窗口，流式写入",
    "mem-recent-7-cycles": "只保留最近 7 个周期的记录",
    "mem-recent-28-cycles": "只保留最近 28 个周期的记录",
    "mem-train-random": "训练段记忆，随机取 K 条",
    "key-input": "按归一化后的输入形态检索",
    "key-input-raw": "按未归一化的输入检索（保留绝对水平）",
    "key-forecast": "按 backbone 预测的形态检索",
    "key-diagonal": "按误差对角线（最近的误差状态）检索",
    "key-input+diagonal": "输入形态与误差对角线拼接",
    "value-future": "记忆里存未来真值而不是残差",
    "unscaled": "去掉尺度对齐（记录与查询之间不按输入标准差换算）",
    "scaled": "加上尺度对齐（记录与查询之间按输入标准差换算）",
    "stepwise": "切换逐步写入（按预测步分块，揭晓后即可用）",
    "tie-latest": "距离相同时的取舍规则取反（最早或最新）",
    "weight-one": "纠正量权重固定为 1",
    "weight-lead": "每个预测步分段各用一个闭式权重",
    "weight-closed": "全程一个闭式权重",
    "post-ridge+ridge": "先做岭回归纠正，记忆里存剩余残差，再检索",
    "ridge": "误差反馈基线：误差对角线加累积岭回归，样本从时间轴开头累积",
    "ridge-oos": "误差反馈基线，只用验证段开始之后成熟的样本",
    "diagonal-direct": "把误差对角线直接当纠正量",
}


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _pct(new, old):
    return f"{100.0 * (new / old - 1):+.2f}%"


def markdown(info, run, selection, result):
    """info: cache info.json; run: dict describing this run; result: evaluate.tables()."""
    s0, rows, parts = result["S0"], result["rows"], result["lead_buckets"]
    base = run["base"]
    L, H = info["lookback"], info["horizon"]
    gap = max(L, H)
    test_start, test_stop = info["spans"]["test"]
    args = info.get("args", {})
    official = info.get("official_test")
    audit = ("与官方 test() 输出一致（差值小于 5e-6）" if official
             else "官方 test() 未运行（长步长下占用内存过大），以缓存步骤的逐批计算为准")
    lines = [
        f"# {run['title']}：{info['dataset']} · {info['model']} · L={L} · H={H}",
        "",
        "## 1. 目的",
        "",
        run["purpose"],
        "",
        "K 和所有权重只在验证段上选定，选定结果写入文件之后才加载测试段。",
        "",
        "## 2. backbone",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        _row(["设定名", f"`{info['setting']}`"]),
        _row(["数据文件", f"`{info.get('data_file', '')}`，SHA-256 `{info.get('data_sha256', '')}`"]),
        _row(["训练入口", "仓库自带的 `Exp_Main.train`，超参数与官方脚本相同"]),
        _row(["主要超参数", "、".join(f"{k}={args[k]}" for k in (
            "seq_len", "pred_len", "learning_rate", "batch_size", "train_epochs", "patience",
            "use_revin", "cycle", "random_seed") if k in args)]),
        _row(["实际训练轮数", info.get("epochs_run", "未记录")]),
        _row(["检查点 SHA-256", f"`{info.get('checkpoint_sha256', '')}`"]),
        _row(["训练、验证、测试的起点区间", str(info["spans"])]),
        _row(["裸 backbone 测试指标的核对", audit]),
        _row(["运行环境", info.get("environment", "未记录")]),
        "",
        "## 3. 插件参数",
        "",
        "| 参数 | 候选 | 选中 |",
        "|---|---|---|",
        _row(["K", run["k_grid"], rows[base]["k"] if base in rows else "—"]),
        _row(["权重", "验证段闭式解，截断到 0–1",
              ", ".join(f"{w:.3f}" for w in rows[base]["weight"][:1]) if base in rows else "—"]),
        _row(["key 类型", "见消融", run["config"]["key"]]),
        _row(["记忆来源", "见消融", run["config"]["memory"]]),
        _row(["记忆里存的值", "见消融", run["config"]["value"]]),
        _row(["写入规则", "完整写入、逐步写入",
              "逐步写入" if run["config"]["stepwise"] else "完整写入"]),
        _row(["岭回归基线", "—", f"正则系数 {run['ridge_lambda']}，每 {run['refit']} 个起点重估"]),
        "",
        f"流式记忆的条数（每个变量）：测试开始时 {test_start - gap - info['first'] + 1}，"
        f"测试结束时 {test_stop - 1 - gap - info['first'] + 1}。"
        f"使用的变量数：{run['variables_used']} / {info['variables']}。",
        "",
        "## 4. 结果",
        "",
        f"裸 backbone：测试 MSE {s0['mse']:.6f}，MAE {s0['mae']:.6f}。",
        "",
        "| 变体 | 含义 | K | 权重 | 测试 MSE | 测试 MAE | MSE 变化 | MAE 变化 |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, r in rows.items():
        weights = sorted(set(round(w, 3) for w in r["weight"]))
        shown = f"{weights[0]:.3f}" if len(weights) == 1 else "按步分段 " + "/".join(
            f"{w:.2f}" for w in r["weight"])
        if r["ridge_weight"]:
            shown += f"，岭回归 {r['ridge_weight']:.3f}"
        meaning = "本方法" if name == base else MEANING.get(
            name, "本方法与岭回归联合加权" if name.endswith("+ridge") else "")
        k = "—" if name in ("ridge", "ridge-oos", "diagonal-direct", "revision") else r["k"]
        lines.append(_row([name, meaning, k, shown, f"{r['mse']:.6f}", f"{r['mae']:.6f}",
                           f"{r['mse_change_pct']:+.2f}%", f"{r['mae_change_pct']:+.2f}%"]))

    heads = [f"{a + 1}–{b}" for a, b in parts]
    lines += ["", "### 按预测步分段的 MSE 变化", "",
              _row(["变体", *heads]), "|---|" + "---:|" * len(heads)]
    for name, r in rows.items():
        lines.append(_row([name, *(_pct(x, y) for x, y in
                                   zip(r["mse_by_lead"], s0["mse_by_lead"]))]))
    lines += ["", "### 按测试期先后四等分的 MSE 变化", "",
              "用来看记忆随部署时间增长后，增益是否变化。", "",
              _row(["变体", "第 1 段", "第 2 段", "第 3 段", "第 4 段"]), "|---|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(_row([name, *(_pct(x, y) for x, y in
                                   zip(r["mse_by_quarter"], s0["mse_by_quarter"]))]))
    if base in rows and len(rows[base]["by_k"]) > 1:
        lines += ["", f"### K 的敏感性（{base}）", "",
                  "每个 K 的权重都在验证段上单独求出。", "",
                  "| K | 测试 MSE | 测试 MAE | MSE 变化 |", "|---:|---:|---:|---:|"]
        for k, cell in rows[base]["by_k"].items():
            lines.append(_row([k, f"{cell['mse']:.6f}", f"{cell['mae']:.6f}",
                               _pct(cell["mse"], s0["mse"])]))
    lines += [
        "",
        "## 5. 对照和异常",
        "",
        f"- 耗时：验证段 {run['seconds_validation']} 秒，测试段 {run['seconds_test']} 秒。",
        "- 随机检索是有放回抽样。记忆条数不足 K 的查询，纠正量记为 0。",
        "- 输出 96、输入 96 时，逐步写入与完整写入等价，表中不会出现 stepwise。",
        f"- 偏离计划的地方：{run.get('deviations') or '无'}。",
        "",
        "## 6. 结论",
        "",
        "（按事先定好的标准填写。）",
        "",
    ]
    return "\n".join(lines)
