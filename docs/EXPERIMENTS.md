# 实验计划

固定设定：Solar，GTR 官方配置，输入 96，种子 2024。

## 阶段一：验证段诊断

不计算任何测试指标。在 H=96 和 H=720 上做。所有结果按预测步分段报告：1–24、25–96、97–336、337–720。

每项报告两个量：纠正量与真实残差的相关性 ρ，以及验证段上的相对增益（百分比）。不报告验证段 MSE、MAE 的绝对值。

| 编号 | 问题 | 比较对象（脚本里的名字） | 判定标准 |
|---|---|---|---|
| D1 | 增益来自相似性吗 | `static`、`static-random` | 随机检索的增益达到相似检索的 80% 以上：增益主要是整体偏差修正，不能归因于检索 |
| D2 | 记忆从哪来 | `static`（只用训练段）、`oos`（只用流式写入的验证窗口）、`stream`（两者合并） | 报告三者的增益，不设门槛 |
| D3 | 误差反馈基线有多强 | `ridge`、`ridge-oos`（误差对角线加累积岭回归，正则系数 1.0）；`diagonal-direct`（把误差对角线直接当纠正量） | 作为 D5 的对照 |
| D4 | 用什么当 key | `stream`（输入形态）、`key-forecast`、`key-diagonal`、`key-input+diagonal`；下限 `stream-random`，上限 `key-oracle` | 上限与输入形态的增益差距小于 1 个百分点：不改 key。误差对角线比输入形态多 1 个百分点以上：采用 |
| D5 | 检索能否在误差反馈之上再降 | 岭回归与每个检索纠正量联合求两个系数；另有 `post-ridge`（记忆里存岭回归纠正后剩下的残差） | 叠加比只用岭回归多降不到 1 个百分点：这条线停止 |
| D6 | 逐步写入有用吗 | `stream`、`stepwise` | 报告各预测步分段的差别 |
| D7 | 预测修订有信息吗 | `revision`：相邻两次预测对同一时刻的差值 | 相关性绝对值低于 0.05：放弃 |

K 的网格为 {8, 32, 128, 512}。运行 `bash scripts/REM/solar_diagnose.sh`（即 `run_rem.py --rem_stage diagnose`），每个 H 在 `rem_results/<设定名>/` 下输出 `diagnose.md` 和 `diagnose.json`。

D5 是决定性的一项。

### 实现上的约定

- **岭回归按块重估**：每 256 个起点重新求一次映射，块内共用；用到的样本只会比逐点重估更少，所以仍然满足因果规则。`ridge` 从时间轴开头就开始流式累积（包含训练段的样本），`ridge-oos` 只用验证段开始之后成熟的样本。
- **逐步写入按块实现**：把预测步每 L 步分成一块，一条记录要等这一块的最后一步揭晓后才用于这一块。这比逐步判断粗，但计算量小得多。
- **随机检索**是有放回抽样。
- **记忆条数不足 K 的查询**，纠正量记为 0。
- **距离相同时取较早的起点**，和 `legacy/` 的脚本一致。Solar 夜间的输入全为 0，归一化后的 key 完全相同，这条规则会让夜间查询总是取到最早的 K 条夜间记录。这是沿用的旧行为，是否改成取最新的记录，留到阶段一之后再定。

### 关于 D6

按输入形态检索并排除输入重叠（s ≤ t − L）时，如果 H ≤ L，逐步写入和完整写入的候选集合相同，结果必然一样。所以 H=96 时不会输出 `stepwise`，D6 只在 H=720 上有结果。

### 关于"上限"

`key-oracle` 按真实残差找近邻，用到了答案，只能作为诊断，不能出现在方法里。

## 阶段二：定稿并测试

阶段一结束后，把通过的设计写成 `run_rem.py` 的默认参数（`--rem_key`、`--rem_memory` 等），提交到仓库，然后才运行测试。

1. **主结果**：`bash scripts/REM/solar.sh`，H=96、192、336、720。表里有四行：方法本身、静态记忆、随机检索、岭回归基线。
2. **消融实验**：`bash scripts/REM/solar_ablation.sh`，同样四个步长。每一行只改方法的一个因素：

| 组 | 行 | 回答的问题 |
|---|---|---|
| 记忆来源 | `mem-train`、`mem-val`、`mem-trainval`、`mem-oos`、`mem-all` | 增益来自样本外残差，还是来自测试期间的新记录 |
| 记忆长度 | `mem-recent-7-cycles`、`mem-recent-28-cycles` | 久远的记录有没有用 |
| 检索 | `random`、`mem-train-random` | 增益是否来自相似性 |
| key | `key-input`、`key-input-raw`、`key-forecast`、`key-diagonal`、`key-input+diagonal` | 误差取决于什么 |
| 记录内容 | `value-future` | 检索残差与检索未来的差别 |
| 尺度 | `unscaled` | 尺度对齐是否必要 |
| 写入 | `stepwise` | 逐步写入是否有用 |
| 并列取舍 | `tie-latest` | 距离相同时取最早还是最新 |
| 权重 | `weight-one`、`weight-lead`、`weight-closed` | 闭式权重的作用 |
| 误差反馈 | `ridge`、`ridge-oos`、`diagonal-direct`、`REM+ridge`、`post-ridge+ridge` | 与误差反馈的比较和叠加 |

每份报告另有三张分解表：按预测步分段、按测试期先后四等分、K 的敏感性。

几组消融的读法：

- `mem-val` 的记忆是样本外的，但测试期间不更新；`mem-train` 是样本内的。两者之差是"样本内污染"的大小。`mem-oos` 与 `mem-val` 之差是"新鲜度"的贡献。
- `value-future` 用同一套检索，只把记录里的残差换成未来真值，对应 FreshCast 一类"检索未来"的做法。
- 按测试期四等分的表用来看记忆随部署时间增长后，增益是否变化。

每一行的 K 和权重都在验证段上各自选定。选参结果先写入 `<suite>-selection.json`，测试阶段只读取这个文件。

## 阶段三：扩展

- 数据集：Traffic、Electricity、Weather、ETTm1、ETTh1 等，全部报告，包括预期没有增益的。
- backbone：iTransformer、FreDN。
- 基线：TAFAS、PETSA、免训练版 RACE、简化版 FreshCast。
- 互补性对照：更长的输入、并入验证段重训、在线微调。

阶段二有结果后再细排。

## 已有结果

见 `README.md` 和 `reports/`。
