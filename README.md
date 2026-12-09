# REM：Residual Error Memory

REM 是一个即插即用的预测纠正插件。backbone 训练完成后冻结；部署期间，REM 把 backbone 每次预测的残差按因果规则写入记忆库，预测时检索出相似时刻的残差，用来纠正当前预测。

- 不改 backbone 的任何代码和参数，只读取它的预测。
- 没有神经网络，不做梯度下降。所有量都来自直接检索或闭式估计。
- 任何时刻只使用已经揭晓的数据。

仓库沿用 [Time-Series-Library](https://github.com/thuml/Time-Series-Library) 的组织方式：`run*.py` 是入口，`exp/` 放实验类，`models/`、`layers/`、`data_provider/`、`utils/` 放 backbone，`scripts/` 里每个数据集一个脚本。

## 仓库由两部分组成

**1. GTR 的完整代码，一个字节都没有改。** 来源是 `knull-cc/GTR` 的提交 `be4860e`，共 71 个文件。`docs/gtr_manifest.json` 记录了每个文件的 SHA-256，`tests/test_gtr_untouched.py` 逐个核对。原仓库的 README 改名为 `GTR_README.md`，其余文件的路径不变。

`knull-cc/GTR` 与官方仓库 `macovaseas/GTR`（提交 `d941619`）的模型代码完全相同，差别只有三处：脚本里的数据路径和种子列表、`requirements.txt`、`utils/tools.py` 里 `np.Inf` 改为 `np.inf` 以兼容 NumPy 2。

**2. REM 新增的文件。** 只新增，不替换。

```
run_rem.py              入口。backbone 的参数与 run.py 逐字相同，后面追加 --rem_* 参数
exp/exp_rem.py          Exp_REM(Exp_Main)：缓存、诊断、选参、测试四个阶段
rem/reference.py        参考实现，也是方法的规格说明（慢，但因果性一目了然）
rem/fast.py  rem/xp.py  批量实现，NumPy 和 PyTorch 两个后端共用一份代码
rem/suite.py            主结果和消融实验各包含哪些行
rem/evaluate.py         验证段求和、选参、测试段评测
rem/pipeline.py         选参阶段和测试阶段；选参结果先落盘，测试阶段只读不改
rem/diagnose.py         阶段一诊断
rem/report.py           生成报告
scripts/REM/            每个数据集的脚本
tests/                  合成数据测试
docs/                   协议、实验计划、报告模板
legacy/                 整理成本仓库之前在 Colab 上跑通的脚本，原样保留
reports/                实验报告
```

## 运行

数据放在 GTR 官方脚本约定的位置，例如 `./dataset/Solar/solar_AL.txt`。

```bash
# 0. 第一次在一台机器上运行时，先跑测试
for t in tests/test_*.py; do python $t || break; done

# 1. 阶段一：训练 backbone，缓存预测，只在验证段上做诊断（H=96、192、336、720）
bash scripts/REM/solar_diagnose.sh

# 2. 主结果：验证段选参，测试段报告（H=96、192、336、720）
bash scripts/REM/solar.sh

# 3. 消融实验
bash scripts/REM/solar_ablation.sh
```

`bash run_rem.sh` 按这个顺序把四步连起来跑，某一步失败不影响后面的步骤。

三个脚本共用检查点和缓存：某个设定已有检查点就不再训练，已有缓存就不再重算。报告写在 `./rem_results/<设定名>/`，测试结果另外追加到 `result_rem.txt`。

backbone 的训练走的是 GTR 自带的 `Exp_Main.train`，超参数与 `scripts/GTR/solar.sh` 相同（测试会核对），设定名也与 `run.py` 相同，所以用官方 `run.py` 训练出的检查点可以直接被 `run_rem.py --is_training 0` 使用。

H 不小于 336 时，脚本会跳过官方的 `Exp_Main.test`，因为它把全部预测放在内存里；测试集指标改由缓存阶段逐批计算。H 不大于 192 时两者都算，并要求相差不超过 5e-6。

### 四个阶段

| `--rem_stage` | 做什么 | 读哪些数据 |
|---|---|---|
| `cache` | 用冻结的 backbone 预测时间轴上的每一个起点 | 全部 |
| `diagnose` | 阶段一的 D1–D7 | 到验证段结束为止 |
| `select` | 为每一行选 K 和权重，写入 `<suite>-selection.json` | 到验证段结束为止 |
| `test` | 读取选参文件，在测试段上评测并生成报告 | 全部 |
| `all` | `cache`、`select`、`test` 依次执行 | |

### 方法的配置

| 参数 | 默认 | 含义 |
|---|---|---|
| `--rem_key` | `input` | 用什么比较两个时刻：`input`、`input-raw`、`forecast`、`diagonal`、`input+diagonal` |
| `--rem_memory` | `all` | 记忆来源：`train`、`val`、`trainval`、`oos`、`all` |
| `--rem_window` | `0` | 只保留最近 N 条记录，0 表示全部保留 |
| `--rem_value` | `residual` | 记录里存什么：`residual`、`future`、`post-ridge` |
| `--rem_scaled` | `0` | 记录与查询之间是否按输入标准差换算（12 月 9 日起默认关闭，原因见 `docs/EXPERIMENTS.md`） |
| `--rem_stepwise` | `0` | 是否逐步写入 |
| `--rem_latest` | `0` | 距离相同时是否取最新的记录 |
| `--rem_weight` | `closed` | 纠正量的权重：`closed`、`one`、`lead` |
| `--rem_k` | `8 32 128 512` | K 的候选，在验证段上选 |

默认值是目前的做法，不是定稿。阶段一的结果出来后再定，定了之后才跑测试集。

## 消融实验

`--rem_suite ablation` 以方法的配置为基准，每一行只改一个因素（定义在 `rem/suite.py`）：

| 组 | 行 | 回答的问题 |
|---|---|---|
| 记忆来源 | `mem-train`、`mem-val`、`mem-trainval`、`mem-oos`、`mem-all` | 增益来自样本外残差，还是来自测试期间的新记录 |
| 记忆长度 | `mem-recent-7-cycles`、`mem-recent-28-cycles` | 久远的记录有没有用 |
| 检索 | `random`、`mem-train-random` | 增益是否来自相似性 |
| key | `key-input`、`key-input-raw`、`key-forecast`、`key-diagonal`、`key-input+diagonal` | 误差取决于什么 |
| 记录内容 | `value-future` | 检索残差与检索未来的差别 |
| 尺度 | `scaled` 或 `unscaled` | 尺度对齐是否必要 |
| 写入 | `stepwise` | 逐步写入是否有用（只在 H 大于输入长度时有区别） |
| 并列取舍 | `tie-latest` | 距离相同时取最早还是最新 |
| 权重 | `weight-one`、`weight-lead`、`weight-closed` | 闭式权重的作用 |
| 误差反馈 | `ridge`、`ridge-oos`、`diagonal-direct`、`REM+ridge`、`post-ridge+ridge` | 与 EFC 式误差反馈的比较和叠加 |

每份报告还包含三张分解表：按预测步分段、按测试期先后四等分、K 的敏感性。与基准配置相同的行会自动去掉。

## 当前状态

方法尚未定稿。目前有测试结果支撑的只有两项（Solar，GTR 官方配置，输入 96，种子 2024），来自 `legacy/` 里的脚本：

| H | 裸 GTR（MSE / MAE） | 静态检索 | 流式检索 |
|---:|---|---|---|
| 96 | .180959 / .236758 | .179893 / .231870（−0.59% / −2.06%） | .174156 / .224108（−3.76% / −5.34%） |
| 192 | .195854 / .245260 | .195456 / .244319（−0.20% / −0.38%） | 未跑 |
| 336 | .209069 / .259592 | .203858 / .250259（−2.49% / −3.60%） | 未跑 |
| 720 | .229166 / .276389 | .216948 / .258736（−5.33% / −6.39%） | 未跑 |

## 代码的验证状态

| 部分 | 验证情况 |
|---|---|
| `rem/reference.py` | 合成数据测试通过 |
| `rem/fast.py`（NumPy 后端） | 与参考实现逐项对齐，覆盖全部消融选项 |
| `rem/evaluate.py`、`rem/pipeline.py`、`rem/diagnose.py` | 在合成缓存上端到端跑通；报告里的测试 MSE、MAE 用参考实现重新算过 |
| `rem/fast.py`（PyTorch 后端）、`rem/xp.py` 的 PyTorch 部分 | **尚未运行过**。`tests/test_fast.py` 在装有 PyTorch 的机器上会自动测试它 |
| `exp/exp_rem.py`、`run_rem.py`、`scripts/REM/` | **尚未在 GPU 上运行过**。缓存阶段内置断言：时间轴、周期下标与官方数据集一致，测试指标与官方输出一致 |

测试里有三类"改写未来"的检查：把某个时刻之后的数据全部改掉，此前发出的纠正量、阶段一的统计量和选参文件必须完全不变。

`Exp_REM.cache` 目前支持只需要输入窗口（以及周期下标）的模型：GTR 系列、CycleNet、各种 Linear、SegRNN、PatchTST。需要时间特征和解码器输入的模型（如 iTransformer）要先扩展它。

## 相关工作

| 工作 | 与 REM 的关系 |
|---|---|
| EFC（arXiv 2610.22872） | 提出误差对角线，用累积岭回归把它映射到未来误差。本仓库的 `ridge` 是它的简化版（没有 EMA，没有 GRU），只作为基线 |
| RACE（arXiv 2610.00405） | 冻结基础模型加残差检索，记忆库是静态的 |
| FreshCast（arXiv 2610.07834） | 流式检索，但检索的是未来真值而不是残差 |
| RATL（arXiv 2609.03937） | 只用训练窗口建残差记忆 |

GTR 的许可证见 `LICENSE`（Apache-2.0）。
