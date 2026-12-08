# REM：Residual Error Memory

REM 是一个即插即用的预测纠正插件。backbone 训练完成后冻结；部署期间，REM 把 backbone 每次预测的残差按因果规则写入记忆库，预测时检索出相似时刻的残差，用来纠正当前预测。

- 不改 backbone 的任何代码和参数，只读取它的预测。
- 没有神经网络，不做梯度下降。所有量都来自直接检索或闭式估计。
- 任何时刻只使用已经揭晓的数据。

## 当前状态

这是一个研究中的仓库，方法尚未定稿。目前有测试结果支撑的只有两项（Solar，GTR 官方配置，输入 96，种子 2024）：

| H | 裸 GTR（MSE / MAE） | 静态检索 | 流式检索 |
|---:|---|---|---|
| 96 | .180959 / .236758 | .179893 / .231870（−0.59% / −2.06%） | .174156 / .224108（−3.76% / −5.34%） |
| 192 | .195854 / .245260 | .195456 / .244319（−0.20% / −0.38%） | 未跑 |
| 336 | .209069 / .259592 | .203858 / .250259（−2.49% / −3.60%） | 未跑 |
| 720 | .229166 / .276389 | .216948 / .258736（−5.33% / −6.39%） | 未跑 |

这些数字来自 `legacy/` 里的脚本。其余设计（检索 key 的选择、逐步写入、与误差反馈的叠加）都在 `docs/EXPERIMENTS.md` 的阶段一里等待验证。

## 代码的验证状态

| 文件 | 作用 | 验证情况 |
|---|---|---|
| `rem/reference.py` | NumPy 参考实现，也是方法的规格说明 | 合成数据测试通过 |
| `rem/fast.py` | 批量实现，NumPy 和 PyTorch 两个后端共用一份代码 | NumPy 后端与参考实现逐项对齐；PyTorch 后端尚未运行过 |
| `rem/xp.py` | 两个后端的少量差异操作 | 同上 |
| `rem/experiments/stage1.py` | 阶段一诊断 | 在合成缓存上端到端跑通（NumPy 后端） |
| `rem/backbone/official.py` | 按官方脚本训练 backbone | 由 `legacy/` 里跑通的脚本改写，尚未在 GPU 上运行 |
| `rem/backbone/cache.py` | 缓存所有起点的预测 | 同上；内置断言会核对时间轴、周期下标和官方测试指标 |

所以第一次在 GPU 上运行时，必须先跑三个测试文件。`tests/test_fast.py` 会自动加上 PyTorch 后端，和参考实现对比。

## 目录

```
rem/reference.py          参考实现（慢，但因果性一目了然）
rem/fast.py  rem/xp.py    批量实现和后端
rem/backbone/             训练和缓存 backbone 的预测
rem/experiments/          实验脚本
tests/                    合成数据测试
legacy/                   之前在 Colab 上跑通的脚本，原样保留
docs/PROTOCOL.md          实验协议和禁用项
docs/EXPERIMENTS.md       实验计划和事先定好的判定标准
docs/REPORT_TEMPLATE.md   实验报告模板
reports/                  每个实验一份报告
```

## 测试

```
python tests/test_reference.py
python tests/test_fast.py
python tests/test_stage1.py
```

只依赖 NumPy；装了 PyTorch 时 `test_fast.py` 会多测一个后端。测试里有三类"改写未来"的检查：把某个时刻之后的数据全部改掉，此前发出的纠正量必须完全不变。

## 在 Colab 上运行阶段一

```bash
git clone https://github.com/knull-cc/REM.git
mkdir work
git clone https://github.com/knull-cc/GTR.git work/GTR
git -C work/GTR checkout be4860e0b68988bee16087b7aae5a11f7d8600eb
mkdir -p work/GTR/dataset/Solar
wget -O work/GTR/dataset/Solar/solar_AL.txt \
  https://media.githubusercontent.com/media/knull-cc/dataset/main/Solar/solar_AL.txt

cd REM
python tests/test_reference.py && python tests/test_fast.py && python tests/test_stage1.py

# H=96；H=720 时把 96 换成 720，并给第一条命令加 --num-workers 0
python -m rem.backbone.official ../work --dataset Solar --horizon 96
python -m rem.backbone.cache ../work/runs/GTR-Solar-L96-H96-seed2024
python -m rem.experiments.stage1 ../work/runs/GTR-Solar-L96-H96-seed2024/cache \
  --out reports/stage1-Solar-GTR-H96
```

阶段一只读到验证段结束，不加载任何测试数据，也不计算测试指标。H=720 的预测缓存约 20 GB。

## backbone

backbone 的代码不放进本仓库。

- GTR 官方仓库：`macovaseas/GTR`。
- 实验使用 `knull-cc/GTR` 的提交 `be4860e0b68988bee16087b7aae5a11f7d8600eb`。它和官方仓库的模型代码完全相同，差别只有三处：数据路径、脚本里的种子列表、`np.Inf` 改为 `np.inf` 以兼容 NumPy 2。
- Solar 数据：`knull-cc/dataset` 的 `Solar/solar_AL.txt`，SHA-256 `230327ef72d2abb387939d4a35d6fd34f1066071bc7c40ce7ecf5531a0122ac2`。

`rem/backbone/cache.py` 目前支持 GTR 仓库里只需要输入窗口（以及周期下标）的模型：GTR 系列、CycleNet、各种 Linear、SegRNN、PatchTST。需要时间特征和解码器输入的模型（如 iTransformer）要先扩展缓存。

## 相关工作

| 工作 | 与 REM 的关系 |
|---|---|
| EFC（arXiv 2610.22872） | 提出误差对角线，用累积岭回归把它映射到未来误差。本仓库的岭回归是它的简化版（没有 EMA，没有 GRU），只作为基线 |
| RACE（arXiv 2610.00405） | 冻结基础模型加残差检索，记忆库是静态的 |
| FreshCast（arXiv 2610.07834） | 流式检索，但检索的是未来真值而不是残差 |
| RATL（arXiv 2609.03937） | 只用训练窗口建残差记忆 |
