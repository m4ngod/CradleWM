# CradleWM 第十阶段 · 学习并改写中间计算

研究日期为 2026 年 12 月 20 日。本包提供可单独调用的统一模型、受控仿真、对照模型、分阶段方案、输入校验和参考汇总表。工作目录建议放在 X 盘。仅使用 Python 标准库和 NumPy，实测环境为 Windows、Python 3.13.7、NumPy 2.4.6。无网络或 GPU 依赖。

## 快速验证

从解压目录打开 PowerShell。请保留断言，避免使用 -O 或 -OO。先验证清单，再用一组样本检查调用方式。

```powershell
$env:PYTHONUTF8 = '1'
python -B reproduce.py check
python -B demo.py
```

示例输出每个对象所属套件、机制、实际采用的模型、256 个动作上的平均绝对误差（毫米）和下一次决策编号。机制名仅用于打印和统计。统一模型见 cradle10.py。示例覆盖 3 类任务的 12 个变化对象和 3 个稳定对照。

## 完整复现

```powershell
python -B reproduce.py replication
```

指定一个尚不存在的子目录名。脚本会新建目录，复制代码与固定输入，将临时文件、生成记录和重算表保存到该目录，并与包内的 17 张表比对。重复运行时可改用 replication2。脚本默认启用多进程，每个进程的 BLAS 并行度设为 1。数值表先比较字节，再允许相对 1e-6、绝对 1e-7 的浮点误差。跨版本的数值差异也可能改变离散选择。报告环境对全部 17 张表及 176 份本地分组记录进行了逐字节复核。逐对象记录通过生成器复现，未随包分发。

## 接入自己的观测

```python
from cradle10 import fit

model = fit(pool, measure, review_x, review)
prediction = model(new_histories)
print(model.evidence)
i, command = model.plan(history, position, goal, plans, last=False)
```

- pool 为 (192, 8, 3) 的实数数组。每个动作历史含 8 个时刻和 3 个输入通道。measure(i) 只返回第 i 条历史的一次带噪标量响应差，按模型请求测量 48 个不同下标。
- review_x 为独立的 (16, 8, 3) 数组。模型冻结候选后仅调用一次 review()，按输入顺序接收形状为 (16,) 的 NumPy 数组。复核数据不再参与拟合。评分动作应与两者分离。
- new_histories 形状为 (N, 8, 3)，返回 N 个预测值。evidence 记录触发情况和最终选择。出现警报并不保证扩展获准。部署接口按需生成新候选，研究脚本还会离线计算消融对照。
- plan 使用本次仿真的已知一维位移累加规则。history 形状为 (8, 3)，plans 为 (K, 2, 3, 3)，表示 K 组提案、每组两个动作块、每块三步三通道。只执行返回的首块，再更新历史和实测位置。最后一轮设置 last=True。噪声尺度、响应单位和状态更新规则见 runtime.py、previous/core8/learner.py 和 control.md，迁移到其他环境时需要重新标定。

## 实验路径与证据

| 入口 | 问题 | 结果 |
|---|---|---|
| protocol.md、study.py | 何时修改中间计算，冻结函数能否迁移 | out/results.csv、pairs.csv、shapes.csv、portability.csv |
| allocation.md、allocation.py | 相同复用条件下主动选点能否提高效率 | out/allocation.csv、allocation_pairs.csv |
| regression/PLAN.md、regression/run.py | 已知旧任务的回归表现 | regression/verification.csv、summary.csv、pairs.csv |
| temporal/protocol.md、temporal/run.py | 首轮失败后，能否学出时间权重 | temporal/summary.csv、paired.csv、directions.csv |
| frontier.md、frontier.py | 统一模型选择输入方向或时间权重 | out/frontier.csv、frontier_pairs.csv、routes.csv |
| control.md、control.py | 六次滚动决策的终点表现 | out/control.csv、control_pairs.csv |

previous/ 包含所需的第八、九阶段模块和由此前 8,448 对来源观测构成的经验库。新函数迁移按每组另计 256 对来源观测。regression/prior.csv 是旧实验的固定参照。复现从这些已有输入开始。各套件样本和来源可重叠，分开计分。统一实验的 384 个变化对象包括 96 个封存新机制对象和 288 个已知机制的新样本。研究者提供可修改的结构类别，模型学习位置、函数、输入和采纳决策。当前证据来自内部仿真。

研究脚本与方案分阶段锁定。首轮原始统计把达标率同误差一起按越低越好计算胜负，替换局部规律后也沿用了来源库原槽位的标签。复现脚本自动执行 tables.py，修正达标率的胜负方向，并将来源槽位和真实对应关系分列。原表保存在新目录内的 private/。这两项修正未改变主误差、区间或模型选择。
