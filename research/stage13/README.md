# CradleWM · 第十三阶段

2026-12-20 · 本地模拟研究。先打开 CradleWM-Stage13-Lab.html。它直接执行保存的两份陶艺程序。选择施釉、出窑，再让模型忘掉甲绘过花的步骤。演示不联网。

## 本轮学到了什么

* 数字装置只给匿名按钮和实验结束的读数。CWM 会寻找能暴露错误的后续按键，用对这些按键的预测来记录过去经历的差别，再把它们编译成独立的读出、保留和更新程序。每一步只读取上一时刻的记忆。程序可以输出零个或多个记录项，一项不一定是一比特。程序和原始状态图在每个可达转移上相同，编译本身没有提高精度。新设备分别从头学，并无跨任意设备发明新运算指令的结论。
* 连续装置只给一串控制量和末端带噪位移。physical/ 中，第一版允许无记忆或一个记忆量的小表达式。看见陌生连续装置上的失败后，研究者提供了一至四阶线性递推选项，在新参数上复验。运行时不读取模拟器状态。两条路径使用不同传感器接口，由调用方选择。没有训练统一的端到端模型。
* 长期留存按重新测量成本和近期出现频率排序，三条程序可执行。独立哈希账本记次数和成本，不能恢复被删除的程序。评测中每次另给 40 条识别读数。重学的结果只在未命中时可用，使用按需重学的固定种子和收费口径。活动任务是已见装置按顺序复现。没有预测从未见过的知识在未来能值多少钱。

## 代码入口

Python 3.13.7，NumPy 2.4.6。无需 GPU、在线服务或模型下载。使用 Python 的普通模式，保留断言。执行目录为本文件所在文件夹。

~~~python
from cradle13 import Library, induce, fit_motion, Motion, displacement
from study import instrument
from discover import Program

# 示例环境。对模型开放的接口只有复位后的一次末端读数。
device = instrument(0, 1)
def observe(actions):
    return device.run(actions)[1]

p, report = induce(observe)
assert p.run([0, 2, 3])[1] == 1
assert p.run([1, 2, 3])[1] == -1
state, reading = p.step(p.start, 0)
exported = p.export()
recovered = Program(**exported)

bank = Library(capacity=3)
rule, evidence = bank.encounter(observe, seed=7)
bank = Library.restore(bank.save())
~~~

在线存储默认在最近一次构图后通过 96 次新检查即可提早停止。对稀有事件较多的设备可使用 full=True 运行完整学习。主试验中的完整版本固定上限 768，噪声压力测试和早停结果各自单列。

连续接口使用 model, info = fit_motion(X, y, V, dy)。拟合和选择矩阵形状分别为 (384,8)、(128,8)，每行只对应一个带噪末端标量，输入单位为毫米，值域 [-4,4]。调用 model.reset() 后逐步传 model.step(x)，或者用 model.predict(X) 做独立批次。Motion(model.definition) 从导出的定义重新开始。displacement(primitive, dials) 支持第十二阶段的双输入可调用部件，要求部件输出已标定到上述范围。接口兼容性不代表已验证任意多级迁移。

## 快速复核

~~~powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B test_api.py
python -B inspect13.py
python -B economy.py
python -B -m neural.test
python -B -m physical.audit
~~~

test_api 检查地址、持久化、仿真外接口、96 个连续流式模型和 96 个追加数字程序。inspect13 核验最初的模型、测量摘要、对照、单独冻结每一格以及 15,360 条价值评测记录的统计。神经对照快速复核读取先前预测，全量研究会重新训练。

## 从头计算

另用一份解压副本。以下程序会重写实验结果。若需对校验文件做逐字节比较，请先完成快速复核。平台、底层线性代数和浮点精度差异可能改变最后几位或临界选择。

~~~powershell
python -B study.py 12
python -B inspect13.py
python -B economy.py
python -B -m stress.study
python -B practical.py
python -B distribution.py
python -B -m physical.study
python -B -m physical.follow
python -B -m physical.audit
python -B -m physical.explain
python -B demo.py
~~~

## 如何读这些数字

* PLAN.md、seal.json 与 exam.json 分别给出初始计划、学习代码与试题指纹。数字装置以单一内部设计者隔离上下文出题。组号决定布局和有限参数，16 组不能视作从所有物理装置中随机抽取的 16 套机制。重采样区间只描述当前变体。无外部预注册。
* results/cases.csv 和 diagnostic.csv 以 0 灯箱、1 双格滑槽、2 转盘、3 静态琴编号。主比较只计前三类。所有数字程序在复位后通过两台有限状态机的同步可达性检查。两段相同后缀上对调记忆，结果只是互换，不能计作独立证据。单格冻结和擦除实验才直接干预记忆。数字装置的传感器有已知离散刻度，主试验噪声极小。
* 固定两步试法在 48 个主装置中有 32 个超过预算，回退到一步。放宽预算可全部学对。补充对照 fixed10 在看过前三类后设计，另两类新装置由新的隔离上下文在锁定后给出。stress/PLAN.md 中 3 是双仓配货台，4 是陶艺工坊，对应 stress/extra 内的 0、1。stress.csv 的 exact 指从复位开始对所有有限长度正确。error 只看随机长序列。practical.csv 是事后用满预算的预定随机试法和早停敏感性分析。每个版本的 12 个固定试法排列不可算成 12 台独立设备。
* events.csv、costs.csv 和 value.csv 记录初始价格分析。calls 计末端测量，actions 计实际按键。empty 也付识别费，economy.py 的 skip 扣除每轮 40 次，作为更公平的不存储对照。discount 去掉重学价格这项权重。late_ 文件是更换装置后的描述性回放。三种按键重排乘三类设备产生九个候选位置，可能功能重复。不同组之间不共享程序。训练计算量和允许重置的成本均不能直接换算为实体机器人费用。
* 连续实验见 physical/README.md。crossings.csv 的 2,048 对轨迹专用于诊断，不能作独立训练样本或统计组。正规报告分开列出已知失败后的复验和未知装置上的失败。

## 方法背景

主动试验与反例细分可追溯至 Dana Angluin (1987), [Learning regular sets from queries and counterexamples](https://doi.org/10.1016/0890-5401(87)90052-6)。用未来试验的预测刻画当前状态参见 Littman, Sutton & Singh (2001), [Predictive Representations of State](https://proceedings.neurips.cc/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)。这里的实作针对有读数的按键系统，训练阶段没有等价性神谕。有限预算下可能错过罕见差异，穷举可达行为仅用于训练完成后的独立检查。
