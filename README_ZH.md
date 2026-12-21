<h1 align="center">DINO-JEPA</h1>

<p align="center">
  <strong>面向机器人操作的联合嵌入预测与控制（Joint-Embedding Prediction and Control）</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg" alt="PyTorch 2.1+"></a>
  <a href="https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-v1.0.0-2ea44f.svg" alt="Release v1.0.0"></a>
  <a href="https://developer.nvidia.com/isaac-sim"><img src="https://img.shields.io/badge/Isaac%20Sim-4.5-76b900.svg" alt="Isaac Sim 4.5"></a>
  <a href="adroit/README.md"><img src="https://img.shields.io/badge/MuJoCo-Adroit%2030--DoF-0077b6.svg" alt="MuJoCo Adroit 30-DoF"></a>
  <a href="adroit_pen/README.md"><img src="https://img.shields.io/badge/MuJoCo-Adroit%20Pen%2024--DoF-6f42c1.svg" alt="MuJoCo Adroit Pen 24-DoF"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#项目简介">项目简介</a> ·
  <a href="#模型架构">模型架构</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#运行指南">运行指南</a> ·
  <a href="#代码索引">代码索引</a> ·
  <a href="deploy/README_DEPLOY_ZH.md">真机部署指南</a>
</p>

---

![PiPER 180度翻面与直接搬运，以及 Adroit 灵巧手双视角搬球演示](docs/media/dino_jepa_rollouts.png)

> **图 1：部分成功 rollout 演示。** 时间从左向右推进。**(a)** 无论支架初始正放还是反放，PiPER 抓的都是同一个 9.9 mm 侧边特征，只有上面那组需要空中 180° 翻面。**(b)** 上下两行是同一回合 Adroit 灵巧手在不同视角下的同步画面。  
> 演示视频：[180° 翻面](docs/media/full_dr_mpc_flip_ep2_PASS.mp4) · [直接搬运](docs/media/full_dr_mpc_direct_ep1_PASS.mp4) · [灵巧手搬球](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) · [手内转笔 (DR)](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4)

## 项目简介

**DINO-JEPA** 是一个约 45M 参数的纯 Transformer 世界-动作模型（World–Action Model），面向基于视觉的机器人操作任务。它把 **Flow-Matching 动作块（Action-Chunking）策略**、**JEPA（联合嵌入预测架构）世界模型**和**安全门控潜空间 MPC** 整合成了一套端到端闭环框架。

工作流程很直观：策略网络根据双目 RGB 画面和机械臂当前位姿，一口气提出多组候选动作序列；世界模型则在 latent space（潜空间）里提前推演每组动作的后果，把容易翻车的候选筛掉，挑最稳妥的一组去执行。我们在**两种差异很大的机器人本体、三项递进操作基准**上验证了同一套架构：

- **6 轴松灵 AgileX PiPER（Isaac Sim 4.5 仿真 + 真机）：** 工业支架抓取与条件 180° 空中翻面。在视觉和物理全量 Domain Randomization（DR）测试中，开启潜空间 MPC 完成了 **16/20（80%）** 次摆放，不开规划直接跑纯策略只完成了 **10/20（50%）**。
- **30 自由度 Shadow Hand（`AdroitHandRelocate-v1`，MuJoCo 4.2）：** 纯视觉灵巧手搬球（本体输入中彻底屏蔽球和目标坐标）。同种子视觉随机化测试中，纯策略和 MPC 均达到 **20/20（100%）**；另一组 50 种子视觉 DR 验证中，MPC 达到 **49/50（98%）**。
- **24 自由度 Shadow Hand（`AdroitHandPen-v1`，MuJoCo 4.2）：** 固定手腕纯手内五指转笔（本体输入彻底屏蔽笔位姿、目标朝向与关节速度）。在独立 50 种子视觉 DR 测试中，MPC 达到 **40/50（80%）** DAPG-20 成功率、**107.5** D4RL 归一化得分（纯双目 RGB 反超 100.0 全状态专家基准），且 **0.0%** 零掉笔。

### 核心设计

- **结构化空间潜空间：** 双视角共享 `DINOv2-S/14` 视觉主干（前 8 层冻结保泛化，后 4 层微调适配任务），用无损 `2 × 2` patch merging（每视角 `7 × 7` 空间 token）加可微 Spatial Softmax 关键点保留几何精度（PiPER / Adroit 搬球为 `102` token，Adroit 转笔为 `103` 视觉+静态 token、无速度通道），全程纯 `LayerNorm`（零 `BatchNorm` 统计漂移）。
- **防“抄近路”的策略输入隔离：** Flow-Matching DiT 策略只能看最近 3 帧的视觉历史 + 当前这一帧的静态位姿（共 `301` 个 token），把历史位姿和关节速度彻底挡在门外，逼策略老老实实看图干活，而不是靠机械臂惯性外推动作。
- **多尺度 EMA-JEPA 世界模型：** 6 层 block-causal Transformer 在潜空间里同时学 1 步细粒度（fine）和 16 步大跨度（macro）动态，对齐 stop-gradient EMA 目标编码器，并结合 `SIGReg`、`SADL`、`VICReg` 三个正则项防止表征坍缩。
- **纯视觉 Critic 与安全门控 MPC：** 把纯视觉 critic 和全状态 critic 拆开联合打分，防止“空手伸到目标区骗分”；推理时默认信任策略的确定性均值输出，只有候选动作同时过风险门槛和得分增益门槛才接管切换。
- **无仿真依赖真机部署：** `deploy/` 目录自带独立推理引擎、纯 NumPy URDF 正运动学、双目机位对齐核查、`--dry-run` 只读自检以及浏览器 Web 控制台。

## 模型架构

![DINO-JEPA 网络结构图](docs/media/dino_jepa_architecture.svg)

> **图 2：DINO-JEPA 在 PiPER 上的网络结构。** 蓝色、琥珀色、紫色分别表示视觉、静态位姿和关节速度；实线箭头传特征，虚线箭头表示条件注入（conditioning）。空间网格与关键点热力图为示意画法。[打开矢量原图](docs/media/dino_jepa_architecture.svg)

### 表征与预测

两路 RGB 画面共用同一个 `DINOv2-S/14` 编码器（冻结 `blocks 0–7`，微调 `blocks 8–11`）。每个视角通过 `2 × 2` patch merging 得到 `49` 个空间 token，再通过 Spatial Softmax 提取 `1` 个关键点 token。合起来的 `100` 个视觉 token 先经过一个两层的视觉 Transformer 交互融合，再由独立的静态位姿编码器和速度编码器各拼上 `1` 个本体 token，组成每帧 **102 个 256 维 token** 的潜状态。

[Flow-Matching 策略网络](models/jepa_lewam.py)只关注三帧视觉历史加上当前帧的静态位姿（共 `301` 个 token），从结构上限制策略靠近期运动惯性外推动作。6 层 block-causal 的 JEPA 预测器则保留三帧完整的 `306` 个 token（包含速度信息），用来准确推演候选动作序列执行后场景会怎么变化。

### 训练与潜空间 MPC 控制

训练时，预测器去拟合一个由 EMA（指数移动平均）更新、且做了 stop-gradient 的目标编码器所给出的未来表征，同时监督 `1` 步（fine）和 `16` 步（macro）两个时间跨度。[总损失函数](models/losses.py)把预测损失、Flow-Matching 损失、抓取几何与任务进度的辅助监督，以及 `SIGReg`、`SADL`、`VICReg` 三个防坍缩正则项合在一起联合优化。

推理时，[模型预测控制器（MPC）](models/mpc_controller.py)会评估 `20` 组候选动作序列（包含策略默认的确定性均值输出）。世界模型在潜空间里对每组候选连续推演两步 16 步跳跃，再交给纯视觉 critic 和全状态 critic 一起打分，估算进度和翻车风险。控制器默认执行确定性均值输出，只有某组候选同时满足风险门槛和得分增益门槛（在 PiPER 上还不能把朝上的涂层面翻反）才会切过去。选定后执行前 `8` 步动作，再重新规划。

| 配置项 | PiPER | Adroit 搬球 | Adroit 转笔 |
|:---|:---|:---|:---|
| 机器人本体 | AgileX PiPER（6 轴 + 平行夹爪） | Shadow Hand（6 腕 + 24 指自由度） | Shadow Hand（24 自由度纯手内，手腕固定） |
| 仿真引擎 | Isaac Sim 4.5 + 240 Hz PhysX | MuJoCo 4.2，`AdroitHandRelocate-v1` | MuJoCo 4.2，`AdroitHandPen-v1` |
| 相机视角 | 顶视 + 腕视 | 全局 + 侧视 | 掌心俯视 + 94° 正交斜侧视 |
| 本体输入（proprioception） | 16 维位姿 + 6 维速度 | 33 维位姿 + 30 维速度 | 24 维静态指腕关节角（零速度） |
| 动作块（action chunk） | 16 步 × 7 维控制（步距 8） | 16 步 × 30 维控制（步距 8） | 12 步 × 24 维控制（步距 4） |
| 评测模型 | 44.95M 参数（Stage 2） | 45.17M 参数（Stage 1） | 45.91M 参数（Stage 1） |

## 实验结果

以下所有成功率均来自仿真测试。**K = 1** 表示纯策略直接执行，**K = 20** 表示开启潜空间 MPC 规划。PiPER 的 Domain Randomization（DR）同时随机化视觉外观和物理参数；标准 Adroit 测试集只改变视觉外观。

### PiPER · 条件翻面支架摆放

机械臂要夹住工件侧边宽 `9.9 mm` 的卡扣（`B4-R`），抓起后放到目标区域并确保涂层一面最终朝上。[仿真环境](env/isaac_tabletop_env.py)的成功判定为：放稳后水平落点误差 `≤ 14 cm`，且倾角约 `≤ 20°`。每套测试固定包含 `10` 次需要空中 180° 翻面（`−Z`）和 `10` 次直接搬运（`+Z`）。

**表 1：PiPER 按初始正反面拆分的成功率。** 两行 Full DR 使用完全一致的随机种子和初始朝向；Replan 为开启 Isaac Sim 共享 GPU 时，每 `0.8 s` 执行周期的平均规划耗时。

| 测试条件 | 控制器 | 总成功率 | 翻面（`−Z`） | 直搬（`+Z`） | 规划耗时 |
|:---|:---|---:|---:|---:|---:|
| 标称环境（`DR 0.0`） | MPC（`K=20`） | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| 全量 DR（`1.0`） | 纯策略（`K=1`） | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| 全量 DR（`1.0`） | MPC（`K=20`） | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| 越界强 DR（`1.5`） | MPC（`K=20`） | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

在 20 个配对的全量 DR 种子上，有 `7` 次只有 MPC 成功、`1` 次只有纯策略成功，净提升 **+30 个百分点**，多出来的 `6` 次成功里有 `4` 次来自高难度的 180° 翻面回合。*（样本量为 20 时，单个回合会影响总体成功率 5 个百分点。）*

原始数据与图表：[逐回合报告 JSON](docs/media/robustness_report_v5.json) · [基准对比图](docs/media/robustness_benchmark_v5.png) · [训练曲线](docs/media/stage1_v5_training_curves.png)

<details>
<summary>展开查看：PiPER 详细诊断指标、RTX 4090 独立推理耗时与更多录屏</summary>

| 测试套件 | 抬升率 | 初始正反识别 | 零碰桌率¹ | 落点误差² | 倾角² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ 最终[评测记录](eval/evaluate.py)中桌面碰撞次数为 0 的回合占比（不累计整条轨迹中的瞬时接触）。  
² 仅统计成功回合的水平落点误差均值与倾角均值。

脱离 Isaac Sim、在单张 RTX 4090 上独立实测耗时：MPC 单次重规划 **105.6 ms**，纯策略 **56.5 ms**，10 Hz 中间帧单步观测编码 **12.9 ms**（每 8 步重规划一次）。

[翻面分镜](docs/media/verify_full_dr_mpc_flip.png) · [直搬分镜](docs/media/verify_full_dr_mpc_direct.png) · [标称视频](docs/media/nominal_mpc_flip_ep0_PASS.mp4) · [强 DR 视频](docs/media/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### Adroit · 灵巧手搬球

Shadow Hand 灵巧手要把球搬到绿色目标 `10 cm` 以内并[连续稳住 5 步](adroit/configs/config.py)。评测使用的是离线训练第 `3,000` 步的 checkpoint，数据由 `180` 条专家轨迹、`25` 条扰动失败轨迹和 `25` 条空手诱饵轨迹组成，本体输入中彻底剔除了球和目标的坐标。

**表 2：Adroit 同种子配对测试结果。** 每组纯策略与 MPC 均使用相同的 20 个随机种子；终态距离为全部回合结束时球心到目标的平均距离。

| 测试条件 | 控制器 | 成功率 | 终态距离 | 掉落率 | 规划耗时 |
|:---|:---|---:|---:|---:|---:|
| 标称环境 | 纯策略（`K=1`） | 19/20 (95%) | 4.77 cm | 5% | 127.7 ms |
| 标称环境 | MPC（`K=20`） | 19/20 (95%) | 4.76 cm | 5% | 197.3 ms |
| 视觉 DR（`1.0`） | 纯策略（`K=1`） | 20/20 (100%) | 4.58 cm | 0% | 128.3 ms |
| 视觉 DR（`1.0`） | MPC（`K=20`） | 20/20 (100%) | 4.54 cm | 0% | 193.0 ms |

表 2 里两种控制器每次都能顺利接触并抬起球；在这里开规划会增加耗时，但没有改变成败结果。在另一组独立的 **50 种子视觉 DR 验证**中，MPC 拿到了 **49/50（98%）**，平均终态距离 `5.27 cm`（该组种子仅跑了 MPC）。

**组合强扰动压测：** 同时拉高视觉 DR（`1.5`）、`1.5×` 球重、`0.55×` 摩擦、接近阶段 `4.5 cm` 外力推偏和动作噪声（`σ = 0.08`），两种控制器成功率都掉到 **13/30（43.3%）**，掉落率均为 `23.3%`。

原始数据与图表：[配对评测 JSON](docs/media/adroit/stage1_eval_report.json) · [压测报告 JSON](docs/media/adroit/stress_test_report.json) · [基准图](docs/media/adroit/stage1_benchmark.png) · [训练曲线](docs/media/adroit/stage1_training_curves.png)

<details>
<summary>展开查看：Adroit 输入敏感度探针、空手防骗分核查与录屏</summary>

- **输入敏感度探针（[probe 报告](docs/media/adroit/sensitivity_probe.json)）：** 跨回合互换双目画面带来的动作变化幅度，在初始接近阶段是互换本体状态的 **5.43 倍**，接触阶段为 **2.82 倍**，搬运阶段为 **1.07 倍**；单独互换关节速度对确定性策略输出没有任何可测影响。
- **空手诱饵审计（[压测脚本](adroit/eval/stress_test.py)）：** 10 次不抓球直接把空手伸进绿色目标区的测试中，纯视觉 critic 打出的平均价值只有 `0.111`，失败概率高达 `1.000`，抓取概率 `< 0.001`，有效杜绝“空手骗分”。

[标称视频](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [标称分镜](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.png) · [视觉 DR 分镜](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.png)

</details>

### Adroit Pen · 24 自由度手内转笔

固定手腕的 Shadow Hand 仅靠五指步态（finger gaiting）在掌心将细长笔旋转对齐随机 3D 半透明绿色目标朝向（距离 `< 7.5 cm` 且余弦 `> 0.95`，即倾角 `≤ 18.2°`）且不掉落（`pen_z ≥ 7.5 cm`）。评测权重（`45.91M` 参数）为 Stage 1 第 `4,000` 步 checkpoint，离线训练集仅 `< 1 GB`（`300` 条 MuJoCo 4.2 真物理回放 `D4RL/pen/expert-v2` + `35` 条真实掉笔/错位失败 + `35` 条空手/错向诱饵），策略输入彻底剔除笔位姿、目标朝向与关节速度。

**表 3：Adroit Pen 未见种子闭环评测结果。** `DAPG-20` 要求 100 步内精准对齐 `≥ 20` 步（`Strict-25` 为 `≥ 25` 步）；`D4RL` 为行业标准归一化得分（`100.0` = 全状态专家基准）。

| 测试条件 | 控制器 | DAPG-20 / Strict-25 | D4RL 得分 | 掉笔率 | 平均对齐步数 | 规划耗时 |
|:---|:---|---:|---:|---:|---:|---:|
| 标称环境（20 种子） | 纯策略（`K=1`） | 13/20 (65%) / 65% | 97.9 | 5.0% | 46.9 | 17.0 ms |
| 标称环境（20 种子） | MPC（`K=20`） | **14/20 (70%)** / **70%** | **100.9** | 5.0% | **48.8** | 30.2 ms |
| 视觉 DR `1.0`（20 种子） | 纯策略（`K=1`） | 14/20 (70%) / 70% | 99.9 | **0.0%** | 48.2 | 16.3 ms |
| 视觉 DR `1.0`（20 种子） | MPC（`K=20`） | 14/20 (70%) / 70% | 95.6 | **0.0%** | 45.6 | 29.3 ms |
| **视觉 DR `1.0`（50 种子）** | 纯策略（`K=1`） | **40/50 (80%)** / **80%** | 106.9 | **0.0%** | **50.8** | — |
| **视觉 DR `1.0`（50 种子）** | MPC（`K=20`） | **40/50 (80%)** / **80%** | **107.5** | **0.0%** | **50.8** | — |
| **L3 五重 OOD（30 种子）** | 纯策略 / MPC | **15/30 (50%)** / **50%** | **72.2** / 71.1 | **3.3%** | 32.5 / 32.0 | — |

标称配对测试中，MPC 净挽救 `1` 局、零退化（`+5.0 pp`，`D4RL 97.9 → 100.9`）。在独立的 **50 种子视觉 DR 验证**中，纯视觉策略与 MPC 均拿到 **80.0% DAPG-20 / Strict-25**、**0/50 零掉笔**，D4RL 得分达 **107.5**。在 **L3 五重极限 OOD 压测**（`DR=1.5`、`1.4×` 笔重、`0.60×` 手指摩擦、`t=25` 空中外力冲击、`σ=0.06` 动作噪声）下依然稳守 **50.0% DAPG-20**，30 局仅掉笔 1 次（**3.3%**）。

![Adroit Pen 视觉 DR 1.0 下纯视觉五指 180 度手内转笔分镜](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)

> **图 3：视觉 DR（`1.0`）下 24 自由度纯视觉手内转笔闭环分镜。** 时间从左向右推进（`t = 0 → 100`，`seed = 50000`）。仅凭双目 RGB（掌心俯视 + 94° 斜侧视），五指步态将蓝帽笔反相翻转近 180°（`cos = −0.81 → +1.00`，对齐 `52` 步，`D4RL 103.4`），纯视觉 critic 同步准确追踪进度（`V: 0.07 → 1.00`，`P_fail = 0.00`）。

原始数据与图表：[配对评测 JSON](docs/media/adroit_pen/stage1_eval_report.json) · [压测报告 JSON](docs/media/adroit_pen/stress_test_report.json) · [基准图](docs/media/adroit_pen/stage1_benchmark.png) · [训练曲线](docs/media/adroit_pen/stage1_training_curves.png)

<details>
<summary>展开查看：Adroit Pen 纯视觉 3D 感知精度、敏感度探针、防骗分审计与录屏</summary>

- **未见验证集纯视觉 3D 感知（零本体输入）：** 笔 3D 位置误差 `7.3 mm`、笔轴朝向误差 `2.5°`、绿目标笔朝向误差 `2.2°`、在手识别 `100.0%`、视觉失败判别 `98.1%`、多步长 JEPA 预测余弦 `0.965`（`k ∈ {1, 2, 4, 8}`）。
- **输入敏感度探针（[probe 报告](docs/media/adroit_pen/sensitivity_probe.json)）：** 跨回合互换双目画面引起的动作变化幅度，起手抓握阶段（`t=0..10`）是互换本体的 **6.51 倍**，中段转笔（`t=15..45`）为 **4.21 倍**，精细对齐（`t=50..85`）为 **3.17 倍**，全阶段均值 **4.70 倍**；互换关节速度引起的动作偏差精确为 **`0.00000`**。
- **空手与错向防骗分审计（[压测脚本](adroit_pen/eval/stress_test.py)）：** 10 例空手卷指诱饵测试中，纯视觉 critic 均值 `vis_V = 0.071`、`vis_Fail = 0.985`、`P(in_hand) = 0.000`；10 例错向诱饵（`trueCos = -0.80`）中 `vis_V = 0.173`、`vis_Fail = 0.671`。

[标称视频](docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [标称分镜](docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS_strip.png) · [视觉 DR 视频](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [双视角相机预览](docs/media/adroit_pen/pen_cam_preview.png)

</details>

## 快速开始

### 环境安装

在仓库根目录下使用 **Python 3.10+** 和 **PyTorch 2.1+** 安装核心依赖：

```bash
git clone https://github.com/Sound-Zero/DINO-JEPA.git
cd DINO-JEPA
python -m pip install -r requirements.txt
```

> [!NOTE]
> 视觉主干默认通过 Torch Hub 加载 `DINOv2-S/14`。如果要在断网机器上离线运行，请提前把 `facebookresearch/dinov2` 仓库和 `dinov2_vits14_pretrain.pth` 权重缓存到本地。

### 下载预训练权重

从 **[GitHub Release `v1.0.0`](https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0)** 下载 `180 MB` 的 FP32 EMA checkpoint，保存到：

```text
weights/piper_jepa_v5_stage2_best.pt
```

[推理引擎](deploy/inference.py)默认读取该路径。

## 运行指南

### 1. PiPER 仿真（Isaac Sim 4.5）

> [!NOTE]
> PiPER 仿真依赖 [Isaac Sim 4.5](https://developer.nvidia.com/isaac-sim) + Isaac Lab，以及本仓库未附带的外部 CAD/网格资产。[configs/config.py](configs/config.py) 默认按以下相对路径读取：
>
> | 外部资产 | 预期相对路径 |
> |:---|:---|
> | 支架几何与元数据 | `../fuyao_isaacsim/assets/parts/bracket.npz`、`bracket.json` |
> | 机械臂外观网格 | `../fuyao_isaacsim/assets/piper/visual.npz` |
> | 机械臂 URDF 与网格 | `../piper_description/urdf/piper_description.urdf`、`../piper_description/meshes/` |

准备好外部资产后，先构建场景文件，再用发布的权重跑 4 套件评测：

```bash
python -m pip install opencv-python pybullet trimesh
python assets/build_assets.py
python eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4
```

评测结果会写到 `outputs/eval/robustness_report_v5.json`，录屏存在 `outputs/videos/`。跑完建议核对报告里的 checkpoint 路径——如果指定文件不存在，`eval/evaluate.py` 会自动回退去加载本地 Stage 1 权重。

<details>
<summary>展开查看：PiPER 完整从头训练流程（Stage 1 离线 + Stage 2 在线 RL / HG-DAgger + 翻面精调）</summary>

```bash
# 1. 采集专家、恢复与对比失败轨迹
python data/collect_isaac_dataset.py --episodes 320 --out-dir outputs/dataset/isaac_rtx

# 2. Stage 1 离线 JEPA + Flow-Matching 训练
python train/train_jepa.py --data-dir outputs/dataset/isaac_rtx --steps 4000 --batch-size 24 --out-dir outputs/checkpoints_v5

# 3. Stage 2 在线闭环 RL + 优势加权 + HG-DAgger 纠偏
python train/train_online_rl.py --ckpt outputs/checkpoints_v5/stage1_best.pt --rounds 5

# 4. （可选）针对抓起后 180° 翻面的专项精调（会自动备份原 stage2_best.pt）
python train/train_flip_polish.py

# 5. 评测并启动交互式离屏预览
python eval/evaluate.py --ckpt outputs/checkpoints_v5/stage2_best.pt --episodes 20 --record 4
python eval/interactive_demo.py --ckpt outputs/checkpoints_v5/stage2_best.pt --dr 1.0
```

</details>

### 2. Adroit 30 自由度仿真（MuJoCo）

基于 MuJoCo 与 Minari 的 `D4RL/relocate/expert-v2` 数据集，无需额外外部资产，可直接一键复现（详见 [adroit/README.md](adroit/README.md)）。训练共跑 `3,500` 步，上方报告对应第 `3,000` 步保存的最佳 checkpoint：

```bash
python -m pip install -r adroit/requirements_adroit.txt
python adroit/data/build_adroit_dataset.py
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt
python adroit/eval/stress_test.py
```

### 3. Adroit Pen 24 自由度手内转笔仿真（MuJoCo）

基于 MuJoCo 与 `farama-minari/D4RL:pen/expert-v2`，全套双视角真物理数据集仅 `< 1 GB`，开箱即跑（详见 [adroit_pen/README.md](adroit_pen/README.md)）：

```bash
python -m pip install -r adroit_pen/requirements_adroit_pen.txt
python adroit_pen/models/test_models.py
python adroit_pen/data/build_pen_dataset.py
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500
python adroit_pen/eval/sensitivity_probe.py
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos
python adroit_pen/eval/stress_test.py
```

### 4. PiPER 真机部署（AgileX PiPER + 双目 D435）

真机推理只需发布权重、仓库自带的 [URDF](assets/piper_description.urdf) 和 [NumPy 正运动学](models/piper_fk.py)，**完全不依赖 Isaac Sim**。相机安装位置、CAN 配置与标定细节详见 [deploy/README_DEPLOY_ZH.md](deploy/README_DEPLOY_ZH.md)。

先把 `TOP_SERIAL` 和 `WRIST_SERIAL` 换成两台 RealSense D435 的序列号，先校对双目画面对齐，再用 `--dry-run` 做只读 CAN 反馈的推理自检（只算不下发运动指令）：

```bash
python -m pip install -r deploy/requirements_deploy.txt
python deploy/check_camera_alignment.py --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python deploy/run_real_piper.py --dry-run --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

<details>
<summary>展开查看：启动真机 Web 控制台</summary>

> [!WARNING]
> `deploy/web_control_server.py` 会直接下发真机运动指令。请务必在可信局域网内使用，清空机械臂工作区，并把硬件急停开关放在随手可按的位置。

```bash
python deploy/web_control_server.py --port 8765 --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

启动后在工控机浏览器打开 `http://localhost:8765/`。

</details>

## 代码索引

| 模块 | 对应源码 |
|:---|:---|
| 模型结构 | [PiPER 网络](models/jepa_lewam.py) · [Transformer 基础模块](models/transformer_blocks.py) · [Adroit 搬球网络](adroit/models/jepa_adroit.py) · [Adroit 转笔网络](adroit_pen/models/jepa_pen.py) |
| 训练管线 | [数据加载](data/dataset.py) · [损失与正则](models/losses.py) · [离线训练](train/train_jepa.py) · [在线 RL / HG-DAgger](train/train_online_rl.py) · [Adroit 转笔训练](adroit_pen/train/train_stage1.py) |
| 控制与部署 | [PiPER MPC](models/mpc_controller.py) · [Adroit 搬球 MPC](adroit/models/mpc_controller.py) · [Adroit 转笔 MPC](adroit_pen/models/mpc_controller.py) · [真机推理引擎](deploy/inference.py) · [Web 控制台](deploy/web_control_server.py) |
| 仿真环境 | [PiPER Isaac 环境](env/isaac_tabletop_env.py) · [特权专家轨迹](env/isaac_expert.py) · [Adroit 搬球环境](adroit/env/adroit_dualview_env.py) · [Adroit 转笔环境](adroit_pen/env/adroit_pen_dualview_env.py) |
| 评测脚本 | [PiPER 基准](eval/evaluate.py) · [Adroit 搬球基准](adroit/eval/evaluate.py) · [Adroit 转笔基准](adroit_pen/eval/evaluate.py) · [报告与录屏](docs/media/) |

## 引用（Citation）

如果本仓库对你的研究或工程有帮助，欢迎引用：

```bibtex
@misc{soundzero2026dinojepa,
  title  = {DINO-JEPA: Joint-Embedding Prediction and Control for Robotic Manipulation},
  author = {Sound-Zero},
  year   = {2026},
  url    = {https://github.com/Sound-Zero/DINO-JEPA}
}
```

## 致谢

本项目基于 [DINOv2](https://github.com/facebookresearch/dinov2)、[NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim)、[MuJoCo](https://mujoco.org/) 以及 Farama Foundation 的 [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/) D4RL 基准构建。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。Copyright © 2026 Sound-Zero.
