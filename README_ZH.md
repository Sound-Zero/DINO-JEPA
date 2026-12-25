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
  <a href="dexjoco/README.md"><img src="https://img.shields.io/badge/MuJoCo-DexJoCo%20v1.1%20(11%2F11)-15803d.svg" alt="MuJoCo DexJoCo v1.1 (11/11)"></a>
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

## 项目简介

**DINO-JEPA** 是一个轻量级机器人操作模型（PiPER / Adroit 约 `45M` 参数；DexJoCo v1.1 `v6.2` 约 `73.8–75.7M` 参数）。流匹配策略根据多视角 RGB 图像与机器人当前静态位姿生成动作序列，联合嵌入预测架构（JEPA）在潜空间中预测未来演化，模型预测控制器（MPC）依据纯视觉进度与失败风险对候选轨迹进行规划筛选。

![灵巧手转笔、搬球和 PiPER 支架翻面的仿真关键帧](docs/media/manipulation_tasks.png)

**图 1　三项代表性操作任务的成功示例。** 各行从左向右展示同一回合的不同时间点。上排为蓝帽笔逐步转向绿色目标，中排每个时间点展示搬球的两个同步视角，下排为 PiPER 抓取支架后在空中翻面。

[DexJoCo 解锁 iPad /B (#1)](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) · [DexJoCo 夹取夹子 (#1)](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) · [手内转笔视频](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [灵巧手搬球](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) · [支架翻面](docs/media/full_dr_mpc_flip_ep2_PASS.mp4)

| 随机化仿真任务 | 纯策略 | 潜空间 MPC | 核心结果 |
|:---|---:|---:|:---|
| [DexJoCo v1.1 `rand_full`（11/11 全榜 3×50）](docs/media/dexjoco/LEADERBOARD.md) | **41.4%** | **39.8%** | **全榜 #2**（单臂 `57.2%`、双臂 `22.4%`），超越 3B π₀.₅（`34.1%`）与 GR00T-N1.5（`30.5%`）；`Unlock iPad /B`（`50.0%`）与 `Pinch Tongs`（`52.7%`）单项 **#1**；MPC 在 `Microwave /B` 净增 `+6.7%`。 |
| [Adroit Pen 转笔](docs/media/adroit_pen/stress_test_report.json) | 40/50 | **40/50（80%）** | 仅纯策略成功 2 次，仅 MPC 成功 2 次。两者均未掉笔。 |
| [Adroit Relocate 搬球](docs/media/adroit/stress_test_report.json) | — | **49/50（98%）** | 这组 50 个种子仅评测了 MPC。 |
| [PiPER 支架摆放](docs/media/robustness_report_v5.json) | 10/20 | **16/20（80%）** | 翻面多成功 4 次，直接搬运多成功 2 次。 |

以上结果均来自仿真。域随机化（DR）用于改变仿真条件。PiPER 同时随机化外观和物理参数，两项 Adroit 实验只随机化外观。每项任务独立训练和判定成功，PiPER 真机配置见[部署指南](deploy/README_DEPLOY_ZH.md)。

## 模型架构

![PiPER 的双视角 DINOv2 编码器、位姿和速度分支、流匹配策略、JEPA 预测器与评估头](docs/media/dino_jepa_architecture.svg)

**图 2　PiPER 网络结构。** 蓝色、琥珀色、紫色分别表示视觉、位姿和速度。实线表示特征传递，虚线表示条件输入。[打开矢量原图](docs/media/dino_jepa_architecture.svg)

两路图像共享 DINOv2-S/14 编码器，冻结第 0–7 个模块，微调第 8–11 个模块。每个视角合并图像块后保留 49 个空间 token。空间 softmax 为 PiPER 和搬球任务每个视角各增加 1 个关键点 token，为转笔任务每个视角各增加 2 个。

策略读取多帧视觉历史和当前静态位姿。PiPER 的六层 Transformer 预测器使用块因果注意力，读取三帧共 306 个 token。[PiPER 预测器](models/jepa_lewam.py)与[搬球预测器](adroit/models/jepa_adroit.py)还使用关节速度；[转笔模型](adroit_pen/models/jepa_pen.py)与 [DexJoCo v6.2 模型](dexjoco/models/jepa_v6.py)全程不输入关节速度（`VelSens == 0.000000`）。在 DexJoCo v1.1 上，`v6.2` 引入了非对称腕部高分辨率通路（`blk3+blk7+blk11`、零 BN 的 `28×28` `WristFineStem` 与 `16×16` 腕部细粒度 KV）、三尺度因果四象限腕部记忆、DECO 风格本体 AdaLN 解耦 + 3 层 `MMDiT-Lite`、纯视觉无条件丢弃（True Visual-CFG）、防空手骗分的双分支 `V_vis = softmin_8(V_wrist, V_joint)`，以及零延迟 `M=4` $SE(3)$ 截断共识与单流 CUDA-Graph JEPA-MPC。

| 配置 | PiPER | Adroit 搬球 | Adroit 转笔 | DexJoCo v1.1（`v6.2`） |
|:---|:---|:---|:---|:---|
| 仿真引擎 | Isaac Sim 4.5，240 Hz PhysX | MuJoCo 4.2 | MuJoCo 4.2 | MuJoCo 3.4.0（官方原版未修改） |
| 相机视角 | 顶视、腕视（`V=2`） | 全局、侧视（`V=2`） | 掌心俯视、斜侧视（`V=2`） | 单臂 `ego+wrist`（`V=2`）；双臂 `ego+wrist_L/R`（`V=3`） |
| 本体输入 | 16 维位姿、6 维速度 | 33 维位姿、30 维速度 | 24 维关节角 | 仅静态 `agent_pos`（`23→25D` / `46→50D`，零速度） |
| 视觉上下文 | 3 帧 | 3 帧 | 3 帧 | 4 帧几何跨度 `(-64,-24,-6,0)` + 3 尺度腕部 EMA 记忆 |
| 训练预测跨度 | 1、16 步 | 1、16 步 | 1、2、4、8 步 | 2、8、16、32 步（`50 Hz`） |
| 动作序列 | 16 步，每步 7 维 | 16 步，每步 30 维 | 12 步，每步 24 维 | 32 步，`25D` / `50D` 相对位姿 + 手指 |
| 重规划间隔 | 8 步 | 8 步 | 4 步 | 4 步（精细任务 `stride=2`） |
| 评测权重 | Stage 2 | Stage 1，第 3,000 步 | Stage 1，第 4,000 步 | Stage 1（`6k`/`8k`）+ Stage 2（`1k`）反事实校准 |
| 参数量 | 44.95 M | 45.17 M | 45.91 M | 73.83 M（单臂）/ 75.74 M（双臂） |

[训练目标](models/losses.py)包括未来表征预测、流匹配、辅助监督和表征正则化。目标编码器通过指数移动平均更新。推理时，视觉评估头和全状态评估头共同为 20 组候选动作打分。只有其他方案通过收益和风险检查，控制器才替换默认动作。[PiPER 控制器](models/mpc_controller.py)连续预测两个 16 步区间，并检查涂层朝向。[转笔控制器](adroit_pen/models/mpc_controller.py)分别评估候选动作执行到第 2、4、8 步时的预测状态。

## 实验结果

以下所有对比均严格遵循**同一条件下的客观对照**原则：
- **DexJoCo v1.1（`rand_full`，`arXiv:2605.16257`）**：严格使用未修改的官方原版 MuJoCo `3.4.0` 环境、官方 100 条示范数据集、同口径官方视角（单臂 `V=2` / 双臂 `V=3`）、无特权纯静态本体输入（11/11 任务因果探针验证 `VelSens == 0.000000`）以及全 11 任务 `3 种子 × 50 局 = 150 局/任务` 官方盲测协议，因此在严格同口径下与论文表 2 主流基线直接对比。
- **PiPER、Adroit 搬球与转笔**：仅报告相同模型权重、观测输入、仿真环境与随机种子下的纯策略 vs MPC 配对消融；因相机配置、示范数量与成功判据不同，不列出非同条件的跨论文基线对比。

### DexJoCo v1.1 · 11 任务全随机灵巧手官方榜单（`rand_full`）

DINO-JEPA `v6.2`（单臂 `73.83 M`、双臂 `75.74 M`）在 DexJoCo v1.1 `rand_full` 全套 6 个单臂与 5 个双臂任务上完成了 **3,300 局配对官方盲测**。所有 checkpoint 择优与 CFG 校准均严格在隔离开发种子（`9000..9009`）上完成，绝不接触官方评测种子。

![DexJoCo v1.1 rand_full 11 任务官方 3×50 榜单对比图](docs/media/dexjoco/rand_full/leaderboard_rand_full.png)

**图 2b　DexJoCo v1.1（`rand_full`）全 11 任务官方 3×50 榜单对比。** 在严格 11/11 全集均分上，DINO-JEPA `v6.2` 位列 **总榜 #2**（纯策略 `41.4%` / JEPA-MPC `39.8%`），仅次于 DECO（`58.0%`），以约 1/40 参数量超越 3B `π₀.₅`（`34.1%`，`+7.3%`）、3B `GR00T-N1.5`（`30.5%`，`+10.9%`）、`DP-C`（`28.4%`）、`ACT`（`22.7%`）与 `DP-T`（`20.0%`）。

**表 1b　DexJoCo v1.1（`rand_full`）全 11 任务官方 3×50 成功率（`均值 ± 样本标准差 %`，每任务 150 局盲测）**

| 任务 | 臂型 | DP-T | DP-C | ACT | π₀.₅ (3B) | GR00T (3B) | DECO | Coordi-π (3B) | **v6.2 纯策略** | **v6.2 MPC** | ΔSR (MPC) |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Water Plant](docs/media/dexjoco/rand_full/water_plant_v62_official_3x50.json) | 单臂 | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 | **80.0** | — | 79.3 ± 2.3 | 79.3 ± 4.6 | +0.0 |
| [Hammer Nail](docs/media/dexjoco/rand_full/hammer_nail_v62_official_3x50.json) | 单臂 | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 | **66.0** | — | 44.0 ± 5.3 | 44.7 ± 1.2 | +0.7 |
| [Fold Glasses](docs/media/dexjoco/rand_full/fold_glasses_v62_official_3x50.json) | 单臂 | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 | **52.0** | — | 35.3 ± 3.1 | 34.0 ± 2.0 | -1.3 |
| [Pinch Tongs](docs/media/dexjoco/rand_full/pinch_tongs_v62_official_3x50.json) | 单臂 | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 | 52.0 | — | **52.7 ± 8.1** | 45.3 ± 4.2 | -7.3 |
| [Pick Bucket](docs/media/dexjoco/rand_full/pick_bucket_v62_official_3x50.json) | 单臂 | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 | **88.0** | — | 64.0 ± 5.3 | 63.3 ± 11.7 | -0.7 |
| [Click Mouse](docs/media/dexjoco/rand_full/click_mouse_v62_official_3x50.json) | 单臂 | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 | **82.0** | — | 68.0 ± 7.2 | 61.3 ± 1.2 | -6.7 |
| [Photograph /B](docs/media/dexjoco/rand_full/bimanual_photograph_v62_official_3x50.json) | 双臂 | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 | **66.0** | 28.7 | 28.7 ± 5.0 | 23.3 ± 4.2 | -5.3 |
| [Unlock iPad /B](docs/media/dexjoco/rand_full/bimanual_unlock_ipad_v62_official_3x50.json) | 双臂 | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 | 40.0 | 28.0 | **50.0 ± 3.5** | 46.7 ± 4.2 | -3.3 |
| [Assembly /B](docs/media/dexjoco/rand_full/bimanual_assembly_v62_official_3x50.json) | 双臂 | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | **16.0** | 2.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 |
| [Hanoi /B](docs/media/dexjoco/rand_full/bimanual_hanoi_v62_official_3x50.json) | 双臂 | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 | 24.0 | **36.0** | 2.7 ± 1.2 | 2.0 ± 2.0 | -0.7 |
| [Microwave /B](docs/media/dexjoco/rand_full/bimanual_microwave_cook_v62_official_3x50.json) | 双臂 | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 | **72.0** | 66.7 | 30.7 ± 6.4 | 37.3 ± 2.3 | **+6.7** |
| **单臂全集均分（6/6）** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | 57.2 | 54.7 | -2.6 |
| **双臂全集均分（5/5）** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | 22.4 | 21.9 | -0.5 |
| **全榜总均分（11/11）** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | **41.4** | **39.8** | -1.6 |

- **优势表现**：在 `Unlock iPad /B`（`50.0%`，超 DECO `+10.0%`，而 3B π₀.₅ 与 GR00T 均为 `0.0%`）与 `Pinch Tongs`（`52.7%`）两项精细视觉操控任务上取得 **全榜 #1**；`Water Plant` 达 `79.3%`；在多阶段双臂长时程任务 `Microwave /B` 上，JEPA-MPC 实现 **`+6.7%` 净救场**（`30.7% → 37.3%`，净救回 `24 vs 14` 局，并将跨种子标准差从 `6.4%` 降至 `2.3%`）。
- **客观短板与根因**：在强依赖全局状态跟踪的长时程双臂任务（`Hanoi /B` `2.7%`、`Assembly /B` `0.0%`、`Microwave /B` `30.7%→37.3%`）上，`EgoSens` 处于全榜最低区间（`0.058–0.076`），表明 `v6.2` 将高分辨率通道倾斜给腕部并施加 `ego_dropout=0.25` 导致全局场景推理不足；在精细接触任务中，单候选（`M=1`）MPC 接管相比 `M=4` 策略共识锚点方差偏高（全 11 任务累计救回 `185` 局、回退 `212` 局，总均 `-1.6%`）。

[DexJoCo 独立模块说明](dexjoco/README.md) · [11/11 完整榜单报告](docs/media/dexjoco/LEADERBOARD.md) · [汇总 JSON](docs/media/dexjoco/rand_full/leaderboard_rand_full.json)

<details>
<summary>展开查看：DexJoCo 11/11 合规探针审计（VelSens == 0.000000）、v6.1 → v6.2 演进与官方成功录屏</summary>

- **非特权因果敏感度探针（`11 / 11 PASS`）**：全部 11 个任务均通过严格速度隔离检验（`VelSens max_abs == 0.000000`），视觉/本体敏感度比（`Vis/Prop`）介于 `0.66×`（`Microwave /B`）至 `1.30×`（`Hammer Nail`），完整逐任务表见 [dexjoco/README.md](dexjoco/README.md#causal-sensitivity-probe--diagnostics-audit-11--11-pass)。
- **架构演进（`v6.1 → v6.2`，官方 3×50）**：`Water Plant` `73.3% → 79.3%`（`+6.0%`），`Unlock iPad /B` `30.0% → 50.0%`（`+20.0%`）。
- **官方 `rand_full` 成功演示录屏与分镜**：
  [Unlock iPad /B 视频](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS_strip.png)） ·
  [Pinch Tongs 视频](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS_strip.png)） ·
  [Water Plant 视频](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS_strip.png)） ·
  [Microwave /B MPC 视频](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS_strip.png)）

</details>

### 潜空间 MPC 消融实验

**表 1　相同模型权重和评测种子下的控制器对比**

![每组 20 个配对回合。开启 MPC 后，PiPER 成功率从 50% 升至 80%，标称环境转笔从 65% 升至 70%，其余三组成功率不变。](docs/media/paired_outcomes_zh.svg)

每行使用相同的 20 个种子分别评测两种控制器。纯策略直接执行默认动作序列（K=1），MPC 从 20 组候选序列中选择（K=20）。最后一列为 MPC 成功率减去纯策略成功率，每多成功一次相当于提高 5 个百分点。

PiPER 在全量随机化下的成功率提高了 **30 个百分点**。转笔在视觉随机化下的成功率均为 70%，但有一个回合仅纯策略成功，另一个回合仅 MPC 成功。

[受控评测协议与完整配对统计](docs/comparisons.md) · [PiPER 逐回合数据](docs/media/robustness_report_v5.json) · [搬球逐回合数据](docs/media/adroit/stage1_eval_report.json) · [转笔逐回合数据](docs/media/adroit_pen/stage1_eval_report.json)

### PiPER · 条件翻面支架摆放

机械臂夹住支架侧边宽 9.9 mm 的卡扣（`B4-R`），将支架放入目标区域，使涂层面向上。[仿真环境](env/isaac_tabletop_env.py)要求放稳后水平落点误差不超过 14 cm，倾角不超过约 20°。每组评测包含 10 次空中 180° 翻面（−Z）和 10 次直接搬运（+Z）。

**表 2　PiPER 按初始朝向统计的成功率。** 全量 DR 的两组评测使用相同的随机种子和初始朝向。规划耗时为与 Isaac Sim 共享 GPU 时，每 0.8 s 执行周期的平均值。

| 测试条件 | 控制器 | 总成功率 | 翻面（`−Z`） | 直搬（`+Z`） | 规划耗时 |
|:---|:---|---:|---:|---:|---:|
| 标称环境（`DR 0.0`） | MPC（`K=20`） | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| 全量 DR（`1.0`） | 纯策略（`K=1`） | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| 全量 DR（`1.0`） | MPC（`K=20`） | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| 增强 DR（`1.5`） | MPC（`K=20`） | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

在全量 DR 的 20 个配对回合中，7 次仅 MPC 成功，1 次仅纯策略成功。MPC 的成功率提高了 **30 个百分点**。其中，翻面成功次数从 3 次增至 7 次，直接搬运从 7 次增至 9 次。每个回合占总体成功率的 5 个百分点。

[逐回合报告 JSON](docs/media/robustness_report_v5.json) · [基准对比图](docs/media/robustness_benchmark_v5.png) · [训练曲线](docs/media/stage1_v5_training_curves.png)

<details>
<summary>PiPER 详细诊断指标、RTX 4090 独立推理耗时与更多录屏</summary>

| 测试套件 | 抬升率 | 初始正反识别 | 零碰桌率¹ | 落点误差² | 倾角² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ 最终[评测记录](eval/evaluate.py)中桌面碰撞次数为 0 的回合占比（不累计整条轨迹中的瞬时接触）。<br>
² 仅统计成功回合的水平落点误差均值与倾角均值。

在单张 RTX 4090 上独立运行推理时，MPC 单次重规划 **105.6 ms**，纯策略 **56.5 ms**，10 Hz 中间帧单步观测编码 **12.9 ms**（每 8 步重规划一次）。

[翻面与直搬对照](docs/media/dino_jepa_rollouts.png) · [翻面分镜](docs/media/verify_full_dr_mpc_flip.png) · [直搬分镜](docs/media/verify_full_dr_mpc_direct.png) · [标称视频](docs/media/nominal_mpc_flip_ep0_PASS.mp4) · [强 DR 视频](docs/media/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### Adroit · 灵巧手搬球

在 `AdroitHandRelocate-v1` 中，Shadow Hand 需要将球送至距目标 10 cm 以内并[连续保持 5 步](adroit/configs/config.py)。数据集包括 180 条专家轨迹、25 条扰动失败轨迹和 25 条空手诱饵轨迹。评测使用离线训练第 3,000 步的权重。本体输入不含球和目标的坐标。

**表 3　搬球任务的配对结果。** 每组纯策略与 MPC 均使用相同的 20 个随机种子。终态距离为所有回合结束时球心到目标的平均距离。

| 测试条件 | 控制器 | 成功率 | 终态距离 | 掉落率 | 规划耗时 |
|:---|:---|---:|---:|---:|---:|
| 标称环境 | 纯策略（`K=1`） | 19/20 (95%) | 4.77 cm | 5% | 127.7 ms |
| 标称环境 | MPC（`K=20`） | 19/20 (95%) | 4.76 cm | 5% | 197.3 ms |
| 视觉 DR（`1.0`） | 纯策略（`K=1`） | 20/20 (100%) | 4.58 cm | 0% | 128.3 ms |
| 视觉 DR（`1.0`） | MPC（`K=20`） | 20/20 (100%) | 4.54 cm | 0% | 193.0 ms |

表 3 中，两种控制器在每个回合均接触并抬起了球。加入规划后，耗时增加，各回合的成败结果保持不变。另一组 **50 个视觉随机化回合**仅评测了 MPC，成功 **49/50（98%）**，平均终态距离为 5.27 cm。

当视觉随机化强度增至 1.5，球重增至 1.5 倍，摩擦系数降至 0.55 倍，并在接近阶段将球推离 4.5 cm、加入标准差为 0.08 的动作噪声时，两种控制器均成功 **13/30（43.3%）**，掉落率均为 23.3%。

[配对评测 JSON](docs/media/adroit/stage1_eval_report.json) · [压测报告 JSON](docs/media/adroit/stress_test_report.json) · [基准图](docs/media/adroit/stage1_benchmark.png) · [训练曲线](docs/media/adroit/stage1_training_curves.png)

<details>
<summary>搬球任务的输入敏感度、空手测试与录屏</summary>

- 在[输入敏感度实验](docs/media/adroit/sensitivity_probe.json)中，跨回合互换两路画面引起的动作变化幅度，在初始接近阶段是互换本体状态的 5.43 倍，接触阶段为 2.82 倍，搬运阶段为 1.07 倍。单独互换关节速度对确定性策略输出没有可测影响。
- 在[空手测试](adroit/eval/stress_test.py)中，灵巧手空手进入目标区域 10 次。视觉评估头预测的平均价值为 0.111，失败概率为 1.000，抓取概率小于 0.001。

[标称视频](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [标称分镜](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.png) · [视觉 DR 分镜](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.png)

</details>

### Adroit Pen · 24 自由度手内转笔

在 `AdroitHandPen-v1` 中，Shadow Hand 需要在手中转动笔，使其与绿色目标对齐。策略读取两路 RGB 图像和 24 个关节角，其中腕部 2 个、手指 22 个。笔的位姿、目标位姿和关节速度均不作为输入。[数据构建脚本](adroit_pen/data/build_pen_dataset.py)汇集 300 条 Minari `D4RL/pen/expert-v2` 回放、35 条失败轨迹和 35 条诱饵轨迹，按轨迹子类型分层抽样，约 85% 用于训练、15% 用于验证。评测使用离线训练第 4,000 步的 Stage 1 权重，参数量为 45.91 M。

**表 4　视觉与物理扰动下的转笔结果。** 按[本仓库的评测规则](adroit_pen/env/adroit_pen_dualview_env.py)，笔仍在手中、距目标小于 7.5 cm 且笔轴与目标轴的余弦相似度大于 0.95 时，计为对齐一步。DAPG-20 要求 100 步内累计对齐至少 20 步，无需连续。将阈值提高到 25 步（Strict-25）后，表中八组成功次数均不变。掉笔单独统计。

| 条件 | 控制器 | 成功率 | D4RL 回报 | 掉笔次数 | 平均对齐步数 | 规划耗时 |
|:---|:---|---:|---:|---:|---:|---:|
| 标称环境 | 纯策略 | 13/20 (65%) | 97.9 | 1/20 | 46.90 | 17.0 ms |
| 标称环境 | MPC | 14/20 (70%) | 100.9 | 1/20 | 48.80 | 30.2 ms |
| 视觉 DR 1.0 | 纯策略 | 14/20 (70%) | 99.9 | 0/20 | 48.20 | 16.3 ms |
| 视觉 DR 1.0 | MPC | 14/20 (70%) | 95.6 | 0/20 | 45.65 | 29.3 ms |
| 视觉 DR 1.0 | 纯策略 | **40/50 (80%)** | 106.9 | **0/50** | 50.80 | 16.2 ms |
| 视觉 DR 1.0 | MPC | **40/50 (80%)** | 107.5 | **0/50** | 50.76 | 29.8 ms |
| 组合扰动（L3） | 纯策略 | 15/30 (50%) | 72.2 | 1/30 | 32.47 | 15.8 ms |
| 组合扰动（L3） | MPC | 15/30 (50%) | 71.1 | 1/30 | 31.97 | 29.1 ms |

在另行评测的 50 个视觉随机化回合中，MPC 替换默认动作序列的次数占全部重规划次数的 **1.2%**。两个回合只有 MPC 成功，另有两个回合只有纯策略成功。平均规划耗时从 16.2 ms 增至 29.8 ms。

[L3 测试](adroit_pen/eval/stress_test.py)同时施加五种扰动，包括强度为 1.5 的视觉随机化、1.4 倍笔重、0.6 倍摩擦系数、第 25 步施加的线性与角冲量，以及标准差为 0.06 的动作噪声。两种控制器在相同的 15 个回合中成功，各掉笔一次。

![视觉随机化条件下，灵巧手逐步将蓝帽笔与目标对齐的六帧分镜](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)

**图 3　视觉随机化强度为 1.0 时的手内转笔。** 该示例来自 20 个种子的 MPC 评测。种子 50000 对应的回合累计对齐 52 步，最终笔轴与目标轴的余弦相似度为 0.985，D4RL 回报为 103.4。该回合中，MPC 每次都保留了策略给出的默认动作。

[配对评测报告](docs/media/adroit_pen/stage1_eval_report.json) · [压力测试报告](docs/media/adroit_pen/stress_test_report.json) · [基准图](docs/media/adroit_pen/stage1_benchmark.png) · [训练曲线](docs/media/adroit_pen/stage1_training_curves.png)

<details>
<summary>转笔任务的视觉感知、输入敏感度、诱饵测试与录屏</summary>

- 在验证集上，[仅接收视觉特征的预测头](adroit_pen/README.md)估计笔位置的平均绝对误差为 7.3 mm，笔轴和目标轴的方向误差分别为 2.5° 和 2.2°。在手识别准确率为 100%，失败识别准确率为 98.1%。四个预测跨度的 JEPA 平均余弦相似度为 0.965。
- 在[输入敏感度实验](docs/media/adroit_pen/sensitivity_probe.json)中，跨回合互换两路画面引起的动作变化幅度平均为互换本体状态的 4.70 倍。初始抓握、转笔和精细对齐阶段分别为 6.51 倍、4.21 倍和 3.17 倍。单独互换关节速度对动作无影响。
- 在[诱饵测试](docs/media/adroit_pen/stress_test_report.json)中，视觉评估头对 10 条空手轨迹和 10 条错向轨迹预测的平均失败概率分别为 0.985 和 0.671，平均价值估计分别为 0.071 和 0.173。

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

### 下载 PiPER 预训练权重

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

准备好外部资产后，先构建场景文件，再用发布的权重运行 4 组评测：

```bash
python -m pip install opencv-python pybullet trimesh
python assets/build_assets.py
python eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4
```

评测结果会写到 `outputs/eval/robustness_report_v5.json`，录屏存在 `outputs/videos/`。请核对报告记录的权重路径。若指定文件不存在，`eval/evaluate.py` 会自动回退去加载本地 Stage 1 权重。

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

基于 MuJoCo 与 Minari 的 `D4RL/relocate/expert-v2` 数据集，无需额外的 CAD 资产（详见 [adroit/README.md](adroit/README.md)）。训练共进行 `3,500` 步，上方报告对应第 `3,000` 步保存的最佳 checkpoint：

```bash
python -m pip install -r adroit/requirements_adroit.txt
python adroit/data/build_adroit_dataset.py
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt
python adroit/eval/stress_test.py
```

### 3. Adroit Pen 24 自由度手内转笔仿真（MuJoCo）

基于 MuJoCo 与 `farama-minari/D4RL:pen/expert-v2`，通过仿真回放构建小于 1 GB 的双视角数据集（详见 [adroit_pen/README.md](adroit_pen/README.md)）：

```bash
python -m pip install -r adroit_pen/requirements_adroit_pen.txt
python adroit_pen/models/test_models.py
python adroit_pen/data/build_pen_dataset.py
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500
python adroit_pen/eval/sensitivity_probe.py
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos
python adroit_pen/eval/stress_test.py
```

### 4. DexJoCo v1.1 11 任务官方基准（MuJoCo 3.4.0）

基于官方原版 DexJoCo v1.1 环境与 `DexJoCo/DexJoCo-Datasets-v1.1`（`rand_full`）严格合规复现（详见 [dexjoco/README.md](dexjoco/README.md)）：

```bash
cd dexjoco
python -m models.test_v6
python -m data.download_v11 --tasks water_plant pinch_tongs bimanual_unlock_ipad --regime rand_full
python -m data.prepare_cache --task bimanual_unlock_ipad --regime rand_full
python -m train.train_dexjoco --task bimanual_unlock_ipad --regime rand_full --model-tag v6.2 --batch-size 24 --stage1-steps 8000 --stage2-steps 1000
python -m eval.sensitivity_probe --task bimanual_unlock_ipad --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_unlock_ipad/stage2_best.pt
python -m eval.eval_dexjoco --task bimanual_unlock_ipad --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_unlock_ipad/stage2_best.pt --seeds 0,1,2 --episodes-per-seed 50 --mode both --consensus-m 4 --version-tag v6.2
python -m eval.leaderboard_report --regime rand_full
```

### 5. PiPER 真机部署（AgileX PiPER + 双目 D435）

真机推理只需发布权重、仓库自带的 [URDF](assets/piper_description.urdf) 和 [NumPy 正运动学](models/piper_fk.py)，**完全不依赖 Isaac Sim**。相机安装位置、CAN 配置与标定细节详见 [deploy/README_DEPLOY_ZH.md](deploy/README_DEPLOY_ZH.md)。

将 `TOP_SERIAL` 和 `WRIST_SERIAL` 设为两台 RealSense D435 的序列号，校对两路画面，再用 `--dry-run` 做只读 CAN 反馈的推理自检（只算不下发运动指令）：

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
| 模型结构 | [PiPER 网络](models/jepa_lewam.py) · [Transformer 基础模块](models/transformer_blocks.py) · [Adroit 搬球网络](adroit/models/jepa_adroit.py) · [Adroit 转笔网络](adroit_pen/models/jepa_pen.py) · [DexJoCo v6.2 网络](dexjoco/models/jepa_v6.py) |
| 训练管线 | [数据加载](data/dataset.py) · [损失与正则](models/losses.py) · [离线训练](train/train_jepa.py) · [在线 RL / HG-DAgger](train/train_online_rl.py) · [Adroit 转笔训练](adroit_pen/train/train_stage1.py) · [DexJoCo 训练](dexjoco/train/train_dexjoco.py) |
| 控制与部署 | [PiPER MPC](models/mpc_controller.py) · [Adroit 搬球 MPC](adroit/models/mpc_controller.py) · [Adroit 转笔 MPC](adroit_pen/models/mpc_controller.py) · [DexJoCo MPC](dexjoco/models/mpc_v6.py) · [真机推理引擎](deploy/inference.py) · [Web 控制台](deploy/web_control_server.py) |
| 仿真环境 | [PiPER Isaac 环境](env/isaac_tabletop_env.py) · [特权专家轨迹](env/isaac_expert.py) · [Adroit 搬球环境](adroit/env/adroit_dualview_env.py) · [Adroit 转笔环境](adroit_pen/env/adroit_pen_dualview_env.py) · [DexJoCo 合规封装](dexjoco/env/dexjoco_wrapper.py) |
| 评测脚本 | [PiPER 基准](eval/evaluate.py) · [Adroit 搬球基准](adroit/eval/evaluate.py) · [Adroit 转笔基准](adroit_pen/eval/evaluate.py) · [DexJoCo 3×50 评测](dexjoco/eval/eval_dexjoco.py) · [报告与录屏](docs/media/) |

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

本项目基于 [DINOv2](https://github.com/facebookresearch/dinov2)、[NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim)、[MuJoCo](https://mujoco.org/)、[DexJoCo v1.1](https://github.com/DexJoCo/DexJoCo)（`arXiv:2605.16257`）以及 Farama Foundation 的 [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/) D4RL 基准构建。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。Copyright © 2026 Sound-Zero.
