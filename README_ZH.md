<p align="center">
  <img src="docs/figures/wordmark.svg" alt="DINO-JEPA：面向机器人操作的联合嵌入预测与控制" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-182739?style=flat-square" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-365e80?style=flat-square" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-9c1927?style=flat-square" alt="PyTorch 2.1+"></a>
  <a href="https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-v1.0.0-182739?style=flat-square" alt="Release v1.0.0"></a>
  <a href="dexjoco/README.md"><img src="https://img.shields.io/badge/DexJoCo%20v1.1-41.4%25%20(%232%20%E6%80%BB%E6%A6%9C)-9c1927?style=flat-square" alt="DexJoCo v1.1"></a>
  <a href="piper/README.md"><img src="https://img.shields.io/badge/PiPER-80%25%20%E5%85%A8%E9%87%8F%20DR%20(%2B30%20pp%20MPC)-365e80?style=flat-square" alt="PiPER"></a>
  <a href="adroit/README.md"><img src="https://img.shields.io/badge/Adroit%20%E6%90%AC%E7%90%83-98%25%20(50%E7%A7%8D%E5%AD%90)-365e80?style=flat-square" alt="Adroit Relocate"></a>
  <a href="adroit_pen/README.md"><img src="https://img.shields.io/badge/Adroit%20%E8%BD%AC%E7%AC%94-80%25%20(0%25%E6%8E%89%E7%AC%94)-365e80?style=flat-square" alt="Adroit Pen"></a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#核心亮点">核心亮点</a> ·
  <a href="#模型架构">模型架构</a> ·
  <a href="#基准评测结果">实验结果</a> ·
  <a href="#仓库目录结构">目录结构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#复现指南">运行指南</a> ·
  <a href="piper/deploy/README_DEPLOY_ZH.md">真机部署指南</a>
</p>

---

## 核心亮点

**DINO-JEPA** 是一套轻量级纯 Transformer 世界–动作架构（PiPER / Adroit 约 `45 M` 参数；DexJoCo v1.1 `v6.2` 约 `73.8–75.7 M` 参数；`v6.3` 含 4 层 1-NFE Rolling Ego Planner 约 `94.0 M` 参数），仅依赖多视角 RGB 图像与无特权静态本体位姿实现闭环灵巧操作与真机控制。

- **非对称多视角感知 + 严格速度隔离**：共享 `DINOv2-S/14` 主干（冻结第 `0–7` 层、微调/LoRA 第 `8–11` 层），配合腕部高分辨率细粒度通路（`WristFineStem 28×28`、三尺度因果四象限 EMA）与三尺度慢衰减 `ego` 因果记忆（`v6.3`），全部 11 项 DexJoCo、`v6.3` 探针与 Adroit 任务严格验证 `VelSens == 0.000000`。
- **潜空间多步世界模型 + 1-NFE 滚动规划**：6 层块因果动作条件 JEPA 预测器与防空手双分支纯视觉 Critic（`V_vis`、失败风险与 OOD 能量门控），叠加 `v6.3` 新增的 `16.9 M` 4 层 **1-NFE Rolling Ego Planner**（单次更新仅 `3.05 ms`），在严格冻结的 `DINOv2 blk11` `4×4` 网格上滚动预测未来 `+3.84 s` 的全局场景演变。
- **规划条件流匹配策略 + 安全门控 JEPA-MPC**：DECO 风格本体 AdaLN 解耦 + `MMDiT-Lite` + 未来 `ego` 视觉规划条件 + True Visual-CFG，以零延迟 `M=4` 截断 $SE(3)$ 共识输出动作块，并在高风险/停滞状态下由 CUDA-Graph JEPA-MPC 触发安全接管。

| 基准测试集 | 仿真引擎与自由度 | 纯策略 | 潜空间 JEPA-MPC | 核心亮点 | 模块文档 |
|:---|:---|---:|---:|:---|:---|
| **DexJoCo v1.1**（`rand_full`，11/11 · 3×50） | MuJoCo 3.4 · 23–46 DoF | **41.4%** *(`v6.2`)* | **39.8%** *(`v6.2`)* | **全榜 #2**（超越 3B $\pi_{0.5}$ `34.1%` 与 GR00T `30.5%`）；**`v6.3` 双臂三任务均值 `+4.0 pp`**：`Unlock iPad /B` 刷新 **#1 至 `52.0%`**、`Microwave /B` 纯策略 **`39.3%`** / Step-1 MPC **`47.3%`**、`Hanoi /B` MPC **`5.3%`（`2.65×`）** | [`dexjoco/`](dexjoco/README.md) |
| **AgileX PiPER**（全量 DR 1.0 · 20 种子） | Isaac Sim 4.5 · 7 DoF | 50.0% (10/20) | **80.0% (16/20)** | **配对 MPC 净增 `+30 pp`**（空中 180° 翻面 `+4` 局、直搬 `+2` 局）；支持零仿真依赖离线真机部署 | [`piper/`](piper/README.md) |
| **Adroit 灵巧手搬球**（视觉 DR 1.0 · 50 种子） | MuJoCo 4.2 · 30 DoF | 100% *（20 种子）* | **98.0% (49/50)** | 平均终态距目标 `5.27 cm`，`0%` 掉落；初始接近阶段视觉敏感度为本体的 `5.43×` | [`adroit/`](adroit/README.md) |
| **Adroit 手内转笔**（视觉 DR 1.0 · 50 种子） | MuJoCo 4.2 · 24 DoF | **80.0% (40/50)** | **80.0% (40/50)** | D4RL 回报 `107.5`，**`0/50` 掉笔**，重规划 `16.2 / 29.8 ms`；视觉主导度 `4.70×` | [`adroit_pen/`](adroit_pen/README.md) |

![四大基准任务的闭环操作成功演示分镜：DexJoCo v1.1 解锁 iPad、Adroit 转笔、Adroit 搬球与 AgileX PiPER 支架翻面](docs/figures/benchmark_rollouts.png)

**图 1　四大基准上的代表性闭环操作回放。** 所有任务均不输入任何物体位姿或目标坐标，仅凭多视角 RGB 与机器人本体观测完成操作。完整成功录屏：
[Unlock iPad /B (#1)](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) ·
[Pinch Tongs (#1)](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) ·
[Water Plant](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4) ·
[Microwave /B MPC](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4) ·
[Adroit 转笔](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) ·
[Adroit 搬球](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) ·
[PiPER 180° 翻面](docs/media/piper/full_dr_mpc_flip_ep2_PASS.mp4)

---

## 模型架构

![DINO-JEPA 架构总览、DexJoCo 11 任务因果敏感度审计与闭环重规划延迟](docs/figures/architecture_overview.png)

**图 2　DINO-JEPA 模型架构、因果速度隔离探针与实测重规划延迟。** **（a）** 共享非对称 `DINOv2-S/14` 视觉编码器同时驱动潜空间多步世界模型（`v_θ`，酒红）与本体解耦流匹配策略（`v_φ`，钢蓝），并通过防空手纯视觉评估头与 CUDA-Graph JEPA-MPC 耦合。**（b）** DexJoCo 全 11 项任务的因果扰动审计验证了严格零速度泄露（`VelSens == 0.000000`），同时清晰定位了长时程双臂任务的全局视觉（`EgoSens`）瓶颈。**（c）** RTX 4090 / 单卡闭环重规划实测耗时。*（PiPER v5 独立矢量结构图归档于 [dino_jepa_architecture.svg](docs/media/piper/dino_jepa_architecture.svg)。）*

### 三大核心设计

1. **非对称多视角感知与严格速度隔离**
   所有相机共享 `DINOv2-S/14` 主干，冻结第 `0–7` 层保持跨域几何泛化，仅微调第 `8–11` 层（PiPER/Adroit 全参微调；DexJoCo `v6.2` 采用 `r=16, α=32` LoRA）。通过无损块合并与无 BatchNorm 的 `SpatialSoftmax2D` 保留亚像素接触几何。在 DexJoCo `v6.2` 中，腕部相机额外融合 `blk3+blk7+blk11`、零 BN 的 `28×28` `WristFineStem`、`16×16` 当前帧腕部细粒度 KV 以及三尺度因果四象限 EMA（`0.35 s / 1.4 s / 4.6 s`）；策略全程零速度输入（`VelSens == 0.000000`）。
2. **多步潜空间世界模型与防空手纯视觉评估**
   6 层块因果 JEPA 预测器以候选动作为条件预测多步未来视觉潜表征（DexJoCo `50 Hz` 下 `h = 2, 8, 16, 32`；转笔 `h = 1, 2, 4, 8`；PiPER/搬球 `h = 1, 16`），以 EMA 目标编码器和 SIGReg/VICReg 防止表征坍塌。双分支纯视觉 Critic（`V_vis = softmin_8(V_wrist, V_joint)`、失败风险头与 `Z_hat_pos` OOD 能量）结合空手诱饵负样本训练，杜绝空手骗分。
3. **本体解耦流匹配策略与安全门控 JEPA-MPC**
   流匹配 DiT 采用 DECO 风格本体 AdaLN 解耦（KV 中零本体 token）与顶层 3 层 `MMDiT-Lite` `[wrist_t, action]` 双向交互，配合互斥视觉丢弃实现 True Visual-CFG。推理时以零延迟 `M=4` 截断 $SE(3)$ 共识稳定策略锚点，仅在候选轨迹同时通过价值增益与风险/OOD 安全检查时由 CUDA-Graph JEPA-MPC 接管纠偏。

### 四大基准配置对照

| 配置项 | [`piper/`](piper/README.md) | [`adroit/`](adroit/README.md) | [`adroit_pen/`](adroit_pen/README.md) | [`dexjoco/`](dexjoco/README.md)（`v6.2`） |
|:---|:---|:---|:---|:---|
| **仿真引擎** | Isaac Sim 4.5（240 Hz PhysX） | MuJoCo 4.2 | MuJoCo 4.2 | MuJoCo 3.4.0（官方原版未修改） |
| **相机视角** | 顶视 + 腕视（`V=2`） | 全局 + 侧视（`V=2`） | 掌心俯视 + 斜侧视（`V=2`） | 单臂 `ego+wrist`（`V=2`）；双臂 `ego+wrist_L/R`（`V=3`） |
| **本体输入** | `16D` 位姿、`6D` 速度*（仅预测器）* | `33D` 位姿、`30D` 速度*（仅预测器）* | `24D` 关节角*（零速度）* | 仅静态 `agent_pos`（`25D` / `50D`，零速度） |
| **视觉上下文** | 3 帧 | 3 帧 | 3 帧 | 4 帧 `(-64,-24,-6,0)` + 3 尺度腕部 EMA |
| **预测跨度** | `1, 16` 步 | `1, 16` 步 | `1, 2, 4, 8` 步 | `2, 8, 16, 32` 步（`50 Hz`） |
| **动作块 / 重规划** | `16` 步 × `7D` / 每 `8` 步 | `16` 步 × `30D` / 每 `8` 步 | `12` 步 × `24D` / 每 `4` 步 | `32` 步 × `25D`/`50D` / 每 `4` 步（精细任务 `2`） |
| **训练阶段** | Stage 1 离线 + Stage 2 在线 RL | Stage 1 离线（第 `3k` 步） | Stage 1 离线（第 `4k` 步） | Stage 1（`6k`/`8k`）+ Stage 2（`1k`）Critic/OOD |
| **模型参数量** | `44.95 M` | `45.17 M` | `45.91 M` | `73.83 M`（单臂）/ `75.74 M`（双臂） |

---

## 基准评测结果

所有实验均遵循**严格同口径受控对照**原则（[完整评测协议与配对统计](docs/comparisons.md)）：
- **DexJoCo v1.1（`rand_full`，`arXiv:2605.16257`）**：使用原版未修改 MuJoCo `3.4.0`、官方 100 条示范、同口径视角（`V=2`/`V=3`）、无特权纯静态本体（11/11 任务 `VelSens == 0.000000`）与 `3 种子 × 50 局 = 150 局/任务` 盲测（**3,300 局配对评测**），与论文表 2 基线直接对比。
- **PiPER、Adroit 搬球与转笔**：仅展示完全相同权重、观测、环境与种子下的纯策略 vs JEPA-MPC 受控消融，不列出非同条件的跨论文对比。

### 1. DexJoCo v1.1 · 11 任务官方榜单（`rand_full`）

![DexJoCo v1.1 rand_full 11 任务官方 3×50 榜单对比](docs/figures/dexjoco_leaderboard.png)

**图 3　DexJoCo v1.1（`rand_full`）全 11 任务官方 3×50 榜单。** 在严格 11/11 全集均分上，DINO-JEPA `v6.2` 位列 **总榜 #2**（纯策略 `41.4%` / JEPA-MPC `39.8%`），仅次于 DECO（`58.0%`），以约 1/40 参数量超越 3B $\pi_{0.5}$（`34.1%`，`+7.3 pp`）、3B GR00T-N1.5（`30.5%`，`+10.9 pp`）、DP-C（`28.4%`）、ACT（`22.7%`）与 DP-T（`20.0%`）。

| 任务 | 臂型 | DP-T | DP-C | ACT | $\pi_{0.5}$ (3B) | GR00T (3B) | DECO | Coordi-$\pi$ (3B) | **v6.2 纯策略** | **v6.2 MPC** | ΔSR (MPC) |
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
| **单臂均分（6/6）** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | 57.2 | 54.7 | -2.6 |
| **双臂均分（5/5）** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | 22.4 | 21.9 | -0.5 |
| **全榜均分（11/11）** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | **41.4** | **39.8** | -1.6 |

- **优势表现**：`Unlock iPad /B`（`50.0%`，领先 DECO `+10.0 pp`，3B $\pi_{0.5}$ 与 GR00T 为 `0.0%`）与 `Pinch Tongs`（`52.7%`）斩获 **单项 #1**；`Water Plant` 达 `79.3%`；在多阶段双臂长时程任务 `Microwave /B` 上，JEPA-MPC 实现 **`+6.7 pp`** 净救场（`30.7% → 37.3%`，救回 `24` 局 vs 回退 `14` 局，标准差由 `6.4%` 压至 `2.3%`）。
- **`v6.2` 瓶颈定位 → `v6.3` Rolling Ego Planner 定向突破**：针对长时程双臂任务中 `EgoSens` 偏低（`0.058–0.076`，见图 2b）的根因，**`v6.3`** 依次引入 **Step 1**（双臂 `ego_dropout: 0.25 → 0.05` + 三尺度慢衰减 `ego` 因果记忆，`+0.74 M`）与 **Step 2**（运行在严格冻结 `DINOv2-S/14 blk11` `4×4` 网格上的 4 层 **1-NFE Rolling Ego Planner**，`16.93 M`，单次更新仅 `3.05 ms`，训练期零未来 GT 泄漏）。在全部 3 个双臂代表任务官方 3×50 盲测中，`v6.3` 全面超越 `v6.2` 且严格保持 `VelSens == 0.000000`：

![DexJoCo v6.3 1-NFE Rolling Ego Planner 噪声调度、三任务官方 3×50 消融与因果 EgoSens 审计](docs/figures/dexjoco_v63_ablation.png)

**图 3b　DINO-JEPA `v6.3` Rolling Ego Planner（`M=7` 槽位，1-NFE）与双臂三任务官方 3×50 盲测消融（`rand_full`）。** `v6.3` 将三任务纯策略均值由 `27.8%` 提升至 **`31.8%`（`+4.0 pp`）**、JEPA-MPC 由 `28.7%` 提升至 **`30.4%`（`+1.8 pp`）**，并在手腕精细接触标杆 `Unlock iPad /B` 上刷新全榜 **#1** 纪录至 **`52.0 ± 2.0%`**（领先 DECO `+12.0 pp`，`WristSens` 反升 `0.610 → 0.643`、`Vis/Prop 0.99× → 1.15×`）。

| 双臂代表任务（`rand_full`, 3×50） | `v6.2` 纯策略 / MPC | `v6.3_step1` 纯策略 / MPC | **`v6.3` (Step 1+2) 纯策略 / MPC** | `EgoSens` (`v6.2 → v6.3`) | `VelSens` | 官方 JSON |
|:---|---:|---:|---:|---:|---:|:---|
| **Microwave /B** | 30.7 / 37.3% | 36.0 / **47.3%** *(+10.0 pp)* | **39.3** *(+8.7 pp)* / **41.3%** | `0.064 → 0.087` (`+35%`) | `0.000000` | [S1](docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_step1_official_3x50.json) · [S2](docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_official_3x50.json) |
| **Hanoi /B** | 2.7 / 2.0% | 0.7 / 1.3% | **4.0** *(1.5×)* / **5.3%** *(2.65×)* | `0.058 → 0.062` | `0.000000` | [S1](docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_step1_official_3x50.json) · [S2](docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_official_3x50.json) |
| **Unlock iPad /B** | 50.0 / 46.7% | — | **52.0%** *(新 #1, +2.0)* / 44.7% | `0.074 → 0.077` *(W: 0.643)* | `0.000000` | [S2](docs/media/dexjoco/rand_full/v63/bimanual_unlock_ipad_v63_official_3x50.json) |
| **三任务均值** | 27.8 / 28.7% | — | **31.8% (+4.0 pp)** / **30.4% (+1.8 pp)** | 全面提升 | **PASS** | — |

[DexJoCo 模块说明](dexjoco/README.md) · [11/11 完整榜单报告](docs/media/dexjoco/LEADERBOARD.md) · [汇总 JSON](docs/media/dexjoco/rand_full/leaderboard_rand_full.json)

<details>
<summary>展开查看：DexJoCo 11/11 合规探针（VelSens == 0.000000）、v6.1 → v6.2 演进与官方录屏</summary>

- **非特权因果敏感度审计（`11 / 11 PASS`）**：全部 11 项任务满足 `VelSens max_abs == 0.000000`，`Vis/Prop` 介于 `0.66×`（`Microwave /B`）至 `1.30×`（`Hammer Nail`），详表见 [dexjoco/README.md](dexjoco/README.md#causal-sensitivity-probe--diagnostics-audit-11--11-pass)。
- **版本演进（`v6.1 → v6.2`，官方 3×50）**：`Water Plant` `73.3% → 79.3%`（`+6.0 pp`），`Unlock iPad /B` `30.0% → 50.0%`（`+20.0 pp`）。
- **官方 PASS 演示与分镜**：
  [Unlock iPad /B MP4](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS_strip.png)） ·
  [Pinch Tongs MP4](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS_strip.png)） ·
  [Water Plant MP4](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS_strip.png)） ·
  [Microwave /B MPC MP4](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4)（[分镜](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS_strip.png)）

</details>

### 2. 配对潜空间 MPC 消融对照（同权重 · 同种子）

![同权重同 20 种子下的纯策略 vs 潜空间 JEPA-MPC 配对消融](docs/figures/paired_ablation_zh.svg)

**图 4　纯策略（`K=1`）与潜空间 JEPA-MPC（`K=20`）配对消融。** 每行使用完全相同的权重与 20 个随机种子（每多成功 1 局 = `+5 pp`）。在 PiPER 全量外观+物理随机化条件下，潜空间 MPC 将成功率净提高 **`+30 pp`**（`50% → 80%`）。[完整受控协议与配对统计 →](docs/comparisons.md)

### 3. AgileX PiPER · 条件 180° 翻面支架摆放（Isaac Sim 4.5 + 真机部署）

6-DoF 机械臂夹持 `9.9 mm` 侧边卡扣（`B4-R`），仅凭 RGB 自主判断正反面并摆正放置于目标区（水平误差 `≤ 14 cm`、倾角 `≤ ~20°`；每组包含 `10` 次 `-Z` 翻面与 `10` 次 `+Z` 直搬）。

| 测试条件 | 控制器 | 总成功率 | 翻面（`−Z`） | 直搬（`+Z`） | 重规划耗时*（共享 GPU）* |
|:---|:---|---:|---:|---:|---:|
| 标称环境（`DR 0.0`） | MPC（`K=20`） | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| 全量 DR（`1.0`） | 纯策略（`K=1`） | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| 全量 DR（`1.0`） | MPC（`K=20`） | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| 增强 DR（`1.5`） | MPC（`K=20`） | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

在独立 RTX 4090 上，每 `800 ms` 执行步幅的重规划耗时仅 **105.6 ms**（MPC）/ **56.5 ms**（纯策略），10 Hz 中间帧编码 `12.9 ms`。
[PiPER 模块指南](piper/README.md) · [真机部署指南](piper/deploy/README_DEPLOY_ZH.md) · [逐回合 JSON](docs/media/piper/robustness_report_v5.json) · [基准图](docs/media/piper/robustness_benchmark_v5.png)

<details>
<summary>展开查看：PiPER 诊断指标、训练曲线与更多录屏</summary>

| 测试套件 | 抬升率 | 初始正反识别 | 零碰桌率¹ | 落点误差² | 倾角² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ 最终[评测记录](piper/eval/evaluate.py)中桌面碰撞为 0 的回合占比。² 仅统计成功回合均值。

[训练曲线](docs/media/piper/stage1_v5_training_curves.png) · [翻面直搬对照](docs/media/piper/dino_jepa_rollouts.png) · [翻面分镜](docs/media/piper/verify_full_dr_mpc_flip.png) · [直搬分镜](docs/media/piper/verify_full_dr_mpc_direct.png) · [标称 MP4](docs/media/piper/nominal_mpc_flip_ep0_PASS.mp4) · [全量 DR 翻面 MP4](docs/media/piper/full_dr_mpc_flip_ep2_PASS.mp4) · [强 DR MP4](docs/media/piper/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### 4. Adroit 灵巧手搬球（30-DoF）与手内转笔（24-DoF）

两项 Shadow Hand 基准均由 Minari `D4RL` 离线回放与失败/空手诱饵轨迹训练，全程仅输入双视角 RGB 与静态手部本体（无物体/目标位姿，`VelSens == 0.000000`）。

| 任务与条件 | 控制器 | 成功率 | 核心指标 | 掉落率 | 重规划耗时 |
|:---|:---|---:|---:|---:|---:|
| **搬球** · 视觉 DR `1.0`（20 种子配对） | 纯策略 / MPC | 20/20（**100%**）/ 20/20（**100%**） | 距目标 `4.58 / 4.54 cm` | 0% / 0% | 128.3 / 193.0 ms |
| **搬球** · 视觉 DR `1.0`（50 种子验证） | MPC（`K=20`） | **49/50（98%）** | 距目标 `5.27 cm` | **0%** | — |
| **搬球** · L3 五维强扰动（30 种子） | 纯策略 / MPC | 13/30（43.3%）/ 13/30（43.3%） | 距目标 `36.6 cm` | 23.3% | — |
| **转笔** · 视觉 DR `1.0`（50 种子配对） | 纯策略 / MPC | **40/50（80%）** / **40/50（80%）** | D4RL `106.9 / 107.5` | **0/50** | **16.2 / 29.8 ms** |
| **转笔** · L3 组合扰动（30 种子配对） | 纯策略 / MPC | 15/30（50%）/ 15/30（50%） | D4RL `72.2 / 71.1` | 1/30 | 15.8 / 29.1 ms |

[Adroit 搬球指南](adroit/README.md) · [Adroit 转笔指南](adroit_pen/README.md) · [搬球压测 JSON](docs/media/adroit/stress_test_report.json) · [转笔压测 JSON](docs/media/adroit_pen/stress_test_report.json)

<details>
<summary>展开查看：Adroit 敏感度探针、空手诱饵审计、图表与录屏</summary>

- **搬球（`45.17 M`）**：视觉/本体敏感度比在接近、接触、搬运阶段分别达 **5.43×**、**2.82×**、**1.07×**；10 次空手进入目标球测试中，纯视觉评估头平均价值 `0.111`、失败概率 `1.000`、抓取概率 `< 0.001`。
  [配对 JSON](docs/media/adroit/stage1_eval_report.json) · [探针 JSON](docs/media/adroit/sensitivity_probe.json) · [基准图](docs/media/adroit/stage1_benchmark.png) · [训练曲线](docs/media/adroit/stage1_training_curves.png) · [DR 录屏](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4)
- **转笔（`45.91 M`）**：验证集纯视觉预测笔位误差 `7.3 mm`、笔轴/目标轴误差 `2.5° / 2.2°`、在手识别 `100%`、失败识别 `98.1%`；视觉/本体敏感度均值 **4.70×**（抓握期 `6.51×`）；空手与错向诱饵失败概率分别为 `0.985` 与 `0.671`。
  [配对 JSON](docs/media/adroit_pen/stage1_eval_report.json) · [探针 JSON](docs/media/adroit_pen/sensitivity_probe.json) · [基准图](docs/media/adroit_pen/stage1_benchmark.png) · [训练曲线](docs/media/adroit_pen/stage1_training_curves.png) · [DR 录屏](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4)

</details>

---

## 仓库目录结构

全仓库采用**顶层四模块对称结构**与集中式 `docs/` 文档/图表归档，所有基准源码相互独立、路径清晰：

```text
DINO-JEPA/
├── dexjoco/                 # DexJoCo v1.1 11 任务官方基准（v6.2，MuJoCo 3.4.0）
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── piper/                   # AgileX PiPER 条件翻面摆放（Isaac Sim 4.5 + 真机部署）
│   ├── assets/ configs/ data/ deploy/ env/ eval/ models/ train/
│   └── README.md
├── adroit/                  # Adroit 30-DoF 灵巧手搬球（MuJoCo 4.2）
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── adroit_pen/              # Adroit 24-DoF 手内转笔（MuJoCo 4.2）
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── docs/
│   ├── figures/             # 双色出版级主图与 Wordmark（architecture、leaderboard、rollouts 等）
│   ├── scripts/             # 一键复现图表脚本（generate_figures.py、plot_comparisons.py）
│   ├── media/               # 按模块分类归档的评测 JSON、训练曲线、分镜与 PASS 视频
│   │   ├── dexjoco/         # 官方 3×50 JSON、11/11 探针、LEADERBOARD.md 与演示视频
│   │   ├── piper/           # Isaac Sim v5 报告、真机相机标定参考图与录屏
│   │   ├── adroit/          # 搬球报告、探针与录屏
│   │   └── adroit_pen/      # 转笔报告、探针与录屏
│   └── comparisons.md       # 严格受控评测协议与完整配对统计
├── requirements.txt
├── README.md
└── README_ZH.md
```

---

## 快速开始

在仓库根目录下使用 **Python 3.10+** 与 **PyTorch 2.1+** 安装基础依赖：

```bash
git clone https://github.com/Sound-Zero/DINO-JEPA.git
cd DINO-JEPA
python -m pip install -r requirements.txt
```

> [!NOTE]
> 视觉主干通过 Torch Hub 加载 `DINOv2-S/14`。断网环境请预先将 `facebookresearch/dinov2` 与 `dinov2_vits14_pretrain.pth` 缓存至 `~/.cache/torch/hub/`。

### 下载 PiPER 预训练权重

从 **[GitHub Release `v1.0.0`](https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0)** 下载 `180 MB` FP32 EMA checkpoint，放置于 `weights/piper_jepa_v5_stage2_best.pt`（[piper/deploy/inference.py](piper/deploy/inference.py) 默认自动加载）。

---

## 复现指南

### 1. DexJoCo v1.1（`rand_full`，MuJoCo 3.4.0）

```bash
cd dexjoco
python -m models.test_v6
python -m data.download_v11 --tasks water_plant pinch_tongs bimanual_unlock_ipad --regime rand_full
python -m data.prepare_cache --task bimanual_unlock_ipad --regime rand_full
python -m train.train_dexjoco --task bimanual_microwave_cook --regime rand_full --model-tag v6.3 --batch-size 24 --stage1-steps 8000 --stage2-steps 1000
python -m eval.sensitivity_probe --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt
python -m eval.eval_dexjoco --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt --seeds 0,1,2 --episodes-per-seed 50 --mode both --consensus-m 4 --version-tag v6.3
python -m eval.leaderboard_report --regime rand_full
```

### 2. AgileX PiPER（Isaac Sim 4.5 与真机部署）

仿真需配备 [Isaac Sim 4.5](https://developer.nvidia.com/isaac-sim) 与外部 CAD 资产（详见 [piper/README.md](piper/README.md)）：

```bash
python -m pip install opencv-python pybullet trimesh
python piper/assets/build_assets.py
python piper/eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4
```

**真机部署**（零 Isaac Sim 依赖，详见 [piper/deploy/README_DEPLOY_ZH.md](piper/deploy/README_DEPLOY_ZH.md)）：

```bash
python -m pip install -r piper/deploy/requirements_deploy.txt
python piper/deploy/check_camera_alignment.py --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python piper/deploy/run_real_piper.py --dry-run --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

### 3. Adroit 30-DoF 搬球（MuJoCo 4.2）

```bash
python -m pip install -r adroit/requirements_adroit.txt
python adroit/data/build_adroit_dataset.py
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt
python adroit/eval/stress_test.py
```

### 4. Adroit 24-DoF 手内转笔（MuJoCo 4.2）

```bash
python -m pip install -r adroit_pen/requirements_adroit_pen.txt
python adroit_pen/models/test_models.py
python adroit_pen/data/build_pen_dataset.py
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500
python adroit_pen/eval/sensitivity_probe.py
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos
python adroit_pen/eval/stress_test.py
```

### 一键重绘主图与统计表

[`docs/figures/`](docs/figures/) 中全部主图均可直接基于本地归档 JSON 与分镜一键重绘：

```bash
python docs/scripts/plot_comparisons.py
python docs/scripts/generate_figures.py
```

---

## 引用与致谢

```bibtex
@misc{soundzero2026dinojepa,
  title  = {DINO-JEPA: Joint-Embedding Prediction and Control for Robotic Manipulation},
  author = {Sound-Zero},
  year   = {2026},
  url    = {https://github.com/Sound-Zero/DINO-JEPA}
}
```

本项目基于 [DINOv2](https://github.com/facebookresearch/dinov2)、[NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim)、[MuJoCo](https://mujoco.org/)、[DexJoCo v1.1](https://github.com/DexJoCo/DexJoCo)（`arXiv:2605.16257`）以及 Farama Foundation 的 [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/) 构建，基于 [MIT License](LICENSE) 开源。
