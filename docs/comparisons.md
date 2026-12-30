# Controlled ablations and evaluation protocols

[English README](../README.md#benchmarks) · [简体中文](../README_ZH.md#基准评测结果) · [Figure generator](scripts/plot_comparisons.py)

## Comparison policy

Every comparison reported in this repository is strictly controlled: both controllers share the exact same model checkpoint, observation sensors, simulator build, domain randomization settings, evaluation seeds, and success predicates.

External cross-paper baselines from other benchmarks (such as single-view frozen-encoder BC, few-shot point-cloud policies, or full-state offline RL) are intentionally omitted from the PiPER and Adroit comparison tables because their camera setups, demonstration counts, auxiliary training targets, and success criteria differ from the local protocols evaluated here.

For **DexJoCo v1.1 (`rand_full`, `arXiv:2605.16257`)**, we run the **exact unmodified official simulator, official 100-demo datasets, matched official camera sets (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only (`VelSens == 0.000000` verified across all 11 tasks), and official `3 seeds × 50 episodes = 150 episodes/task` protocol** across all 11/11 tasks, enabling direct apples-to-apples comparison against Official Table 2 baselines.

本仓库仅报告**严格同一条件下**的受控对照结果（完全相同的模型权重、观测输入、仿真版本、随机化配置、评测种子与成功判据）。PiPER 与 Adroit 任务因与外部论文在相机视角、示范轨迹数量、辅助监督或成功判据上不一致，不作跨协议对比；**DexJoCo v1.1（`rand_full`）** 严格遵循官方原版仿真环境、官方 100 条示范数据集、同口径相机配置（单臂 2 路 / 双臂 3 路）、纯静态本体无特权输入及全 11 任务 `3×50` 官方盲测协议，因此在严格同口径下与论文表 2 基线直接对照。

## Paired controller comparison

[Figure 4 (EN)](figures/paired_ablation.svg) and [图 4 (ZH)](figures/paired_ablation_zh.svg) compare direct policy execution (`K=1`) against latent MPC (`K=20`) at the same checkpoint. The [figure generator](scripts/plot_comparisons.py) joins per-episode logs by `seed` within each condition. "Policy only" and "MPC only" count trials in which only that controller succeeded. Change is the MPC success rate minus the direct policy success rate, in percentage points. On 20-seed suites, each trial shifts the rate by 5 percentage points.

### 20-seed matched suites (Figure 4)

| Task and condition | Both succeed | MPC only | Policy only | Both fail | MPC gain |
|:---|---:|---:|---:|---:|---:|
| [PiPER, full DR](media/piper/robustness_report_v5.json) | 9 | 7 | 1 | 3 | +30 pp |
| [Relocate, nominal](media/adroit/stage1_eval_report.json) | 19 | 0 | 0 | 1 | 0 pp |
| [Relocate, visual DR](media/adroit/stage1_eval_report.json) | 20 | 0 | 0 | 0 | 0 pp |
| [Pen, nominal](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 0 | 6 | +5 pp |
| [Pen, visual DR](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 1 | 5 | 0 pp |

### Additional paired stress suites (Adroit Pen)

| Task and condition | Episodes | Policy (`K=1`) | MPC (`K=20`) | MPC only | Policy only | MPC gain |
|:---|---:|---:|---:|---:|---:|---:|
| [Pen, visual DR 1.0](media/adroit_pen/stress_test_report.json) | 50 | 40/50 (80.0%) | 40/50 (80.0%) | 2 | 2 | 0.0 pp |
| [Pen, combined L3 shifts](media/adroit_pen/stress_test_report.json) | 30 | 15/30 (50.0%) | 15/30 (50.0%) | 0 | 0 | 0.0 pp |

### DexJoCo v1.1 (`rand_full`, Official 11/11 3×50 Paired Evaluation)

Each task runs 3 independent seeds × 50 episodes = 150 blind episodes (`ep_seed = seed_idx * 1000 + ep_i`, 1,650 paired episodes / 3,300 total evaluations across 11 tasks) using identical DINO-JEPA `v6.2` checkpoints, unmodified official MuJoCo `3.4.0` environments, strict official camera sets (`V=2` single-arm, `V=3` bimanual), and non-privileged static proprioception only (`VelSens == 0.000000` verified across all 11 tasks). Policy-Only uses zero-lag `M=4` trimmed-$SE(3)$ consensus; JEPA-MPC uses `K=16` candidates with wall-clock rescue gating.

| Task (`rand_full`) | Stride | Policy (`M=4`) | JEPA-MPC (`K=16`) | MPC only (Rescued) | Policy only (Regressed) | MPC gain | Official JSON |
|:---|---:|---:|---:|---:|---:|---:|:---|
| Water Plant | 4 | 79.3 ± 2.3% | 79.3 ± 4.6% | 12 | 12 | +0.0 pp | [JSON](media/dexjoco/rand_full/water_plant_v62_official_3x50.json) |
| Hammer Nail | 4 | 44.0 ± 5.3% | 44.7 ± 1.2% | 24 | 23 | +0.7 pp | [JSON](media/dexjoco/rand_full/hammer_nail_v62_official_3x50.json) |
| Fold Glasses | 4 | 35.3 ± 3.1% | 34.0 ± 2.0% | 26 | 28 | -1.3 pp | [JSON](media/dexjoco/rand_full/fold_glasses_v62_official_3x50.json) |
| Pinch Tongs | 4 | 52.7 ± 8.1% | 45.3 ± 4.2% | 26 | 37 | -7.3 pp | [JSON](media/dexjoco/rand_full/pinch_tongs_v62_official_3x50.json) |
| Pick Bucket | 4 | 64.0 ± 5.3% | 63.3 ± 11.7% | 24 | 25 | -0.7 pp | [JSON](media/dexjoco/rand_full/pick_bucket_v62_official_3x50.json) |
| Click Mouse | 2 | 68.0 ± 7.2% | 61.3 ± 1.2% | 22 | 32 | -6.7 pp | [JSON](media/dexjoco/rand_full/click_mouse_v62_official_3x50.json) |
| Photograph /B | 4 | 28.7 ± 5.0% | 23.3 ± 4.2% | 14 | 22 | -5.3 pp | [JSON](media/dexjoco/rand_full/bimanual_photograph_v62_official_3x50.json) |
| Unlock iPad /B | 2 | 50.0 ± 3.5% | 46.7 ± 4.2% | 11 | 16 | -3.3 pp | [JSON](media/dexjoco/rand_full/bimanual_unlock_ipad_v62_official_3x50.json) |
| Assembly /B | 2 | 0.0 ± 0.0% | 0.0 ± 0.0% | 0 | 0 | +0.0 pp | [JSON](media/dexjoco/rand_full/bimanual_assembly_v62_official_3x50.json) |
| Hanoi /B | 4 | 2.7 ± 1.2% | 2.0 ± 2.0% | 2 | 3 | -0.7 pp | [JSON](media/dexjoco/rand_full/bimanual_hanoi_v62_official_3x50.json) |
| Microwave /B | 4 | 30.7 ± 6.4% | 37.3 ± 2.3% | 24 | 14 | **+6.7 pp** | [JSON](media/dexjoco/rand_full/bimanual_microwave_cook_v62_official_3x50.json) |
| **11-Task Mean** | — | **41.4%** | **39.8%** | **185** | **212** | **-1.6 pp** | [Leaderboard](media/dexjoco/LEADERBOARD.md) |

### DexJoCo v1.1 `v6.3` Bimanual Canary Paired Evaluation (`rand_full`, Official 3×50)

Matched 3×50 blind paired runs evaluating `v6.3_step1` (`+0.74 M`, 3-scale slow-decay causal `ego` memory + bimanual `ego_dropout=0.05`) and `v6.3` (`+16.93 M`, 4-layer 1-NFE Rolling Ego Planner on frozen `DINOv2-S/14 blk11` `4×4` grids), with `VelSens == 0.000000` verified on every checkpoint:

| Task (`rand_full`) | Version | Stride | Policy (`M=4`) | JEPA-MPC (`K=16`) | MPC only (Rescued) | Policy only (Regressed) | MPC gain | Official JSON |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| Microwave /B | `v6.3_step1` | 4 | 36.0 ± 7.2% | **47.3 ± 11.0%** | **37** | 20 | **+11.3 pp** | [JSON](media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_step1_official_3x50.json) |
| Microwave /B | `v6.3` | 4 | **39.3 ± 11.4%** | 41.3 ± 7.0% | 19 | 16 | **+2.0 pp** | [JSON](media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_official_3x50.json) |
| Hanoi /B | `v6.3_step1` | 4 | 0.7 ± 1.2% | 1.3 ± 2.3% | 1 | 0 | +0.7 pp | [JSON](media/dexjoco/rand_full/v63/bimanual_hanoi_v63_step1_official_3x50.json) |
| Hanoi /B | `v6.3` | 4 | **4.0 ± 2.0%** | **5.3 ± 1.2%** | **6** | 4 | **+1.3 pp** | [JSON](media/dexjoco/rand_full/v63/bimanual_hanoi_v63_official_3x50.json) |
| Unlock iPad /B | `v6.3` | 2 | **52.0 ± 2.0%** | 44.7 ± 2.3% | 10 | 21 | -7.3 pp | [JSON](media/dexjoco/rand_full/v63/bimanual_unlock_ipad_v63_official_3x50.json) |

## Local task protocols and metric definitions

- **DexJoCo v1.1 (`MuJoCo 3.4.0`, `arXiv:2605.16257`, `rand_full`)**: Unmodified official single-arm (`V=2`: `ego`, `wrist`) and bimanual (`V=3`: `ego`, `wrist_left`, `wrist_right`) environments rendered at `640×640` (`offsamples=0`, `action_format="quaternion"`), trained strictly on the official 100 demos/task (`90` train / `10` val episodes) with static proprioception only (`VelSens == 0.000000` verified across all 11 tasks) and evaluated on 3 seeds × 50 episodes = 150 blind episodes per task (`0..49`, `1000..1049`, `2000..2049`; all dev selection strictly on disjoint seeds `9000..9009`). See [dexjoco/README.md](../dexjoco/README.md) and [LEADERBOARD.md](media/dexjoco/LEADERBOARD.md).

- **PiPER (`Isaac Sim 4.5`)**: Uses a [custom bracket placement task](../piper/env/isaac_tabletop_env.py) with 10 trials requiring a 180° flip (`−Z`) and 10 direct transfers (`+Z`). Placement succeeds when the bracket settles within `14 cm` horizontally of the target with coated-face tilt `≤ ~20°`. The Full-DR suite varies both appearance and physical parameters.
- **Adroit Relocate (`MuJoCo 4.2`, `AdroitHandRelocate-v1`)**: Succeeds when the ball stays within `10 cm` of the target sphere for [five consecutive steps](../adroit/configs/config.py). The separate [50-seed visual-DR test](media/adroit/stress_test_report.json) evaluated MPC only (`49/50`, `98%`) and is therefore reported as a standalone stress run rather than a policy-vs-MPC ablation.
- **Adroit Pen (`MuJoCo 4.2`, `AdroitHandPen-v1`)**: Uses [local thresholds](../adroit_pen/configs/config.py) and [episode metrics](../adroit_pen/env/adroit_pen_dualview_env.py). A step counts as aligned when the pen is at least `11.5 cm` high, within `12.5 cm` of the palm, within `7.5 cm` of the target, and its axis cosine exceeds `0.95`. `DAPG-20` requires at least `20` aligned steps in `100` (`Strict-25`: at least `25`). A drop is recorded independently whenever `pen_z < 7.5 cm`.
  - **D4RL normalized return** is reported strictly as a standard task reward scale computed directly from the native environment return via the [D4RL reference constants](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py) (`96.262799` → `0`, `3076.8331017826877` → `100`).
- **Evaluation seed sequences**: Adroit 20-seed suites start at `50000` (`50000 + 17 * i`), 50-seed visual-DR suites start at `60000`, and 30-seed L3 OOD suites start at `80000` (`adroit_pen/eval/stress_test.py`). All evaluation seeds are strictly disjoint from training and validation data.

## Regenerating Figure 4

Run from the repository root with Python 3.10 or later (standard library only):

```bash
python docs/scripts/plot_comparisons.py
```

This script reads only the archived local JSON reports and regenerates `docs/figures/paired_ablation.svg` and `docs/figures/paired_ablation_zh.svg`.
