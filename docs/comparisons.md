# Controlled ablations and evaluation protocols

[English README](../README.md#results) · [简体中文](../README_ZH.md#实验结果) · [Table generator](plot_comparisons.py)

## Comparison policy

Every comparison reported in this repository is strictly controlled: both controllers share the exact same model checkpoint, observation sensors, simulator build, domain randomization settings, evaluation seeds, and success predicates.

External cross-paper baselines from other benchmarks (such as single-view frozen-encoder BC, few-shot point-cloud policies, or full-state offline RL) are intentionally omitted from the repository's comparison tables and charts because their camera setups, demonstration counts, auxiliary training targets, and success criteria differ from the protocols evaluated here.

本仓库仅报告**严格同一条件下**的受控对照结果（完全相同的模型权重、观测输入、仿真版本、随机化配置、评测种子与成功判据）。对于相机视角、示范轨迹数量、辅助监督或成功判据不同的外部论文结果，本仓库不作跨协议对比展示。

## Paired controller comparison

[Table 1 (EN)](media/paired_outcomes.svg) and [表 1 (ZH)](media/paired_outcomes_zh.svg) compare direct policy execution (`K=1`) against latent MPC (`K=20`) at the same checkpoint. The [table generator](plot_comparisons.py) joins per-episode logs by `seed` within each condition. "Policy only" and "MPC only" count trials in which only that controller succeeded. Change is the MPC success rate minus the direct policy success rate, in percentage points. On 20-seed suites, each trial shifts the rate by 5 percentage points.

### 20-seed matched suites (Table 1)

| Task and condition | Both succeed | MPC only | Policy only | Both fail | MPC gain |
|:---|---:|---:|---:|---:|---:|
| [PiPER, full DR](media/robustness_report_v5.json) | 9 | 7 | 1 | 3 | +30 pp |
| [Relocate, nominal](media/adroit/stage1_eval_report.json) | 19 | 0 | 0 | 1 | 0 pp |
| [Relocate, visual DR](media/adroit/stage1_eval_report.json) | 20 | 0 | 0 | 0 | 0 pp |
| [Pen, nominal](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 0 | 6 | +5 pp |
| [Pen, visual DR](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 1 | 5 | 0 pp |

### Additional paired stress suites (Adroit Pen)

| Task and condition | Episodes | Policy (`K=1`) | MPC (`K=20`) | MPC only | Policy only | MPC gain |
|:---|---:|---:|---:|---:|---:|---:|
| [Pen, visual DR 1.0](media/adroit_pen/stress_test_report.json) | 50 | 40/50 (80.0%) | 40/50 (80.0%) | 2 | 2 | 0.0 pp |
| [Pen, combined L3 shifts](media/adroit_pen/stress_test_report.json) | 30 | 15/30 (50.0%) | 15/30 (50.0%) | 0 | 0 | 0.0 pp |

## Local task protocols and metric definitions

- **PiPER (`Isaac Sim 4.5`)**: Uses a [custom bracket placement task](../env/isaac_tabletop_env.py) with 10 trials requiring a 180° flip (`−Z`) and 10 direct transfers (`+Z`). Placement succeeds when the bracket settles within `14 cm` horizontally of the target with coated-face tilt `≤ ~20°`. The Full-DR suite varies both appearance and physical parameters.
- **Adroit Relocate (`MuJoCo 4.2`, `AdroitHandRelocate-v1`)**: Succeeds when the ball stays within `10 cm` of the target sphere for [five consecutive steps](../adroit/configs/config.py). The separate [50-seed visual-DR test](media/adroit/stress_test_report.json) evaluated MPC only (`49/50`, `98%`) and is therefore reported as a standalone stress run rather than a policy-vs-MPC ablation.
- **Adroit Pen (`MuJoCo 4.2`, `AdroitHandPen-v1`)**: Uses [local thresholds](../adroit_pen/configs/config.py) and [episode metrics](../adroit_pen/env/adroit_pen_dualview_env.py). A step counts as aligned when the pen is at least `11.5 cm` high, within `12.5 cm` of the palm, within `7.5 cm` of the target, and its axis cosine exceeds `0.95`. `DAPG-20` requires at least `20` aligned steps in `100` (`Strict-25`: at least `25`). A drop is recorded independently whenever `pen_z < 7.5 cm`.
  - **D4RL normalized return** is reported strictly as a standard task reward scale computed directly from the native environment return via the [D4RL reference constants](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py) (`96.262799` → `0`, `3076.8331017826877` → `100`).
- **Evaluation seed sequences**: Adroit 20-seed suites start at `50000` (`50000 + 17 * i`), 50-seed visual-DR suites start at `60000`, and 30-seed L3 OOD suites start at `80000` (`adroit_pen/eval/stress_test.py`). All evaluation seeds are strictly disjoint from training and validation data.

## Regenerating Table 1

Run from the repository root with Python 3.10 or later (standard library only):

```bash
python docs/plot_comparisons.py
```

This script reads only the archived local JSON reports and regenerates `docs/media/paired_outcomes.svg` and `docs/media/paired_outcomes_zh.svg`.
