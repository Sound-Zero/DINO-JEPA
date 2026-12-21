# Adroit comparisons and evaluation protocols

[English README](../README.md#published-comparisons) · [简体中文](../README_ZH.md#公开研究对照) · [Figure source](plot_comparisons.py)

The public references below come from two papers that report **individual Adroit tasks** in comparable or clearly anchored regimes: 100-demo visual imitation ([Theia / CortexBench](https://arxiv.org/pdf/2407.20179#page=20)) and state-based offline RL on D4RL `pen-expert` ([ReBRAC](https://arxiv.org/pdf/2305.09836#page=6)). Even here, sensors, demonstration counts, auxiliary training targets, environment versions, and checkpoint selection rules differ across studies. Only the [paired controller comparison](#paired-controller-comparison) holds the local model and evaluation seeds fixed.

图 2 和图 3 中的蓝色行摘自论文，绿色行来自本仓库的仿真报告。公开论文中的训练种子衡量重复训练的差异，本仓库的评测种子用于改变同一份权重所面对的仿真条件。跨论文结果仅用于定位各自实验条件下的梯队位置，而非严格同条件排名。[表 1](media/paired_outcomes_zh.svg) 在每种条件下固定模型权重和评测种子，比较开启与关闭潜空间规划时的成功率。

## Visual encoders on Adroit (100-demo tier)

[Figure 2](media/adroit_visual_comparison.svg) and the left panel of [Figure 3](media/pen_public_comparison.svg) use the Pen and Relocate columns of **Shang et al., [Theia: Distilling Diverse Vision Foundation Models for Robot Learning](https://arxiv.org/pdf/2407.20179#page=20), Table 12**. Each row is a visual encoder evaluated with behavior cloning in the CortexBench Adroit setup. Values are success rates in percent (`-sp` denotes spatial features).

| Encoder | Pen (%) | Relocate (%) |
|:---|---:|---:|
| CLIP-L | 73.33 ± 8.33 | 37.33 ± 6.11 |
| DINOv2-S | 77.33 ± 4.62 | 36.00 ± 4.00 |
| MVP-L-sp | 77.33 ± 12.22 | 26.67 ± 11.55 |
| R3M | 73.33 ± 2.31 | 58.67 ± 4.62 |
| Theia-B | 78.67 ± 2.31 | 46.67 ± 2.31 |
| Theia-S | 81.33 ± 2.31 | 50.67 ± 6.11 |
| VC-1-L-sp | 68.00 ± 0.00 | 24.00 ± 8.00 |

The [CortexBench paper](https://arxiv.org/abs/2303.18240) and [Adroit behavior cloning configuration](https://github.com/facebookresearch/eai-vc/blob/76fe35e87b1937168f1ec4b236e863451883eaf3/cortexbench/mujoco_vc/visual_imitation/config/Adroit_BC_config.yaml) use a single RGB camera, robot proprioception, and **100 demonstrations per task** evaluated over 75 runs across three seeds under nominal rendering.

**Interpretation:**
- **Pen:** DINO-JEPA achieves **65–70%** on the 20-seed nominal suite and **80%** on the 50-seed Visual DR (`1.0`) suite (using two RGB views, 24 static joint angles, and 300 expert replays + 70 failure/decoy episodes before the 85/15 split, plus train-only 3D auxiliary heads). On Pen success rate, this places DINO-JEPA **in the same performance tier** as mainstream 100-demo visual encoders (`73–81%`, e.g., `DINOv2-S` at `77.33%` and `Theia-S` at `81.33%`), while demonstrating `0/50` pen drops under Visual DR `1.0` and `50%` survival (`3.3%` drop) under 5-way L3 physical + visual shifts.
- **Relocate:** DINO-JEPA achieves **95%** nominal and **98%** on 50-seed Visual DR (`1.0`), markedly higher than the CortexBench 100-demo single-view BC rates (`24–59%`), benefiting from two orthogonal views, 180 expert replays, flow-matching chunking, and 3D auxiliary supervision.

## Pen normalized return (state-based offline RL reference)

The right panel of [Figure 3](media/pen_public_comparison.svg) uses the `pen-expert` row of **Tarasov et al., [Revisiting the Minimalist Approach to Offline Reinforcement Learning](https://arxiv.org/pdf/2305.09836#page=6), Table 4**. Those agents observe full 45-D simulator state (including exact pen pose, velocity, and target orientation) and train for one million steps on D4RL Adroit v1. Table 4 reports means and standard deviations across ten training seeds for rerun methods; BC and CQL are quoted from Yang et al. (2022) without spread.

| Method | D4RL normalized return |
|:---|---:|
| ReBRAC | 154.1 ± 5.4 |
| TD3+BC | 146.0 ± 7.3 |
| IQL | 133.6 ± 16.0 |
| CQL | 107.0 |
| BC | 85.1 |
| SAC-RND | 45.4 ± 22.9 |

DINO-JEPA observes **only two RGB views and 24 static joint angles** (no pen pose, target pose, or velocities). The [local scoring code](../adroit_pen/env/adroit_pen_dualview_env.py) sums native environment rewards and maps the [D4RL reference returns](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py) (`96.262799` → `0`, `3076.8331017826877` → `100`).

**Interpretation:** Pure-vision DINO-JEPA reaches **100.9** (nominal, 20 eps) and **107.5** (Visual DR `1.0`, 50 eps), matching state-based **CQL (`107.0`)** and exceeding state-based **BC (`85.1`)** without privileged pen state, while remaining **clearly below** top state-based offline RL methods (**IQL `133.6`**, **TD3+BC `146.0`**, **ReBRAC `154.1`**). Under 5-way L3 physical + visual shifts, return drops to **71.1** (MPC) / **72.2** (Policy).

## Why 10-demo few-shot benchmarks (e.g., DP3) are excluded from the bar charts

Low-data few-shot imitation studies such as **Ze et al., [3D Diffusion Policy (DP3)](https://arxiv.org/pdf/2403.03954#page=4)** train on only **10 single-view demonstrations** per Adroit task without 3D auxiliary training supervision (reporting `25 ± 4%` for 2D Diffusion Policy and `43 ± 6%` for point-cloud DP3 on Pen, using the [DP3 `pen_v0` orientation-only goal flag](https://github.com/YanjieZe/3D-Diffusion-Policy/blob/47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97/third_party/rrl-dependencies/mj_envs/mj_envs/hand_manipulation_suite/pen_v0.py#L92)). Because our Pen model trains on **255 dual-view expert episodes** (300 before the 85/15 split, plus 70 failure/decoy episodes and train-only 3D geometry heads), plotting a 25× larger dual-view training regime directly against 10-demo single-view baselines would be an apples-to-oranges visual comparison. We therefore anchor our visual comparison against the 100-demo Theia / CortexBench tier instead.

Whiskers in Figures 2 and 3 reproduce the papers' published ± values. The DINO-JEPA rows evaluate one checkpoint per task across unseen environment seeds, so no across-training-seed dispersion is plotted.

## Paired controller comparison

[Table 1](media/paired_outcomes.svg) compares direct policy execution (`K=1`) with latent MPC (`K=20`) at the same checkpoint. The [table generator](plot_comparisons.py) matches episodes by `seed` within each condition. "Policy only" and "MPC only" count trials in which just that controller succeeded. Change is the MPC success rate minus the direct policy success rate, in percentage points. One trial changes the rate by five points. The separate 50-episode visual suites and 30-episode stress tests are excluded.

The counts below include trials where both controllers reached the same outcome.

| Task and condition | Both succeed | MPC only | Policy only | Both fail | MPC gain |
|:---|---:|---:|---:|---:|---:|
| [PiPER, full DR](media/robustness_report_v5.json) | 9 | 7 | 1 | 3 | +30 pp |
| [Relocate, nominal](media/adroit/stage1_eval_report.json) | 19 | 0 | 0 | 1 | 0 pp |
| [Relocate, visual DR](media/adroit/stage1_eval_report.json) | 20 | 0 | 0 | 0 | 0 pp |
| [Pen, nominal](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 0 | 6 | +5 pp |
| [Pen, visual DR](media/adroit_pen/stage1_eval_report.json) | 13 | 1 | 1 | 5 | 0 pp |

- **PiPER** uses a [custom bracket placement task](../env/isaac_tabletop_env.py) with ten flips and ten direct transfers. The full DR suite varies appearance and physics. Its reference is the direct policy on the same trial seeds.
- **Relocate** requires the ball to remain within 10 cm of the target for [five consecutive steps](../adroit/configs/config.py). The separate [50-seed visual suite](media/adroit/stress_test_report.json) evaluated only MPC, so it provides no estimate of the effect of planning.
- **Pen** uses [local thresholds](../adroit_pen/configs/config.py) and [episode metrics](../adroit_pen/env/adroit_pen_dualview_env.py). A step counts when the pen is at least 11.5 cm high, less than 12.5 cm from the palm, less than 7.5 cm from the target and its axis cosine exceeds 0.95. The local DAPG-20 label requires at least 20 such steps in 100, while Strict-25 requires at least 25. The [historical D4RL evaluator](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/hand_manipulation_suite/pen_v0.py#L140-L148) uses more than 20 goal steps. A local drop is recorded separately whenever the pen falls below 7.5 cm.
- **Pen stress tests** use the [50-seed and 30-seed reports](media/adroit_pen/stress_test_report.json). The [stress script](../adroit_pen/eval/stress_test.py) starts these seed sequences at 60000 and 80000, respectively. The [20-seed evaluation](../adroit_pen/eval/evaluate.py) starts at 50000.

## Regenerating the charts and table

Run the following command from the repository root with Python 3.10 or later.

```bash
python docs/plot_comparisons.py
```

The [script](plot_comparisons.py) uses only the Python standard library. It reads the archived JSON reports and the two transcribed paper tables at the top of the file. It regenerates Figures 2 and 3 and both language versions of Table 1 as SVGs without network access or model inference. When updating the reports, check the sample sizes, protocol descriptions and Markdown tables against the new runs.
