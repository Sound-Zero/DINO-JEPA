# Adroit comparisons and evaluation protocols

[English README](../README.md#published-comparisons) · [简体中文](../README_ZH.md#公开研究对照) · [Figure source](plot_comparisons.py)

The public results below come from three papers. We selected studies that report **individual Adroit tasks**, so readers can look up Pen and Relocate without inferring them from a benchmark average. The papers evaluate visual encoders, imitation policies and offline reinforcement learning, respectively. Their data, observations, environment versions and checkpoint selection rules differ. Only the [paired controller comparison](#paired-controller-comparison) holds the local model and evaluation seeds fixed.

图 2 和图 3 中的蓝色行摘自论文，绿色行来自本仓库的仿真报告。公开论文中的训练种子衡量重复训练的差异，本仓库的评测种子用于改变同一份权重所面对的仿真条件。跨论文结果仅用于说明各自实验条件下的表现。[表 1](media/paired_outcomes_zh.svg) 在每种条件下固定模型权重和评测种子，比较开启与关闭潜空间规划时的成功率。

## Visual encoders on Adroit

[Figure 2](media/adroit_visual_comparison.svg) uses the Pen and Relocate columns of **Shang et al., [Theia: Distilling Diverse Vision Foundation Models for Robot Learning](https://arxiv.org/pdf/2407.20179#page=20), Table 12**. Each row is an encoder evaluated in the Theia study. The values are success rates in percent. The suffix `-sp` indicates spatial features.

| Encoder | Pen (%) | Relocate (%) |
|:---|---:|---:|
| CLIP-L | 73.33 ± 8.33 | 37.33 ± 6.11 |
| DINOv2-S | 77.33 ± 4.62 | 36.00 ± 4.00 |
| MVP-L-sp | 77.33 ± 12.22 | 26.67 ± 11.55 |
| R3M | 73.33 ± 2.31 | 58.67 ± 4.62 |
| Theia-B | 78.67 ± 2.31 | 46.67 ± 2.31 |
| Theia-S | 81.33 ± 2.31 | 50.67 ± 6.11 |
| VC-1-L-sp | 68.00 ± 0.00 | 24.00 ± 8.00 |

The [CortexBench paper](https://arxiv.org/abs/2303.18240) and [Adroit behavior cloning configuration](https://github.com/facebookresearch/eai-vc/blob/76fe35e87b1937168f1ec4b236e863451883eaf3/cortexbench/mujoco_vc/visual_imitation/config/Adroit_BC_config.yaml) describe an RGB camera, proprioception and 100 demonstrations per task. Appendices D.2 and F of Theia describe changes to policy output noise and spatial features. Each MuJoCo task has 75 evaluation runs across three seeds. Figure 2 uses the nominal DINO-JEPA suites for both tasks, with 20 episodes per controller per task.

## Pen success rate

The left panel of [Figure 3](media/pen_public_comparison.svg) uses the Pen column of **Ze et al., [3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations](https://arxiv.org/pdf/2403.03954#page=4), Table II**. Table III gives the demonstration counts. The authors used ten VRL3 demonstrations per Adroit task. Section IV-A describes evaluation on 20 episodes every 200 epochs. For each training seed the authors averaged the five highest evaluation rates, then reported the mean and standard deviation across three seeds.

| Policy | Pen success (%) |
|:---|---:|
| BCRNN | 9 ± 3 |
| BCRNN+3D | 8 ± 1 |
| IBC | 9 ± 2 |
| IBC+3D | 10 ± 1 |
| Diffusion Policy | 25 ± 4 |
| DP3 | 43 ± 6 |

The [Pen environment distributed with DP3](https://github.com/YanjieZe/3D-Diffusion-Policy/blob/47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97/third_party/rrl-dependencies/mj_envs/mj_envs/hand_manipulation_suite/pen_v0.py#L92) sets its per-step goal flag using orientation. The local DINO-JEPA environment also checks position and whether the pen is in hand. The two success rates therefore depend on different task implementations.

## Pen normalized return

The right panel of [Figure 3](media/pen_public_comparison.svg) uses the `pen-expert` row of **Tarasov et al., [Revisiting the Minimalist Approach to Offline Reinforcement Learning](https://arxiv.org/pdf/2305.09836#page=6), Table 4**. The authors trained state-based agents for one million steps on D4RL Adroit v1. Each final evaluation used ten episodes. The table reports means and standard deviations across ten training seeds for the rerun methods. BC and CQL are quoted from Yang et al. (2022), with no spread given in Table 4.

| Method | D4RL normalized return |
|:---|---:|
| BC | 85.1 |
| CQL | 107.0 |
| IQL | 133.6 ± 16.0 |
| SAC-RND | 45.4 ± 22.9 |
| TD3+BC | 146.0 ± 7.3 |
| ReBRAC | 154.1 ± 5.4 |

DINO-JEPA uses MuJoCo replays of Minari `D4RL/pen/expert-v2` with additional failure and decoy episodes. The policy observes two RGB views and 24 joint angles. The [local scoring code](../adroit_pen/env/adroit_pen_dualview_env.py) sums the environment rewards and maps the [D4RL reference returns](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py) of 96.262799 and 3076.8331017826877 to 0 and 100, respectively. A return above the expert reference yields a normalized score above 100. For example, MPC earned a mean normalized return of 107.5 in the 50-seed visual suite while succeeding in 40 of those 50 episodes.

Whiskers in Figures 2 and 3 reproduce the papers’ published ± values. Each paper defines its own measure of variation. The DINO-JEPA rows use one checkpoint per task, so no across-training-seed dispersion is shown.

## Paired controller comparison

[Table 1](media/paired_outcomes.svg) compares direct policy execution (K=1) with latent MPC (K=20) at the same checkpoint. The [table generator](plot_comparisons.py) matches episodes by `seed` within each condition. “Policy only” and “MPC only” count trials in which just that controller succeeded. Change is the MPC success rate minus the direct policy success rate, in percentage points. One trial changes the rate by five points. The separate 50-episode visual suites and 30-episode stress tests are excluded.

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

The [script](plot_comparisons.py) uses only the Python standard library. It reads the archived JSON reports and the three transcribed paper tables at the top of the file. It regenerates Figures 2 and 3 and both language versions of Table 1 as SVGs without network access or model inference. When updating the reports, check the sample sizes, protocol descriptions and Markdown tables against the new runs.
