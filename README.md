<h1 align="center">DINO-JEPA</h1>

<p align="center">
  <strong>Joint-Embedding Prediction and Control for Robotic Manipulation</strong>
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
  <strong>English</strong> · <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#published-comparisons">Published comparisons</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#project-structure">Structure</a> ·
  <a href="deploy/README_DEPLOY_ZH.md">Hardware Guide (ZH)</a>
</p>

---

## Overview

**DINO-JEPA** is a robotic manipulation model with about 45 million parameters. Its flow-matching policy proposes actions from two RGB views and the robot’s current pose. A joint-embedding predictive architecture (JEPA) predicts the consequences of those actions. A model predictive controller (MPC) evaluates candidate sequences in latent space before the robot moves.

![Simulation sequences for pen reorientation, ball relocation and bracket flipping, shown in time order.](docs/media/manipulation_tasks.png)

**Figure 1. Three manipulation tasks.** Each row shows one successful simulation from left to right. The Pen sequence shows the blue-capped pen rotating toward the green target. Relocate shows two synchronized views per time step. PiPER flips the bracket before placement.

[Pen video](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [Ball relocation](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) · [Bracket flip](docs/media/full_dr_mpc_flip_ep2_PASS.mp4) · [Direct transfer](docs/media/full_dr_mpc_direct_ep1_PASS.mp4)

| Randomized simulation | Direct policy | Latent MPC | What changed with planning |
|:---|---:|---:|:---|
| [Adroit Pen](docs/media/adroit_pen/stress_test_report.json) | 40/50 | **40/50 (80%)** | Each controller succeeded on two trials the other missed. Neither controller dropped the pen. |
| [Adroit Relocate](docs/media/adroit/stress_test_report.json) | — | **49/50 (98%)** | This 50-seed run evaluated MPC only. |
| [PiPER](docs/media/robustness_report_v5.json) | 10/20 | **16/20 (80%)** | Four additional flips and two additional direct transfers succeeded. |

PiPER uses domain randomization (DR) for both appearance and physics. The Adroit runs above randomize appearance. Each task uses its own checkpoint and success criterion. The [hardware guide](deploy/README_DEPLOY_ZH.md) covers physical PiPER deployment.

## Published comparisons

Figures 2 and 3 place DINO-JEPA next to same-order-of-magnitude published benchmarks rather than 10-demo few-shot setups. **Blue rows** reproduce paper tables. **Green rows** use this repository’s reports. Because camera counts, demonstration sizes, auxiliary training supervision and success predicates still differ across studies, cross-paper figures show where each system sits under its own protocol rather than a controlled ranking. For an exact controlled comparison at the same checkpoint and seeds, see [controller results](#results).

### Visual imitation on Adroit (100-demo tier)

![CortexBench success for seven visual encoders on Pen and Relocate (100 single-view demos), alongside DINO-JEPA nominal and Visual DR 1.0 results.](docs/media/adroit_visual_comparison.svg)

**Figure 2. Visual encoders on two Adroit tasks.** In [Theia, Table 12](https://arxiv.org/pdf/2407.20179#page=20) (100 single-view demonstrations with behavior cloning), Pen success spans **68.0%–81.3%** (`DINOv2-S`: `77.33%`, `Theia-S`: `81.33%`), and Relocate spans **24.0%–58.7%** (`DINOv2-S`: `36.00%`, `R3M`: `58.67%`). Using two RGB views, joint angles and train-only 3D auxiliary heads, DINO-JEPA lands **in the same tier as mainstream visual encoders on Pen** (`65–70%` nominal, `80%` on 50-seed Visual DR `1.0` with `0/50` drops), while scoring substantially higher on **Relocate** (`95%` nominal, `98%` on 50-seed Visual DR `1.0`).

### Adroit Pen: visual-tier success and state-based D4RL return

![Left, Adroit Pen success rates from Theia Table 12 (100 demos, clean) versus DINO-JEPA across Nominal, Visual DR 1.0 and L3 5-way OOD. Right, D4RL pen-expert normalized returns for state-based offline RL from ReBRAC Table 4 versus pure-vision DINO-JEPA.](docs/media/pen_public_comparison.svg)

**Figure 3. Adroit Pen against 100-demo visual imitation and state-based offline RL.** Left: compared with [Theia, Table 12](https://arxiv.org/pdf/2407.20179#page=20) (`73%–81%` for top encoders under clean nominal rendering), DINO-JEPA does **not** claim to break the clean Pen success ceiling (`70%` nominal); its distinctive evidence is maintaining **80% (`0/50` drops)** under Visual DR `1.0` and **50% (`3.3%` drop)** under 5-way L3 physical + visual shifts. Right: compared with state-based offline RL on D4RL `pen-expert` ([ReBRAC, Table 4](https://arxiv.org/pdf/2305.09836#page=6)), pure-vision DINO-JEPA (**100.9** nominal, **107.5** Visual DR `1.0`, zero pen pose or velocity inputs) matches state-based **CQL (`107.0`)** and exceeds state-based **BC (`85.1`)**, while remaining clearly below top state-based offline RL (**IQL `133.6`**, **TD3+BC `146.0`**, **ReBRAC `154.1`**). *(10-demo single-view few-shot baselines such as DP3 are intentionally omitted from the bar charts to avoid an unfair 25× data-scale comparison; see [docs/comparisons.md](docs/comparisons.md#why-10-demo-few-shot-benchmarks-eg-dp3-are-excluded-from-the-bar-charts).)*

| Study | Data and observations | Evaluation unit |
|:---|:---|:---|
| Theia / CortexBench | 1 RGB view + proprioception, 100 demonstrations per task (nominal) | 75 runs across 3 training seeds per MuJoCo task |
| ReBRAC | Full 45-D state observations (incl. pen pose/vel), D4RL Adroit v1 | Final evaluation over 10 training seeds for rerun methods |
| DINO-JEPA Pen | 2 RGB views + 24 static joint angles, 300 expert + 70 fail/decoy eps (85/15 split) + train-only 3D aux heads | One checkpoint: 20 nominal, 50 Visual DR `1.0`, or 30 L3 OOD trials |

[Data sources, metric definitions and figure generation](docs/comparisons.md) · [CortexBench protocol](https://arxiv.org/abs/2303.18240)

## Architecture

![The PiPER model with dual-view DINOv2 features, pose and velocity encoders, flow-matching policy, JEPA predictor and critic heads.](docs/media/dino_jepa_architecture.svg)

**Figure 4. PiPER network.** Blue, amber and violet indicate vision, pose and velocity. Solid arrows carry features and dashed arrows indicate conditioning. [Open the vector figure](docs/media/dino_jepa_architecture.svg)

Each view passes through a shared DINOv2-S/14 encoder. Blocks 0–7 stay frozen and blocks 8–11 are fine-tuned. Patch merging produces 49 spatial tokens per view. Spatial softmax adds one keypoint token per view on PiPER and Relocate, or two on Pen.

The policy attends to three visual frames and the current static pose. On PiPER, a six-layer Transformer with block-causal attention processes all 306 tokens across the three frames for prediction. The [PiPER predictor](models/jepa_lewam.py) and [Relocate predictor](adroit/models/jepa_adroit.py) also receive joint velocities. The [Pen model](adroit_pen/models/jepa_pen.py) excludes velocities throughout and learns shorter prediction horizons for in-hand motion.

| Configuration | PiPER | Adroit Relocate | Adroit Pen |
|:---|:---|:---|:---|
| Simulator | Isaac Sim 4.5, PhysX at 240 Hz | MuJoCo 4.2 | MuJoCo 4.2 |
| Views | Overhead and wrist | Global and side | Palm and oblique side |
| State inputs | 16 pose, 6 velocity | 33 pose, 30 velocity | 24 joint angles |
| Tokens per frame | 100 visual, 2 robot | 100 visual, 2 robot | 102 visual, 1 robot |
| Policy context | 301 tokens | 301 tokens | 307 tokens |
| Prediction horizons | 1 and 16 steps | 1 and 16 steps | 1, 2, 4 and 8 steps |
| Action sequence | 16 steps, 7 controls | 16 steps, 30 controls | 12 steps, 24 controls |
| Replan every | 8 steps | 8 steps | 4 steps |
| Checkpoint | Stage 2 | Stage 1, step 3,000 | Stage 1, step 4,000 |
| Parameters | 44.95 M | 45.17 M | 45.91 M |

The [training objective](models/losses.py) combines latent prediction, flow matching, auxiliary supervision and representation regularization. The target encoder tracks an exponential moving average of the online encoder weights. At inference, the controller scores 20 candidates using visual and full-state critics. It keeps the deterministic proposal unless another sequence passes the score and risk checks. [PiPER MPC](models/mpc_controller.py) predicts two consecutive 16-step transitions and checks the coated face orientation. [Pen MPC](adroit_pen/models/mpc_controller.py) evaluates the candidates at steps 2, 4 and 8.

## Results

### Latent MPC ablation

**Table 1. Controller performance with matched checkpoints and evaluation seeds**

![Each row compares 20 paired trials. MPC raised PiPER success from 50% to 80% and nominal Pen success from 65% to 70%. The other three rates were unchanged.](docs/media/paired_outcomes.svg)

Each row uses the same 20 seeds for both controllers. The direct policy executes its default sequence (K=1). MPC chooses among 20 candidates (K=20). Change is the MPC success rate minus the direct policy success rate in percentage points (pp). Each additional success contributes five points.

PiPER gained **30 percentage points** under full randomization. On Pen with visual randomization, both controllers succeeded in 70% of trials, with one success unique to each controller.

[Full paired counts](docs/comparisons.md#paired-controller-comparison) · [PiPER episodes](docs/media/robustness_report_v5.json) · [Relocate episodes](docs/media/adroit/stage1_eval_report.json) · [Pen episodes](docs/media/adroit_pen/stage1_eval_report.json)

### PiPER · Conditional Bracket Placement

The arm must grasp a 9.9 mm side snap (`B4-R`), lift the bracket, and place it coated-side up. The [environment](env/isaac_tabletop_env.py) requires settling within `14 cm` horizontally of the target with tilt `≤ ~20°`. Each suite has `10` trials requiring a 180° flip (`−Z`) and `10` direct transfers (`+Z`).

**Table 2. PiPER success by initial orientation.** The two Full-DR rows use identical seeds and starting orientations. Replan latency is measured per `0.8 s` execution interval while Isaac Sim shares the GPU.

| Condition | Controller | Success | Flip (`−Z`) | Direct (`+Z`) | Replan |
|:---|:---|---:|---:|---:|---:|
| Nominal (`DR 0.0`) | MPC (`K=20`) | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| Full DR (`1.0`) | Policy (`K=1`) | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| Full DR (`1.0`) | MPC (`K=20`) | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| Stronger DR (`1.5`) | MPC (`K=20`) | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

Across the 20 matched Full-DR seeds, `7` trials succeeded only with MPC and `1` succeeded only with direct policy execution—a net gain of **+30 percentage points**, with `4` of the `6` additional successes coming from 180° flip trials. *(With 20 seeds, each trial corresponds to 5 percentage points.)*

[Per-episode JSON](docs/media/robustness_report_v5.json) · [Benchmark plot](docs/media/robustness_benchmark_v5.png) · [Training curves](docs/media/stage1_v5_training_curves.png)

<details>
<summary>PiPER diagnostics, standalone RTX 4090 timing, and extra recordings</summary>

| Suite | Lift | Initial Orientation Acc. | Zero Table Hits¹ | Placement Error² | Tilt² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ Fraction of episodes with zero table hits in the final [evaluation record](eval/evaluate.py) (does not aggregate transient contacts over the full trajectory).<br>
² Mean horizontal placement error and tilt over successful episodes only.

On a dedicated RTX 4090, MPC took **105.6 ms** per replan and the policy took **56.5 ms**. Encoding each intermediate observation at 10 Hz took **12.9 ms**.

[Flip and direct transfer](docs/media/dino_jepa_rollouts.png) · [Flip storyboard](docs/media/verify_full_dr_mpc_flip.png) · [Direct storyboard](docs/media/verify_full_dr_mpc_direct.png) · [Nominal video](docs/media/nominal_mpc_flip_ep0_PASS.mp4) · [Stronger DR video](docs/media/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### Adroit · Dexterous Ball Relocation

In `AdroitHandRelocate-v1`, the Shadow Hand must hold the ball within `10 cm` of the target for [five consecutive steps](adroit/configs/config.py). The evaluation uses the checkpoint at step 3,000. The offline dataset contains 180 expert trajectories, 25 perturbed failures and 25 empty-hand decoys. Proprioceptive inputs exclude ball and target coordinates.

**Table 3. Adroit matched-seed evaluation.** Each policy–MPC pair shares the same 20 seeds. Final distance averages ball-to-target distance across all episodes.

| Condition | Controller | Success | Final Distance | Drop Rate | Replan |
|:---|:---|---:|---:|---:|---:|
| Nominal | Policy (`K=1`) | 19/20 (95%) | 4.77 cm | 5% | 127.7 ms |
| Nominal | MPC (`K=20`) | 19/20 (95%) | 4.76 cm | 5% | 197.3 ms |
| Visual DR (`1.0`) | Policy (`K=1`) | 20/20 (100%) | 4.58 cm | 0% | 128.3 ms |
| Visual DR (`1.0`) | MPC (`K=20`) | 20/20 (100%) | 4.54 cm | 0% | 193.0 ms |

Both controllers reached and lifted the ball in every trial of Table 3. Planning increased latency without changing trial outcomes. On a **separate 50-seed visual-DR test**, MPC succeeded on **49/50 (98%)** trials with `5.27 cm` mean final distance (MPC only).

Under stronger visual DR (`1.5`), `1.5×` ball mass, `0.55×` friction, a `4.5 cm` mid-approach push, and action noise (`σ = 0.08`), both controllers succeeded on **13/30 (43.3%)** trials with a `23.3%` drop rate.

[Paired JSON](docs/media/adroit/stage1_eval_report.json) · [Stress test JSON](docs/media/adroit/stress_test_report.json) · [Benchmark plot](docs/media/adroit/stage1_benchmark.png) · [Training curves](docs/media/adroit/stage1_training_curves.png)

<details>
<summary>Adroit input sensitivity probe, empty-hand audit, and recordings</summary>

- In the [input sensitivity probe](docs/media/adroit/sensitivity_probe.json), swapping both camera views across episodes changed predicted actions by **5.43×** as much as swapping proprioception during initial reach, **2.82×** during contact, and **1.07×** during transport. Swapping joint velocities alone produced no measurable change in deterministic policy output.
- Across [ten empty-hand trials](adroit/eval/stress_test.py) entering the target sphere without the ball, the visual critic output mean value `0.111`, failure probability `1.000`, and grasp probability `< 0.001`.

[Nominal video](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [Nominal storyboard](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.png) · [Visual DR storyboard](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.png)

</details>

### Adroit Pen · In-Hand Reorientation

In `AdroitHandPen-v1`, the Shadow Hand rotates a pen to match the green target. The policy reads two RGB views and 24 joint angles (two wrist and 22 finger joints). It receives no pen pose, target pose or joint velocities. The [dataset builder](adroit_pen/data/build_pen_dataset.py) combines 300 replays of Minari `D4RL/pen/expert-v2`, 35 failures and 35 decoys, then splits episodes by subtype into approximately 85% for training and 15% for validation. Evaluation uses the 45.91 M parameter Stage 1 checkpoint at step 4,000.

**Table 4. Pen reorientation under visual and physical perturbations.** The [local evaluator](adroit_pen/env/adroit_pen_dualview_env.py) counts steps when the pen is in hand, within 7.5 cm of the target and aligned with an axis cosine above 0.95. DAPG-20 requires at least 20 such steps in a 100-step episode. They need not be consecutive. Raising the threshold to 25 (Strict-25) leaves all eight success counts unchanged. Drops are recorded separately.

| Condition | Controller | Success | D4RL return | Drops | Mean aligned steps | Replan |
|:---|:---|---:|---:|---:|---:|---:|
| Nominal | Policy | 13/20 (65%) | 97.9 | 1/20 | 46.90 | 17.0 ms |
| Nominal | MPC | 14/20 (70%) | 100.9 | 1/20 | 48.80 | 30.2 ms |
| Visual DR 1.0 | Policy | 14/20 (70%) | 99.9 | 0/20 | 48.20 | 16.3 ms |
| Visual DR 1.0 | MPC | 14/20 (70%) | 95.6 | 0/20 | 45.65 | 29.3 ms |
| Visual DR 1.0 | Policy | **40/50 (80%)** | 106.9 | **0/50** | 50.80 | 16.2 ms |
| Visual DR 1.0 | MPC | **40/50 (80%)** | 107.5 | **0/50** | 50.76 | 29.8 ms |
| Combined shifts (L3) | Policy | 15/30 (50%) | 72.2 | 1/30 | 32.47 | 15.8 ms |
| Combined shifts (L3) | MPC | 15/30 (50%) | 71.1 | 1/30 | 31.97 | 29.1 ms |

In the separate 50-seed visual suite, MPC replaced the default action sequence in **1.2% of replans**. Two trials succeeded only with MPC and two only with the direct policy. Mean replanning time rose from 16.2 to 29.8 ms.

The [L3 test](adroit_pen/eval/stress_test.py) combines visual DR 1.5, 1.4× pen mass, 0.6× friction, a linear and angular impulse at step 25 and action noise with standard deviation 0.06. Both controllers succeeded on the same 15 trials and each dropped the pen once.

![Six snapshots of the hand aligning the blue-capped pen with its target under visual randomization.](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)

**Figure 5. Pen reorientation under visual DR 1.0.** In the 20-seed MPC suite, seed 50000 accumulated 52 aligned steps, a final axis cosine of 0.985 and a D4RL return of 103.4. MPC kept the policy proposal at every replan in this example.

[Paired report](docs/media/adroit_pen/stage1_eval_report.json) · [Stress test](docs/media/adroit_pen/stress_test_report.json) · [Benchmark plot](docs/media/adroit_pen/stage1_benchmark.png) · [Training curves](docs/media/adroit_pen/stage1_training_curves.png)

<details>
<summary>Pen perception, input sensitivity, decoy trials and videos</summary>

- The [visual prediction heads](adroit_pen/README.md) estimated pen position with 7.3 mm mean absolute error on held-out data. The pen and target axis errors were 2.5° and 2.2°. In-hand classification accuracy was 100% and visual failure detection accuracy was 98.1%. Mean JEPA cosine similarity across four horizons was 0.965.
- In the [input sensitivity probe](docs/media/adroit_pen/sensitivity_probe.json), swapping the two camera streams between episodes changed predicted actions 4.70 times as much as swapping proprioception overall. The ratios were 6.51 during initial grip, 4.21 during rotation and 3.17 during final alignment. Swapping velocities had no effect.
- In the [decoy trials](docs/media/adroit_pen/stress_test_report.json), the visual critic assigned a mean failure probability of 0.985 to ten empty-hand examples and 0.671 to ten wrong-angle examples. Their mean value estimates were 0.071 and 0.173.

[Nominal video](docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [Nominal storyboard](docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS_strip.png) · [Visual DR video](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [Camera preview](docs/media/adroit_pen/pen_cam_preview.png)

</details>

## Getting Started

### Installation

Run commands from the repository root with **Python 3.10+** and **PyTorch 2.1+**:

```bash
git clone https://github.com/Sound-Zero/DINO-JEPA.git
cd DINO-JEPA
python -m pip install -r requirements.txt
```

> [!NOTE]
> The visual encoder loads `DINOv2-S/14` via Torch Hub. For offline workstations, pre-cache the `facebookresearch/dinov2` hub repository and `dinov2_vits14_pretrain.pth` before running.

### Pretrained PiPER Weights

Download the `180 MB` FP32 EMA checkpoint from **[GitHub Release `v1.0.0`](https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0)** and place it at:

```text
weights/piper_jepa_v5_stage2_best.pt
```

The [inference engine](deploy/inference.py) loads this path by default.

## Usage

### 1. PiPER Simulation (Isaac Sim 4.5)

> [!NOTE]
> PiPER simulation requires [Isaac Sim 4.5](https://developer.nvidia.com/isaac-sim) + Isaac Lab and external CAD/mesh assets not distributed in this repository. Default paths in [configs/config.py](configs/config.py) are relative to the repository root:
>
> | External Asset | Expected Path |
> |:---|:---|
> | Bracket geometry & metadata | `../fuyao_isaacsim/assets/parts/bracket.npz`, `bracket.json` |
> | Robot visuals | `../fuyao_isaacsim/assets/piper/visual.npz` |
> | Robot URDF & meshes | `../piper_description/urdf/piper_description.urdf`, `../piper_description/meshes/` |

Build the scene assets and evaluate the released checkpoint:

```bash
python -m pip install opencv-python pybullet trimesh
python assets/build_assets.py
python eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4
```

Results are written to `outputs/eval/robustness_report_v5.json` and videos to `outputs/videos/`. Verify the checkpoint path recorded in the report—if the requested file is missing, `eval/evaluate.py` falls back to the local Stage 1 checkpoint.

<details>
<summary>Full PiPER training pipeline (Stage 1 offline + Stage 2 online RL / HG-DAgger + flip polish)</summary>

```bash
# 1. Collect expert, recovery, and contrastive failure trajectories
python data/collect_isaac_dataset.py --episodes 320 --out-dir outputs/dataset/isaac_rtx

# 2. Stage 1 offline JEPA + Flow-Matching training
python train/train_jepa.py --data-dir outputs/dataset/isaac_rtx --steps 4000 --batch-size 24 --out-dir outputs/checkpoints_v5

# 3. Stage 2 online closed-loop RL + advantage weighting + HG-DAgger
python train/train_online_rl.py --ckpt outputs/checkpoints_v5/stage1_best.pt --rounds 5

# 4. (Optional) Specialized post-grasp 180° flip refinement (backs up previous stage2_best.pt)
python train/train_flip_polish.py

# 5. Evaluate and launch interactive offscreen viewer
python eval/evaluate.py --ckpt outputs/checkpoints_v5/stage2_best.pt --episodes 20 --record 4
python eval/interactive_demo.py --ckpt outputs/checkpoints_v5/stage2_best.pt --dr 1.0
```

</details>

### 2. Adroit 30-DoF Simulation (MuJoCo)

Self-contained reproduction using MuJoCo and Minari's `D4RL/relocate/expert-v2` dataset (see [adroit/README.md](adroit/README.md) for details). Training runs for `3,500` steps. Reported results use the best checkpoint saved at step `3,000`:

```bash
python -m pip install -r adroit/requirements_adroit.txt
python adroit/data/build_adroit_dataset.py
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt
python adroit/eval/stress_test.py
```

### 3. Adroit Pen 24-DoF In-Hand Spinning (MuJoCo)

Self-contained reproduction using MuJoCo and `farama-minari/D4RL:pen/expert-v2` (`< 1 GB` live dual-view dataset, see [adroit_pen/README.md](adroit_pen/README.md)):

```bash
python -m pip install -r adroit_pen/requirements_adroit_pen.txt
python adroit_pen/models/test_models.py
python adroit_pen/data/build_pen_dataset.py
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500
python adroit_pen/eval/sensitivity_probe.py
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos
python adroit_pen/eval/stress_test.py
```

### 4. Real-Robot Deployment (AgileX PiPER)

Hardware inference uses the released checkpoint, the [bundled URDF](assets/piper_description.urdf), and [NumPy forward kinematics](models/piper_fk.py)—**zero Isaac Sim dependencies**. Refer to [deploy/README_DEPLOY_ZH.md](deploy/README_DEPLOY_ZH.md) for camera mounting, CAN setup, and calibration.

Set `TOP_SERIAL` and `WRIST_SERIAL` to your two Intel RealSense D435 serial numbers, check camera alignment, then verify inference with `--dry-run` (read-only CAN feedback, no motion commands):

```bash
python -m pip install -r deploy/requirements_deploy.txt
python deploy/check_camera_alignment.py --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python deploy/run_real_piper.py --dry-run --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

<details>
<summary>Launch live Web Control Console</summary>

> [!WARNING]
> `deploy/web_control_server.py` commands physical robot motion. Run it only on a trusted local network with a clear workspace and a hardware emergency stop within reach.

```bash
python deploy/web_control_server.py --port 8765 --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

Open `http://localhost:8765/` on the robot workstation.

</details>

## Project Structure

| Component | Source Files |
|:---|:---|
| Models | [PiPER network](models/jepa_lewam.py) · [Transformer blocks](models/transformer_blocks.py) · [Adroit Relocate](adroit/models/jepa_adroit.py) · [Adroit Pen](adroit_pen/models/jepa_pen.py) |
| Training | [Data loader](data/dataset.py) · [Losses & regularizers](models/losses.py) · [Offline training](train/train_jepa.py) · [Online RL / HG-DAgger](train/train_online_rl.py) · [Adroit Pen train](adroit_pen/train/train_stage1.py) |
| Control & Deploy | [PiPER MPC](models/mpc_controller.py) · [Adroit MPC](adroit/models/mpc_controller.py) · [Adroit Pen MPC](adroit_pen/models/mpc_controller.py) · [Hardware inference](deploy/inference.py) · [Web console](deploy/web_control_server.py) |
| Simulation | [PiPER Isaac env](env/isaac_tabletop_env.py) · [Privileged expert](env/isaac_expert.py) · [Adroit Relocate env](adroit/env/adroit_dualview_env.py) · [Adroit Pen env](adroit_pen/env/adroit_pen_dualview_env.py) |
| Evaluation | [PiPER benchmark](eval/evaluate.py) · [Adroit Relocate eval](adroit/eval/evaluate.py) · [Adroit Pen eval](adroit_pen/eval/evaluate.py) · [Reports & media](docs/media/) |

## Citation

If you find this repository helpful in your research or engineering work, please consider citing:

```bibtex
@misc{soundzero2026dinojepa,
  title  = {DINO-JEPA: Joint-Embedding Prediction and Control for Robotic Manipulation},
  author = {Sound-Zero},
  year   = {2026},
  url    = {https://github.com/Sound-Zero/DINO-JEPA}
}
```

## Acknowledgements

This codebase builds on [DINOv2](https://github.com/facebookresearch/dinov2), [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim), [MuJoCo](https://mujoco.org/), and the Farama Foundation [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/) D4RL benchmarks.

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Sound-Zero.
