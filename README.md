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
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#project-structure">Structure</a> ·
  <a href="deploy/README_DEPLOY_ZH.md">Hardware Guide (ZH)</a>
</p>

---

![Two PiPER sequences show a 180-degree flip and a direct transfer. Two synchronized views show the Adroit hand lifting a ball into a green target.](docs/media/dino_jepa_rollouts.png)

> **Figure 1. Selected successful rollouts.** Time runs from left to right. **(a)** PiPER grasps the same 9.9 mm side feature in both initial orientations; only the upper sequence requires a 180° flip. **(b)** Both rows show the same Adroit episode from synchronized cameras.  
> Videos: [180° flip](docs/media/full_dr_mpc_flip_ep2_PASS.mp4) · [Direct transfer](docs/media/full_dr_mpc_direct_ep1_PASS.mp4) · [Ball relocation](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) · [In-hand pen spinning (DR)](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4)

## Overview

**DINO-JEPA** is a ~45M-parameter pure-Transformer world–action model for visuomotor robotic manipulation. It combines a **flow-matching action-chunking policy** with a **joint-embedding predictive architecture (JEPA)** world model and **safety-gated latent MPC**.

From two RGB camera views and current robot proprioception, the policy proposes candidate action sequences, while the world model rolls out their consequences in latent space to filter risky trajectories before execution. We evaluate the same architecture across **three manipulation benchmarks spanning two distinct embodiments**:

- **6-DOF AgileX PiPER (Isaac Sim 4.5 + real hardware):** Conditional bracket grasping and 180° reorientation. Under full visual and physical domain randomization, latent MPC completed **16/20 (80%)** placements versus **10/20 (50%)** for direct policy execution.
- **30-DoF Shadow Hand (`AdroitHandRelocate-v1`, MuJoCo 4.2):** Dexterous ball relocation from vision without object coordinates in proprioception. Both controllers completed **20/20 (100%)** matched visually randomized trials, and MPC achieved **49/50 (98%)** on a separate 50-seed visual-DR test.
- **24-DoF Shadow Hand (`AdroitHandPen-v1`, MuJoCo 4.2):** Pure in-hand pen spinning (fixed wrist, five-finger gaiting) from stereo RGB without pen pose or velocity in proprioception. On a 50-seed visual-DR test, MPC achieved **40/50 (80%)** DAPG-20 success, **107.5** D4RL normalized score (exceeding the `100.0` state-expert reference), and **0.0%** pen drops.

### Key Features

- **Structured Spatial Latent Space:** Shared `DINOv2-S/14` visual backbone (blocks 0–7 frozen, 8–11 fine-tuned) with lossless `2 × 2` patch merging (`7 × 7` spatial tokens per view), differentiable Spatial Softmax keypoints (`102` tokens on PiPER/Relocate; `103` visual+static tokens on Adroit Pen), and pure `LayerNorm` (zero `BatchNorm` drift).
- **Anti-Copycat Policy Conditioning:** The flow-matching DiT policy attends strictly to visual history and current static pose (`301` tokens across 3 frames), blocking proprioceptive history and joint velocity to prevent motion-extrapolation shortcuts.
- **Multi-Horizon EMA-JEPA World Model:** A 6-layer block-causal Transformer predicts both 1-step fine dynamics and 16-step macro transitions in latent space against a stop-gradient EMA target encoder regularized by `SIGReg`, `SADL`, and `VICReg`.
- **Visual-Grounded Critics & Safety-Gated MPC:** Dual visual-only and full-state critics score progress and failure risk to prevent empty-gripper reward hacking. A safety gate retains the deterministic policy output by default and overrides only when an alternative passes risk and score checks.
- **Simulation-Free Hardware Deployment:** Standalone inference package (`deploy/`) with pure-NumPy URDF forward kinematics, camera alignment checks, dry-run verification, and a browser control console.

## Architecture

![DINO-JEPA network. The two camera views and the pose and velocity encoders produce latent tokens for the policy, predictor and attention pooling heads.](docs/media/dino_jepa_architecture.svg)

> **Figure 2. DINO-JEPA architecture on PiPER.** Blue, amber, and violet distinguish vision, static pose, and velocity. Solid arrows carry features and dashed arrows indicate conditioning. Spatial grids and keypoint heatmaps are schematic. [Open vector SVG](docs/media/dino_jepa_architecture.svg)

### Representation and Prediction

A shared `DINOv2-S/14` encoder processes both RGB views (`blocks 0–7` frozen, `blocks 8–11` fine-tuned). Each view produces `49` spatial tokens via `2 × 2` patch merging and `1` keypoint token via Spatial Softmax. A 2-layer visual Transformer mixes the `100` visual tokens before separate static-pose and velocity encoders append `1` token each, forming **102 tokens of dimension 256** per frame.

The [flow-matching policy](models/jepa_lewam.py) attends to three frames of visual tokens plus only the current static pose (`301` tokens total), limiting its ability to extrapolate actions from recent robot motion. The 6-layer block-causal JEPA predictor retains all `306` tokens across three frames—including velocity—to forecast scene evolution under candidate action sequences.

### Learning and Control

During training, the predictor matches future embeddings produced by a stop-gradient target encoder updated via exponential moving average (EMA). Fine and macro horizons span `1` and `16` control steps. The [training objective](models/losses.py) combines fine/macro prediction losses with flow matching, auxiliary grasp-geometry and progress supervision, and three representation regularizers (`SIGReg`, `SADL`, and `VICReg`).

At inference, the [model predictive controller](models/mpc_controller.py) (MPC) evaluates `20` candidate action chunks (including the deterministic policy output). For each candidate, the world model rolls out two consecutive 16-step transitions in latent space, scored by visual-only and full-state critics for progress and failure risk. The controller keeps the deterministic sequence unless an alternative satisfies the risk and score override thresholds (and preserves coated-face orientation on PiPER). The first `8` actions of the chosen sequence are executed before replanning.

| Configuration | PiPER | Adroit Relocate | Adroit Pen |
|:---|:---|:---|:---|
| Platform | AgileX PiPER (6 joints + parallel gripper) | Shadow Hand (6 wrist + 24 finger DoF) | Shadow Hand (24-DoF pure in-hand, fixed wrist) |
| Simulator | Isaac Sim 4.5 with 240 Hz PhysX | MuJoCo 4.2, `AdroitHandRelocate-v1` | MuJoCo 4.2, `AdroitHandPen-v1` |
| Camera views | Overhead and wrist | Global and side | Overhead palm and 94° oblique side |
| Proprioception | 16 pose + 6 velocity inputs | 33 pose + 30 velocity inputs | 24 static finger/wrist joints (zero velocity) |
| Action chunk | 16 steps × 7 controls (stride 8) | 16 steps × 30 controls (stride 8) | 12 steps × 24 controls (stride 4) |
| Evaluated checkpoint | 44.95M parameters (Stage 2) | 45.17M parameters (Stage 1) | 45.91M parameters (Stage 1) |

## Results

All reported success rates are measured in simulation. **K = 1** denotes direct policy execution and **K = 20** denotes latent MPC. Domain randomization (DR) varies both visual and physical parameters on PiPER, while standard Adroit suites vary visual appearance only.

### PiPER · Conditional Bracket Placement

The arm must grasp a 9.9 mm side snap (`B4-R`), lift the bracket, and place it coated-side up. The [environment](env/isaac_tabletop_env.py) requires settling within `14 cm` horizontally of the target with tilt `≤ ~20°`. Each suite has `10` trials requiring a 180° flip (`−Z`) and `10` direct transfers (`+Z`).

**Table 1. PiPER success by initial orientation.** The two Full-DR rows use identical seeds and starting orientations. Replan latency is measured per `0.8 s` execution interval while Isaac Sim shares the GPU.

| Condition | Controller | Success | Flip (`−Z`) | Direct (`+Z`) | Replan |
|:---|:---|---:|---:|---:|---:|
| Nominal (`DR 0.0`) | MPC (`K=20`) | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| Full DR (`1.0`) | Policy (`K=1`) | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| Full DR (`1.0`) | MPC (`K=20`) | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| Stronger DR (`1.5`) | MPC (`K=20`) | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

Across the 20 matched Full-DR seeds, `7` trials succeeded only with MPC and `1` succeeded only with direct policy execution—a net gain of **+30 percentage points**, with `4` of the `6` additional successes coming from 180° flip trials. *(With 20 seeds, each trial corresponds to 5 percentage points.)*

Reports & media: [Per-episode JSON](docs/media/robustness_report_v5.json) · [Benchmark plot](docs/media/robustness_benchmark_v5.png) · [Training curves](docs/media/stage1_v5_training_curves.png)

<details>
<summary>PiPER diagnostics, standalone RTX 4090 timing, and extra recordings</summary>

| Suite | Lift | Initial Orientation Acc. | Zero Table Hits¹ | Placement Error² | Tilt² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ Fraction of episodes with zero table hits in the final [evaluation record](eval/evaluate.py) (does not aggregate transient contacts over the full trajectory).  
² Mean horizontal placement error and tilt over successful episodes only.

Standalone timing on an RTX 4090 (without Isaac Sim sharing the GPU): **105.6 ms** per MPC replan, **56.5 ms** per policy replan, and **12.9 ms** per 10 Hz intermediate observation tick (replanning every 8 steps).

[Flip storyboard](docs/media/verify_full_dr_mpc_flip.png) · [Direct storyboard](docs/media/verify_full_dr_mpc_direct.png) · [Nominal video](docs/media/nominal_mpc_flip_ep0_PASS.mp4) · [Stronger DR video](docs/media/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### Adroit · Dexterous Ball Relocation

The Shadow Hand must hold the ball within `10 cm` of the target for [five consecutive steps](adroit/configs/config.py). The evaluated checkpoint is taken from step `3,000` of offline training on `180` expert trajectories, `25` perturbed failures, and `25` empty-hand decoys. Ball and target coordinates are strictly excluded from proprioception.

**Table 2. Adroit matched-seed evaluation.** Each policy–MPC pair shares the same 20 seeds. Final distance averages ball-to-target distance across all episodes.

| Condition | Controller | Success | Final Distance | Drop Rate | Replan |
|:---|:---|---:|---:|---:|---:|
| Nominal | Policy (`K=1`) | 19/20 (95%) | 4.77 cm | 5% | 127.7 ms |
| Nominal | MPC (`K=20`) | 19/20 (95%) | 4.76 cm | 5% | 197.3 ms |
| Visual DR (`1.0`) | Policy (`K=1`) | 20/20 (100%) | 4.58 cm | 0% | 128.3 ms |
| Visual DR (`1.0`) | MPC (`K=20`) | 20/20 (100%) | 4.54 cm | 0% | 193.0 ms |

Both controllers reached and lifted the ball in every trial of Table 2; planning increased latency without changing trial outcomes. On a **separate 50-seed visual-DR test**, MPC succeeded on **49/50 (98%)** trials with `5.27 cm` mean final distance (MPC only).

**Combined OOD perturbations:** Under stronger visual DR (`1.5`), `1.5×` ball mass, `0.55×` friction, a `4.5 cm` mid-approach push, and action noise (`σ = 0.08`), both controllers succeeded on **13/30 (43.3%)** trials with a `23.3%` drop rate.

Reports & media: [Paired JSON](docs/media/adroit/stage1_eval_report.json) · [Stress test JSON](docs/media/adroit/stress_test_report.json) · [Benchmark plot](docs/media/adroit/stage1_benchmark.png) · [Training curves](docs/media/adroit/stage1_training_curves.png)

<details>
<summary>Adroit input sensitivity probe, empty-hand audit, and recordings</summary>

- **Input sensitivity ([probe report](docs/media/adroit/sensitivity_probe.json)):** Swapping both camera views across episodes changed predicted actions by **5.43×** as much as swapping proprioception during initial reach, **2.82×** during contact, and **1.07×** during transport. Swapping joint velocities alone produced no measurable change in deterministic policy output.
- **Empty-hand audit ([stress test](adroit/eval/stress_test.py)):** Across `10` empty-hand decoy trials entering the target sphere without the ball, the visual critic output mean value `0.111`, failure probability `1.000`, and grasp probability `< 0.001`.

[Nominal video](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [Nominal storyboard](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.png) · [Visual DR storyboard](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.png)

</details>

### Adroit Pen · 24-DoF In-Hand Pen Spinning

The fixed-wrist Shadow Hand must spin a pen in-hand via five-finger gaiting to align within `7.5 cm` and `cos > 0.95` (`≤ 18.2°`) of a randomized 3D translucent green target orientation without dropping (`pen_z ≥ 7.5 cm`). The evaluated checkpoint (`45.91M` params) is taken from step `4,000` of Stage 1 offline training on `300` live MuJoCo 4.2 replays of `D4RL/pen/expert-v2`, `35` live dropped/misaligned failures, and `35` empty-hand/wrong-angle decoys (`< 1 GB` total). Pen pose, target pose, and joint velocities are strictly excluded from policy proprioception.

**Table 3. Adroit Pen unseen-seed evaluation.** `DAPG-20` requires `≥ 20` aligned steps out of `100` (`Strict-25`: `≥ 25`). `D4RL` is the standard normalized return (`100.0` = state-based expert).

| Condition | Controller | DAPG-20 / Strict-25 | D4RL Score | Drop Rate | Aligned Steps | Replan |
|:---|:---|---:|---:|---:|---:|---:|
| Nominal (20 seeds) | Policy (`K=1`) | 13/20 (65%) / 65% | 97.9 | 5.0% | 46.9 | 17.0 ms |
| Nominal (20 seeds) | MPC (`K=20`) | **14/20 (70%)** / **70%** | **100.9** | 5.0% | **48.8** | 30.2 ms |
| Visual DR `1.0` (20 seeds) | Policy (`K=1`) | 14/20 (70%) / 70% | 99.9 | **0.0%** | 48.2 | 16.3 ms |
| Visual DR `1.0` (20 seeds) | MPC (`K=20`) | 14/20 (70%) / 70% | 95.6 | **0.0%** | 45.6 | 29.3 ms |
| **Visual DR `1.0` (50 seeds)** | Policy (`K=1`) | **40/50 (80%)** / **80%** | 106.9 | **0.0%** | **50.8** | — |
| **Visual DR `1.0` (50 seeds)** | MPC (`K=20`) | **40/50 (80%)** / **80%** | **107.5** | **0.0%** | **50.8** | — |
| **L3 5-Way OOD (30 seeds)** | Policy / MPC | **15/30 (50%)** / **50%** | **72.2** / 71.1 | **3.3%** | 32.5 / 32.0 | — |

On the paired nominal suite, MPC rescued `1` episode with `0` regressions (`+5.0 pp`, `D4RL 97.9 → 100.9`). On the independent **50-seed visual-DR test**, both controllers achieved **80.0% DAPG-20 / Strict-25** with **0/50 pen drops** and **D4RL 107.5** from raw pixels alone. Under simultaneous **L3 5-way OOD shocks** (`DR=1.5`, `1.4×` pen mass, `0.60×` finger friction, `t=25` mid-spin linear+angular impulse, and `σ=0.06` action noise), the controller retained **50.0% DAPG-20** with only **1/30 (3.3%)** drops.

![Adroit Pen 180-degree in-hand spin under Visual DR 1.0](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)

> **Figure 3. Closed-loop 24-DoF in-hand pen spinning under Visual DR (`1.0`).** Time runs from left to right (`t = 0 → 100`, `seed = 50000`). From dual-view RGB (`pen_top` + `pen_side`) alone, five-finger gaiting rotates the blue-capped pen nearly 180° (`cos = −0.81 → +1.00`, `52` aligned steps, `D4RL 103.4`) while the visual-only critic tracks progress (`V: 0.07 → 1.00`, `P_fail = 0.00`).

Reports & media: [Paired JSON](docs/media/adroit_pen/stage1_eval_report.json) · [Stress test JSON](docs/media/adroit_pen/stress_test_report.json) · [Benchmark plot](docs/media/adroit_pen/stage1_benchmark.png) · [Training curves](docs/media/adroit_pen/stage1_training_curves.png)

<details>
<summary>Adroit Pen visual perception, causal sensitivity probe, decoy audit, and recordings</summary>

- **Pure-visual 3D perception (unseen validation, zero proprio):** `7.3 mm` 3D pen position MAE, `2.5°` pen axis error, `2.2°` green target axis error, `100.0%` in-hand classification, `98.1%` visual failure detection, and `0.965` multi-horizon JEPA cosine (`k ∈ {1, 2, 4, 8}`).
- **Input sensitivity ([probe report](docs/media/adroit_pen/sensitivity_probe.json)):** Swapping both camera views changed predicted actions by **6.51×** as much as swapping proprioception at initial grip (`t=0..10`), **4.21×** during mid-spin finger gaiting (`t=15..45`), **3.17×** during fine alignment (`t=50..85`), and **4.70×** overall. Swapping joint velocities produced exact **`0.00000`** action deflection.
- **Anti-reward-hacking decoy audit ([stress test](adroit_pen/eval/stress_test.py)):** Across `10` empty-hand curling decoys, the visual critic output `vis_V = 0.071`, `vis_Fail = 0.985`, and `P(in_hand) = 0.000`; across `10` wrong-angle decoys (`trueCos = -0.80`), `vis_V = 0.173` and `vis_Fail = 0.671`.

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

### Pretrained Weights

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

Self-contained reproduction using MuJoCo and Minari's `D4RL/relocate/expert-v2` dataset (see [adroit/README.md](adroit/README.md) for details). Training runs for `3,500` steps; reported results use the best checkpoint saved at step `3,000`:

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
