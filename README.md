# PiPER-DINO-JEPA

**A ~45M-Parameter Pure-Transformer JEPA World-Action Model for 6-DOF Robotic Grasping & Conditional 180° Flipping (Isaac Sim 4.5 RTX PBR + Real AgileX PiPER) — Extended to 30-DoF Dexterous Shadow Hand Manipulation (`AdroitHandRelocate-v1`, 98.0% on 50 Unseen Visual-DR Seeds)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Isaac Sim 4.5](https://img.shields.io/badge/Isaac%20Sim-4.5%20RTX-76b900.svg)](https://developer.nvidia.com/isaac-sim)
[![MuJoCo 4.2](https://img.shields.io/badge/MuJoCo-Adroit%2030--DoF-0077b6.svg)](adroit/README.md)

**PiPER-DINO-JEPA** is an end-to-end **Joint-Embedding Predictive Architecture (JEPA)** embodied control framework trained in **NVIDIA Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS** (real frictional grasping, zero constraint cheating), deployed on a physical **AgileX PiPER 6-DOF arm + Dual Intel RealSense D435** setup, and validated on **30-DoF multi-fingered dexterous manipulation** (`AdroitHandRelocate-v1` Shadow Hand in MuJoCo).

## Architecture Overview (`PiPER-DINO-JEPA v5`, 44.95M)

![PiPER-DINO-JEPA v5 Architecture](docs/media/piper_dino_jepa_v5_architecture.svg)

Given dual-view RGB images (Overhead + Wrist) and 22D robot proprioception, the model autonomously determines whether an asymmetric industrial bracket starts coated-side-UP (`+Z`) or uncoated-side-UP (`-Z`), grasps a `9.9 mm` side snap (`B4-R`) without touching the coated surface, executes a singularity-free **mid-air 180° flip** when needed, and places the part coated-side-UP in the target zone.

---

## Key Highlights / 核心特性

- **44.95M Pure-Transformer Architecture (`PiPER-DINO-JEPA v5`)**:
  - **Visual Backbone**: Pretrained `DINOv2-S/14` (`22.06M`, blocks 0–7 frozen for Sim2Real invariance, blocks 8–11 fine-tuned end-to-end).
  - **Lossless Spatial Bottleneck + `14×14` Spatial-Softmax**: `2×2` Swin patch-merging (`7×7 = 49` tokens/view) + differentiable `14×14` 2D Spatial-Softmax keypoint tokens + pure `LayerNorm` (zero `BatchNorm1d` drift during online RL).
  - **Anti-Collapse Multi-Horizon JEPA World Model (`7.65M`)**: 6-layer AdaLN-Zero block-causal Transformer predicting both 1-step fine dynamics and 16-step (`1.6 s`) macro jumps against a strict **EMA Stop-Grad target encoder** regularized with **Epps-Pulley SIGReg + SADL + VICReg variance floor**.
  - **Anti-Copycat Flow-Matching DiT Policy (`10.40M`)**: Splits static pose and velocity tokens and hides proprioceptive history/velocity from the policy head with stochastic proprio regularization, eliminating causal confusion (`PropSens` shortcut) and achieving **`9.1 mm`** wrist-camera visual servoing error.
  - **Dual-Branch Visual-Grounded Critics & Safety-Gated Latent MPC**: Visual-only Critics (`vis_value`, `vis_fail`, `coated_up`) prevent empty-gripper MPC exploitation; safety-gated latent rollout search (`K=20`, `stride=8`) boosts full-DR closed-loop success by **+30.0%** over zero-search policy execution (`50% → 80%`) at **~105 ms / 0.8 s chunk** on RTX 4090.
- **Two-Stage Sim2Real Training Pipeline**:
  - **Stage 1**: Offline multi-source RTX domain-randomized training (expert + recovery + contrastive failures).
  - **Stage 2**: Online closed-loop RL + zero-bad-prefix interactive **HG-DAgger** + frozen-backbone **post-grasp 180° flip polish** inside Isaac Sim 4.5 RTX.
- **Real-Robot Ready (`deploy/`)**:
  - Zero-simulation-dependency inference engine (`PiperJEPAInference`), pure-NumPy URDF FK (`PiperFK`), camera alignment checker, and a zero-dependency **Web Control Console** (`web_control_server.py`) with live dual-D435 MJPEG HUD and one-click Start / Home / E-Stop / CAN Reconnect.

---

## Visual Demonstrations (Isaac Sim 4.5 RTX PBR + 240 Hz PhysX)

### Full Domain Randomization (`DR = 1.0`) — `-Z` UP Conditional 180° Flip
![Full DR 180-deg Flip](docs/media/verify_full_dr_mpc_flip.png)

### Full Domain Randomization (`DR = 1.0`) — `+Z` Coated-Side UP Direct Transfer
![Full DR Direct Transfer](docs/media/verify_full_dr_mpc_direct.png)

> Full 3-panel RTX MP4 videos (`3D Overview | Overhead RTX | Wrist RTX + Live JEPA HUD`) are included in [`docs/media/`](docs/media/):
> - [`full_dr_mpc_flip_ep2_PASS.mp4`](docs/media/full_dr_mpc_flip_ep2_PASS.mp4)
> - [`full_dr_mpc_direct_ep1_PASS.mp4`](docs/media/full_dr_mpc_direct_ep1_PASS.mp4)
> - [`extreme_ood_dr15_mpc_flip_ep2_PASS.mp4`](docs/media/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)
> - [`nominal_mpc_flip_ep0_PASS.mp4`](docs/media/nominal_mpc_flip_ep0_PASS.mp4)

---

## 4-Suite Closed-Loop Robustness Benchmark (80 Unseen Episodes)

Evaluated on `PiPER-DINO-JEPA v5` (`stage2_best.pt`, `44.95M` params) in **Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS** (`20` unseen seeds per suite, balanced `10` `-Z` UP + `10` `+Z` UP):

| Benchmark Suite | DR Strength | Overall SR | `-Z` UP (180° Flip) | `+Z` UP (Direct) | Lift Rate | Init Face Acc | Zero-Table-Hit | Mean Place Dist | Mean Tilt | Replan Latency (`0.8s` chunk) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nominal_mpc`** | `0.0` | **75.0%** | 60.0% | **90.0%** | 85.0% | **100.0%** | **90.0%** | 4.45 cm | 5.99° | 198.5 ms |
| **`full_dr_mpc`** | `1.0` | **80.0%** | **70.0%** | **90.0%** | **90.0%** | **100.0%** | **85.0%** | **3.88 cm** | 6.94° | **196.6 ms** |
| **`extreme_ood_dr15_mpc`** | `1.5` | **60.0%** | 50.0% | 70.0% | 80.0% | **100.0%** | 70.0% | 4.03 cm | 7.29° | 196.7 ms |
| **`full_dr_policy_only`** (Ablation `K=1`) | `1.0` | 50.0% | 30.0% | 70.0% | 75.0% | 100.0% | 65.0% | 4.58 cm | 6.77° | 120.1 ms |

*Standalone deployment latency (without Isaac Sim sharing GPU) is **105.6 ms** (JEPA-MPC `K=20`) and **56.5 ms** (Policy-Only `K=1`) on RTX 4090, with **12.9 ms** per 10 Hz intermediate observation tick.*

![Robustness Benchmark](docs/media/robustness_benchmark_v5.png)

![Stage 1 Training Curves](docs/media/stage1_v5_training_curves.png)

---

## 30-DoF Dexterous Hand Validation (`AdroitHandRelocate-v1` Shadow Hand)

To test whether the exact same `DINO-JEPA v5` architectural principles scale from a `7-DoF` parallel-jaw manipulator to a high-DOF **30-DoF multi-fingered Shadow Hand** (`6-DoF` wrist + `24-DoF` articulated fingers), we ported the full stack into [`adroit/`](adroit/README.md) with zero architectural hacks (`45.17M` params, `63D` anti-cheat proprio split into `33D` static pose + `30D` velocity, `84°` stereo MuJoCo cameras, and live-physics empty-hand decoy inoculation).

Trained **offline in Stage 1 only** (`3,000` steps / ~33 min on a single 20 GB GPU from `180` real-physics expert + `50` failure/decoy trajectories):

| Adroit 30-DoF Benchmark Suite (Unseen Seeds) | Episodes | Closed-Loop SR | Reach / Lift | Mean Final Dist | Drop Rate | Replan Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`policy_only_clean`** (`K=1`, `DR=0.0`) | 20 | **95.0%** | 100% / 100% | **4.8 cm** | 5.0% | 127.7 ms |
| **`jepa_mpc_clean`** (`K=20`, `DR=0.0`) | 20 | **95.0%** | 100% / 100% | **4.8 cm** | 5.0% | 197.3 ms |
| **`policy_only_dr`** (`K=1`, `Visual DR=1.0`) | 20 | **100.0%** | 100% / 100% | **4.6 cm** | **0.0%** | 128.3 ms |
| **`jepa_mpc_dr`** (`K=20`, `Visual DR=1.0`) | 20 | **100.0%** | 100% / 100% | **4.5 cm** | **0.0%** | 193.0 ms |
| **50-Seed Visual DR=1.0 Verification (`JEPA-MPC`)** | **50** | **98.0% (49/50)** | — / 98.0% | **5.27 cm** | **0.0%** | — |
| **L3 5-Way Hard OOD Stress** (`DR=1.5`, `1.5×` mass, `0.55×` friction, `4.5 cm` mid-push, `0.08` noise) | 30 | **43.3%** | — / 66.7% | 36.61 cm | 23.3% | Ovr 24.2% |

- **10-Second Causal-Confusion Probe**: Visual sensitivity dominates proprioception by **`5.43×`** at initial reach (`t=0..5`) and **`2.82×`** during pre-grasp finger servoing (`t=15..40`), with exact **`VelSens = 0.00000`** (`max_abs = 0.00e+00`) and **`10.1 mm`** pure-visual relative 3D localization (`99.2%` ball-in-hand accuracy).
- **Empty-Hand Anti-Reward-Hacking Audit**: Forcing an empty hand directly into the green target sphere (`10/10` decoys) yields **`vis_V = 0.111`**, **`vis_Fail = 1.000`**, and **`P(grasped) = 0.000`** (vs `V = 0.99` when holding the ball).

![Adroit 30-DoF Benchmark](docs/media/adroit/stage1_benchmark.png)

![Adroit 30-DoF Visual-DR Rollout](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.png)

> Full 3-panel MuJoCo MP4 demos (`3D Overview | Global View | Side Close-Up + Live 30-DoF JEPA HUD`) and full JSON reports are in [`docs/media/adroit/`](docs/media/adroit/):
> - [`jepa_mpc_clean_ep0_s50000_PASS.mp4`](docs/media/adroit/jepa_mpc_clean_ep0_s50000_PASS.mp4)
> - [`jepa_mpc_dr_ep1_s50017_PASS.mp4`](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4)

---

## Repository Structure

```text
DINO-JEPA/
├── configs/config.py                # Simulation, Domain Randomization & training hyperparameters
├── models/
│   ├── jepa_lewam.py                # PiPER-DINO-JEPA v5 (44.95M pure-Transformer architecture)
│   ├── transformer_blocks.py        # 1D-RoPE, QK-Norm, AdaLN-Zero, Cross-Attn DiT blocks
│   ├── losses.py                    # EMA JEPA + SIGReg + SADL + VICReg + Flow-Matching + Spatial Grounding
│   ├── mpc_controller.py            # Safety-gated Latent JEPA-MPC controller (K=20, stride=8)
│   └── piper_fk.py                  # Pure-NumPy URDF forward kinematics (zero simulator deps)
├── env/
│   ├── isaac_tabletop_env.py        # Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS environment
│   ├── isaac_expert.py              # 20/20 verified privileged expert + HG-DAgger handoff collectors
│   └── piper_ik_numpy.py            # Closed-form spherical-wrist 6-DOF IK + LM polish
├── data/
│   ├── collect_isaac_dataset.py     # Multi-source full-DR RTX dataset collector
│   └── dataset.py                   # Zero-copy memmap dataset + GPU visual augmentor
├── train/
│   ├── train_jepa.py                # Stage 1 offline JEPA + Flow-Matching training
│   ├── train_online_rl.py           # Stage 2 online closed-loop RL + interactive HG-DAgger
│   └── train_flip_polish.py         # Stage 2b frozen-backbone post-grasp 180° flip polish
├── eval/
│   ├── evaluate.py                  # 4-suite RTX robustness benchmark & 3-panel MP4 exporter
│   ├── interactive_demo.py          # Live Tkinter offscreen RTX viewer
│   ├── plot_curves.py               # Diagnostic curves & benchmark plots
│   └── diagnose_rollout.py          # Fast closed-loop storyboard debugger
├── deploy/                          # Standalone real AgileX PiPER + Dual D435 inference suite
│   ├── inference.py                 # PiperJEPAInference 10 Hz API (safety clamp + FK + preprocessing)
│   ├── web_control_server.py        # All-in-one browser control console (MJPEG HUD + buttons)
│   ├── check_camera_alignment.py    # Live real-camera alignment & perception verifier
│   ├── run_real_piper.py            # CLI real-robot runner (--dry-run & live modes)
│   ├── verify_package.py            # Offline GPU verification & latency benchmark
│   └── README_DEPLOY_ZH.md          # Detailed Chinese real-robot deployment guide
├── adroit/                          # 30-DoF Shadow Hand (AdroitHandRelocate-v1) extension
│   ├── configs/config.py            # 30-DoF Model / Env / MPC / Train configuration
│   ├── env/adroit_dualview_env.py   # Headless dual-view stereo MuJoCo wrapper + Visual DR
│   ├── data/                        # Minari D4RL replay collector + zero-copy memmap dataset
│   ├── models/                      # 45.17M 30-DoF AdroitDINOJEPA, losses, MPC & CUDA unit tests
│   ├── train/                       # Stage 1 offline JEPA + Stage 2 online RL finetuning
│   ├── eval/                        # 10s sensitivity probe, 4-suite evaluator & L3 OOD stress test
│   ├── requirements_adroit.txt      # MuJoCo / gymnasium-robotics / minari requirements
│   └── README.md                    # Standalone Adroit 30-DoF reproduction guide
├── assets/
│   ├── build_assets.py              # Workpiece URDF/collision-box & tabletop texture builder
│   └── piper_description.urdf       # AgileX PiPER kinematics URDF
└── docs/media/                      # Architecture SVG, benchmark plots, storyboards & MP4 demos
    ├── piper_dino_jepa_v5_architecture.svg
    └── adroit/                      # 30-DoF Shadow Hand curves, storyboards, JSONs & MP4s
```

---

## Pretrained Weights

Download the slimmed fp32 EMA inference checkpoint (`piper_jepa_v5_stage2_best.pt`, `180 MB`) from **[GitHub Releases (`v1.0.0`)](https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0)** and place it at:
```text
weights/piper_jepa_v5_stage2_best.pt
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(For training & simulation evaluation, install [NVIDIA Isaac Sim 4.5](https://developer.nvidia.com/isaac-sim) + Isaac Lab. Real-robot inference under `deploy/` requires **zero** simulator packages.)*

### 2. Real-Robot Deployment (AgileX PiPER + Dual RealSense D435)
See detailed Chinese hardware setup & calibration instructions in [`deploy/README_DEPLOY_ZH.md`](deploy/README_DEPLOY_ZH.md).

```bash
# Install real-robot SDKs (on robot workstation)
pip install -r deploy/requirements_deploy.txt

# Launch the all-in-one Web Control Console (works over SSH / headless terminals!)
python deploy/web_control_server.py \
    --port 8765 \
    --can can0 \
    --top-serial <OVERHEAD_D435_SERIAL> \
    --wrist-serial <WRIST_D435_SERIAL>
# Then open http://<ROBOT_HOST_IP>:8765/ in your browser
```

### 3. Simulation Training & Evaluation (Isaac Sim 4.5 RTX)
```bash
# Stage 1: Collect full-DR RTX dataset & train PiPER-DINO-JEPA v5
python data/collect_isaac_dataset.py --episodes 320
python train/train_jepa.py --steps 4000 --batch-size 24 --out-dir outputs/checkpoints_v5

# Stage 2: Online Closed-Loop RL + Interactive HG-DAgger + Flip Polish
python train/train_online_rl.py --ckpt outputs/checkpoints_v5/stage1_best.pt --rounds 5
python train/train_flip_polish.py

# Evaluate all 4 robustness suites & export 3-panel RTX MP4 videos
python eval/evaluate.py --ckpt outputs/checkpoints_v5/stage2_best.pt --episodes 20 --record 4

# Watch live offscreen RTX rollouts in Tkinter window
python eval/interactive_demo.py --ckpt outputs/checkpoints_v5/stage2_best.pt --dr 1.0
```

---

## License

This project is released under the [MIT License](LICENSE).
