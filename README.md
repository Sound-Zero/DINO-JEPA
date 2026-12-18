# PiPER-DINO-JEPA

**A 45M-Parameter Pure-Transformer JEPA World-Action Model for 6-DOF Robotic Grasping & Conditional 180° Flipping (Isaac Sim 4.5 RTX PBR + Real AgileX PiPER)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![Isaac Sim 4.5](https://img.shields.io/badge/Isaac%20Sim-4.5%20RTX-76b900.svg)](https://developer.nvidia.com/isaac-sim)

**PiPER-DINO-JEPA** is an end-to-end **Joint-Embedding Predictive Architecture (JEPA)** embodied control framework trained in **NVIDIA Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS** (real frictional grasping, zero constraint cheating) and deployed on a physical **AgileX PiPER 6-DOF arm + Dual Intel RealSense D435** setup.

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
├── assets/
│   ├── build_assets.py              # Workpiece URDF/collision-box & tabletop texture builder
│   └── piper_description.urdf       # AgileX PiPER kinematics URDF
└── docs/media/                      # Verified benchmark plots, storyboards & RTX MP4 demos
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
