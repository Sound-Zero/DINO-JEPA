# DINO-JEPA — 30-DoF Shadow Hand Extension (Adroit)

<p>
  <a href="../README.md">← Back to DINO-JEPA (English)</a> ·
  <a href="../README_ZH.md">简体中文主文档</a>
</p>

Validates the exact **`DINO-JEPA`** Pure-Transformer World-Action Architecture (`45.17M` params) on the canonical 30-DoF multi-fingered dexterous Pick-and-Place benchmark **`AdroitHandRelocate-v1`** (6-DoF wrist + 24-DoF Shadow Hand in live MuJoCo 4.2 physics).

## Key Architecture Transfer (Zero Architectural Hackery)
- **Dual-View Stereo DINOv2-S/14 (`22.06M`)**: `84°` orthogonal oblique global + close-up side views (`192×192×3`), blocks `0–7` frozen, `8–11 + norm` fine-tuned.
- **Full-Rank Zero-BN Spatial Bottleneck (`3.06M`)**: Lossless `2×2` Swin patch merging (`7×7 = 49` tok/view) + differentiable `14×14` `SpatialSoftmax2D` keypoint tokens (`Slots 98–99`) + pure `LayerNorm`.
- **Strict Anti-Cheat 63D Proprio Split**:
  - `prop_static (33D)` = `qpos[:30] + palm_pos[3]` → `Slot 100` (ZERO ball/target coordinates, ZERO velocity!).
  - `prop_vel (30D)` = `qvel[:30]` → `Slot 101` (**strictly blocked from `FlowMatchingPolicyDiT`**, `VelSens = 0.00000`!).
- **Pure-Visual Grounded Critics (`Z[:, :100]`)**: `vis_value`, `vis_fail`, `P(grasped)` (ball-in-hand classifier), plus train-only pure-visual 3D ball/target grounding (`12.4 mm` world / `10.1 mm` relative error on unseen validation episodes).
- **Anti-Reward-Hacking Inoculation**: Dataset includes live-physics failed grasps, genuine mid-air drops, and 25 **empty-hand-to-green-target decoys**. Live audit confirms `vis_V = 0.111`, `vis_Fail = 1.000`, `P(grasped) = 0.000` when an empty hand enters the green target!

## Verified Closed-Loop Results (Stage 1 Offline Only, 3,000 Steps, ~33 Min on 1× 20GB GPU)

| Suite (Unseen Seeds) | Episodes | Closed-Loop SR | Reach / Lift | Final Ball→Target | Drop Rate | Replan Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `policy_only_clean` (`K=1`, `DR=0.0`) | 20 | **95.0%** | 100% / 100% | **4.8 cm** | 5.0% | 127.7 ms |
| `jepa_mpc_clean` (`K=20`, `DR=0.0`) | 20 | **95.0%** | 100% / 100% | **4.8 cm** | 5.0% | 197.3 ms |
| `policy_only_dr` (`K=1`, `DR=1.0`) | 20 | **100.0%** | 100% / 100% | **4.6 cm** | **0.0%** | 128.3 ms |
| `jepa_mpc_dr` (`K=20`, `DR=1.0`) | 20 | **100.0%** | 100% / 100% | **4.5 cm** | **0.0%** | 193.0 ms |
| **50-Seed Visual DR=1.0 Verification (`JEPA-MPC`)** | **50** | **98.0% (49/50)** | — / 98.0% | **5.27 cm** | **0.0%** | — |
| **L3 Hard 5-Way OOD Stress (`DR=1.5`, `1.5×` mass, `0.55×` friction, `4.5cm` mid-push, `0.08` noise)** | 30 | **43.3%** | — / 66.7% | 36.61 cm | 23.3% | Ovr 24.2% |

### 10-Second Causal-Confusion Sensitivity Probe (`stage1_best.pt`)
- **Initial Reach (`t=0..5`)**: `VisSens = 0.764` vs `PropSens = 0.141` (**`5.43×` Visual Dominance**)
- **Pre-Grasp / Contact (`t=15..40`)**: `VisSens = 1.176` (`Top=0.571`, `Wrist=0.763`) vs `PropSens = 0.417` (**`2.82×` Visual Dominance**)
- **Velocity Leakage (`VelSens`)**: **`0.00000`** (`max_abs = 0.00e+00`, exact mathematical isolation)

## Quick Start

```bash
# 1. Install Adroit / MuJoCo dependencies
pip install -r adroit/requirements_adroit.txt

# 2. Verify 30-DoF model, gradient isolation, and CUDA latency
python adroit/models/test_models.py

# 3. Build dual-view live-physics dataset (180 expert + 25 fail/drop + 25 empty-hand decoys from Minari D4RL/relocate/expert-v2)
python adroit/data/build_adroit_dataset.py

# 4. Train Stage 1 DINO-JEPA (Adroit 30-DoF, ~33 min on RTX 4090 / 20GB GPU)
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4

# 5. Run 10-second causal-confusion sensitivity probe
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt

# 6. Run 4-suite paired closed-loop evaluation + 3-panel MP4 demo export
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2

# 7. Run 50-seed verification, empty-hand Critic audit & L3 hard OOD stress test
python adroit/eval/stress_test.py

# 8. (Optional) Stage 2 closed-loop Online RL + Failure-Contrastive finetuning
python adroit/train/train_stage2_rl.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --rounds 3
```
