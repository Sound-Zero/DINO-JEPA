# DINO-JEPA — 24-DoF Shadow Hand In-Hand Pen Spinning (`AdroitHandPen-v1`)

<p>
  <a href="../README.md">← Back to DINO-JEPA (English)</a> ·
  <a href="../README_ZH.md">简体中文主文档</a>
</p>

Validates **`DINO-JEPA`** (`45.91M` params, Pure-Transformer, zero BatchNorm) on the classic 24-DoF pure in-hand dexterous manipulation benchmark **`AdroitHandPen-v1`** (fixed wrist, five-finger gaiting to reorient a pen to arbitrary 3D target orientations in live MuJoCo 4.2 physics—strictly from dual-view RGB + static finger joint angles, with zero pen pose or velocity inputs).

![AdroitPen-DINO-JEPA Benchmark Summary](../docs/media/adroit_pen/stage1_benchmark.png)

## Key Architecture Adaptation
- **94° Orthogonal Stereo Close-Up Views (`192×192×3`)**: `pen_top` (overhead palm) + `pen_side` (oblique side) shared through `DINOv2-S/14` (`blocks 0–7` frozen, `8–11 + norm` fine-tuned) to eliminate 3D pen pitch/orientation ambiguity under finger occlusion.
- **103-Token Structured Latent Space (Zero BatchNorm)**: Lossless `2×2` Swin patch merging (`49` spatial tokens/view) + `2` `SpatialSoftmax2D` keypoint tokens/view = **`102` pure visual tokens** (`Z_vis`, slots `0..101`), plus `1` strictly isolated `static_prop (24D)` token (`qpos[0:24]` ONLY) at slot `102`. Joint velocity `qvel` never enters the encoder, policy, critics, or MPC (**`VelSens = 0.00000`**).
- **Pure-Visual 3D Pen Geometry & Anti-Drop Supervision (Train-Only)**: Attached strictly to `Z_vis` (zero proprio leakage): on held-out validation episodes (`56` unseen eps), achieves **`7.3 mm`** 3D pen position error, **`2.5°`** pen axis orientation error, **`2.2°`** target pen orientation error, **`100.0%`** in-hand accuracy, **`98.1%`** visual failure/decoy accuracy, and **`0.965`** multi-horizon JEPA cosine (`k ∈ {1, 2, 4, 8}`).
- **Fast Receding-Horizon Finger Gaiting (`chunk=12`, `stride=4`) + CUDA-Graph `PenJEPAMPC`**: Flow-Matching DiT with `1.5×` temporal loss weight on immediate steps `k=0..3` and anti-copycat proprio noise/dropout. End-to-end GPU latency: **`16–17 ms`** (`K=1` policy) / **`29–30 ms`** (`K=20` multi-horizon JEPA-MPC).
- **Anti-Reward-Hacking Decoy Inoculation**: Dataset (`0.96 GB`, `370` live MuJoCo 4.2 episodes) combines `300` verified live replays of `farama-minari/D4RL:pen/expert-v2`, `35` live dropped/misaligned failures, and `35` empty-hand & wrong-angle decoys.

## Verified Closed-Loop Results (`stage1_best.pt`, 4,000 Steps, ~49 Min on 1× 20 GB GPU)

| Suite (Unseen Seeds) | Episodes | DAPG-20 SR (`≥20`) | Strict-25 SR (`≥25`) | Any-Step SR | D4RL Score | Drop Rate | Aligned Steps | Replan Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `policy_only_clean` (`K=1`, `DR=0.0`) | 20 | 65.0% | 65.0% | 75.0% | 97.9 | 5.0% | 46.9 / 100 | 17.0 ms |
| `jepa_mpc_clean` (`K=20`, `DR=0.0`) | 20 | **70.0%** (`+5.0%`) | **70.0%** | 80.0% | **100.9** | 5.0% | 48.8 / 100 | 30.2 ms |
| `policy_only_dr` (`K=1`, `DR=1.0`) | 20 | 70.0% | 70.0% | 85.0% | 99.9 | **0.0%** | 48.2 / 100 | 16.3 ms |
| `jepa_mpc_dr` (`K=20`, `DR=1.0`) | 20 | 70.0% | 70.0% | **90.0%** | 95.6 | **0.0%** | 45.6 / 100 | 29.3 ms |
| **50-Seed Visual DR=1.0 (`Policy-Only`)** | **50** | **80.0% (40/50)** | **80.0%** | 88.0% | **106.9** | **0.0%** | **50.8 / 100** | — |
| **50-Seed Visual DR=1.0 (`JEPA-MPC`)** | **50** | **80.0% (40/50)** | **80.0%** | 86.0% | **107.5** | **0.0%** | **50.8 / 100** | — |
| **L3 5-Way Hard OOD (`DR=1.5`, `1.4×` mass, `0.60×` friction, `t=25` impulse, `0.06` noise)** | 30 | **50.0% (15/30)** | **50.0%** | 56.7% | **72.2** | **3.3%** | 32.5 / 100 | — |

### Causal Sensitivity Probe & Anti-Reward-Hacking Audit
- **Visual vs. Proprio Dominance (`sensitivity_probe.py`)**: **`6.51×`** at init grip (`t=0..10`), **`4.21×`** during mid-spin finger gaiting (`t=15..45`), **`3.17×`** during fine alignment (`t=50..85`), **`4.70×` overall**.
- **Velocity Isolation (`VelSens`)**: **`0.00000`** (`max_abs = 0.00e+00`, exact zero).
- **Decoy Audit (`stress_test.py`)**: Across `10` empty-hand curling decoys, `vis_V = 0.071`, `vis_Fail = 0.985`, `P(in_hand) = 0.000`; across `10` wrong-angle decoys, `vis_V = 0.173`, `vis_Fail = 0.671` (`OVERALL_AUDIT = PASS`).

### Visual Evidence & Training Diagnostics
- [Stage 1 training curves](../docs/media/adroit_pen/stage1_training_curves.png) · [Dual-view camera preview](../docs/media/adroit_pen/pen_cam_preview.png)
- [Clean rollout MP4](../docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [Clean storyboard](../docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS_strip.png)
- [Visual DR 1.0 rollout MP4](../docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [Visual DR 1.0 storyboard](../docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)
- Raw JSON reports: [Paired eval](../docs/media/adroit_pen/stage1_eval_report.json) · [Sensitivity probe](../docs/media/adroit_pen/sensitivity_probe.json) · [50-seed DR & L3 stress](../docs/media/adroit_pen/stress_test_report.json)

## Quick Start

```bash
# 1. Install dependencies
pip install -r adroit_pen/requirements_adroit_pen.txt

# 2. Verify 24-DoF model, isolation audits, and CUDA-Graph MPC latency
python adroit_pen/models/test_models.py

# 3. Build dual-view live-physics dataset (<1 GB, 300 expert + 35 fail + 35 decoy)
python adroit_pen/data/build_pen_dataset.py

# 4. Train Stage 1 AdroitPen-DINO-JEPA (~49 min on 1x 20 GB GPU)
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500

# 5. Run 10-second causal sensitivity probe
python adroit_pen/eval/sensitivity_probe.py

# 6. Run 4-suite paired closed-loop evaluation + 3-panel MP4 demo export
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos

# 7. Run decoy audit, 50-seed Visual DR=1.0 verification & L3 5-way hard OOD stress test
python adroit_pen/eval/stress_test.py
```
