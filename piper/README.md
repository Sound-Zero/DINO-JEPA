# DINO-JEPA — AgileX PiPER Conditional 180° Bracket Placement

<p>
  <a href="../README.md">← Back to DINO-JEPA (English)</a> ·
  <a href="../README_ZH.md">简体中文主文档</a> ·
  <a href="deploy/README_DEPLOY_ZH.md">Real-Robot Deploy Guide (ZH)</a>
</p>

**PiPER-DINO-JEPA v5** (`44.95 M` parameters) performs conditional 180° aerial bracket flipping and precision placement from dual-view RGB (`Overhead + Wrist`, `192×192`) and robot proprioception in **Isaac Sim 4.5 (PhysX 240 Hz)**, with a standalone, zero-Isaac-Sim offline deployment stack for physical AgileX PiPER arms.

![PiPER v5 network architecture](../docs/media/piper/dino_jepa_architecture.svg)

## Task & Model Summary

- **Task ([env/isaac_tabletop_env.py](env/isaac_tabletop_env.py)):** Grasp a `9.9 mm` side snap (`B4-R`), visually classify whether the coated `+Z` face starts up (`+Z` direct transfer) or down (`−Z` 180° aerial flip), and settle within `14 cm` horizontally of the target with tilt `≤ ~20°`.
- **Architecture ([models/jepa_lewam.py](models/jepa_lewam.py)):** Shared `DINOv2-S/14` (blocks `0–7` frozen, `8–11` fine-tuned) → `2×2` patch merging (`49` tokens/view) + differentiable `SpatialSoftmax2D` keypoints (`1` token/view) → 6-layer block-causal JEPA predictor (`h = 1, 16`) + 6-layer flow-matching policy (`16`-step chunks, replan every `8` steps).
- **Latent JEPA-MPC ([models/mpc_controller.py](models/mpc_controller.py)):** Evaluates `K=20` candidate action chunks over two consecutive 16-step transitions using pure-visual value, failure risk, and coated-face orientation heads.

## Verified Closed-Loop Results (20-Seed Matched Suites)

| Condition | Controller | Success | Flip (`−Z`) | Direct (`+Z`) | Lift | Zero Table Hits | Placement Error | Replan *(shared GPU)* |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Nominal (`DR 0.0`) | MPC (`K=20`) | 15/20 (75%) | 6/10 | 9/10 | 85% | 90% | 4.45 cm | 198.5 ms |
| Full DR (`1.0`) | Policy (`K=1`) | 10/20 (50%) | 3/10 | 7/10 | 75% | 65% | 4.58 cm | 120.1 ms |
| Full DR (`1.0`) | MPC (`K=20`) | **16/20 (80%)** | **7/10** | **9/10** | **90%** | **85%** | **3.88 cm** | 196.6 ms |
| Stronger DR (`1.5`) | MPC (`K=20`) | 12/20 (60%) | 5/10 | 7/10 | 80% | 70% | 4.03 cm | 196.7 ms |

- **Standalone RTX 4090 timing:** `105.6 ms` (MPC `K=20`) / `56.5 ms` (Policy `K=1`) per `800 ms` execution stride, `12.9 ms` per 10 Hz intermediate observation.
- **Archived artifacts:** [Per-episode JSON](../docs/media/piper/robustness_report_v5.json) · [Benchmark chart](../docs/media/piper/robustness_benchmark_v5.png) · [Training curves](../docs/media/piper/stage1_v5_training_curves.png) · [Flip storyboard](../docs/media/piper/verify_full_dr_mpc_flip.png) · [Full-DR Flip MP4](../docs/media/piper/full_dr_mpc_flip_ep2_PASS.mp4)

## Simulation Quick Start (Isaac Sim 4.5)

Default external CAD paths in [configs/config.py](configs/config.py) are relative to the parent workspace (`SIM_WORKSPACE = REPO_ROOT.parent`):

| External Asset | Expected Path (relative to repo root) |
|:---|:---|
| Bracket geometry & metadata | `../fuyao_isaacsim/assets/parts/bracket.npz`, `bracket.json` |
| Robot visual meshes | `../fuyao_isaacsim/assets/piper/visual.npz` |
| Robot URDF & STL meshes | `../piper_description/urdf/piper_description.urdf`, `../piper_description/meshes/` |

```bash
# 1. Build simulation assets and evaluate released v1.0.0 weights
python -m pip install opencv-python pybullet trimesh
python piper/assets/build_assets.py
python piper/eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4

# 2. Full training pipeline (Stage 1 offline + Stage 2 online RL / HG-DAgger + optional flip polish)
python piper/data/collect_isaac_dataset.py --episodes 320 --out-dir piper/outputs/dataset/isaac_rtx
python piper/train/train_jepa.py --data-dir piper/outputs/dataset/isaac_rtx --steps 4000 --batch-size 24 --out-dir piper/outputs/checkpoints_v5
python piper/train/train_online_rl.py --ckpt piper/outputs/checkpoints_v5/stage1_best.pt --rounds 5
python piper/train/train_flip_polish.py
python piper/eval/interactive_demo.py --ckpt piper/outputs/checkpoints_v5/stage2_best.pt --dr 1.0
```

## Real-Robot Deployment (Zero Isaac Sim Dependency)

Hardware inference runs strictly offline using the bundled [URDF](assets/piper_description.urdf), [NumPy FK](models/piper_fk.py), and released `weights/piper_jepa_v5_stage2_best.pt`. See [deploy/README_DEPLOY_ZH.md](deploy/README_DEPLOY_ZH.md) for wiring, camera mounting, and calibration:

```bash
python -m pip install -r piper/deploy/requirements_deploy.txt
python piper/deploy/check_camera_alignment.py --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python piper/deploy/run_real_piper.py --dry-run --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python piper/deploy/web_control_server.py --port 8765 --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```
