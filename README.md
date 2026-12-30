<p align="center">
  <img src="docs/figures/wordmark.svg" alt="DINO-JEPA: Joint-Embedding Prediction and Control for Robotic Manipulation" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-182739?style=flat-square" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-365e80?style=flat-square" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-9c1927?style=flat-square" alt="PyTorch 2.1+"></a>
  <a href="https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Weights-v1.0.0-182739?style=flat-square" alt="Release v1.0.0"></a>
  <a href="dexjoco/README.md"><img src="https://img.shields.io/badge/DexJoCo%20v1.1-41.4%25%20(%232%20Overall)-9c1927?style=flat-square" alt="DexJoCo v1.1"></a>
  <a href="piper/README.md"><img src="https://img.shields.io/badge/PiPER-80%25%20Full--DR%20(%2B30%20pp%20MPC)-365e80?style=flat-square" alt="PiPER"></a>
  <a href="adroit/README.md"><img src="https://img.shields.io/badge/Adroit%20Relocate-98%25%20(50--seed)-365e80?style=flat-square" alt="Adroit Relocate"></a>
  <a href="adroit_pen/README.md"><img src="https://img.shields.io/badge/Adroit%20Pen-80%25%20(0%25%20Drop)-365e80?style=flat-square" alt="Adroit Pen"></a>
</p>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#repository-layout">Repository Layout</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#reproducing-benchmarks">Usage</a> ·
  <a href="piper/deploy/README_DEPLOY_ZH.md">Real-Robot Deploy (ZH)</a>
</p>

---

## Highlights

**DINO-JEPA** is a compact pure-Transformer world–action architecture (`~45 M` parameters on PiPER and Adroit; `73.8–75.7 M` on DexJoCo v1.1 `v6.2`; `94.0 M` on `v6.3` with a 4-layer 1-NFE Rolling Ego Planner) for closed-loop robotic manipulation from multi-view RGB observations and non-privileged static proprioception.

- **Perceive asymmetrically, isolate velocities:** Shared `DINOv2-S/14` backbone (blocks `0–7` frozen, `8–11` fine-tuned/LoRA) paired with high-resolution wrist pathways (`WristFineStem 28×28`, 3-scale causal quadrant EMA), 3-scale slow-decay causal `ego` memory (`v6.3`), and exact zero velocity leakage (`VelSens == 0.000000` across all 11 DexJoCo tasks, all `v6.3` probes, and Adroit).
- **Predict & plan in latent space:** Multi-horizon action-conditioned JEPA world model trained with EMA targets and SIGReg/VICReg regularization, empty-hand-proof pure-visual critics (`V_vis`, failure risk, OOD distance), plus a `16.9 M` 4-layer **1-NFE Rolling Ego Planner** (`v6.3`, `3.05 ms/call`) predicting future frozen `DINOv2 blk11` `4×4` scene trajectories up to `+3.84 s`.
- **Decode fast, rescue when needed:** Plan-conditioned Flow-Matching DiT policy (`MMDiT-Lite` with decoupled proprioception AdaLN, True Visual-CFG, and zero-lag `M=4` trimmed-$SE(3)$ consensus) paired with safety-gated latent JEPA-MPC.

| Benchmark Suite | Simulator & DoF | Direct Policy | Latent JEPA-MPC | Headline Result | Module |
|:---|:---|---:|---:|:---|:---|
| **DexJoCo v1.1** (`rand_full`, 11/11 · 3×50) | MuJoCo 3.4 · 23–46 DoF | **41.4%** *(v6.2)* | **39.8%** *(v6.2)* | **#2 overall** (beats 3B $\pi_{0.5}$ `34.1%` & GR00T `30.5%`); **`v6.3` bimanual canary (`+4.0 pp` Policy avg)**: **#1** `Unlock iPad /B` **`52.0%`**, `Microwave /B` **`39.3%` Pol / `47.3%` Step-1 MPC**, `Hanoi /B` **`5.3%` (`2.65×`)** | [`dexjoco/`](dexjoco/README.md) |
| **AgileX PiPER** (Full DR 1.0 · 20-seed) | Isaac Sim 4.5 · 7 DoF | 50.0% (10/20) | **80.0% (16/20)** | **`+30 pp` paired MPC gain** (`+4` aerial 180° flips, `+2` direct transfers); offline real-robot deploy | [`piper/`](piper/README.md) |
| **Adroit Relocate** (Visual DR 1.0 · 50-seed) | MuJoCo 4.2 · 30 DoF | 100% *(20-seed)* | **98.0% (49/50)** | `5.27 cm` mean final distance, `0%` drop rate; `5.43×` visual-to-proprio dominance during reach | [`adroit/`](adroit/README.md) |
| **Adroit Pen** (Visual DR 1.0 · 50-seed) | MuJoCo 4.2 · 24 DoF | **80.0% (40/50)** | **80.0% (40/50)** | `107.5` D4RL score, **`0/50` drops**, `16.2 / 29.8 ms` replan; `4.70×` visual dominance | [`adroit_pen/`](adroit_pen/README.md) |

![Representative closed-loop manipulation rollouts across DexJoCo v1.1, Adroit Pen, Adroit Relocate, and AgileX PiPER.](docs/figures/benchmark_rollouts.png)

**Figure 1. Representative closed-loop rollouts across all four benchmarks.** Every task runs strictly from multi-view RGB images and non-privileged robot proprioception (no object poses or target coordinates). Watch full PASS recordings:
[Unlock iPad /B (#1)](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) ·
[Pinch Tongs (#1)](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) ·
[Water Plant](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4) ·
[Microwave /B MPC](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4) ·
[Adroit Pen](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) ·
[Adroit Relocate](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) ·
[PiPER 180° Flip](docs/media/piper/full_dr_mpc_flip_ep2_PASS.mp4)

---

## Architecture

![DINO-JEPA architecture overview, DexJoCo 11-task causal sensitivity audit, and closed-loop replan latency profile.](docs/figures/architecture_overview.png)

**Figure 2. DINO-JEPA architecture, causal isolation audit, and measured replan latency.** **(a)** Asymmetric multi-view `DINOv2-S/14` feeds a multi-horizon latent JEPA world model (`v_θ`, crimson) and a decoupled flow-matching DiT policy (`v_φ`, steel blue) coupled via pure-visual critics and safety-gated JEPA-MPC. **(b)** Causal perturbation probe across all 11 DexJoCo tasks verifies exact zero velocity leakage (`VelSens == 0.000000`) while exposing the global-view (`EgoSens`) bottleneck on long-horizon bimanual tasks. **(c)** Measured closed-loop replanning latency on RTX 4090 / single-GPU evaluation. *(See also the archived [PiPER v5 vector schematic](docs/media/piper/dino_jepa_architecture.svg).)*

### Core Design Pillars

1. **Asymmetric Multi-View Perception & Exact Velocity Isolation**
   Shared `DINOv2-S/14` keeps blocks `0–7` frozen to preserve domain-general visual geometry while adapting blocks `8–11` (full fine-tune on PiPER/Adroit; LoRA `r=16, α=32` on DexJoCo `v6.2`). Patch merging and differentiable `SpatialSoftmax2D` keypoints preserve fine contact geometry without BatchNorm. On DexJoCo `v6.2`, wrist cameras additionally fuse `blk3 + blk7 + blk11`, a zero-BN `28×28` `WristFineStem`, a current-frame `16×16` fine wrist KV stream, and an exact 3-scale causal quadrant EMA (`0.35 s / 1.4 s / 4.6 s`). Policy inputs never access joint velocities (`VelSens == 0.000000`).
2. **Multi-Horizon Latent World Model & Empty-Hand-Proof Critics**
   A 6-layer block-causal JEPA predictor rolls out action-conditioned future visual latents (`h = 2, 8, 16, 32` at `50 Hz` on DexJoCo; `h = 1, 2, 4, 8` on Pen; `h = 1, 16` on PiPER/Relocate) against an EMA target encoder regularized by SIGReg/VICReg. To prevent empty-hand reward hacking, pure-visual critics (`V_vis = softmin_8(V_wrist, V_joint)`, failure risk, and `Z_hat_pos` OOD energy) are explicitly trained with hard counterfactual and empty-hand decoy negatives.
3. **Decoupled Flow-Matching Policy & Safety-Gated JEPA-MPC**
   The flow-matching DiT proposes continuous action chunks conditioned via norm-balanced decoupled proprioception AdaLN (zero proprio tokens in KV) and top-3 `MMDiT-Lite` `[wrist_t, action]` self-attention, with mutually exclusive visual dropout enabling True Visual-CFG. At inference, zero-lag `M=4` trimmed-$SE(3)$ consensus stabilizes the policy anchor, while CUDA-Graph JEPA-MPC overrides only when candidate rollouts pass both value-gain and failure/OOD safety gates.

### Cross-Benchmark Configuration Matrix

| Configuration | [`piper/`](piper/README.md) | [`adroit/`](adroit/README.md) | [`adroit_pen/`](adroit_pen/README.md) | [`dexjoco/`](dexjoco/README.md) (`v6.2`) |
|:---|:---|:---|:---|:---|
| **Simulator** | Isaac Sim 4.5 (PhysX 240 Hz) | MuJoCo 4.2 | MuJoCo 4.2 | MuJoCo 3.4.0 (unmodified official) |
| **Cameras** | Overhead + Wrist (`V=2`) | Global + Side (`V=2`) | Palm + Oblique Side (`V=2`) | Single `ego+wrist` (`V=2`); Biman `ego+wrist_L/R` (`V=3`) |
| **Proprioception** | `16D` pose, `6D` vel *(pred only)* | `33D` pose, `30D` vel *(pred only)* | `24D` joint angles *(zero vel)* | Static `agent_pos` only (`25D` / `50D`, zero vel) |
| **Visual Context** | 3 frames | 3 frames | 3 frames | 4 frames `(-64,-24,-6,0)` + 3-scale wrist EMA |
| **JEPA Horizons** | `1, 16` steps | `1, 16` steps | `1, 2, 4, 8` steps | `2, 8, 16, 32` steps (`50 Hz`) |
| **Action Chunk / Stride** | `16` steps × `7D` / stride `8` | `16` steps × `30D` / stride `8` | `12` steps × `24D` / stride `4` | `32` steps × `25D`/`50D` / stride `4` (`2` precision) |
| **Training Stages** | Stage 1 offline + Stage 2 RL/HG-DAgger | Stage 1 offline (step `3k`) | Stage 1 offline (step `4k`) | Stage 1 (`6k`/`8k`) + Stage 2 (`1k`) critic/OOD |
| **Parameters** | `44.95 M` | `45.17 M` | `45.91 M` | `73.83 M` (single) / `75.74 M` (bimanual) |

---

## Benchmarks

All reported comparisons follow a **strict apples-to-apples** rule ([full protocol audit](docs/comparisons.md)):
- **DexJoCo v1.1 (`rand_full`, `arXiv:2605.16257`)** uses the exact unmodified official simulator, official 100-demo datasets, matched camera sets (`V=2`/`V=3`), non-privileged static proprioception (`VelSens == 0.000000` on 11/11 tasks), and official `3 seeds × 50 episodes = 150 blind episodes/task` protocol (**3,300 paired official episodes**), enabling direct comparison against Official Table 2 baselines.
- **PiPER, Adroit Relocate, and Adroit Pen** report strictly controlled matched-seed Policy vs. JEPA-MPC ablations on identical checkpoints, sensors, and seeds; non-controlled cross-paper baselines are intentionally omitted.

### 1. DexJoCo v1.1 · Official 11-Task Benchmark (`rand_full`)

![DexJoCo v1.1 official 3x50 leaderboard comparing DINO-JEPA v6.2 against Table 2 baselines.](docs/figures/dexjoco_leaderboard.png)

**Figure 3. DexJoCo v1.1 (`rand_full`) Official 3×50 Leaderboard (11 / 11 tasks).** On the strict 11/11 macro-average, DINO-JEPA `v6.2` ranks **#2 overall** (`41.4%` Policy / `39.8%` JEPA-MPC), trailing only DECO (`58.0%`) while beating 3B $\pi_{0.5}$ (`34.1%`, `+7.3 pp`), 3B GR00T-N1.5 (`30.5%`, `+10.9 pp`), DP-C (`28.4%`), ACT (`22.7%`), and DP-T (`20.0%`) with ~40× fewer parameters.

| Task | Arm | DP-T | DP-C | ACT | $\pi_{0.5}$ (3B) | GR00T (3B) | DECO | Coordi-$\pi$ (3B) | **v6.2 Policy** | **v6.2 MPC** | ΔSR (MPC) |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Water Plant](docs/media/dexjoco/rand_full/water_plant_v62_official_3x50.json) | Single | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 | **80.0** | — | 79.3 ± 2.3 | 79.3 ± 4.6 | +0.0 |
| [Hammer Nail](docs/media/dexjoco/rand_full/hammer_nail_v62_official_3x50.json) | Single | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 | **66.0** | — | 44.0 ± 5.3 | 44.7 ± 1.2 | +0.7 |
| [Fold Glasses](docs/media/dexjoco/rand_full/fold_glasses_v62_official_3x50.json) | Single | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 | **52.0** | — | 35.3 ± 3.1 | 34.0 ± 2.0 | -1.3 |
| [Pinch Tongs](docs/media/dexjoco/rand_full/pinch_tongs_v62_official_3x50.json) | Single | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 | 52.0 | — | **52.7 ± 8.1** | 45.3 ± 4.2 | -7.3 |
| [Pick Bucket](docs/media/dexjoco/rand_full/pick_bucket_v62_official_3x50.json) | Single | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 | **88.0** | — | 64.0 ± 5.3 | 63.3 ± 11.7 | -0.7 |
| [Click Mouse](docs/media/dexjoco/rand_full/click_mouse_v62_official_3x50.json) | Single | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 | **82.0** | — | 68.0 ± 7.2 | 61.3 ± 1.2 | -6.7 |
| [Photograph /B](docs/media/dexjoco/rand_full/bimanual_photograph_v62_official_3x50.json) | Biman | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 | **66.0** | 28.7 | 28.7 ± 5.0 | 23.3 ± 4.2 | -5.3 |
| [Unlock iPad /B](docs/media/dexjoco/rand_full/bimanual_unlock_ipad_v62_official_3x50.json) | Biman | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 | 40.0 | 28.0 | **50.0 ± 3.5** | 46.7 ± 4.2 | -3.3 |
| [Assembly /B](docs/media/dexjoco/rand_full/bimanual_assembly_v62_official_3x50.json) | Biman | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | **16.0** | 2.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 |
| [Hanoi /B](docs/media/dexjoco/rand_full/bimanual_hanoi_v62_official_3x50.json) | Biman | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 | 24.0 | **36.0** | 2.7 ± 1.2 | 2.0 ± 2.0 | -0.7 |
| [Microwave /B](docs/media/dexjoco/rand_full/bimanual_microwave_cook_v62_official_3x50.json) | Biman | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 | **72.0** | 66.7 | 30.7 ± 6.4 | 37.3 ± 2.3 | **+6.7** |
| **Single-Arm Mean (6/6)** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | 57.2 | 54.7 | -2.6 |
| **Bimanual Mean (5/5)** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | 22.4 | 21.9 | -0.5 |
| **Overall Mean (11/11)** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | **41.4** | **39.8** | -1.6 |

- **Strengths:** Wins **#1** across all baselines on `Unlock iPad /B` (`50.0%`, `+10.0 pp` over DECO; 3B $\pi_{0.5}$ and GR00T score `0.0%`) and `Pinch Tongs` (`52.7%`); reaches `79.3%` on `Water Plant`; delivers **`+6.7 pp`** paired JEPA-MPC recovery on multi-stage `Microwave /B` (`30.7% → 37.3%`, `24` rescued vs `14` regressed, halving cross-seed std `6.4% → 2.3%`).
- **Observed Limitations (`v6.2`) → Resolved by `v6.3` Rolling Ego Planner:** On long-horizon global-state bimanual tasks (`Hanoi /B` `2.7%`, `Microwave /B` `30.7%`), `v6.2` exhibited the lowest `EgoSens` across the suite (`0.058–0.076`, Fig. 2b). **`v6.3`** introduces Step 1 (`ego_dropout_prob: 0.25 → 0.05` + 3-scale slow-decay causal `ego` memory, `+0.74 M`) and Step 2 (a `16.93 M` 4-layer **1-NFE Rolling Ego Planner** on frozen `DINOv2-S/14 blk11` `4×4` grids, `3.05 ms/call`), lifting all 3 bimanual canary tasks under official 3×50 blind evaluation while keeping `VelSens == 0.000000`:

![DexJoCo v6.3 Rolling Ego Planner schedule, official 3x50 bimanual ablation, and causal sensitivity audit.](docs/figures/dexjoco_v63_ablation.png)

**Figure 3b. DINO-JEPA `v6.3` Rolling Ego Planner (`M=7`, 1-NFE) & Official 3×50 Bimanual Canary Ablation (`rand_full`).** Across `Microwave /B`, `Hanoi /B`, and `Unlock iPad /B`, `v6.3` raises 3-task Policy-Only average by **`+4.0 pp`** (`27.8% → 31.8%`) and JEPA-MPC by **`+1.8 pp`** (`28.7% → 30.4%`), setting a new **#1** record on `Unlock iPad /B` (**`52.0 ± 2.0%`**, `+12.0 pp` over DECO) with higher wrist sensitivity (`0.610 → 0.643`) and visual dominance (`Vis/Prop 0.99× → 1.15×`).

| Bimanual Canary (`rand_full`, 3×50) | `v6.2` Pol / MPC | `v6.3_step1` Pol / MPC | **`v6.3` (Step 1+2) Pol / MPC** | `EgoSens` (`v6.2 → v6.3`) | `VelSens` | Reports |
|:---|---:|---:|---:|---:|---:|:---|
| **Microwave /B** | 30.7 / 37.3% | 36.0 / **47.3%** *(+10.0 pp)* | **39.3** *(+8.7 pp)* / **41.3%** | `0.064 → 0.087` (`+35%`) | `0.000000` | [S1](docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_step1_official_3x50.json) · [S2](docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_official_3x50.json) |
| **Hanoi /B** | 2.7 / 2.0% | 0.7 / 1.3% | **4.0** *(1.5×)* / **5.3%** *(2.65×)* | `0.058 → 0.062` | `0.000000` | [S1](docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_step1_official_3x50.json) · [S2](docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_official_3x50.json) |
| **Unlock iPad /B** | 50.0 / 46.7% | — | **52.0%** *(new #1, +2.0)* / 44.7% | `0.074 → 0.077` *(W: 0.643)* | `0.000000` | [S2](docs/media/dexjoco/rand_full/v63/bimanual_unlock_ipad_v63_official_3x50.json) |
| **3-Task Mean** | 27.8 / 28.7% | — | **31.8% (+4.0 pp)** / **30.4% (+1.8 pp)** | All ↑ | **PASS** | — |

[DexJoCo module guide](dexjoco/README.md) · [Full 11/11 Leaderboard](docs/media/dexjoco/LEADERBOARD.md) · [Summary JSON](docs/media/dexjoco/rand_full/leaderboard_rand_full.json)

<details>
<summary>DexJoCo compliance audit (11/11 VelSens == 0.000000), v6.1 → v6.2 progression, and PASS videos</summary>

- **Non-privileged causal probe (`11 / 11 PASS`):** Exact `VelSens max_abs == 0.000000` on every task; `Vis/Prop` spans `0.66×` (`Microwave /B`) to `1.30×` (`Hammer Nail`). Full per-task table in [dexjoco/README.md](dexjoco/README.md#causal-sensitivity-probe--diagnostics-audit-11--11-pass).
- **Version progression (`v6.1 → v6.2`, Official 3×50):** `Water Plant` `73.3% → 79.3%` (`+6.0 pp`), `Unlock iPad /B` `30.0% → 50.0%` (`+20.0 pp`).
- **Official PASS rollouts:**
  [Unlock iPad /B MP4](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS_strip.png)) ·
  [Pinch Tongs MP4](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS_strip.png)) ·
  [Water Plant MP4](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS_strip.png)) ·
  [Microwave /B MPC MP4](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS_strip.png))

</details>

### 2. Controlled Latent MPC Ablation (Matched Checkpoints & Seeds)

![Matched-seed latent MPC ablation across PiPER, Adroit Relocate, and Adroit Pen.](docs/figures/paired_ablation.svg)

**Figure 4. Matched-seed Policy (`K=1`) vs. Latent JEPA-MPC (`K=20`) ablation.** Every row evaluates identical checkpoints and 20 matched seeds (`1 trial = 5 pp`). Under full visual and physical randomization on PiPER, latent MPC raises closed-loop success by **`+30 pp`** (`50% → 80%`). [Full paired protocol & counts →](docs/comparisons.md)

### 3. PiPER · Conditional 180° Bracket Placement (Isaac Sim 4.5 + Real Robot)

The 6-DoF arm must grasp a `9.9 mm` side snap (`B4-R`), infer bracket orientation from RGB alone, and place it coated-side up within `14 cm` horizontally and `≤ ~20°` tilt (`10` flips `−Z` + `10` direct transfers `+Z` per suite).

| Condition | Controller | Success | Flip (`−Z`) | Direct (`+Z`) | Replan *(shared GPU)* |
|:---|:---|---:|---:|---:|---:|
| Nominal (`DR 0.0`) | MPC (`K=20`) | 15/20 (75%) | 6/10 | 9/10 | 198.5 ms |
| Full DR (`1.0`) | Policy (`K=1`) | 10/20 (50%) | 3/10 | 7/10 | 120.1 ms |
| Full DR (`1.0`) | MPC (`K=20`) | **16/20 (80%)** | **7/10** | **9/10** | 196.6 ms |
| Stronger DR (`1.5`) | MPC (`K=20`) | 12/20 (60%) | 5/10 | 7/10 | 196.7 ms |

On a standalone RTX 4090, replanning takes **105.6 ms** (MPC) / **56.5 ms** (Policy) per `800 ms` execution stride (`12.9 ms` per 10 Hz intermediate observation).
[PiPER guide](piper/README.md) · [Hardware deploy (ZH)](piper/deploy/README_DEPLOY_ZH.md) · [Per-episode JSON](docs/media/piper/robustness_report_v5.json) · [Benchmark plot](docs/media/piper/robustness_benchmark_v5.png)

<details>
<summary>PiPER diagnostics table, training curves, and recordings</summary>

| Suite | Lift | Initial Orientation Acc. | Zero Table Hits¹ | Placement Error² | Tilt² |
|:---|---:|---:|---:|---:|---:|
| `nominal_mpc` | 85% | 100% | 90% | 4.45 cm | 5.99° |
| `full_dr_policy_only` | 75% | 100% | 65% | 4.58 cm | 6.77° |
| `full_dr_mpc` | 90% | 100% | 85% | 3.88 cm | 6.94° |
| `extreme_ood_dr15_mpc` | 80% | 100% | 70% | 4.03 cm | 7.29° |

¹ Episodes with zero table hits in the final [evaluation record](piper/eval/evaluate.py). ² Mean over successful episodes.

[Training curves](docs/media/piper/stage1_v5_training_curves.png) · [Rollouts](docs/media/piper/dino_jepa_rollouts.png) · [Flip storyboard](docs/media/piper/verify_full_dr_mpc_flip.png) · [Direct storyboard](docs/media/piper/verify_full_dr_mpc_direct.png) · [Nominal MP4](docs/media/piper/nominal_mpc_flip_ep0_PASS.mp4) · [Full-DR Flip MP4](docs/media/piper/full_dr_mpc_flip_ep2_PASS.mp4) · [Stronger-DR MP4](docs/media/piper/extreme_ood_dr15_mpc_flip_ep2_PASS.mp4)

</details>

### 4. Adroit Relocate (30-DoF) & Adroit Pen (24-DoF)

Both Shadow Hand benchmarks run strictly from dual RGB views and non-privileged hand proprioception (no object/target poses, `VelSens == 0.000000`) trained offline from Minari `D4RL` replays plus failure and empty-hand decoy trajectories.

| Benchmark & Condition | Controller | Success | Primary Metric | Drops | Replan |
|:---|:---|---:|---:|---:|---:|
| **Relocate** · Visual DR `1.0` (20-seed paired) | Policy / MPC | 20/20 (**100%**) / 20/20 (**100%**) | `4.58 / 4.54 cm` dist | 0% / 0% | 128.3 / 193.0 ms |
| **Relocate** · Visual DR `1.0` (50-seed verify) | MPC (`K=20`) | **49/50 (98%)** | `5.27 cm` dist | **0%** | — |
| **Relocate** · L3 5-Way OOD Stress (30-seed) | Policy / MPC | 13/30 (43.3%) / 13/30 (43.3%) | `36.6 cm` dist | 23.3% | — |
| **Pen** · Visual DR `1.0` (50-seed paired) | Policy / MPC | **40/50 (80%)** / **40/50 (80%)** | `106.9 / 107.5` D4RL | **0/50** | **16.2 / 29.8 ms** |
| **Pen** · Combined L3 Shifts (30-seed paired) | Policy / MPC | 15/30 (50%) / 15/30 (50%) | `72.2 / 71.1` D4RL | 1/30 | 15.8 / 29.1 ms |

[Adroit Relocate guide](adroit/README.md) · [Adroit Pen guide](adroit_pen/README.md) · [Relocate JSON](docs/media/adroit/stress_test_report.json) · [Pen JSON](docs/media/adroit_pen/stress_test_report.json)

<details>
<summary>Adroit sensitivity probes, empty-hand decoy audits, plots, and videos</summary>

- **Relocate (`45.17 M`):** Visual-to-proprio action dominance of **5.43×** (initial reach), **2.82×** (contact), **1.07×** (transport). On 10 empty-hand decoys entering the target sphere, the pure-visual critic outputs mean value `0.111`, failure probability `1.000`, and grasp probability `< 0.001`.
  [Paired JSON](docs/media/adroit/stage1_eval_report.json) · [Probe JSON](docs/media/adroit/sensitivity_probe.json) · [Benchmark plot](docs/media/adroit/stage1_benchmark.png) · [Curves](docs/media/adroit/stage1_training_curves.png) · [DR MP4](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4)
- **Pen (`45.91 M`):** Held-out visual head accuracy `7.3 mm` position MAE, `2.5° / 2.2°` pen/target axis error, `100%` in-hand accuracy, `98.1%` failure detection; overall **4.70×** visual-to-proprio dominance (`6.51×` initial grip); empty-hand / wrong-angle decoy failure probabilities `0.985` / `0.671`.
  [Paired JSON](docs/media/adroit_pen/stage1_eval_report.json) · [Probe JSON](docs/media/adroit_pen/sensitivity_probe.json) · [Benchmark plot](docs/media/adroit_pen/stage1_benchmark.png) · [Curves](docs/media/adroit_pen/stage1_training_curves.png) · [DR MP4](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4)

</details>

---

## Repository Layout

The codebase is organized into **four symmetric, self-contained benchmark modules** plus a centralized `docs/` directory for publication figures, reproducible plotting scripts, and archived evaluation artifacts:

```text
DINO-JEPA/
├── dexjoco/                 # DexJoCo v1.1 11-task benchmark (v6.2, MuJoCo 3.4.0)
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── piper/                   # AgileX PiPER conditional 180° flip (Isaac Sim 4.5 + real-robot deploy)
│   ├── assets/ configs/ data/ deploy/ env/ eval/ models/ train/
│   └── README.md
├── adroit/                  # 30-DoF Shadow Hand Relocate (MuJoCo 4.2)
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── adroit_pen/              # 24-DoF Shadow Hand In-Hand Pen Spinning (MuJoCo 4.2)
│   ├── configs/ data/ env/ eval/ models/ train/
│   └── README.md
├── docs/
│   ├── figures/             # Publication figures & hero wordmark (SwiftWAM duotone style)
│   ├── scripts/             # Reproducible figure generators (generate_figures.py, plot_comparisons.py)
│   ├── media/               # Archived JSON reports, training curves, storyboards & PASS videos
│   │   ├── dexjoco/         # Official 3x50 JSONs, 11/11 probes, LEADERBOARD.md & PASS demos
│   │   ├── piper/           # Isaac Sim v5 reports, camera alignment refs & videos
│   │   ├── adroit/          # Relocate reports, probes & videos
│   │   └── adroit_pen/      # Pen reports, probes & videos
│   └── comparisons.md       # Strictly controlled evaluation protocols & full paired counts
├── requirements.txt
├── README.md
└── README_ZH.md
```

---

## Getting Started

Run from the repository root with **Python 3.10+** and **PyTorch 2.1+**:

```bash
git clone https://github.com/Sound-Zero/DINO-JEPA.git
cd DINO-JEPA
python -m pip install -r requirements.txt
```

> [!NOTE]
> The visual encoder loads `DINOv2-S/14` via Torch Hub. On offline workstations, pre-cache `facebookresearch/dinov2` and `dinov2_vits14_pretrain.pth` in `~/.cache/torch/hub/`.

### Pretrained PiPER Weights

Download the `180 MB` FP32 EMA checkpoint from **[GitHub Release `v1.0.0`](https://github.com/Sound-Zero/DINO-JEPA/releases/tag/v1.0.0)** and save it at `weights/piper_jepa_v5_stage2_best.pt` (loaded automatically by [piper/deploy/inference.py](piper/deploy/inference.py)).

---

## Reproducing Benchmarks

### 1. DexJoCo v1.1 (`rand_full`, MuJoCo 3.4.0)

```bash
cd dexjoco
python -m models.test_v6
python -m data.download_v11 --tasks water_plant pinch_tongs bimanual_unlock_ipad --regime rand_full
python -m data.prepare_cache --task bimanual_unlock_ipad --regime rand_full
python -m train.train_dexjoco --task bimanual_microwave_cook --regime rand_full --model-tag v6.3 --batch-size 24 --stage1-steps 8000 --stage2-steps 1000
python -m eval.sensitivity_probe --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt
python -m eval.eval_dexjoco --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt --seeds 0,1,2 --episodes-per-seed 50 --mode both --consensus-m 4 --version-tag v6.3
python -m eval.leaderboard_report --regime rand_full
```

### 2. AgileX PiPER (Isaac Sim 4.5 & Real-Robot Deploy)

Requires [Isaac Sim 4.5](https://developer.nvidia.com/isaac-sim) + external CAD assets (see [piper/README.md](piper/README.md) for asset paths and full training pipeline):

```bash
python -m pip install opencv-python pybullet trimesh
python piper/assets/build_assets.py
python piper/eval/evaluate.py --ckpt weights/piper_jepa_v5_stage2_best.pt --episodes 20 --record 4
```

**Real-robot hardware deployment** (zero Isaac Sim dependency; see [piper/deploy/README_DEPLOY_ZH.md](piper/deploy/README_DEPLOY_ZH.md)):

```bash
python -m pip install -r piper/deploy/requirements_deploy.txt
python piper/deploy/check_camera_alignment.py --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
python piper/deploy/run_real_piper.py --dry-run --can can0 --top-serial "$TOP_SERIAL" --wrist-serial "$WRIST_SERIAL"
```

### 3. Adroit Relocate (30-DoF, MuJoCo 4.2)

```bash
python -m pip install -r adroit/requirements_adroit.txt
python adroit/data/build_adroit_dataset.py
python adroit/train/train_stage1.py --steps 3500 --batch-size 24 --lr 3e-4
python adroit/eval/evaluate.py --ckpt adroit/outputs/checkpoints/stage1_best.pt --episodes 20 --record 2
python adroit/eval/sensitivity_probe.py --ckpt adroit/outputs/checkpoints/stage1_best.pt
python adroit/eval/stress_test.py
```

### 4. Adroit Pen (24-DoF, MuJoCo 4.2)

```bash
python -m pip install -r adroit_pen/requirements_adroit_pen.txt
python adroit_pen/models/test_models.py
python adroit_pen/data/build_pen_dataset.py
python adroit_pen/train/train_stage1.py --max-steps 4000 --batch-size 32 --eval-every 500
python adroit_pen/eval/sensitivity_probe.py
python adroit_pen/eval/evaluate.py --episodes 20 --save-videos
python adroit_pen/eval/stress_test.py
```

### Rebuilding Publication Figures

All figures in [`docs/figures/`](docs/figures/) are generated reproducibly from the archived local JSON reports and rollout strips:

```bash
python docs/scripts/plot_comparisons.py
python docs/scripts/generate_figures.py
```

---

## Citation & Acknowledgements

```bibtex
@misc{soundzero2026dinojepa,
  title  = {DINO-JEPA: Joint-Embedding Prediction and Control for Robotic Manipulation},
  author = {Sound-Zero},
  year   = {2026},
  url    = {https://github.com/Sound-Zero/DINO-JEPA}
}
```

Built upon [DINOv2](https://github.com/facebookresearch/dinov2), [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim), [MuJoCo](https://mujoco.org/), [DexJoCo v1.1](https://github.com/DexJoCo/DexJoCo) (`arXiv:2605.16257`), and Farama Foundation [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/). Released under the [MIT License](LICENSE).
