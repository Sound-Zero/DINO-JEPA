# DINO-JEPA v6.2 / v6.3 — DexJoCo v1.1 Benchmark (`rand_full`)

<p>
  <a href="../README.md">← Back to DINO-JEPA (English)</a> ·
  <a href="../README_ZH.md">简体中文主文档</a> ·
  <a href="../docs/media/dexjoco/LEADERBOARD.md">Full Leaderboard Report</a>
</p>

**DINO-JEPA v6.2** (`73.83 M` parameters single-arm, `75.74 M` bimanual) is evaluated across **all 11 / 11 tasks** of the official **DexJoCo v1.1** (`arXiv:2605.16257`) `rand_full` benchmark under strict apples-to-apples Track-1 compliance (**3 seeds × 50 episodes = 150 blind episodes per task**, **3,300 paired official episodes** across Policy-Only and JEPA-MPC).

On the strict 11/11 macro-average under `rand_full`, DINO-JEPA v6.2 achieves **41.4%** (Policy-Only) and **39.8%** (JEPA-MPC) — ranking **#2 overall** behind DECO (`58.0%`) while outperforming **3B π₀.₅ (`34.1%`, +7.3 pp)**, **3B GR00T-N1.5 (`30.5%`, +10.9 pp)**, **DP-C (`28.4%`, +13.0 pp)**, **ACT (`22.7%`, +18.7 pp)**, and **DP-T (`20.0%`, +21.4 pp)** with ~40× fewer parameters.

**DINO-JEPA v6.3** (`76.48 M` Step 1 / `94.04 M` Step 1+2 with 4-layer 1-NFE Rolling Ego Planner) directly addresses the bimanual global-state (`EgoSens`) bottleneck identified in `v6.2`. Across all 3 evaluated bimanual canary tasks (official 3×50 blind), `v6.3` improves Policy-Only macro-average by **`+4.0 pp`** (`27.8% → 31.8%`) and JEPA-MPC by **`+1.8 pp`** (`28.7% → 30.4%`), setting a new **#1** record on `Unlock iPad /B` (**`52.0 ± 2.0%`**, `+12.0 pp` over DECO), lifting `Microwave /B` by **`+8.7 pp`** Policy (`30.7% → 39.3%`) and **`+10.0 pp`** Step-1 JEPA-MPC (`37.3% → 47.3%`, beating 3B GR00T-N1.5 `42.0%`), and raising `Hanoi /B` JEPA-MPC by **`2.65×`** (`2.0% → 5.3%`, beating ACT `4.7%`).

![DexJoCo v1.1 rand_full 11-task official 3x50 leaderboard](../docs/figures/dexjoco_leaderboard.png)

## Strict Apples-to-Apples Compliance Protocol

Every result in this module obeys the exact DexJoCo v1.1 (`arXiv:2605.16257`) Table 2 evaluation protocol:

1. **Official Dataset Only:** Single-task specialists trained strictly on the official 100 demos/task from `DexJoCo/DexJoCo-Datasets-v1.1` (`90` train / `10` val episodes, normalization stats computed on train episodes only).
2. **Exact Official Cameras:** `("ego", "wrist")` (`V=2`) on all 6 single-arm tasks and `("ego", "wrist_left", "wrist_right")` (`V=3`) on all 5 bimanual tasks — unrandomized `ego_left` / `ego_right` views are strictly excluded.
3. **Zero Privileged Inputs:** Policy and critics consume ONLY RGB images and static proprioception `agent_pos` (`23D → 25D` single-arm, `46D → 50D` bimanual with 6D rotation). Object poses, tactile forces, and joint velocities are excluded (`VelSens == 0.000000` verified by causal probe on all 11/11 tasks).
4. **Unmodified Official Environments & Blind 3×50 Seeds:** Unmodified official DexJoCo MuJoCo `3.4.0` environments (`offsamples=0`, `640×640`, `action_format="quaternion"`), evaluated on `3` independent seeds (`0, 1, 2`) × `50` episodes (`ep_seed = seed_idx * 1000 + ep_i`). All checkpoint and CFG selections strictly use disjoint development seeds (`9000..9009`).

## Architecture (`v6.2` & `v6.3`)

- **Asymmetric Multi-Scale Vision Backbone ([models/jepa_v6.py](models/jepa_v6.py)):** Shared `DINOv2-S/14` with blocks `0–7` strictly frozen and LoRA (`r=16, α=32`) on blocks `8–11`. Wrist camera(s) fuse `blk3 + blk7 + blk11` with a zero-BatchNorm `WristFineStem` (`224 → 56 → 28×28`, `8 px/cell`), `28×28` fp32 `SpatialSoftmax2D` (`64` keypoints → `8` tokens/wrist), and a current-frame `16×16` fine wrist KV side-stream; `ego` remains texture-invariant (`blk7 + blk11`) with perspective/homography domain randomization during training.
- **Exact 3-Scale Causal Quadrant Wrist Memory ([data/dexjoco_dataset.py](data/dexjoco_dataset.py)):** Causal multi-timescale EMA (`γ = 0.960, 0.990, 0.997` → `0.35 s / 1.4 s / 4.6 s`) over per-quadrant `RMSNorm(wrist_blk7)` across `[0..t]`, updated identically at test time (`0.01 ms/step`), paired with a widened geometric visual context `(-64, -24, -6, 0)` (`1.28 s`).
- **Decoupled Proprioception & MMDiT-Lite Flow-Matching Policy:** Following DECO's proprioception decoupling, `agent_pos` enters the 6-layer Flow-Matching DiT strictly via norm-balanced AdaLN (`RMSNorm(c_vis) + γ_p · RMSNorm(c_prop)` with tied `prop_drop=0.20`), zero proprio tokens in KV. Top 3 DiT layers run compact `[wrist_t, action]` bidirectional self-attention (`MMDiT-Lite`). Mutually exclusive visual dropout (`vis_drop_prob=0.10`) enables True Visual-CFG with `sin(πτ)` taper.
- **Empty-Hand-Proof Dual Pure-Visual Critic & CUDA-Graph MPC ([models/mpc_v6.py](models/mpc_v6.py)):** Multi-horizon JEPA predictor (`h = 2, 8, 16, 32`) with `V_vis = softmin_8(V_wrist, V_joint)` trained with same-episode `(ego_late, wrist_early)` empty-hand negatives and Stage-2 predicted-manifold (`Z_hat_pos p99`) OOD calibration. Inference uses zero-lag `M=4` on-shell medoid/trimmed-$SE(3)$ consensus for the policy anchor and single-stream CUDA-Graph JEPA-MPC with wall-clock stall rescue gating.
- **v6.3 Step 1 — 3-Scale Slow-Decay Causal Ego Memory (`--model-tag v6.3_step1`, `+0.74 M`):** Lowers bimanual `ego_dropout_prob` (`0.25 → 0.05`) and adds exact 3-scale slow-decay causal `ego` quadrant memory (`1.5 s / 5 s / 15 s`, `γ = 0.9867, 0.9960, 0.9987`; offline/online cosine parity `0.999989`) injected as 3 KV tokens into the Flow-Matching policy (`use_ego_mem=True`).
- **v6.3 Step 2 — 4-Layer 1-NFE Rolling Ego Planner ([models/rolling_ego_planner.py](models/rolling_ego_planner.py), `--model-tag v6.3`, `+16.93 M`):** A lightweight 4-layer DiT (`D=384`, 6 heads) operating on strictly frozen pretrained `DINOv2-S/14 blk11` `4×4` RMSNorm `ego` grids (LoRA bypass guarantees `max_diff = 0.00e+00`). Predicts `M=7` future ego slots (`+4, +8, +16, +32` dense near + `+64, +128, +192` sparse far up to `+3.84 s`) trained via hybrid Diffusion Forcing + rolling noise schedule (`τ_start = 0.65 → 0.00`), generating `67` detached plan KV tokens (`4×16` near + `3` far) for the Plan-Conditioned Wrist Flow-IDM using strictly causal 2-pass rollouts (zero future-GT leakage in train or val). At inference, vectorized zero-sync `shift_plan_by_stride` + 1-NFE rolling updates run in **`3.05 ms`**. All `v6.3` toggles default `False` for 100% `v6.2` backward compatibility.

## Official 3×50 Results (`rand_full`, 11 / 11 Tasks)

All numbers below are `mean ± sample_std (%)` across 3 seeds × 50 episodes = 150 episodes/task, compared directly against verified Official Table 2 baselines (`arXiv:2605.16257`). Full per-episode JSONs are archived in [docs/media/dexjoco/rand_full/](../docs/media/dexjoco/rand_full/).

| Task | Arm | DP-T | DP-C | ACT | π₀.₅ (3B) | GR00T-N1.5 (3B) | DECO | Coordi-π (3B) | **v6.2 Policy** | **v6.2 JEPA-MPC** | ΔSR (MPC) | Report |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| Water Plant | Single | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 | **80.0** | — | 79.3 ± 2.3 | 79.3 ± 4.6 | +0.0 | [JSON](../docs/media/dexjoco/rand_full/water_plant_v62_official_3x50.json) |
| Hammer Nail | Single | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 | **66.0** | — | 44.0 ± 5.3 | 44.7 ± 1.2 | +0.7 | [JSON](../docs/media/dexjoco/rand_full/hammer_nail_v62_official_3x50.json) |
| Fold Glasses | Single | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 | **52.0** | — | 35.3 ± 3.1 | 34.0 ± 2.0 | -1.3 | [JSON](../docs/media/dexjoco/rand_full/fold_glasses_v62_official_3x50.json) |
| Pinch Tongs | Single | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 | 52.0 | — | **52.7 ± 8.1** | 45.3 ± 4.2 | -7.3 | [JSON](../docs/media/dexjoco/rand_full/pinch_tongs_v62_official_3x50.json) |
| Pick Bucket | Single | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 | **88.0** | — | 64.0 ± 5.3 | 63.3 ± 11.7 | -0.7 | [JSON](../docs/media/dexjoco/rand_full/pick_bucket_v62_official_3x50.json) |
| Click Mouse | Single | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 | **82.0** | — | 68.0 ± 7.2 | 61.3 ± 1.2 | -6.7 | [JSON](../docs/media/dexjoco/rand_full/click_mouse_v62_official_3x50.json) |
| Photograph /B | Biman | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 | **66.0** | 28.7 | 28.7 ± 5.0 | 23.3 ± 4.2 | -5.3 | [JSON](../docs/media/dexjoco/rand_full/bimanual_photograph_v62_official_3x50.json) |
| Unlock iPad /B | Biman | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 | 40.0 | 28.0 | **50.0 ± 3.5** | 46.7 ± 4.2 | -3.3 | [JSON](../docs/media/dexjoco/rand_full/bimanual_unlock_ipad_v62_official_3x50.json) |
| Assembly /B | Biman | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | **16.0** | 2.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 | [JSON](../docs/media/dexjoco/rand_full/bimanual_assembly_v62_official_3x50.json) |
| Hanoi /B | Biman | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 | 24.0 | **36.0** | 2.7 ± 1.2 | 2.0 ± 2.0 | -0.7 | [JSON](../docs/media/dexjoco/rand_full/bimanual_hanoi_v62_official_3x50.json) |
| Microwave /B | Biman | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 | **72.0** | 66.7 | 30.7 ± 6.4 | 37.3 ± 2.3 | **+6.7** | [JSON](../docs/media/dexjoco/rand_full/bimanual_microwave_cook_v62_official_3x50.json) |
| **Single-Arm Mean (6/6)** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | 57.2 | 54.7 | -2.6 | — |
| **Bimanual Mean (5/5)** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | 22.4 | 21.9 | -0.5 | — |
| **Overall Mean (11/11)** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | **41.4** | **39.8** | -1.6 | [Summary](../docs/media/dexjoco/rand_full/leaderboard_rand_full.json) |

*`Coordi-π` is evaluated on the 5 bimanual tasks only (`32.3%` across 5/5 bimanual) and is excluded from the 11/11 overall ranking.*

### Version Progression: `v6.2` → `v6.3_step1` → `v6.3` (Bimanual Canary 3/3, Official 3×50)

![DexJoCo v6.3 Rolling Ego Planner schedule, official 3x50 bimanual ablation, and causal sensitivity audit](../docs/figures/dexjoco_v63_ablation.png)

| Task (`rand_full`) | Version | Params | `EgoSens` | `WristSens` | `Vis/Prop` | `VelSens` | **Policy-Only (3×50)** | **JEPA-MPC (3×50)** | ΔSR (MPC) | Plan ms (Pol / MPC) | Report |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| Microwave /B | `v6.2` | 75.74M | 0.064 | 0.828 | 0.66× | `0.000000` | 30.7 ± 6.4% | 37.3 ± 2.3% | +6.7 | 30.8 / 98.5 | [JSON](../docs/media/dexjoco/rand_full/bimanual_microwave_cook_v62_official_3x50.json) |
| Microwave /B | `v6.3_step1` | 76.48M | **0.077** | **0.833** | 0.66× | `0.000000` | **36.0 ± 7.2%** (+5.3) | **47.3 ± 11.0%** (**+10.0**) | **+11.3** | 39.2 / 91.3 | [JSON](../docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_step1_official_3x50.json) |
| Microwave /B | **`v6.3`** | 94.04M | **0.087** | 0.822 | 0.63× | `0.000000` | **39.3 ± 11.4%** (**+8.7**) | **41.3 ± 7.0%** (+4.0) | +2.0 | 42.9 / **71.8** | [JSON](../docs/media/dexjoco/rand_full/v63/bimanual_microwave_cook_v63_official_3x50.json) |
| Hanoi /B | `v6.2` | 75.74M | 0.058 | 0.548 | 0.89× | `0.000000` | 2.7 ± 1.2% | 2.0 ± 2.0% | -0.7 | — / 97.3 | [JSON](../docs/media/dexjoco/rand_full/bimanual_hanoi_v62_official_3x50.json) |
| Hanoi /B | `v6.3_step1` | 76.48M | **0.072** | 0.499 | 0.84× | `0.000000` | 0.7 ± 1.2% | 1.3 ± 2.3% | +0.7 | 18.2 / 59.0 | [JSON](../docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_step1_official_3x50.json) |
| Hanoi /B | **`v6.3`** | 94.04M | **0.062** | 0.507 | 0.82× | `0.000000` | **4.0 ± 2.0%** (**1.5×**) | **5.3 ± 1.2%** (**2.65×**) | **+1.3** | **18.2 / 34.1** | [JSON](../docs/media/dexjoco/rand_full/v63/bimanual_hanoi_v63_official_3x50.json) |
| Unlock iPad /B | `v6.2` | 75.74M | 0.074 | 0.610 | 0.99× | `0.000000` | 50.0 ± 3.5% | 46.7 ± 4.2% | -3.3 | — / 93.8 | [JSON](../docs/media/dexjoco/rand_full/bimanual_unlock_ipad_v62_official_3x50.json) |
| Unlock iPad /B | **`v6.3`** | 94.04M | **0.077** | **0.643** | **1.15×** | `0.000000` | **52.0 ± 2.0%** (**#1, +2.0**) | 44.7 ± 2.3% | -7.3 | 32.9 / 74.6 | [JSON](../docs/media/dexjoco/rand_full/v63/bimanual_unlock_ipad_v63_official_3x50.json) |
| **3-Task Mean** | `v6.2` → **`v6.3`** | — | — | — | — | **PASS** | **27.8% → 31.8% (+4.0 pp)** | **28.7% → 30.4% (+1.8 pp)** | — | — | — |

### Version Progression (`v6.1` → `v6.2`, Official 3×50)

| Task (`rand_full`) | `v6.1` Policy | `v6.1` MPC | `v6.2` Policy | `v6.2` MPC | ΔPolicy |
|:---|---:|---:|---:|---:|---:|
| Water Plant | 73.3 ± 9.2 | 74.0 ± 10.4 | **79.3 ± 2.3** | **79.3 ± 4.6** | **+6.0 pp** |
| Unlock iPad /B | 30.0 ± 8.7 | — | **50.0 ± 3.5** | 46.7 ± 4.2 | **+20.0 pp** |

## Causal Sensitivity Probe & Diagnostics Audit (11 / 11 PASS)

Every evaluated checkpoint passed the non-privileged isolation probe (`eval/sensitivity_probe.py`) with exact zero velocity sensitivity (`VelSens max_abs == 0.000000`):

| Task | `VelSens max_abs` | `EgoSens` | `WristSens` | `VisSens` | `PropSens` | `Vis / Prop` | MPC Rescued / Regressed | Probe |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| Water Plant | `0.000000` | 0.090 | 0.361 | 0.418 | 0.568 | 0.74× | 12 / 12 | [JSON](../docs/media/dexjoco/rand_full/water_plant_probe.json) |
| Hammer Nail | `0.000000` | 0.145 | 0.814 | 0.855 | 0.659 | 1.30× | 24 / 23 | [JSON](../docs/media/dexjoco/rand_full/hammer_nail_probe.json) |
| Fold Glasses | `0.000000` | 0.138 | 0.685 | 0.716 | 0.699 | 1.03× | 26 / 28 | [JSON](../docs/media/dexjoco/rand_full/fold_glasses_probe.json) |
| Pinch Tongs | `0.000000` | 0.089 | 0.530 | 0.566 | 0.461 | 1.23× | 26 / 37 | [JSON](../docs/media/dexjoco/rand_full/pinch_tongs_probe.json) |
| Pick Bucket | `0.000000` | 0.095 | 1.028 | 1.052 | 0.971 | 1.08× | 24 / 25 | [JSON](../docs/media/dexjoco/rand_full/pick_bucket_probe.json) |
| Click Mouse | `0.000000` | 0.126 | 0.512 | 0.559 | 0.446 | 1.25× | 22 / 32 | [JSON](../docs/media/dexjoco/rand_full/click_mouse_probe.json) |
| Photograph /B | `0.000000` | 0.079 | 0.626 | 0.651 | 0.533 | 1.22× | 14 / 22 | [JSON](../docs/media/dexjoco/rand_full/bimanual_photograph_probe.json) |
| Unlock iPad /B | `0.000000` | 0.074 | 0.610 | 0.617 | 0.621 | 0.99× | 11 / 16 | [JSON](../docs/media/dexjoco/rand_full/bimanual_unlock_ipad_probe.json) |
| Assembly /B | `0.000000` | 0.076 | 1.047 | 1.056 | 0.818 | 1.29× | 0 / 0 | [JSON](../docs/media/dexjoco/rand_full/bimanual_assembly_probe.json) |
| Hanoi /B | `0.000000` | 0.058 | 0.548 | 0.566 | 0.638 | 0.89× | 2 / 3 | [JSON](../docs/media/dexjoco/rand_full/bimanual_hanoi_probe.json) |
| Microwave /B | `0.000000` | 0.064 | 0.828 | 0.848 | 1.282 | 0.66× | **24 / 14** | [JSON](../docs/media/dexjoco/rand_full/bimanual_microwave_cook_probe.json) |

### Key Diagnostic Findings

- **Wrist-Precision Strengths vs. Long-Horizon Global-State Bottleneck:** `v6.2` excels on wrist-guided precision tasks (`Unlock iPad /B` 50.0%, `Pinch Tongs` 52.7%, `Water Plant` 79.3%, `Click Mouse` 68.0%). On multi-stage global-state bimanual tasks (`Hanoi /B` 2.7%, `Microwave /B` 30.7%→37.3%, `Assembly /B` 0.0%), `EgoSens` is the lowest across all 11 tasks (`0.058–0.076`), pointing directly to under-weighted global `ego` state tracking when wrist high-resolution pathways and `ego_dropout=0.25` dominate.
- **JEPA-MPC Rescue vs. Variance Trade-Off:** Across all 1,650 paired episodes, JEPA-MPC rescued **185 episodes** — notably delivering **+6.7 pp** on `Microwave /B` (`30.7% → 37.3%`, `24` rescued vs `14` regressed, reducing cross-seed std from `6.4%` to `2.3%`) and **+0.7 pp** on `Hammer Nail` (`44.0% → 44.7%`, std `5.3% → 1.2%`). On fine-contact tasks (`Pinch Tongs`, `Click Mouse`), overriding an `M=4` consensus policy anchor with a single `M=1` rescue candidate introduces variance (`-1.6 pp` overall).

## Official Rollout Demos (`rand_full`)

- **Unlock iPad /B (`50.0%` #1):** [MP4](../docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) · [Storyboard](../docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS_strip.png)
- **Pinch Tongs (`52.7%` #1):** [MP4](../docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) · [Storyboard](../docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS_strip.png)
- **Water Plant (`79.3%`):** [MP4](../docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4) · [Storyboard](../docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS_strip.png)
- **Microwave /B (MPC `+6.7 pp` rescue):** [MP4](../docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4) · [Storyboard](../docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS_strip.png)

## Quick Start

Requires the official unmodified [DexJoCo v1.1](https://github.com/DexJoCo/DexJoCo) simulator (`MuJoCo 3.4.0`) cloned alongside this module (see `DEXJOCO_REPO_SRC` in [configs/config.py](configs/config.py)). Run commands from `dexjoco/`:

```bash
# 1. Verify v6.2 architecture, zero velocity/ego leakage, and CUDA-Graph MPC parity
python -m models.test_v6

# 2. Download compliant camera streams only from DexJoCo/DexJoCo-Datasets-v1.1
python -m data.download_v11 --tasks water_plant pinch_tongs bimanual_unlock_ipad --regime rand_full

# 3. Build compact 224x224 RAM-cacheable binary JPEG stores (90/10 train/val split)
python -m data.prepare_cache --task bimanual_unlock_ipad --regime rand_full

# 4. Train DINO-JEPA v6.2 or v6.3 (Stage 1 + Stage 2 counterfactual critic & OOD calibration)
# Model tags: v6.2 (baseline) | v6.3_step1 (+3-scale ego memory) | v6.3 (+4L 1-NFE Rolling Ego Planner)
# Single-arm: --batch-size 32 --stage1-steps 6000 | Bimanual: --batch-size 24 --stage1-steps 8000
python -m train.train_dexjoco --task bimanual_microwave_cook --regime rand_full --model-tag v6.3 --batch-size 24 --stage1-steps 8000 --stage2-steps 1000

# 5. Run causal sensitivity compliance audit (asserts VelSens == 0.000000)
python -m eval.sensitivity_probe --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt

# 6. Run official 3x50 blind paired evaluation (Policy-Only + JEPA-MPC, M=4 consensus)
python -m eval.eval_dexjoco --task bimanual_microwave_cook --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_microwave_cook/stage2_best.pt --seeds 0,1,2 --episodes-per-seed 50 --mode both --consensus-m 4 --version-tag v6.3

# 7. Aggregate all evaluated tasks into LEADERBOARD.md & leaderboard_rand_full.png
python -m eval.leaderboard_report --regime rand_full
```
