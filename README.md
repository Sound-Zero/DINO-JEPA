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
  <a href="dexjoco/README.md"><img src="https://img.shields.io/badge/MuJoCo-DexJoCo%20v1.1%20(11%2F11)-15803d.svg" alt="MuJoCo DexJoCo v1.1 (11/11)"></a>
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

## Overview

**DINO-JEPA** is a compact robotic manipulation architecture (`~45M` parameters on PiPER / Adroit; `73.8–75.7M` on DexJoCo v1.1 `v6.2`). Its flow-matching policy proposes action chunks from multi-view RGB observations and static robot proprioception. A joint-embedding predictive architecture (JEPA) predicts future latent states conditioned on candidate actions, and a latent model predictive controller (MPC) evaluates candidate rollouts before execution.

![Simulation sequences for pen reorientation, ball relocation and bracket flipping, shown in time order.](docs/media/manipulation_tasks.png)

**Figure 1. Representative manipulation rollouts.** Each row shows one successful simulation from left to right. The Pen sequence shows the blue-capped pen rotating toward the green target. Relocate shows two synchronized views per time step. PiPER flips the bracket before placement.

[DexJoCo Unlock iPad /B (#1)](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) · [DexJoCo Pinch Tongs (#1)](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) · [Pen video](docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [Ball relocation](docs/media/adroit/jepa_mpc_dr_ep1_s50017_PASS.mp4) · [Bracket flip](docs/media/full_dr_mpc_flip_ep2_PASS.mp4)

| Randomized simulation | Direct policy | Latent MPC | Key finding |
|:---|---:|---:|:---|
| [DexJoCo v1.1 `rand_full` (11/11, 3×50)](docs/media/dexjoco/LEADERBOARD.md) | **41.4%** | **39.8%** | **#2 overall** (single-arm `57.2%`, bimanual `22.4%`); beats 3B π₀.₅ (`34.1%`) & GR00T-N1.5 (`30.5%`); **#1** on `Unlock iPad /B` (`50.0%`) & `Pinch Tongs` (`52.7%`); MPC `+6.7 pp` on `Microwave /B`. |
| [Adroit Pen](docs/media/adroit_pen/stress_test_report.json) | 40/50 | **40/50 (80%)** | Each controller succeeded on two trials the other missed. Neither controller dropped the pen. |
| [Adroit Relocate](docs/media/adroit/stress_test_report.json) | — | **49/50 (98%)** | This 50-seed run evaluated MPC only. |
| [PiPER](docs/media/robustness_report_v5.json) | 10/20 | **16/20 (80%)** | Four additional flips and two additional direct transfers succeeded. |

PiPER uses domain randomization (DR) for both appearance and physics. The Adroit runs above randomize appearance. Each task uses its own checkpoint and success criterion. The [hardware guide](deploy/README_DEPLOY_ZH.md) covers physical PiPER deployment.

## Architecture

![The PiPER model with dual-view DINOv2 features, pose and velocity encoders, flow-matching policy, JEPA predictor and critic heads.](docs/media/dino_jepa_architecture.svg)

**Figure 2. PiPER network.** Blue, amber and violet indicate vision, pose and velocity. Solid arrows carry features and dashed arrows indicate conditioning. [Open the vector figure](docs/media/dino_jepa_architecture.svg)

Each view passes through a shared DINOv2-S/14 encoder. Blocks 0–7 stay frozen and blocks 8–11 are fine-tuned. Patch merging produces 49 spatial tokens per view. Spatial softmax adds one keypoint token per view on PiPER and Relocate, or two on Pen.

The policy attends to multi-frame visual history and current static proprioception. On PiPER, a six-layer Transformer with block-causal attention processes all 306 tokens across three frames for prediction. The [PiPER predictor](models/jepa_lewam.py) and [Relocate predictor](adroit/models/jepa_adroit.py) also receive joint velocities. The [Pen model](adroit_pen/models/jepa_pen.py) and [DexJoCo v6.2 model](dexjoco/models/jepa_v6.py) exclude velocities throughout (`VelSens == 0.000000`). On DexJoCo v1.1, `v6.2` adds asymmetric wrist fine-detail extraction (`blk3 + blk7 + blk11` + zero-BN `28×28` `WristFineStem` + `16×16` fine wrist KV), exact 3-scale causal quadrant wrist memory, DECO-style decoupled proprioception AdaLN with 3-layer `MMDiT-Lite`, True Visual-CFG (`vis_drop_prob=0.10`), empty-hand-proof dual `V_vis = softmin_8(V_wrist, V_joint)`, and zero-lag `M=4` trimmed-$SE(3)$ consensus.

| Configuration | PiPER | Adroit Relocate | Adroit Pen | DexJoCo v1.1 (`v6.2`) |
|:---|:---|:---|:---|:---|
| Simulator | Isaac Sim 4.5, PhysX 240 Hz | MuJoCo 4.2 | MuJoCo 4.2 | MuJoCo 3.4.0 (official unmodified) |
| Views | Overhead and wrist (`V=2`) | Global and side (`V=2`) | Palm and oblique side (`V=2`) | Single-arm `ego+wrist` (`V=2`); Bimanual `ego+wrist_L/R` (`V=3`) |
| State inputs | 16 pose, 6 velocity | 33 pose, 30 velocity | 24 joint angles | Static `agent_pos` only (`23→25D` / `46→50D`, zero vel) |
| Visual history | 3 frames | 3 frames | 3 frames | 4 geometric frames `(-64,-24,-6,0)` + 3-scale wrist EMA |
| Prediction horizons | 1 and 16 steps | 1 and 16 steps | 1, 2, 4 and 8 steps | 2, 8, 16 and 32 steps (`50 Hz`) |
| Action sequence | 16 steps, 7 controls | 16 steps, 30 controls | 12 steps, 24 controls | 32 steps, `25D` / `50D` relative pose + fingers |
| Replan every | 8 steps | 8 steps | 4 steps | 4 steps (`stride=2` on precision tasks) |
| Checkpoint | Stage 2 | Stage 1, step 3,000 | Stage 1, step 4,000 | Stage 1 (`6k`/`8k`) + Stage 2 (`1k`) critic/OOD |
| Parameters | 44.95 M | 45.17 M | 45.91 M | 73.83 M (single) / 75.74 M (bimanual) |

The [training objective](models/losses.py) combines latent prediction, flow matching, auxiliary supervision and representation regularization. The target encoder tracks an exponential moving average of the online encoder weights. At inference, the controller scores 20 candidates using visual and full-state critics. It keeps the deterministic proposal unless another sequence passes the score and risk checks. [PiPER MPC](models/mpc_controller.py) predicts two consecutive 16-step transitions and checks the coated face orientation. [Pen MPC](adroit_pen/models/mpc_controller.py) evaluates the candidates at steps 2, 4 and 8.

## Results

All comparisons below are strictly apples-to-apples:
- On **DexJoCo v1.1 (`rand_full`, `arXiv:2605.16257`)**, we evaluate all **11 / 11 tasks** using the exact unmodified official simulator, official 100-demo datasets, matched official camera sets (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only (`VelSens == 0.000000` on 11/11 tasks), and official `3 seeds × 50 episodes = 150 blind episodes/task` protocol, enabling direct comparison against Official Table 2 baselines.
- On **PiPER, Adroit Relocate, and Adroit Pen**, each policy–MPC pair evaluates the exact same checkpoint, sensors, environment, and seeds; non-controlled external cross-paper baselines trained under differing cameras, demo counts, or success predicates are intentionally omitted.

### DexJoCo v1.1 · Full 11-Task Official Benchmark (`rand_full`)

DINO-JEPA `v6.2` (`73.83 M` single-arm, `75.74 M` bimanual) was trained and blind-evaluated across all 6 single-arm and 5 bimanual tasks (**3,300 paired official episodes**). All checkpoint and CFG selections strictly used disjoint development seeds (`9000..9009`).

![DexJoCo v1.1 rand_full official 11-task 3x50 leaderboard comparing DINO-JEPA v6.2 against Table 2 baselines.](docs/media/dexjoco/rand_full/leaderboard_rand_full.png)

**Figure 2b. DexJoCo v1.1 (`rand_full`) Official 3×50 Leaderboard (11 / 11 tasks).** On the strict 11/11 macro-average, DINO-JEPA `v6.2` ranks **#2 overall** (`41.4%` Policy / `39.8%` JEPA-MPC), behind DECO (`58.0%`) while surpassing 3B π₀.₅ (`34.1%`, `+7.3 pp`), 3B GR00T-N1.5 (`30.5%`, `+10.9 pp`), DP-C (`28.4%`), ACT (`22.7%`), and DP-T (`20.0%`) with ~40× fewer parameters.

**Table 1b. DexJoCo v1.1 (`rand_full`) Official 3×50 Success Rate (`mean ± sample_std %`, 150 blind episodes/task)**

| Task | Arm | DP-T | DP-C | ACT | π₀.₅ (3B) | GR00T (3B) | DECO | Coordi-π (3B) | **v6.2 Policy** | **v6.2 MPC** | ΔSR (MPC) |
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

- **Strengths:** Achieves **#1** across all baselines on `Unlock iPad /B` (`50.0%`, `+10.0 pp` over DECO, while 3B π₀.₅ and GR00T score `0.0%`) and `Pinch Tongs` (`52.7%`), reaches `79.3%` on `Water Plant`, and delivers `+6.7 pp` paired JEPA-MPC recovery on multi-stage `Microwave /B` (`30.7% → 37.3%`, `24` rescued vs `14` regressed, cutting seed std from `6.4%` to `2.3%`).
- **Observed limitations:** Long-horizon global-state bimanual tasks (`Hanoi /B` `2.7%`, `Assembly /B` `0.0%`, `Microwave /B` `30.7%→37.3%`) exhibit the lowest `EgoSens` across all 11 tasks (`0.058–0.076`), indicating that v6.2's wrist-centric high-res pathways and `ego_dropout=0.25` under-weight global scene state tracking. On fine-contact tasks, single-candidate (`M=1`) MPC overrides add variance relative to the `M=4` consensus policy anchor (`185` total rescued vs `212` regressed across 1,650 pairs).

[DexJoCo module guide](dexjoco/README.md) · [Full 11/11 Leaderboard](docs/media/dexjoco/LEADERBOARD.md) · [Summary JSON](docs/media/dexjoco/rand_full/leaderboard_rand_full.json)

<details>
<summary>DexJoCo v1.1 compliance probes (11/11 VelSens == 0.000000), v6.1 → v6.2 progression, and official PASS demos</summary>

- **Non-privileged causal probe audit (`11 / 11 PASS`):** Every task verified exact `VelSens max_abs == 0.000000`, with visual-to-proprioception sensitivity ratios (`Vis/Prop`) ranging from `0.66×` (`Microwave /B`) to `1.30×` (`Hammer Nail`) — full per-task audit in [dexjoco/README.md](dexjoco/README.md#causal-sensitivity-probe--diagnostics-audit-11--11-pass).
- **Version progression (`v6.1 → v6.2`, Official 3×50):** `Water Plant` `73.3% → 79.3%` (`+6.0 pp`), `Unlock iPad /B` `30.0% → 50.0%` (`+20.0 pp`).
- **Official `rand_full` PASS rollouts:**
  [Unlock iPad /B MP4](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/bimanual_unlock_ipad_rand_full_policy_only_s0_ep03_seed3_PASS_strip.png)) ·
  [Pinch Tongs MP4](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/pinch_tongs_rand_full_policy_only_s0_ep01_seed1_PASS_strip.png)) ·
  [Water Plant MP4](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/water_plant_rand_full_jepa_mpc_s0_ep00_seed0_PASS_strip.png)) ·
  [Microwave /B MPC MP4](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS.mp4) ([strip](docs/media/dexjoco/rand_full/demos/bimanual_microwave_cook_rand_full_jepa_mpc_s0_ep01_seed1_PASS_strip.png))

</details>

### Latent MPC ablation

**Table 1. Controller performance with matched checkpoints and evaluation seeds**

![Each row compares 20 paired trials. MPC raised PiPER success from 50% to 80% and nominal Pen success from 65% to 70%. The other three rates were unchanged.](docs/media/paired_outcomes.svg)

Each row uses the same 20 seeds for both controllers. The direct policy executes its default sequence (K=1). MPC chooses among 20 candidates (K=20). Change is the MPC success rate minus the direct policy success rate in percentage points (pp). Each additional success contributes five points.

PiPER gained **30 percentage points** under full randomization. On Pen with visual randomization, both controllers succeeded in 70% of trials, with one success unique to each controller.

[Controlled protocols & full paired counts](docs/comparisons.md) · [PiPER episodes](docs/media/robustness_report_v5.json) · [Relocate episodes](docs/media/adroit/stage1_eval_report.json) · [Pen episodes](docs/media/adroit_pen/stage1_eval_report.json)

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

**Figure 3. Pen reorientation under visual DR 1.0.** In the 20-seed MPC suite, seed 50000 accumulated 52 aligned steps, a final axis cosine of 0.985 and a D4RL return of 103.4. MPC kept the policy proposal at every replan in this example.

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

### 4. DexJoCo v1.1 Full 11-Task Benchmark (MuJoCo 3.4.0)

Strictly compliant reproduction against `DexJoCo/DexJoCo-Datasets-v1.1` (`rand_full`, see [dexjoco/README.md](dexjoco/README.md) for full details and all 11 official reports):

```bash
cd dexjoco
python -m models.test_v6
python -m data.download_v11 --tasks water_plant pinch_tongs bimanual_unlock_ipad --regime rand_full
python -m data.prepare_cache --task bimanual_unlock_ipad --regime rand_full
python -m train.train_dexjoco --task bimanual_unlock_ipad --regime rand_full --model-tag v6.2 --batch-size 24 --stage1-steps 8000 --stage2-steps 1000
python -m eval.sensitivity_probe --task bimanual_unlock_ipad --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_unlock_ipad/stage2_best.pt
python -m eval.eval_dexjoco --task bimanual_unlock_ipad --regime rand_full --ckpt outputs/checkpoints/rand_full/bimanual_unlock_ipad/stage2_best.pt --seeds 0,1,2 --episodes-per-seed 50 --mode both --consensus-m 4 --version-tag v6.2
python -m eval.leaderboard_report --regime rand_full
```

### 5. Real-Robot Deployment (AgileX PiPER)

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
| Models | [PiPER network](models/jepa_lewam.py) · [Transformer blocks](models/transformer_blocks.py) · [Adroit Relocate](adroit/models/jepa_adroit.py) · [Adroit Pen](adroit_pen/models/jepa_pen.py) · [DexJoCo v6.2](dexjoco/models/jepa_v6.py) |
| Training | [Data loader](data/dataset.py) · [Losses & regularizers](models/losses.py) · [Offline training](train/train_jepa.py) · [Online RL / HG-DAgger](train/train_online_rl.py) · [Adroit Pen train](adroit_pen/train/train_stage1.py) · [DexJoCo train](dexjoco/train/train_dexjoco.py) |
| Control & Deploy | [PiPER MPC](models/mpc_controller.py) · [Adroit MPC](adroit/models/mpc_controller.py) · [Adroit Pen MPC](adroit_pen/models/mpc_controller.py) · [DexJoCo MPC](dexjoco/models/mpc_v6.py) · [Hardware inference](deploy/inference.py) · [Web console](deploy/web_control_server.py) |
| Simulation | [PiPER Isaac env](env/isaac_tabletop_env.py) · [Privileged expert](env/isaac_expert.py) · [Adroit Relocate env](adroit/env/adroit_dualview_env.py) · [Adroit Pen env](adroit_pen/env/adroit_pen_dualview_env.py) · [DexJoCo wrapper](dexjoco/env/dexjoco_wrapper.py) |
| Evaluation | [PiPER benchmark](eval/evaluate.py) · [Adroit Relocate eval](adroit/eval/evaluate.py) · [Adroit Pen eval](adroit_pen/eval/evaluate.py) · [DexJoCo 3×50 eval](dexjoco/eval/eval_dexjoco.py) · [Reports & media](docs/media/) |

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

This codebase builds on [DINOv2](https://github.com/facebookresearch/dinov2), [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac-sim), [MuJoCo](https://mujoco.org/), [DexJoCo v1.1](https://github.com/DexJoCo/DexJoCo) (`arXiv:2605.16257`), and the Farama Foundation [Gymnasium-Robotics](https://robotics.farama.org/) / [Minari](https://minari.farama.org/) D4RL benchmarks.

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Sound-Zero.
