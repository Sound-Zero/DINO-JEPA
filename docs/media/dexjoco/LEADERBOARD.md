# DexJoCo v1.1 (arXiv:2605.16257) — DINO-JEPA v6 Master Leaderboard

# DexJoCo v1.1 Official 3×50 Leaderboard — `rand_full`

Official 3×50 evaluated tasks: **11 / 11** (Single-Arm: 6/6, Bimanual: 5/5, primary version: `v6.2`). Protocol: Official DexJoCo v1.1 (`arXiv:2605.16257`), 3 seeds × 50 episodes = 150 episodes/task, strict apples-to-apples cameras (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only. *(Non-official dev/diagnostic runs `< 3×50` are strictly excluded from this table and listed separately below.)*

| Task | Arm | DP-T | DP-C | ACT | π₀.₅ | GR00T-N1.5 | DECO | Coordi-π | DINO-JEPA v6.2 (Policy) | DINO-JEPA v6.2 (JEPA-MPC) | ΔSR (MPC) | vs Best Base |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Water Plant` | Single | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 | **80.0** | — | 79.3 ± 2.3 | 79.3 ± 4.6 | +0.0 | -0.7 |
| `Hammer Nail` | Single | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 | **66.0** | — | 44.0 ± 5.3 | 44.7 ± 1.2 | +0.7 | -21.3 |
| `Fold Glasses` | Single | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 | **52.0** | — | 35.3 ± 3.1 | 34.0 ± 2.0 | -1.3 | -16.7 |
| `Pinch Tongs` | Single | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 | 52.0 | — | **52.7 ± 8.1** | 45.3 ± 4.2 | -7.3 | +0.7 |
| `Pick Bucket` | Single | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 | **88.0** | — | 64.0 ± 5.3 | 63.3 ± 11.7 | -0.7 | -24.0 |
| `Click Mouse` | Single | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 | **82.0** | — | 68.0 ± 7.2 | 61.3 ± 1.2 | -6.7 | -14.0 |
| `Photograph /B` | Biman | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 | **66.0** | 28.7 | 28.7 ± 5.0 | 23.3 ± 4.2 | -5.3 | -37.3 |
| `Unlock iPad /B` | Biman | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 | 40.0 | 28.0 | **50.0 ± 3.5** | 46.7 ± 4.2 | -3.3 | +10.0 |
| `Assembly /B` | Biman | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | **16.0** | 2.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 | -16.0 |
| `Hanoi /B` | Biman | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 | 24.0 | **36.0** | 2.7 ± 1.2 | 2.0 ± 2.0 | -0.7 | -33.3 |
| `Microwave /B` | Biman | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 | **72.0** | 66.7 | 30.7 ± 6.4 | 37.3 ± 2.3 | +6.7 | -34.7 |
| **Evaluated Subset (11 tasks)** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | 41.4 | 39.8 | -1.6 | -16.6 |
| **Canary Subset (3/3)** | — | 25.6 | 31.6 | 25.6 | 31.3 | 23.8 | 57.3 | *28.0 (1/3)* | **60.7** | 57.1 | -3.6 | +3.3 |
| **Single-Arm Mean (6 tasks)** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | 57.2 | 54.7 | -2.6 | -12.8 |
| **Bimanual Mean (5 tasks)** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | 22.4 | 21.9 | -0.5 | -21.2 |
| **Overall Mean (11 tasks)** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | 41.4 | 39.8 | -1.6 | -16.6 |

*Note: Italicized `val (k/N)` aggregate cells indicate partial task coverage (`k < N`) and are strictly excluded from full-set (`N/N`) bolding, `ΔSR`, and `vs Best Base` comparisons.*

## Version Progression: DINO-JEPA `v6.1` → `v6.2` → `v6.3` (Official 3×50)

### 1. `v6.2` → `v6.3_step1` → `v6.3` (Rolling Ego Planner — Bimanual Canary 3 / 3, Official 3×50)

All `v6.3` evaluations obey the exact same unmodified official DexJoCo v1.1 `rand_full` 3×50 protocol (`V=3` cameras, zero velocity inputs `VelSens == 0.000000`, checkpoints selected strictly on disjoint dev seeds `9000..9009`):

| Task (`rand_full`) | Version | Params | `EgoSens` | `WristSens` | `Vis/Prop` | `VelSens` | **Policy-Only (3×50)** | **JEPA-MPC (3×50)** | ΔSR (MPC) | Rescued / Regressed | Plan ms (Pol / MPC) | Report |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| Microwave /B | `v6.2` | 75.74M | 0.064 | 0.828 | 0.66× | `0.000000` | 30.7 ± 6.4% (46/150) | 37.3 ± 2.3% (56/150) | +6.7 | 24 / 14 | 30.8 / 98.5 | [JSON](rand_full/bimanual_microwave_cook_v62_official_3x50.json) |
| Microwave /B | `v6.3_step1` | 76.48M | **0.077** | **0.833** | 0.66× | `0.000000` | **36.0 ± 7.2%** (+5.3) | **47.3 ± 11.0%** (**+10.0**) | **+11.3** | **37 / 20** | 39.2 / 91.3 | [JSON](rand_full/v63/bimanual_microwave_cook_v63_step1_official_3x50.json) |
| Microwave /B | **`v6.3`** | 94.04M | **0.087** | 0.822 | 0.63× | `0.000000` | **39.3 ± 11.4%** (**+8.7**) | **41.3 ± 7.0%** (+4.0) | +2.0 | 19 / 16 | 42.9 / **71.8** | [JSON](rand_full/v63/bimanual_microwave_cook_v63_official_3x50.json) |
| Hanoi /B | `v6.2` | 75.74M | 0.058 | 0.548 | 0.89× | `0.000000` | 2.7 ± 1.2% (4/150) | 2.0 ± 2.0% (3/150) | -0.7 | 2 / 3 | — / 97.3 | [JSON](rand_full/bimanual_hanoi_v62_official_3x50.json) |
| Hanoi /B | `v6.3_step1` | 76.48M | **0.072** | 0.499 | 0.84× | `0.000000` | 0.7 ± 1.2% (1/150) | 1.3 ± 2.3% (2/150) | +0.7 | 1 / 0 | 18.2 / 59.0 | [JSON](rand_full/v63/bimanual_hanoi_v63_step1_official_3x50.json) |
| Hanoi /B | **`v6.3`** | 94.04M | **0.062** | 0.507 | 0.82× | `0.000000` | **4.0 ± 2.0%** (**1.5×**) | **5.3 ± 1.2%** (**2.65×**, +3.3) | **+1.3** | **6 / 4** | **18.2 / 34.1** | [JSON](rand_full/v63/bimanual_hanoi_v63_official_3x50.json) |
| Unlock iPad /B | `v6.2` | 75.74M | 0.074 | 0.610 | 0.99× | `0.000000` | 50.0 ± 3.5% (75/150) | 46.7 ± 4.2% (70/150) | -3.3 | 11 / 16 | — / 93.8 | [JSON](rand_full/bimanual_unlock_ipad_v62_official_3x50.json) |
| Unlock iPad /B | **`v6.3`** | 94.04M | **0.077** | **0.643** | **1.15×** | `0.000000` | **52.0 ± 2.0%** (**#1, +2.0**) | 44.7 ± 2.3% (67/150) | -7.3 | 10 / 21 | 32.9 / 74.6 | [JSON](rand_full/v63/bimanual_unlock_ipad_v63_official_3x50.json) |
| **3-Task Canary Mean** | `v6.2` → **`v6.3`** | — | — | — | — | **PASS** | **27.8% → 31.8% (+4.0 pp)** | **28.7% → 30.4% (+1.8 pp)** | — | — | — | — |

### 2. `v6.1` → `v6.2` Progression (Official 3×50)

| Task | `v6.1` Policy | `v6.1` MPC | `v6.2` Policy | `v6.2` MPC | ΔPolicy (v6.2−v6.1) | ΔMPC (v6.2−v6.1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water Plant | 73.3 ± 9.2 | 74.0 ± 10.4 | 79.3 ± 2.3 | 79.3 ± 4.6 | +6.0 | +5.3 |
| Hammer Nail | — | — | 44.0 ± 5.3 | 44.7 ± 1.2 | — | — |
| Fold Glasses | — | — | 35.3 ± 3.1 | 34.0 ± 2.0 | — | — |
| Pinch Tongs | — | — | 52.7 ± 8.1 | 45.3 ± 4.2 | — | — |
| Pick Bucket | — | — | 64.0 ± 5.3 | 63.3 ± 11.7 | — | — |
| Click Mouse | — | — | 68.0 ± 7.2 | 61.3 ± 1.2 | — | — |
| Photograph /B | — | — | 28.7 ± 5.0 | 23.3 ± 4.2 | — | — |
| Unlock iPad /B | 30.0 ± 8.7 | — | 50.0 ± 3.5 | 46.7 ± 4.2 | +20.0 | — |
| Assembly /B | — | — | 0.0 ± 0.0 | 0.0 ± 0.0 | — | — |
| Hanoi /B | — | — | 2.7 ± 1.2 | 2.0 ± 2.0 | — | — |
| Microwave /B | — | — | 30.7 ± 6.4 | 37.3 ± 2.3 | — | — |
| **Mean Delta (2/1 paired)** | *51.7 (2/11)* | *74.0 (1/11)* | 41.4 | 39.8 | +13.0 | +5.3 |

## Paired JEPA-MPC & Diagnostics Audit (Official 3×50)

| Task | Ver | Stride | Policy SR | MPC SR | ΔSR | Rescued | Regressed | Ovr% | Plan ms | V_vis end | Fail_vis max | E_OOD max |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Water Plant | v6.2 | 4 | 79.3 ± 2.3 | 79.3 ± 4.6 | +0.0 | 12 | 12 | 12.8% | 84.9 | 0.87 | 0.31 | 1.49 |
| Hammer Nail | v6.2 | 4 | 44.0 ± 5.3 | 44.7 ± 1.2 | +0.7 | 24 | 23 | 26.2% | 110.1 | 0.72 | 0.52 | 1.38 |
| Fold Glasses | v6.2 | 4 | 35.3 ± 3.1 | 34.0 ± 2.0 | -1.3 | 26 | 28 | 34.1% | 85.0 | 0.64 | 0.42 | 1.31 |
| Pinch Tongs | v6.2 | 4 | 52.7 ± 8.1 | 45.3 ± 4.2 | -7.3 | 26 | 37 | 32.6% | 105.5 | 0.60 | 0.38 | 1.34 |
| Pick Bucket | v6.2 | 4 | 64.0 ± 5.3 | 63.3 ± 11.7 | -0.7 | 24 | 25 | 25.6% | 105.1 | 0.74 | 0.41 | 1.40 |
| Click Mouse | v6.2 | 2 | 68.0 ± 7.2 | 61.3 ± 1.2 | -6.7 | 22 | 32 | 35.9% | 95.0 | 0.82 | 0.44 | 1.41 |
| Photograph /B | v6.2 | 4 | 28.7 ± 5.0 | 23.3 ± 4.2 | -5.3 | 14 | 22 | 18.8% | 99.5 | 0.71 | 0.48 | 1.24 |
| Unlock iPad /B | v6.2 | 2 | 50.0 ± 3.5 | 46.7 ± 4.2 | -3.3 | 11 | 16 | 17.8% | 93.8 | 0.82 | 0.37 | 1.24 |
| Assembly /B | v6.2 | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | +0.0 | 0 | 0 | 16.2% | 94.8 | 0.50 | 0.67 | 1.23 |
| Hanoi /B | v6.2 | 4 | 2.7 ± 1.2 | 2.0 ± 2.0 | -0.7 | 2 | 3 | 11.4% | 97.3 | 0.62 | 0.34 | 0.99 |
| Microwave /B | v6.2 | 4 | 30.7 ± 6.4 | 37.3 ± 2.3 | +6.7 | 24 | 14 | 19.7% | 98.5 | 0.74 | 0.31 | 1.22 |

## Causal Sensitivity Probe Audit (Non-Privileged Compliance)

| Task | VelSens max_abs | EgoSens | WristSens | VisSens | PropSens | Vis/Prop | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Water Plant | `0.000000` | 0.090 | 0.361 | 0.418 | 0.568 | 0.74x | **PASS** |
| Hammer Nail | `0.000000` | 0.145 | 0.814 | 0.855 | 0.659 | 1.30x | **PASS** |
| Fold Glasses | `0.000000` | 0.138 | 0.685 | 0.716 | 0.699 | 1.03x | **PASS** |
| Pinch Tongs | `0.000000` | 0.089 | 0.530 | 0.566 | 0.461 | 1.23x | **PASS** |
| Pick Bucket | `0.000000` | 0.095 | 1.028 | 1.052 | 0.971 | 1.08x | **PASS** |
| Click Mouse | `0.000000` | 0.126 | 0.512 | 0.559 | 0.446 | 1.25x | **PASS** |
| Photograph /B | `0.000000` | 0.079 | 0.626 | 0.651 | 0.533 | 1.22x | **PASS** |
| Unlock iPad /B | `0.000000` | 0.074 | 0.610 | 0.617 | 0.621 | 0.99x | **PASS** |
| Assembly /B | `0.000000` | 0.076 | 1.047 | 1.056 | 0.818 | 1.29x | **PASS** |
| Hanoi /B | `0.000000` | 0.058 | 0.548 | 0.566 | 0.638 | 0.89x | **PASS** |
| Microwave /B | `0.000000` | 0.064 | 0.828 | 0.848 | 1.282 | 0.66x | **PASS** |

## Diagnostic / Dev Runs (Non-Official, < 3×50 Episodes — Excluded from Official Table)

| File | Task | Ver | Budget | Policy SR | MPC SR | ΔSR | Ovr% | Plan ms | ODE / Anchor |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `water_plant_v1_dev20.json` | Water Plant | v6.0 | 1×20=20 | 40.0 ± 0.0 | 50.0 ± 0.0 | +10.0 | 17.2% | 56.0 | mid / zeros |

---

# DexJoCo v1.1 Official 3×50 Leaderboard — `rand_obj`

Official 3×50 evaluated tasks: **0 / 11** (Single-Arm: 0/6, Bimanual: 0/5, primary version: `v6`). Protocol: Official DexJoCo v1.1 (`arXiv:2605.16257`), 3 seeds × 50 episodes = 150 episodes/task, strict apples-to-apples cameras (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only. *(Non-official dev/diagnostic runs `< 3×50` are strictly excluded from this table and listed separately below.)*

| Task | Arm | DP-T | DP-C | ACT | π₀.₅ | GR00T-N1.5 | DECO | Coordi-π | DINO-JEPA v6 (Policy) | DINO-JEPA v6 (JEPA-MPC) | ΔSR (MPC) | vs Best Base |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Water Plant | Single | 84.0 | 63.3 | 47.3 | **88.7** | 72.7 | 88.0 | — | — | — | — | — |
| Hammer Nail | Single | 81.3 | 58.7 | 50.0 | **84.7** | 67.3 | 68.0 | — | — | — | — | — |
| Fold Glasses | Single | 53.3 | 54.0 | 47.3 | **72.0** | 27.3 | 50.0 | — | — | — | — | — |
| Pinch Tongs | Single | 22.7 | **57.3** | 31.3 | 24.0 | 12.7 | 46.0 | — | — | — | — | — |
| Pick Bucket | Single | 83.3 | 70.0 | 64.0 | **84.0** | 72.0 | 80.0 | — | — | — | — | — |
| Click Mouse | Single | 62.0 | 74.0 | 61.3 | 64.7 | 85.3 | **90.0** | — | — | — | — | — |
| Photograph /B | Biman | 56.7 | 24.0 | 7.3 | 56.7 | 40.7 | **76.0** | 72.0 | — | — | — | — |
| Unlock iPad /B | Biman | 8.0 | **52.0** | 9.3 | 12.0 | 12.7 | 40.0 | **52.0** | — | — | — | — |
| Assembly /B | Biman | 4.7 | 3.3 | 0.0 | 5.3 | 0.7 | 0.0 | **7.3** | — | — | — | — |
| Hanoi /B | Biman | 24.7 | 12.7 | 6.0 | 15.3 | 0.7 | 18.0 | **48.7** | — | — | — | — |
| Microwave /B | Biman | 73.3 | 54.0 | 66.0 | 70.0 | 50.7 | 64.0 | **76.7** | — | — | — | — |
| **Single-Arm Mean (6 tasks)** | — | 64.4 | 62.9 | 50.2 | 69.7 | 56.2 | **70.3** | — | — | — | — | — |
| **Bimanual Mean (5 tasks)** | — | 33.5 | 29.2 | 17.7 | 31.9 | 21.1 | 39.6 | **51.3** | — | — | — | — |
| **Overall Mean (11 tasks)** | — | 50.4 | 47.6 | 35.4 | 52.5 | 40.3 | **56.4** | *51.3 (5/11)* | — | — | — | — |

*Note: Italicized `val (k/N)` aggregate cells indicate partial task coverage (`k < N`) and are strictly excluded from full-set (`N/N`) bolding, `ΔSR`, and `vs Best Base` comparisons.*

---
