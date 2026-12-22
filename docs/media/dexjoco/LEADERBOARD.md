# DexJoCo v1.1 (arXiv:2605.16257) — DINO-JEPA v6 Master Leaderboard

# DexJoCo v1.1 Official 3×50 Leaderboard — `rand_full`

Official 3×50 evaluated tasks: **2 / 11** (Single-Arm: 1/6, Bimanual: 1/5, primary version: `v6.1`). Protocol: Official DexJoCo v1.1 (`arXiv:2605.16257`), 3 seeds × 50 episodes = 150 episodes/task, strict apples-to-apples cameras (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only. *(Non-official dev/diagnostic runs `< 3×50` are strictly excluded from this table and listed separately below.)*

| Task | Arm | DP-T | DP-C | ACT | π₀.₅ | GR00T-N1.5 | DECO | Coordi-π | DINO-JEPA v6.1 (Policy) | DINO-JEPA v6.1 (JEPA-MPC) | ΔSR (MPC) | vs Best Base |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Water Plant` | Single | 56.0 | 54.0 | 52.7 | 75.3 | 66.0 | **80.0** | — | 73.3 ± 9.2 | 74.0 ± 10.4 | +0.7 | -6.0 |
| Hammer Nail | Single | 18.7 | 19.3 | 22.7 | 17.3 | 38.7 | **66.0** | — | — | — | — | — |
| Fold Glasses | Single | 11.3 | 15.3 | 7.3 | 39.3 | 20.7 | **52.0** | — | — | — | — | — |
| Pinch Tongs | Single | 18.7 | 28.7 | 23.3 | 18.7 | 5.3 | **52.0** | — | — | — | — | — |
| Pick Bucket | Single | 58.7 | 68.0 | 36.0 | 78.7 | 69.3 | **88.0** | — | — | — | — | — |
| Click Mouse | Single | 25.3 | 34.7 | 48.7 | 54.7 | 74.0 | **82.0** | — | — | — | — | — |
| Photograph /B | Biman | 7.3 | 8.7 | 3.3 | 21.3 | 18.7 | **66.0** | 28.7 | — | — | — | — |
| `Unlock iPad /B` | Biman | 2.0 | 12.0 | 0.7 | 0.0 | 0.0 | **40.0** | 28.0 | 30.0 ± 8.7 | — | — | -10.0 |
| Assembly /B | Biman | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | **16.0** | 2.0 | — | — | — | — |
| Hanoi /B | Biman | 0.7 | 9.3 | 4.7 | 15.3 | 0.0 | 24.0 | **36.0** | — | — | — | — |
| Microwave /B | Biman | 21.3 | 62.7 | 50.0 | 54.7 | 42.0 | **72.0** | 66.7 | — | — | — | — |
| **Evaluated Subset (2 tasks)** | — | 29.0 | 33.0 | 26.7 | 37.6 | 33.0 | **60.0** | *28.0 (1/2)* | 51.7 | *74.0 (1/2)* | — | -8.3 |
| **Canary Subset (2/3)** | — | 29.0 | 33.0 | 26.7 | 37.6 | 33.0 | **60.0** | *28.0 (1/2)* | 51.7 | *74.0 (1/2)* | — | -8.3 |
| **Single-Arm Mean (6 tasks)** | — | 31.5 | 36.7 | 31.8 | 47.3 | 45.7 | **70.0** | — | *73.3 (1/6)* | *74.0 (1/6)* | — | — |
| **Bimanual Mean (5 tasks)** | — | 6.3 | 18.5 | 11.7 | 18.3 | 12.4 | **43.6** | 32.3 | *30.0 (1/5)* | — | — | — |
| **Overall Mean (11 tasks)** | — | 20.0 | 28.4 | 22.7 | 34.1 | 30.5 | **58.0** | *32.3 (5/11)* | *51.7 (2/11)* | *74.0 (1/11)* | — | — |

*Note: Italicized `val (k/N)` aggregate cells indicate partial task coverage (`k < N`) and are strictly excluded from full-set (`N/N`) bolding, `ΔSR`, and `vs Best Base` comparisons.*

## Paired JEPA-MPC & Diagnostics Audit (Official 3×50)

| Task | Ver | Stride | Policy SR | MPC SR | ΔSR | Rescued | Regressed | Ovr% | Plan ms | V_vis end | Fail_vis max | E_OOD max |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Water Plant | v6.1 | 4 | 73.3 ± 9.2 | 74.0 ± 10.4 | +0.7 | 12 | 11 | 29.3% | 87.7 | 0.90 | 0.19 | 1.62 |
| Unlock iPad /B | v6.1 | 2 | 30.0 ± 8.7 | — | — | — | — | 0.0% | 22.3 | 0.81 | 0.28 | 1.26 |

## Causal Sensitivity Probe Audit (Non-Privileged Compliance)

| Task | VelSens max_abs | EgoSens | WristSens | VisSens | PropSens | Vis/Prop | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Water Plant | `0.000000` | 0.067 | 0.126 | 0.171 | 0.632 | 0.27x | **PASS** |
| Unlock iPad /B | `0.000000` | 0.090 | 0.699 | 0.733 | 0.533 | 1.37x | **PASS** |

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
