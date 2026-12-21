# DINO-JEPA — 24-DoF Shadow Hand In-Hand Pen Spinning (`AdroitHandPen-v1`)

<p>
  <a href="../README.md">← Back to DINO-JEPA (English)</a> ·
  <a href="../README_ZH.md">简体中文主文档</a>
</p>

The 45.91 M parameter DINO-JEPA model controls a Shadow Hand in MuJoCo 4.2. The goal is to align a pen with a target orientation while keeping it in hand. The policy takes two RGB views and 24 joint angles, including [two wrist and 22 finger joints](configs/config.py). It receives no pen pose, target pose or joint velocities.

![Adroit Pen learning and evaluation summary](../docs/media/adroit_pen/stage1_benchmark.png)

## Model and training data

- **Vision.** The top and side cameras provide 192 × 192 RGB images. They share a DINOv2-S/14 backbone. Blocks 0–7 are frozen, while blocks 8–11 and the final normalization layer are fine-tuned.
- **Representation.** Each view contributes 49 merged patch tokens and two spatial softmax keypoint tokens. The [encoder](models/jepa_pen.py) adds one token for the current joint angles to the 102 visual tokens. The policy reads three frames of vision and the current pose, for 307 tokens in total.
- **Visual supervision.** On 56 validation episodes, the visual heads achieved 7.3 mm pen position error, 2.5° pen axis error and 2.2° target axis error. In-hand classification accuracy was 100% and failure detection accuracy was 98.1%. Mean JEPA cosine similarity was 0.965 over horizons of 1, 2, 4 and 8 steps.
- **Control.** The flow-matching policy proposes 12 actions per sequence. Training weights the first four steps by a factor of 1.5. The [controller](models/mpc_controller.py) replans every four steps and can score 20 candidates using predicted states at steps 2, 4 and 8.
- **Dataset.** The [builder](data/build_pen_dataset.py) combines 300 MuJoCo replays of Minari `D4RL/pen/expert-v2`, 35 drop or misalignment failures and 35 empty-hand or wrong-angle decoys. The 0.96 GB dataset is split by episode, stratified by trajectory subtype.

## Closed-loop results

The archived evaluation uses `stage1_best.pt` at step 4,000 after approximately 49 minutes of training on one 20 GB GPU. The local [DAPG-20 and Strict-25 rules](env/adroit_pen_dualview_env.py) require at least 20 and 25 aligned steps, respectively, within a 100-step episode. A drop is recorded independently. The D4RL score measures normalized return.

| Condition | Controller | DAPG-20 | Strict-25 | Any aligned step | D4RL score | Drop rate | Mean aligned steps | Replan |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | Policy | 13/20 (65%) | 65% | 75% | 97.9 | 5% | 46.90 | 17.0 ms |
| Nominal | MPC | 14/20 (70%) | 70% | 80% | 100.9 | 5% | 48.80 | 30.2 ms |
| Visual DR 1.0 | Policy | 14/20 (70%) | 70% | 85% | 99.9 | 0% | 48.20 | 16.3 ms |
| Visual DR 1.0 | MPC | 14/20 (70%) | 70% | 90% | 95.6 | 0% | 45.65 | 29.3 ms |
| Visual DR 1.0 | Policy | **40/50 (80%)** | 80% | 88% | 106.9 | 0% | 50.80 | 16.2 ms |
| Visual DR 1.0 | MPC | **40/50 (80%)** | 80% | 86% | 107.5 | 0% | 50.76 | 29.8 ms |
| Combined shifts (L3) | Policy | 15/30 (50%) | 50% | 56.7% | 72.2 | 3.3% | 32.47 | 15.8 ms |
| Combined shifts (L3) | MPC | 15/30 (50%) | 50% | 56.7% | 71.1 | 3.3% | 31.97 | 29.1 ms |

The 50-seed visual suite uses a different set of initial conditions from the 20-seed suite. With MPC, two additional trials succeeded and two previously successful trials failed. The [L3 evaluation](eval/stress_test.py) combines visual DR 1.5, 1.4× mass, 0.6× friction, a mid-spin impulse at step 25 and action noise with standard deviation 0.06.

## Published results on Adroit Pen

![Adroit Pen 100-demo visual encoder success rates from Theia Table 12 (left) and state-based D4RL pen-expert normalized returns from ReBRAC Table 4 (right), alongside pure-vision DINO-JEPA across Nominal, Visual DR 1.0, and L3 OOD.](../docs/media/pen_public_comparison.svg)

The left panel compares against 100-demo visual encoders from [Theia, Table 12](https://arxiv.org/pdf/2407.20179#page=20) (`68%–81%` under clean nominal rendering): DINO-JEPA sits in the same tier (`70%` nominal, `80%` with `0/50` drops under Visual DR `1.0`, `50%` under L3 5-way OOD). The right panel compares against state-based offline RL on D4RL `pen-expert` from [ReBRAC, Table 4](https://arxiv.org/pdf/2305.09836#page=6): pure-vision DINO-JEPA (`100.9` nominal, `107.5` Visual DR `1.0`) matches state-based `CQL` (`107.0`) and exceeds `BC` (`85.1`), while remaining clearly below `IQL` (`133.6`), `TD3+BC` (`146.0`), and `ReBRAC` (`154.1`). Ten-demo few-shot benchmarks such as DP3 are intentionally excluded from the bar charts; see [docs/comparisons.md](../docs/comparisons.md) for details.

## Input sensitivity and decoy trials

- In the [sensitivity probe](eval/sensitivity_probe.py), swapping the two camera streams across episodes changed actions 4.70 times as much as swapping joint angles. The ratios were 6.51 during initial grip (steps 0–10), 4.21 during rotation (15–45) and 3.17 during alignment (50–85).
- Swapping joint velocities produced zero change, consistent with the model’s input specification.
- The [visual critic](eval/stress_test.py) assigned mean failure probabilities of 0.985 and 0.671 to ten empty-hand trials and ten wrong-angle trials, respectively. Mean values were 0.071 and 0.173. The predicted in-hand probability on empty-hand trials rounded to 0.000.

## Videos and training diagnostics

- [Stage 1 training curves](../docs/media/adroit_pen/stage1_training_curves.png) · [Dual-view camera preview](../docs/media/adroit_pen/pen_cam_preview.png)
- [Clean rollout MP4](../docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS.mp4) · [Clean storyboard](../docs/media/adroit_pen/jepa_mpc_clean_ep0_s50000_PASS_strip.png)
- [Visual DR 1.0 rollout MP4](../docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS.mp4) · [Visual DR 1.0 storyboard](../docs/media/adroit_pen/jepa_mpc_dr_ep0_s50000_PASS_strip.png)
- [Paired evaluation report](../docs/media/adroit_pen/stage1_eval_report.json) · [Sensitivity probe](../docs/media/adroit_pen/sensitivity_probe.json) · [50-seed DR & L3 stress](../docs/media/adroit_pen/stress_test_report.json)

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
