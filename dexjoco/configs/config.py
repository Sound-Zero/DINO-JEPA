"""Frozen shared contract for Strictly Compliant DexJoCo (`arXiv:2605.16257`, v1.1) DINO-JEPA v6 Benchmarking.

Compliance Invariants Enforced Globally:
1. Official Dataset: `DexJoCo/DexJoCo-Datasets-v1.1` (`rand_obj` & `rand_full`, 100 demos/task, 50 Hz, quat `wxyz`).
2. Strict Apples-to-Apples Camera Protocol (matches Table 2, Coordi-pi, DECO):
   - Single-arm (6 tasks): EXACTLY 2 cameras `("ego", "wrist")` (excludes unrandomized `ego_left`/`ego_right`!).
   - Bimanual  (5 tasks): EXACTLY 3 cameras `("ego", "wrist_left", "wrist_right")`.
3. Strict Non-Privileged Policy Inputs:
   - Allowed: multi-view RGB + static proprioception `agent_pos` (23D single-arm / 46D bimanual -> encoded as 25D/50D
     with 6D rotation & canonicalized left-hand finger order).
   - Forbidden: object poses/velocities, joint velocities (`VelSens == 0.00000`), contact forces, tactile sensors.
4. Official Evaluation Protocol:
   - Unmodified official DexJoCo MuJoCo environments (`offsamples=0`, `640x640`, `action_format="quaternion"`).
   - 3 independent random seeds (`0, 1, 2`) x 50 episodes per seed = 150 episodes per `(task, regime)` -> mean +/- std.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT_ROOT.parent
DEXJOCO_REPO_SRC = BENCHMARK_ROOT / "dexjoco" / "dexjoco1" / "src"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RAW_HF_DIR = BENCHMARK_ROOT / "datasets_v1.1_hf"
CACHE_DIR = BENCHMARK_ROOT / "datasets_v1.1_cache"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
EVAL_DIR = OUTPUTS_DIR / "eval"
VIDEO_DIR = OUTPUTS_DIR / "videos"

HF_DATASET_REPO = "DexJoCo/DexJoCo-Datasets-v1.1"

# Local DINOv2-S/14 hub cache & vendor fallback
DINOV2_HUB_CACHE = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
_SIM_ROOT = BENCHMARK_ROOT.parent
DEPLOY_VENDOR_DINO = _SIM_ROOT / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local"

SINGLE_ARM_TASKS: Tuple[str, ...] = (
    "water_plant",
    "hammer_nail",
    "fold_glasses",
    "pinch_tongs",
    "pick_bucket",
    "click_mouse",
)

BIMANUAL_TASKS: Tuple[str, ...] = (
    "bimanual_photograph",
    "bimanual_unlock_ipad",
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
)

ALL_TASKS: Tuple[str, ...] = SINGLE_ARM_TASKS + BIMANUAL_TASKS

# 3-Task Canary Suite for fast architectural iteration (covers single-arm tool-use, bimanual rand-full fragility, fine contact)
CANARY_TASKS: Tuple[str, ...] = (
    "water_plant",
    "bimanual_unlock_ipad",
    "pinch_tongs",
)


@dataclass(frozen=True)
class TaskSpec:
    task: str
    paper_name: str
    bimanual: bool
    cameras: Tuple[str, ...]
    raw_state_dim: int       # 23 single-arm, 46 bimanual (wxyz quat)
    raw_action_dim: int      # 23 single-arm, 46 bimanual (wxyz quat)
    internal_arm_dim: int    # 25 per arm: rel_pos(3) + rel_rot6d(6) + rel_fingers(16)
    internal_action_dim: int # 25 single-arm, 50 bimanual
    internal_prop_dim: int   # 25 single-arm, 50 bimanual: pos(3) + rot6d(6) + fingers(16) per arm
    max_episode_steps: int
    recommended_stride: int


TASK_SPECS: Dict[str, TaskSpec] = {
    "water_plant": TaskSpec("water_plant", "Water Plant", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1000, 4),
    "hammer_nail": TaskSpec("hammer_nail", "Hammer Nail", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1000, 4),
    "fold_glasses": TaskSpec("fold_glasses", "Fold Glasses", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1200, 4),
    "pinch_tongs": TaskSpec("pinch_tongs", "Pinch Tongs", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1000, 4),
    "pick_bucket": TaskSpec("pick_bucket", "Pick Bucket", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1200, 4),
    "click_mouse": TaskSpec("click_mouse", "Click Mouse", False, ("ego", "wrist"), 23, 23, 25, 25, 25, 1200, 2),
    "bimanual_photograph": TaskSpec("bimanual_photograph", "Photograph /B", True, ("ego", "wrist_left", "wrist_right"), 46, 46, 25, 50, 50, 1000, 4),
    "bimanual_unlock_ipad": TaskSpec("bimanual_unlock_ipad", "Unlock iPad /B", True, ("ego", "wrist_left", "wrist_right"), 46, 46, 25, 50, 50, 1200, 2),
    "bimanual_assembly": TaskSpec("bimanual_assembly", "Assembly /B", True, ("ego", "wrist_left", "wrist_right"), 46, 46, 25, 50, 50, 1500, 2),
    "bimanual_hanoi": TaskSpec("bimanual_hanoi", "Hanoi /B", True, ("ego", "wrist_left", "wrist_right"), 46, 46, 25, 50, 50, 1500, 4),
    "bimanual_microwave_cook": TaskSpec("bimanual_microwave_cook", "Microwave /B", True, ("ego", "wrist_left", "wrist_right"), 46, 46, 25, 50, 50, 1100, 4),
}


def get_task_spec(task: str) -> TaskSpec:
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown DexJoCo task {task!r}. Valid: {list(TASK_SPECS.keys())}")
    return TASK_SPECS[task]


# Verified Official Table 2 Baselines (`arXiv:2605.16257`, 3 seeds x 50 eps = 150 eps/task) + Coordi-pi + DECO
OFFICIAL_TABLE2_RAND_OBJ: Dict[str, Dict[str, float]] = {
    "water_plant":             {"DP-T": 84.0, "DP-C": 63.3, "ACT": 47.3, "Pi0.5": 88.7, "GR00T-N1.5": 72.7, "DECO": 88.0},
    "hammer_nail":             {"DP-T": 81.3, "DP-C": 58.7, "ACT": 50.0, "Pi0.5": 84.7, "GR00T-N1.5": 67.3, "DECO": 68.0},
    "fold_glasses":            {"DP-T": 53.3, "DP-C": 54.0, "ACT": 47.3, "Pi0.5": 72.0, "GR00T-N1.5": 27.3, "DECO": 50.0},
    "pinch_tongs":             {"DP-T": 22.7, "DP-C": 57.3, "ACT": 31.3, "Pi0.5": 24.0, "GR00T-N1.5": 12.7, "DECO": 46.0},
    "pick_bucket":             {"DP-T": 83.3, "DP-C": 70.0, "ACT": 64.0, "Pi0.5": 84.0, "GR00T-N1.5": 72.0, "DECO": 80.0},
    "click_mouse":             {"DP-T": 62.0, "DP-C": 74.0, "ACT": 61.3, "Pi0.5": 64.7, "GR00T-N1.5": 85.3, "DECO": 90.0},
    "bimanual_photograph":     {"DP-T": 56.7, "DP-C": 24.0, "ACT":  7.3, "Pi0.5": 56.7, "GR00T-N1.5": 40.7, "DECO": 76.0, "Coordi-pi": 72.0},
    "bimanual_unlock_ipad":    {"DP-T":  8.0, "DP-C": 52.0, "ACT":  9.3, "Pi0.5": 12.0, "GR00T-N1.5": 12.7, "DECO": 40.0, "Coordi-pi": 52.0},
    "bimanual_assembly":       {"DP-T":  4.7, "DP-C":  3.3, "ACT":  0.0, "Pi0.5":  5.3, "GR00T-N1.5":  0.7, "DECO":  0.0, "Coordi-pi":  7.3},
    "bimanual_hanoi":          {"DP-T": 24.7, "DP-C": 12.7, "ACT":  6.0, "Pi0.5": 15.3, "GR00T-N1.5":  0.7, "DECO": 18.0, "Coordi-pi": 48.7},
    "bimanual_microwave_cook": {"DP-T": 73.3, "DP-C": 54.0, "ACT": 66.0, "Pi0.5": 70.0, "GR00T-N1.5": 50.7, "DECO": 64.0, "Coordi-pi": 76.7},
}

OFFICIAL_TABLE2_RAND_FULL: Dict[str, Dict[str, float]] = {
    "water_plant":             {"DP-T": 56.0, "DP-C": 54.0, "ACT": 52.7, "Pi0.5": 75.3, "GR00T-N1.5": 66.0, "DECO": 80.0},
    "hammer_nail":             {"DP-T": 18.7, "DP-C": 19.3, "ACT": 22.7, "Pi0.5": 17.3, "GR00T-N1.5": 38.7, "DECO": 66.0},
    "fold_glasses":            {"DP-T": 11.3, "DP-C": 15.3, "ACT":  7.3, "Pi0.5": 39.3, "GR00T-N1.5": 20.7, "DECO": 52.0},
    "pinch_tongs":             {"DP-T": 18.7, "DP-C": 28.7, "ACT": 23.3, "Pi0.5": 18.7, "GR00T-N1.5":  5.3, "DECO": 52.0},
    "pick_bucket":             {"DP-T": 58.7, "DP-C": 68.0, "ACT": 36.0, "Pi0.5": 78.7, "GR00T-N1.5": 69.3, "DECO": 88.0},
    "click_mouse":             {"DP-T": 25.3, "DP-C": 34.7, "ACT": 48.7, "Pi0.5": 54.7, "GR00T-N1.5": 74.0, "DECO": 82.0},
    "bimanual_photograph":     {"DP-T":  7.3, "DP-C":  8.7, "ACT":  3.3, "Pi0.5": 21.3, "GR00T-N1.5": 18.7, "DECO": 66.0, "Coordi-pi": 28.7},
    "bimanual_unlock_ipad":    {"DP-T":  2.0, "DP-C": 12.0, "ACT":  0.7, "Pi0.5":  0.0, "GR00T-N1.5":  0.0, "DECO": 40.0, "Coordi-pi": 28.0},
    "bimanual_assembly":       {"DP-T":  0.0, "DP-C":  0.0, "ACT":  0.0, "Pi0.5":  0.0, "GR00T-N1.5":  1.3, "DECO": 16.0, "Coordi-pi":  2.0},
    "bimanual_hanoi":          {"DP-T":  0.7, "DP-C":  9.3, "ACT":  4.7, "Pi0.5": 15.3, "GR00T-N1.5":  0.0, "DECO": 24.0, "Coordi-pi": 36.0},
    "bimanual_microwave_cook": {"DP-T": 21.3, "DP-C": 62.7, "ACT": 50.0, "Pi0.5": 54.7, "GR00T-N1.5": 42.0, "DECO": 72.0, "Coordi-pi": 66.7},
}


@dataclass
class DexJoCoModelConfig:
    """DINO-JEPA v6.2 Architecture Config (supports single-arm V=2 / 25D & bimanual V=3 / 50D; 100% v6.0/v6.1 backward-compat)."""
    bimanual: bool = False
    img_size: int = 224                  # 16x16 patches for DINOv2-S/14
    dino_img_size: int = 224
    vit_dim: int = 384
    use_lora: bool = True                # Frozen DINOv2-S/14 blocks 0..7 + LoRA on blocks 8..11
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_start_block: int = 8            # Blocks 0..7 strictly frozen (shared prefix!); LoRA on blocks 8..11
    use_multiscale_dino: bool = True     # Free blk7 + blk11 zero-init per-view fusion (millimeter edge fidelity!)
    use_blk3_wrist: bool = True          # v6.2: Free blk3 + blk7 + blk11 on wrist ONLY (ego stays texture-invariant!)
    use_wrist_fine_stem: bool = True     # v6.2: Zero-BN 224->56->28x28 WristFineStem (8px/cell!) -> 28x28 SpatialSoftmax + 16x16 fusion
    use_fine_wrist_kv: bool = True       # v6.2: Current-frame t full 16x16 fine wrist side-stream in policy_dit KV ONLY (Z_vis stays 8x8!)
    spatial_grid: int = 8                # 2x2 Swin merge: 16x16 -> 8x8 = 64 tokens/view (JEPA predictor & history)
    ego_sem_tokens: int = 2              # Learned attention-pooled semantic tokens on ego (NO absolute cell_xy!)
    wrist_kp_tokens: int = 8             # v6.2: 8 fine keypoint tokens/wrist (v6.1 ckpts override to 4)
    num_kp: int = 64                     # v6.2: 64 2D keypoints per wrist view over 28x28/16x16 grid (v6.1 ckpts override to 32)
    ego_dropout_prob: float = 0.25       # Manipulation-phase stochastic ego dropout (forces wrist autonomy!)
    ego_dropout_early_prob: float = 0.05 # Low early-reach ego dropout (prog < 0.25 needs global ego localization!)
    latent_dim: int = 256                # JEPA & visual token dimension
    policy_dim: int = 384                # Coordi-pi Interleaved Flow-Matching DiT width
    spatial_mixer_depth: int = 2
    spatial_heads: int = 4
    arm_dim: int = 25                    # Internal per-arm dim: pos(3) + rot6d(6) + fingers(16)
    context_len: int = 4                 # Geometric multi-timescale visual context
    context_offsets: Tuple[int, ...] = (-64, -24, -6, 0)  # v6.2: 1.28s direct span + 0.12s crisp velocity (v6.1: -18,-9,-3,0)
    jepa_horizons: Tuple[int, ...] = (2, 8, 16, 32)  # 0.04s, 0.16s, 0.32s, 0.64s at 50 Hz
    chunk_len: int = 32                  # 0.64 s action chunk at 50 Hz
    action_blocks: int = 8               # 8 causal action tokens (4 steps/block) for JEPA predictor cross-attn
    pred_depth: int = 6
    pred_heads: int = 4
    pred_dropout: float = 0.10
    policy_depth: int = 6
    policy_heads: int = 6                # 384 / 6 = 64 head_dim -> 32d seq RoPE + 32d timestep RoPE!
    policy_dropout: float = 0.10
    proj_hidden: int = 1024
    ode_steps: int = 8                   # 8 shifted-Euler steps (8 NFE, fine near tau=0!)
    ode_method: str = "shifted_euler"
    time_shift_mu: float = 0.65
    use_episodic_mem: bool = True        # Online EMA pure-visual summary token z_mem (PRE-mixer Z_vis space!)
    episodic_mem_decay: float = 0.96
    use_quadrant_wrist_mem: bool = True  # v6.2: Exact 3-scale (0.35s/1.4s/4.6s) causal frozen-blk7 2x2-quadrant wrist memory (3 KV tokens)
    quadrant_mem_gammas: Tuple[float, ...] = (0.960, 0.990, 0.997)
    quadrant_mem_noise_std: float = 0.05
    quadrant_mem_drop_prob: float = 0.15
    use_mmdit_lite: bool = True          # v6.2: Top 3 DiT layers run DECO-style joint bidirectional [compact_wrist_t, action] self-attn
    mmdit_start_layer: int = 3
    use_norm_balanced_adaln: bool = True # v6.2: RMSNorm(c_vis) + gamma_p*RMSNorm(c_prop) + per-wrist RMSNorm + cross_gate_init=0.25
    policy_prop_noise_std: float = 0.03  # v6.2: Mild uncompensated jitter (dataset already injects exact compensated 1.5mm co-jitter!)
    policy_prop_drop_prob: float = 0.20  # v6.2: Tied single prop_drop_mask across wrist_film_mlp & policy_dit AdaLN
    vis_drop_prob: float = 0.10          # v6.2: Mutually exclusive visual dropout ([NULL_VIS]) unlocking True Visual-CFG!
    use_dual_v_vis: bool = True          # v6.2: Empty-hand-proof V_vis = softmin_beta(V_wrist(zw), V_joint(zv, zw))
    dual_v_softmin_beta: float = 8.0
    decouple_policy_prop_kv: bool = True # DECO Table 7: proprio strictly via AdaLN, ZERO proprio tokens in KV!
    use_grad_checkpoint: bool = True     # Token-aware high thresholds (DINO M>640, Pred B_eff*N_tok>18000)
    goal_bank_size: int = 100            # Multi-modal wrist terminal goal bank (100 expert demos)
    # v6.3 Step 1: 3-scale slow-decay causal ego memory (1.5s / 5s / 15s at 50 Hz)
    use_ego_mem: bool = False
    ego_mem_gammas: Tuple[float, ...] = (0.9867, 0.9960, 0.9987)
    ego_mem_noise_std: float = 0.05
    ego_mem_drop_prob: float = 0.10
    # v6.3 Step 2: 4L Rolling Ego Planner on frozen DINOv2 blk11 4x4 ego grids -> Plan-Conditioned Wrist Flow-IDM
    use_rolling_ego_planner: bool = False
    ego_plan_grid: int = 4
    ego_plan_near_horizons: Tuple[int, ...] = (4, 8, 16, 32)
    ego_plan_far_horizons: Tuple[int, ...] = (64, 128, 192)
    ego_plan_dim: int = 384
    ego_plan_depth: int = 4
    ego_plan_heads: int = 6
    ego_plan_dropout: float = 0.10
    ego_plan_tau_start: Tuple[float, ...] = (0.65, 0.45, 0.30, 0.18, 0.09, 0.03, 0.00)
    ego_plan_tau_end: Tuple[float, ...] = (1.00, 0.72, 0.50, 0.34, 0.20, 0.10, 0.04)
    ego_plan_drop_prob: float = 0.15

    @property
    def num_arms(self) -> int:
        return 2 if self.bimanual else 1

    @property
    def num_views(self) -> int:
        return 3 if self.bimanual else 2  # (ego, wrist) or (ego, wrist_left, wrist_right)

    @property
    def num_wrist_views(self) -> int:
        return 2 if self.bimanual else 1

    @property
    def action_dim(self) -> int:
        return self.arm_dim * self.num_arms  # 25 single-arm, 50 bimanual

    @property
    def static_dim(self) -> int:
        return self.arm_dim * self.num_arms  # 25 single-arm, 50 bimanual (ZERO velocity!)

    @property
    def ego_tokens(self) -> int:
        return self.spatial_grid * self.spatial_grid + self.ego_sem_tokens  # 64 + 2 = 66

    @property
    def wrist_tokens_per_view(self) -> int:
        return self.spatial_grid * self.spatial_grid + self.wrist_kp_tokens  # 64 + 4 = 68

    @property
    def num_vis_tokens(self) -> int:
        # Single-arm: 66 + 68 = 134; Bimanual: 66 + 2*68 = 202
        return self.ego_tokens + self.num_wrist_views * self.wrist_tokens_per_view

    @property
    def num_prop_tokens(self) -> int:
        return self.num_arms  # 1 token per arm

    @property
    def num_latent_tokens(self) -> int:
        return self.num_vis_tokens + self.num_prop_tokens


@dataclass
class DexJoCoMPCConfig:
    num_candidates: int = 16
    ode_steps: int = 8
    ode_method: str = "shifted_euler"    # 8 shifted-Euler steps (fine near tau=0!) or "midpoint" (5 steps)
    time_shift_mu: float = 0.65
    anchor_mode: str = "shell_iid"       # Unbiased on-shell N(0,I) per replan (proven +60% over zeros, +70% over shell_fixed!)
    consensus_m: int = 4                 # v6.2: Zero-lag M=4 on-shell medoid/trimmed-SE(3) consensus at frame t (1=disabled)
    consensus_trim_frac: float = 0.75    # Keep closest ceil(0.75*M) chunks around medoid in k=0..7
    visual_cfg_scale: float = 1.0        # v6.2: Visual-CFG w_0 >= 1.0 with sin(pi*tau) taper (1.0=off; sweep 1.25-1.45 on v6.2)
    proprio_attenuate_alpha: float = 0.0 # Optional zero-retrain proprio attenuation (0.0=off)
    warm_start_k: int = 4
    warm_start_rho: float = 0.20         # Tighter spherical warm-start on N(0,I) shell for precision contact
    explore_rho: float = 0.35            # v6.2: Tighter precision exploration sphere (avoids mode jumps!)
    rescue_explore_rho: float = 0.75     # v6.2: Wider global escape sphere ONLY during active stall/failure rescue
    warm_start_sigma: float = 0.05       # Legacy compat alias
    explore_sigma: float = 0.12          # Structured candidate perturbation amplitude
    micro_tcp_shift_m: float = 0.004     # v6.2: +/- 4mm wrist-plane micro-TCP structured candidates
    struct_k: int = 5                    # 2 speed-warp, 1 micro-TCP, 1 finger-squeeze, 1 smooth-bimanual
    exec_stride: int = 4                 # 12.5 Hz replanning at 50 Hz (override to 2 for precision tasks!)
    temporal_ensemble_decay: float = 0.30 # Exact SE(3)xR^16 exponential temporal ensembling
    mpc_horizons: Tuple[int, ...] = (8, 16, 32)
    horizon_weights: Tuple[float, ...] = (0.20, 0.35, 0.45)
    # Task-agnostic pure-visual composite score weights
    w_dv: float = 0.80                   # Pairwise progress-delta dV_vis(Z_t, Z_hat_{t+h})
    w_val: float = 0.70                  # Monotonic progress critic V_vis(Z_hat_{t+h})
    w_goal: float = 0.25                 # Multi-modal wrist goal-bank similarity (gated by goal_v_gate)
    goal_v_gate: float = 0.60            # Apply terminal wrist goal bonus only when V_vis > 0.60
    w_fail: float = 2.50                 # Fail_vis + lambda_ood * E_OOD_excess penalty
    lambda_ood: float = 0.50
    ood_excess_thresh: float = 1.0       # Hinge excess: zero OOD penalty inside 95th/99th percentile!
    w_smooth: float = 0.12
    override_margin: float = 0.40        # v6.2: High-confidence conservative margin
    stall_dv_thresh: float = 0.02        # Persistent stall threshold
    stall_seconds: float = 0.50          # v6.2: Wall-clock stall timer -> ceil(0.50/(stride*0.02)) = 13 @ stride=2, 6 @ stride=4!
    stall_streak_thresh: int = 6         # Fallback replan streak (overridden by wall-clock stall_seconds when > 0!)
    rescue_only_gate: bool = True        # v6.2: Zero unprompted OVERRIDE on healthy taps -> Regressed -> 0!
    fail_trigger_thresh: float = 0.42    # Genuine failure rescue trigger (calibrated to dual-branch Fail_vis)
    ood_trigger_thresh: float = 1.85     # v6.2: Calibrated to Stage-2 predicted Z_hat_pos p99!
    max_fail_increase: float = 0.02
    policy_only: bool = False


@dataclass
class DexJoCoTrainConfig:
    stage1_steps: int = 8000             # High-throughput convergence (~1.0 it/s)
    stage2_steps: int = 1200             # Frozen encoder+policy counterfactual critic calibration
    batch_size: int = 32                 # Fits comfortably under 15 GB VRAM on 20 GB GPU (V=2); use 24 for V=3
    grad_accum: int = 1                  # Effective batch = 32
    warmup_steps: int = 400
    lr: float = 3e-4
    min_lr: float = 1e-5
    lora_lr: float = 1e-4
    stage2_lr: float = 1e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    num_workers: int = 0                 # Windows RAM-cached JPEG store
    log_every: int = 100
    eval_every: int = 1000
    save_every: int = 3000
    seed: int = 42
    # v6.2 Group-balanced & front-loaded relative action loss weights (cures O(k^2) k=0..3 starvation!)
    w_pos: float = 3.5
    w_rot6d: float = 2.0
    w_finger: float = 1.5
    fm_step_base: float = 0.35
    fm_step_amp: float = 3.15
    fm_step_tau: float = 5.0
    fm_vel_weight: float = 1.50          # Stationary-variance 1st-diff velocity loss over k=0..11
    fm_init_weight: float = 0.50         # Initial-step k=0 precision continuity loss
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "fm": 2.50,
            "jepa_fine": 1.00,
            "jepa_multi": 0.60,
            "macro": 0.50,
            "act_sens": 0.25,
            "view_inv": 0.15,
            "sigreg": 0.008,
            "sadl": 0.08,
            "vicreg_var": 0.20,
            "v_prog": 0.40,
            "dv_delta": 0.30,
            "fail_aux": 0.35,
            "idm": 0.25,
            "ego_plan": 1.00,
        }
    )
