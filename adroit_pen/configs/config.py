"""Shared configuration contract for Adroit-Pen DINO-JEPA v5 (24-DoF Shadow Hand In-Hand Pen Spinning)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_DIR = OUTPUTS_DIR / "dataset" / "adroit_pen"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
EVAL_DIR = OUTPUTS_DIR / "eval"
VIDEO_DIR = OUTPUTS_DIR / "videos"

# Local DINOv2-S/14 hub cache & fallback vendor dir
DINOV2_HUB_CACHE = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
DEPLOY_VENDOR_DINO = PROJECT_ROOT.parent / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local"


@dataclass
class EnvConfig:
    env_id: str = "AdroitHandPen-v1"
    img_size: int = 192
    action_dim: int = 24          # 24-DoF Shadow Hand ONLY (2D wrist + 22D fingers in [-1, 1])
    static_dim: int = 24          # qpos[0:24] ONLY — NO qvel, NO pen pose, NO target pose!
    vel_dim: int = 24             # qvel[0:24] — stored for VelSens == 0 audit ONLY, NEVER fed to policy!
    proprio_dim: int = 48         # static_dim (24) + vel_dim (24)
    max_episode_steps: int = 100  # Official AdroitHandPen-v1 horizon
    goal_dist_thresh: float = 0.075
    orien_sim_thresh: float = 0.95
    dapg_success_steps: int = 20  # Official DAPG/D4RL pen success criterion (>= 20 aligned steps)
    strict_success_steps: int = 25
    drop_z_thresh: float = 0.075
    d4rl_random_score: float = 96.262799
    d4rl_expert_score: float = 3076.8331017826877
    top_cam_name: str = "pen_top"
    side_cam_name: str = "pen_side"
    rel_spatial_scale: float = 0.15  # 1.0 unit = 15 cm for palm-relative pen position supervision

    @property
    def wrist_cam_name(self) -> str:
        return self.side_cam_name


@dataclass
class ModelConfig:
    img_size: int = 192
    dino_img_size: int = 196      # 14 * 14 patches for DINOv2-S/14
    vit_dim: int = 384
    freeze_dino_blocks: int = 8   # Freeze blocks 0..7, finetune blocks 8..11 + norm
    spatial_grid: int = 7         # Lossless 2x2 Swin: 14x14 -> 7x7 (49 tok/view) + 2 Spatial-Softmax KP = 100 vis + 2 proprio = 102
    num_kp: int = 16
    latent_dim: int = 256
    spatial_mixer_depth: int = 2
    spatial_heads: int = 4
    static_dim: int = 24
    vel_dim: int = 24
    proprio_dim: int = 48
    # Anti-copycat causal-confusion guard for FlowMatchingPolicyDiT
    policy_prop_noise_std: float = 0.25
    policy_prop_drop_prob: float = 0.20
    # Multi-horizon JEPA Predictor (6L over all 102 tokens)
    pred_depth: int = 6
    pred_heads: int = 4
    pred_dropout: float = 0.08
    # Flow-Matching Action-Chunking DiT
    action_dim: int = 24
    chunk_len: int = 12
    exec_stride: int = 4
    context_len: int = 3
    policy_depth: int = 6
    policy_heads: int = 4
    policy_dropout: float = 0.03
    proj_hidden: int = 1024
    ode_steps: int = 8
    jepa_horizons: Tuple[int, ...] = (1, 2, 4, 8)  # Dense short-horizon dynamics for fast 100-step pen spinning

    @property
    def num_vis_tokens_per_view(self) -> int:
        return self.spatial_grid * self.spatial_grid

    @property
    def num_vis_tokens(self) -> int:
        return 2 * (self.num_vis_tokens_per_view + 2)  # 102 (49 Swin + 2 KP per view)

    @property
    def num_latent_tokens(self) -> int:
        return self.num_vis_tokens + 1  # 103 (102 visual + 1 static_prop)


@dataclass
class MPCConfig:
    num_candidates: int = 20
    ode_steps: int = 8
    lookahead_macro_steps: int = 2
    lookahead_ode_steps: int = 4
    warm_start_k: int = 4
    warm_start_sigma: float = 0.07
    explore_sigma: float = 0.14
    exec_stride: int = 4
    # Visual-grounded composite latent score weights
    w_val1: float = 0.55
    w_val2: float = 0.90
    w_fail: float = 3.20
    w_in_hand: float = 0.65       # Penalize dropping pen / reward keeping pen securely in hand
    w_orien: float = 0.60         # Reward visual pen-to-target orientation alignment
    w_goal: float = 0.10
    w_smooth: float = 0.15
    override_margin: float = 0.10
    fail_trigger_thresh: float = 0.22
    policy_only: bool = False

    @property
    def mpc_num_candidates(self) -> int:
        return self.num_candidates

    @property
    def mpc_exec_stride(self) -> int:
        return self.exec_stride

    @property
    def w_grasp(self) -> float:
        return self.w_in_hand


@dataclass
class TrainConfig:
    max_steps: int = 4000
    batch_size: int = 32
    warmup_steps: int = 300
    sharpen_start_step: int = 2500
    lr: float = 3e-4
    min_lr: float = 1e-5
    dino_lr: float = 3e-5
    vis_lr_mult: float = 0.10     # dino_lr / lr = 3e-5 / 3e-4
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.997
    num_workers: int = 0          # Safe & fast on Windows with memmap
    log_every: int = 50
    eval_every: int = 500
    save_every: int = 1000
    seed: int = 42
    mpc_num_candidates: int = 20
    mpc_exec_stride: int = 4
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "jepa_fine": 1.00,
            "jepa_multi": 0.60,
            "macro": 0.50,
            "sigreg": 0.008,
            "sadl": 0.08,
            "vicreg_var": 0.20,
            "fm": 2.50,
            "aux": 0.60,
        }
    )

    @property
    def total_steps(self) -> int:
        return self.max_steps

    @property
    def val_every(self) -> int:
        return self.eval_every
