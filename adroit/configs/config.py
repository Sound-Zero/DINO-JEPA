"""Shared configuration contract for Adroit-DINO-JEPA v5 (30-DoF Shadow Hand Relocate)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_DIR = OUTPUTS_DIR / "dataset" / "adroit_relocate"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
EVAL_DIR = OUTPUTS_DIR / "eval"
VIDEO_DIR = OUTPUTS_DIR / "videos"

# Local DINOv2-S/14 hub cache & fallback vendor dir
DINOV2_HUB_CACHE = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
DEPLOY_VENDOR_DINO = PROJECT_ROOT.parent / "piper" / "deploy" / "vendor" / "dinov2_local"


@dataclass
class EnvConfig:
    env_id: str = "AdroitHandRelocate-v1"
    img_size: int = 192
    action_dim: int = 30        # 6D wrist + 24D Shadow Hand fingers in [-1, 1]
    static_dim: int = 33        # 30D hand/wrist qpos + 3D palm world position (NO vel, NO ball/target!)
    vel_dim: int = 30           # 30D hand/wrist qvel
    proprio_dim: int = 63       # static_dim (33) + vel_dim (30)
    max_episode_steps: int = 200
    success_dist_thresh: float = 0.10  # Adroit official ball-to-target < 0.10 m
    success_hold_steps: int = 5
    # Dual-camera names / viewpoints rendered from MuJoCo
    top_cam_name: str = "fixed_global"
    wrist_cam_name: str = "closeup_side"
    rel_spatial_scale: float = 0.25    # 1.0 unit = 25 cm for relative ball/target supervision


@dataclass
class ModelConfig:
    img_size: int = 192
    dino_img_size: int = 196    # 14 * 14 patches for DINOv2-S/14
    vit_dim: int = 384
    freeze_dino_blocks: int = 8  # Freeze blocks 0..7, finetune blocks 8..11 + norm
    spatial_grid: int = 7        # Lossless 2x2 Swin: 14x14 -> 7x7 (49 tok/view) + 2 Spatial-Softmax KP = 100 vis + 2 proprio = 102
    num_kp: int = 16
    latent_dim: int = 256
    spatial_mixer_depth: int = 2
    spatial_heads: int = 4
    static_dim: int = 33
    vel_dim: int = 30
    proprio_dim: int = 63
    # Anti-copycat causal-confusion guard for FlowMatchingPolicyDiT
    policy_prop_noise_std: float = 0.25
    policy_prop_drop_prob: float = 0.20
    # Multi-horizon JEPA Predictor (6L over all 102 tokens)
    pred_depth: int = 6
    pred_heads: int = 4
    pred_dropout: float = 0.08
    # Flow-Matching Action-Chunking DiT
    action_dim: int = 30
    chunk_len: int = 16
    context_len: int = 3
    policy_depth: int = 6
    policy_heads: int = 4
    policy_dropout: float = 0.03
    proj_hidden: int = 1024

    @property
    def num_vis_tokens_per_view(self) -> int:
        return self.spatial_grid * self.spatial_grid

    @property
    def num_vis_tokens(self) -> int:
        return 2 * self.num_vis_tokens_per_view + 2  # 100

    @property
    def num_latent_tokens(self) -> int:
        return self.num_vis_tokens + 2  # 102


@dataclass
class MPCConfig:
    num_candidates: int = 20
    ode_steps: int = 8
    lookahead_macro_steps: int = 2
    lookahead_ode_steps: int = 4
    warm_start_k: int = 4
    warm_start_sigma: float = 0.07
    explore_sigma: float = 0.14
    exec_stride: int = 8        # Avoid stride=2 action-chunk zero-velocity freeze!
    # Visual-grounded composite latent score weights
    w_val1: float = 0.55
    w_val2: float = 0.90
    w_fail: float = 3.20
    w_grasp: float = 0.55       # Reward keeping the blue ball securely grasped in hand!
    w_goal: float = 0.10
    w_smooth: float = 0.18
    override_margin: float = 0.10
    fail_trigger_thresh: float = 0.22
    policy_only: bool = False


@dataclass
class TrainConfig:
    batch_size: int = 24
    total_steps: int = 3500
    warmup_steps: int = 300
    sharpen_start_step: int = 2200
    lr: float = 3e-4
    min_lr: float = 1e-5
    vis_lr_mult: float = 0.25
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.997
    num_workers: int = 0        # Safe & fast on Windows with memmap
    log_every: int = 50
    val_every: int = 500
    save_every: int = 1000
    seed: int = 42
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "macro": 0.50,
            "sigreg": 0.008,
            "sadl": 0.08,
            "vicreg_var": 0.20,
            "fm": 2.50,
            "aux": 0.50,
        }
    )
