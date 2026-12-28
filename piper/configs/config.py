"""Central configuration for PiPER Bracket Flipping Tabletop Environment & JEPA Training."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SIM_WORKSPACE = REPO_ROOT.parent

# Source asset locations (read-only)
SRC_BRACKET_NPZ = SIM_WORKSPACE / "fuyao_isaacsim" / "assets" / "parts" / "bracket.npz"
SRC_BRACKET_JSON = SIM_WORKSPACE / "fuyao_isaacsim" / "assets" / "parts" / "bracket.json"
SRC_PIPER_DIR = SIM_WORKSPACE / "piper_description"

# Generated PyBullet assets inside our project
ASSETS_DIR = PROJECT_ROOT / "assets" / "generated"
BRACKET_URDF = ASSETS_DIR / "bracket_colored.urdf"
PIPER_URDF = ASSETS_DIR / "piper_pybullet.urdf"
PIPER_KIN_URDF = ASSETS_DIR / "piper_kin_novis.urdf"
ASSET_META_JSON = ASSETS_DIR / "bracket_meta.json"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_DIR = OUTPUTS_DIR / "dataset" / "isaac_rtx"
CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
EVAL_DIR = OUTPUTS_DIR / "eval"
VIDEO_DIR = OUTPUTS_DIR / "videos"


@dataclass
class SimConfig:
    physics_hz: int = 240
    control_hz: int = 10
    solver_iterations: int = 150
    img_size: int = 192
    tcp_z: float = 0.130
    open_half: float = 0.025  # 50 mm total opening
    close_half: float = 0.0
    nominal_grip_force: float = 55.0
    nominal_arm_force: float = 85.0

    # Workspace zones (robot base at [0, 0, 0], table surface at z = 0)
    pickup_x_range: Tuple[float, float] = (0.34, 0.50)
    pickup_y_range: Tuple[float, float] = (-0.24, -0.10)
    # Yaw ranges where B4-R snap faces robot cleanly with 100% collision-free IK
    # (-Z UP nominal ~72 deg; +Z UP nominal ~-108 deg)
    pickup_yaw_minus_z_deg: Tuple[float, float] = (32.0, 112.0)
    pickup_yaw_plus_z_deg: Tuple[float, float] = (-148.0, -68.0)

    place_center: Tuple[float, float] = (0.42, 0.18)
    place_xy_jitter: float = 0.035
    place_zone_half_extent: Tuple[float, float] = (0.16, 0.12)

    # Observe / Home pose (clear of overhead view)
    q_home: Tuple[float, ...] = (0.0, 0.55, -0.95, 0.0, 0.85, 0.0)

    # Verified B4-R primary grasp point in bracket local frame (zero contact on coated +Z face!)
    grasp_b4r_minus_z: Tuple[float, float, float] = (0.0683, -0.0440, -0.0170)
    grasp_b4r_plus_z: Tuple[float, float, float] = (0.0683, -0.0440, -0.0145)
    pitch_pick_minus_z_deg: float = 28.0
    pitch_pick_plus_z_deg: float = 23.0
    pitch_place_flip_deg: float = 26.0
    pitch_place_direct_deg: float = 24.0

    # Camera nominal extrinsics
    overhead_eye: Tuple[float, float, float] = (0.42, 0.0, 0.82)
    overhead_target: Tuple[float, float, float] = (0.41, 0.0, 0.0)
    overhead_up: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    overhead_fov: float = 55.0

    wrist_local_eye: Tuple[float, float, float] = (-0.055, 0.0, 0.035)
    wrist_local_target: Tuple[float, float, float] = (0.0, 0.0, 0.240)
    wrist_local_up: Tuple[float, float, float] = (-1.0, 0.0, 0.0)
    wrist_fov: float = 60.0

    # Success evaluation thresholds
    success_coated_up_cos: float = 0.94  # <= 19.9 deg tilt from +Z up (natural tripod rest is 5.8 deg)
    success_place_radius: float = 0.14   # CoM within 14 cm of target center
    success_max_com_z: float = 0.045     # Settled cleanly on table
    max_episode_steps: int = 160         # 16.0 s at 10 Hz


@dataclass
class DRConfig:
    enabled: bool = True
    strength: float = 1.0  # 0.0 = nominal, 1.0 = full training DR, 1.5 = extreme OOD stress test
    # Visual DR
    cam_overhead_pos_jitter: float = 0.018
    cam_overhead_target_jitter: float = 0.015
    cam_overhead_fov_jitter: float = 2.5
    cam_wrist_pos_jitter: float = 0.004
    cam_wrist_target_jitter: float = 0.008
    light_color_jitter: float = 0.22
    bracket_albedo_jitter: float = 0.05
    distractor_prob: float = 0.35
    # Physical DR
    mass_scale_range: Tuple[float, float] = (0.78, 1.28)
    finger_friction_range: Tuple[float, float] = (0.95, 1.80)
    table_friction_range: Tuple[float, float] = (0.35, 0.95)
    bracket_friction_range: Tuple[float, float] = (0.65, 1.30)
    grip_force_scale_range: Tuple[float, float] = (0.82, 1.20)
    arm_kp_scale_range: Tuple[float, float] = (0.85, 1.15)
    proprio_q_noise_std: float = 0.004
    proprio_q_bias_range: float = 0.005
    proprio_qd_noise_std: float = 0.03
    action_delay_prob: float = 0.25


@dataclass
class TrainConfig:
    img_size: int = 192
    batch_size: int = 24
    grad_accum: int = 1
    total_steps: int = 12000
    warmup_steps: int = 500
    warmup_macro_detach_steps: int = 800
    sharpen_start_step: int = 9500
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    ema_decay: float = 0.997
    num_workers: int = 4
    log_every: int = 50
    val_every: int = 500
    save_every: int = 2000
    seed: int = 42
    loss_weights: dict = field(
        default_factory=lambda: {
            "macro": 0.50,
            "sigreg": 0.008,
            "sadl": 0.08,
            "vicreg_var": 0.20,
            "fm": 2.50,
            "aux": 0.45,
        }
    )
