"""Standalone Production Inference Engine for PiPER-DINO-JEPA v5 (44.95M Pure Transformer).

Features:
- 100% OFFLINE: zero Isaac Sim, zero PyBullet, zero internet / GitHub downloads.
- Exact 22D proprioception builder via bundled `models/piper_fk.py` + `assets/piper_description.urdf`.
- Built-in RGB square-crop + resize + optional rotation alignment to `192x192`.
- Built-in 10 Hz chunked execution (`exec_stride=8`), safety-gated JEPA-MPC (`K=20`), joint-limit
  clipping, and per-step maximum joint-delta safety clamping (`max_dq_per_step_rad`).
- Live perception telemetry: P(Coated UP), Critic Value, Failure Risk, MPC Score, and predicted
  B4-R world 3D coordinates + wrist-frame visual servoing offset (in mm!).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

import sys as _sys
_PIPER_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PIPER_ROOT.parent
if str(_PIPER_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PIPER_ROOT))
from models.jepa_lewam import ModelConfig, PiPERLeWAM
from models.mpc_controller import JEPAMPCController, MPCConfig
from models.piper_fk import PiperFK

PKG_ROOT = Path(__file__).resolve().parent
_CANDIDATE_WEIGHTS = _REPO_ROOT / "weights" / "piper_jepa_v5_stage2_best.pt"
_LOCAL_WEIGHTS = _PIPER_ROOT / "weights" / "piper_jepa_v5_stage2_best.pt"
DEFAULT_WEIGHTS = _CANDIDATE_WEIGHTS if _CANDIDATE_WEIGHTS.exists() or not _LOCAL_WEIGHTS.exists() else _LOCAL_WEIGHTS
DEFAULT_URDF = _PIPER_ROOT / "assets" / "piper_description.urdf"

# Same normalization constants used in training (for decoding visual B4-R localization telemetry)
GRASP_POS_MEAN = np.array([0.3805, -0.1548, 0.0175], dtype=np.float32)
GRASP_POS_STD = np.array([0.0600, 0.0750, 0.0100], dtype=np.float32)
GRASP_REL_SCALE = 0.10


@dataclass
class DeployConfig:
    checkpoint_path: Path = DEFAULT_WEIGHTS
    urdf_path: Path = DEFAULT_URDF
    device: str = "cuda"  # falls back to "cpu" if CUDA unavailable
    # Controller mode: False = JEPA World-Model MPC (K=20, 80% full-DR SR), True = Fast Flow Policy (K=1)
    policy_only: bool = False
    num_candidates: int = 20
    ode_steps: int = 8
    exec_stride: int = 8  # Execute 8 steps (0.8s @ 10Hz) per 16-step chunk (prevents pre-grasp zero-vel stall!)
    # Real-robot physical mapping & safety guardrails
    gripper_open_total_width_m: float = 0.050  # 50 mm total opening maps to grip_norm = 1.0
    max_dq_per_step_rad: float = 0.22  # Hard safety clamp per 10 Hz step (~12.6 deg/0.1s)
    # Camera preprocessing (optional clockwise rotation in {0, 90, 180, 270} and BGR->RGB switch)
    input_is_bgr: bool = False
    top_rot_cw_deg: int = 0
    wrist_rot_cw_deg: int = 0
    img_size: int = 192


def preprocess_camera_frame(
    img: np.ndarray,
    target_size: int = 192,
    is_bgr: bool = False,
    rot_cw_deg: int = 0,
    center_crop_square: bool = True,
) -> np.ndarray:
    """Convert any HxWx3 uint8 camera image into exact (192, 192, 3) uint8 RGB for PiPER-DINO-JEPA."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image, got shape {img.shape}")
    arr = img[:, :, ::-1] if is_bgr else img
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)

    if rot_cw_deg == 90:
        arr = np.rot90(arr, k=3)
    elif rot_cw_deg == 180:
        arr = np.rot90(arr, k=2)
    elif rot_cw_deg == 270:
        arr = np.rot90(arr, k=1)

    H, W = arr.shape[:2]
    if center_crop_square and H != W:
        side = min(H, W)
        y0 = (H - side) // 2
        x0 = (W - side) // 2
        arr = arr[y0 : y0 + side, x0 : x0 + side]

    if arr.shape[0] != target_size or arr.shape[1] != target_size:
        arr = np.asarray(Image.fromarray(arr).resize((target_size, target_size), Image.Resampling.BILINEAR), dtype=np.uint8)
    return np.ascontiguousarray(arr)


class PiperJEPAInference:
    """High-level 10 Hz real-robot inference controller for PiPER-DINO-JEPA v5."""

    def __init__(self, cfg: Optional[DeployConfig] = None):
        self.cfg = cfg or DeployConfig()
        use_cuda = (self.cfg.device == "cuda") and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")

        ckpt_path = Path(self.cfg.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.robot_meta: Dict[str, Any] = ckpt.get("robot_meta", {})
        self.model_cfg = ModelConfig(**ckpt["model_cfg"])
        self.model = PiPERLeWAM(self.model_cfg).to(self.device)
        missing, unexpected = self.model.load_state_dict(ckpt["ema_state"], strict=True)
        assert len(missing) == 0 and len(unexpected) == 0
        self.model.eval()

        tcp_z = float(self.robot_meta.get("tcp_z_m", 0.130))
        self.fk = PiperFK(tcp_z=tcp_z, urdf_path=self.cfg.urdf_path)
        self.arm_ll = self.fk.arm_ll.copy()
        self.arm_ul = self.fk.arm_ul.copy()
        self.q_home_rad = np.array(
            self.robot_meta.get("q_home_rad", [0.0, 0.55, -0.95, 0.0, 0.85, 0.0]), dtype=np.float64
        )

        mpc_cfg = MPCConfig(
            num_candidates=1 if self.cfg.policy_only else self.cfg.num_candidates,
            ode_steps=self.cfg.ode_steps,
            lookahead_macro_steps=2,
            exec_stride=self.cfg.exec_stride,
            policy_only=self.cfg.policy_only,
        )
        self.controller = JEPAMPCController(
            self.model,
            ckpt["action_stats"],
            ckpt["proprio_stats"],
            self.device,
            cfg=mpc_cfg,
        )

        self._chunk: Optional[np.ndarray] = None
        self._chunk_idx: int = self.cfg.exec_stride
        self._q_anchor: Optional[np.ndarray] = None
        self._step_count: int = 0
        self._last_diag: Dict[str, float] = {}

    def reset(self):
        """Call at the start of every pick-and-place episode (when arm is at `q_home_rad`)."""
        self.controller.reset()
        self._chunk = None
        self._chunk_idx = self.cfg.exec_stride
        self._q_anchor = None
        self._step_count = 0
        self._last_diag = {}

    def _decode_spatial_diag(self) -> Dict[str, Any]:
        """Extract decoded B4-R world 3D & wrist-local 3D predictions from last visual encoding."""
        h = self.controller.last_heads
        if not h:
            return {}
        out: Dict[str, Any] = {}
        if "grasp_world_pred" in h:
            gw = h["grasp_world_pred"][0, :3].float().cpu().numpy()
            out["pred_b4_world_m"] = (gw * GRASP_POS_STD + GRASP_POS_MEAN).tolist()
        if "grasp_rel_wrist_pred" in h:
            wr = h["grasp_rel_wrist_pred"][0].float().cpu().numpy()
            out["pred_b4_wrist_mm"] = (wr * GRASP_REL_SCALE * 1000.0).tolist()
        return out

    def inspect_perception(
        self,
        top_img: np.ndarray,
        wrist_img: np.ndarray,
        q_rad: np.ndarray,
        qd_rad_s: Optional[np.ndarray] = None,
        grip_width_m: float = 0.050,
    ) -> Dict[str, Any]:
        """Run visual perception + JEPA heads ONLY (no action planning) — ideal for camera calibration checks."""
        top_rgb = preprocess_camera_frame(top_img, self.cfg.img_size, self.cfg.input_is_bgr, self.cfg.top_rot_cw_deg)
        wr_rgb = preprocess_camera_frame(wrist_img, self.cfg.img_size, self.cfg.input_is_bgr, self.cfg.wrist_rot_cw_deg)
        qd = np.zeros(6, dtype=np.float64) if qd_rad_s is None else np.asarray(qd_rad_s, dtype=np.float64)
        grip_norm = float(np.clip(grip_width_m / max(self.cfg.gripper_open_total_width_m, 1e-6), 0.0, 1.0))
        prop22 = self.fk.build_proprio_22d(q_rad, qd, grip_norm)
        diag = self.controller.observe(top_rgb, wr_rgb, prop22)
        diag.update(self._decode_spatial_diag())
        diag["top_rgb_192"] = top_rgb
        diag["wrist_rgb_192"] = wr_rgb
        return diag

    def step_control(
        self,
        top_img: np.ndarray,
        wrist_img: np.ndarray,
        q_rad: np.ndarray,
        qd_rad_s: np.ndarray,
        grip_width_m: float,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Execute one 10 Hz control tick.

        Args:
            top_img: Overhead RGB (or BGR if cfg.input_is_bgr=True) image of any resolution.
            wrist_img: Wrist D435 RGB (or BGR if cfg.input_is_bgr=True) image of any resolution.
            q_rad: Current 6-DOF PiPER joint angles in radians, shape (6,).
            qd_rad_s: Current 6-DOF PiPER joint velocities in rad/s, shape (6,).
            grip_width_m: Current total parallel gripper opening in meters (0.0 = closed, 0.050 = open).

        Returns:
            q_cmd_rad: Safe target 6-DOF joint angles in radians, shape (6,).
            grip_width_cmd_m: Target total parallel gripper opening in meters in [0.0, cfg.gripper_open_total_width_m].
            diag: Telemetry dictionary (cur_coated_up, cur_val, cur_fail, best_score, plan_ms, replanned, ...).
        """
        q_cur = np.asarray(q_rad, dtype=np.float64).reshape(6)
        qd_cur = np.asarray(qd_rad_s, dtype=np.float64).reshape(6)
        grip_norm = float(np.clip(grip_width_m / max(self.cfg.gripper_open_total_width_m, 1e-6), 0.0, 1.0))

        top_rgb = preprocess_camera_frame(top_img, self.cfg.img_size, self.cfg.input_is_bgr, self.cfg.top_rot_cw_deg)
        wr_rgb = preprocess_camera_frame(wrist_img, self.cfg.img_size, self.cfg.input_is_bgr, self.cfg.wrist_rot_cw_deg)
        prop22 = self.fk.build_proprio_22d(q_cur, qd_cur, grip_norm)

        return self.step_control_from_proprio22(top_rgb, wr_rgb, prop22)

    def step_control_from_proprio22(
        self,
        top_rgb_192: np.ndarray,
        wrist_rgb_192: np.ndarray,
        proprio22: np.ndarray,
    ) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """Lower-level 10 Hz control tick accepting pre-computed 192x192 RGB and exact 22D proprioception."""
        t0 = time.perf_counter()
        q_cur = np.asarray(proprio22[:6], dtype=np.float64)

        # Always call observe() on EVERY 10 Hz step so z_buffer stays strictly consecutive [t-2, t-1, t]!
        obs_diag = self.controller.observe(top_rgb_192, wrist_rgb_192, proprio22)
        replanned = False
        if self._chunk is None or self._chunk_idx >= self.cfg.exec_stride:
            self._chunk, plan_diag = self.controller.plan(
                top_rgb_192, wrist_rgb_192, proprio22, already_observed=True
            )
            self._chunk_idx = 0
            self._q_anchor = q_cur.copy()
            self._last_diag = dict(plan_diag)
            replanned = True
        else:
            self._last_diag.update(obs_diag)

        dq_raw = self._chunk[self._chunk_idx, :6].astype(np.float64)
        g_norm_cmd = float(np.clip(self._chunk[self._chunk_idx, 6], 0.0, 1.0))
        self._chunk_idx += 1
        self._step_count += 1

        # Target joint angles + hard URDF joint-limit clipping + per-step delta safety clamp
        q_target = np.clip(self._q_anchor + dq_raw, self.arm_ll, self.arm_ul)
        if self.cfg.max_dq_per_step_rad > 0.0:
            delta = np.clip(q_target - q_cur, -self.cfg.max_dq_per_step_rad, self.cfg.max_dq_per_step_rad)
            q_cmd = np.clip(q_cur + delta, self.arm_ll, self.arm_ul)
        else:
            q_cmd = q_target

        grip_width_cmd_m = g_norm_cmd * self.cfg.gripper_open_total_width_m
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        diag: Dict[str, Any] = dict(self._last_diag)
        diag.update(self._decode_spatial_diag())
        diag["step"] = self._step_count
        diag["replanned"] = replanned
        diag["step_ms"] = elapsed_ms
        diag["grip_norm_cmd"] = g_norm_cmd
        return q_cmd, grip_width_cmd_m, diag

    def parameter_summary(self) -> Dict[str, float]:
        return {k: round(v / 1e6, 2) for k, v in self.model.parameter_breakdown().items()}
