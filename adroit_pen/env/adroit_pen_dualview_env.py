"""Offscreen Dual-View 24-DoF Shadow Hand In-Hand Pen Spinning Environment (`AdroitHandPen-v1`, MuJoCo 4.2).

Features:
- Automatic headless OpenGL bootstrap on Windows virtual-display hosts (stages Mesa LLVMpipe
  `opengl32sw.dll` into `env/_gl/opengl32.dll` before MuJoCo/GLFW loads, zero GUI popups).
- Two ~94-deg orthogonal close-up cameras (`pen_top` and `pen_side`) so all 5 fingers, the
  blue-capped pen, and the translucent green target pen are 100% visually unambiguous in 3D:
    * `top_rgb`   (192, 192, 3) uint8 — steep overhead upright palm view (`pen_top`)
    * `wrist_rgb` (192, 192, 3) uint8 — orthogonal front-oblique close-up view (`pen_side`,
      aliased as `wrist_rgb` for DINO-JEPA v5 naming consistency)
    * `render_overview(width=480, height=360)` — crisp 3/4 view for MP4 demo videos
- Strict Anti-Cheat Non-Privileged Observations:
    * `static_prop` (24,) float32 — `qpos[0:24]` ONLY (2D wrist + 22D fingers)
    * `vel_prop`    (24,) float32 — `qvel[0:24]` ONLY (stored for VelSens == 0 audit, NEVER fed to policy!)
    * `proprio`     (48,) float32 — `concat([static_prop, vel_prop])`
    * ZERO pen position, ZERO pen orientation, ZERO pen velocity, ZERO target orientation!
- Pure-visual Domain Randomization (`visual_dr in [0.0, 1.5]`) using an isolated RNG so paired
  clean vs DR evaluations share identical physics initial conditions.
- Built-in L3 Physics OOD stress knobs (`mass_scale`, `friction_scale`, `impulse_step`,
  `impulse_lin`, `impulse_ang`, `action_noise_std`) with guaranteed clean restoration on `reset()`.
- Official DAPG / D4RL episode metrics via `compute_episode_metrics(...)`.
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


_GL_BOOTSTRAPPED = False


def _windows_needs_sw_opengl() -> bool:
    """Detect whether the active Windows desktop uses a virtual/headless display adapter
    lacking native hardware WGL OpenGL support (e.g. GameViewer, ToDesk, RDP, Basic Display).
    Uses only `user32.dll` so `opengl32.dll` is NOT loaded prematurely.
    """
    if platform.system() != "Windows":
        return False
    if os.environ.get("ADROIT_FORCE_HW_GL", "0") == "1":
        return False
    if os.environ.get("ADROIT_FORCE_SW_GL", "0") == "1":
        return True

    class _DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("DeviceName", wintypes.WCHAR * 32),
            ("DeviceString", wintypes.WCHAR * 128),
            ("StateFlags", wintypes.DWORD),
            ("DeviceID", wintypes.WCHAR * 128),
            ("DeviceKey", wintypes.WCHAR * 128),
        ]

    try:
        user32 = ctypes.windll.user32
        attached_hw = False
        attached_virtual = False
        i = 0
        while True:
            dd = _DISPLAY_DEVICEW()
            dd.cb = ctypes.sizeof(dd)
            if not user32.EnumDisplayDevicesW(None, i, ctypes.byref(dd), 0):
                break
            if dd.StateFlags & 0x1:  # DISPLAY_DEVICE_ATTACHED_TO_DESKTOP
                desc = dd.DeviceString.lower()
                if any(k in desc for k in ("virtual", "gameviewer", "todesk", "microsoft basic", "idd", "parsec")):
                    attached_virtual = True
                elif any(k in desc for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "amd", "radeon", "intel")):
                    attached_hw = True
            i += 1
        return attached_virtual and (not attached_hw)
    except Exception:
        return False


def ensure_mujoco_gl_ready() -> None:
    """Stage Windows Mesa LLVMpipe OpenGL into `env/_gl/opengl32.dll` before MuJoCo/GLFW loads."""
    global _GL_BOOTSTRAPPED
    if _GL_BOOTSTRAPPED:
        return
    _GL_BOOTSTRAPPED = True

    if not _windows_needs_sw_opengl():
        return

    gl_dir = Path(__file__).resolve().parent / "_gl"
    dst = gl_dir / "opengl32.dll"
    if not dst.exists():
        candidates: List[Path] = []
        try:
            import importlib.util

            for pkg_name in ("PySide6", "PyQt6", "PyQt5"):
                spec = importlib.util.find_spec(pkg_name)
                if spec and spec.submodule_search_locations:
                    for loc in spec.submodule_search_locations:
                        candidates.append(Path(loc) / "opengl32sw.dll")
        except Exception:
            pass
        candidates.append(Path(sys.prefix) / "Lib" / "site-packages" / "PySide6" / "opengl32sw.dll")
        candidates.append(Path(sys.prefix) / "Library" / "bin" / "opengl32sw.dll")
        # Fast fallback to sibling project staged GL DLL if present
        candidates.append(
            Path(__file__).resolve().parents[2] / "DINO-JEPA" / "adroit" / "env" / "_gl" / "opengl32.dll"
        )

        src = next((p for p in candidates if p.exists()), None)
        if src is not None:
            gl_dir.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, dst)
            except OSError:
                # Another worker process may be copying concurrently
                pass

    if dst.exists():
        os.environ["PATH"] = str(gl_dir) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(gl_dir))
            except OSError:
                pass
        try:
            ctypes.WinDLL(str(dst))
        except OSError:
            pass


# Bootstrap OpenGL BEFORE importing gymnasium_robotics / mujoco / glfw
ensure_mujoco_gl_ready()

import gymnasium as gym  # noqa: E402
import gymnasium_robotics  # noqa: E402, F401
import mujoco  # noqa: E402

try:
    from configs.config import EnvConfig
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from configs.config import EnvConfig


def compute_episode_metrics(
    step_infos: Sequence[Dict[str, Any]],
    cfg: Optional[EnvConfig] = None,
) -> Dict[str, Any]:
    """Compute official DAPG / D4RL episode metrics from per-step `info` dicts.

    Returns:
        dict with keys:
            `dapg20_success`  (aligned_steps >= 20, official DAPG/D4RL pen success)
            `strict25_success` (aligned_steps >= 25)
            `any_success`     (aligned_steps >= 1)
            `d4rl_score`      (100 * (return - random) / (expert - random))
            `dropped`         (min_pen_z < 0.075)
            `aligned_steps`   (int)
            `final_orien_sim` (float)
            `max_orien_sim`   (float)
            `min_pen_z`       (float)
            `episode_return`  (float)
            `num_steps`       (int)
    """
    ecfg = cfg or EnvConfig()
    if not step_infos:
        return {
            "dapg20_success": False,
            "strict25_success": False,
            "any_success": False,
            "d4rl_score": float(
                100.0 * (0.0 - ecfg.d4rl_random_score) / (ecfg.d4rl_expert_score - ecfg.d4rl_random_score)
            ),
            "dropped": False,
            "aligned_steps": 0,
            "final_orien_sim": 0.0,
            "max_orien_sim": -1.0,
            "min_pen_z": 0.25,
            "episode_return": 0.0,
            "num_steps": 0,
        }

    aligned_steps = int(sum(1 for inf in step_infos if bool(inf.get("goal_achieved", inf.get("success", False)))))
    ep_return = float(sum(float(inf.get("reward", 0.0)) for inf in step_infos))
    orien_sims = [float(inf.get("orien_sim", 0.0)) for inf in step_infos]
    pen_zs = [float(inf.get("pen_z", 0.25)) for inf in step_infos]
    min_pen_z = float(min(pen_zs))
    d4rl_score = float(
        100.0 * (ep_return - float(ecfg.d4rl_random_score))
        / max(float(ecfg.d4rl_expert_score) - float(ecfg.d4rl_random_score), 1e-6)
    )

    return {
        "dapg20_success": bool(aligned_steps >= int(ecfg.dapg_success_steps)),
        "strict25_success": bool(aligned_steps >= int(ecfg.strict_success_steps)),
        "any_success": bool(aligned_steps >= 1),
        "d4rl_score": d4rl_score,
        "dropped": bool(min_pen_z < float(ecfg.drop_z_thresh)),
        "aligned_steps": aligned_steps,
        "final_orien_sim": float(orien_sims[-1]),
        "max_orien_sim": float(max(orien_sims)),
        "min_pen_z": min_pen_z,
        "episode_return": ep_return,
        "num_steps": len(step_infos),
    }


def _unit_random_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(0.0, 1.0, size=3).astype(np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


class AdroitPenDualViewEnv:
    """Dual-view offscreen MuJoCo 4.2 wrapper for 24-DoF `AdroitHandPen-v1`."""

    # ~94-deg orthogonal close-up stereo pair framing all 5 fingers, blue pen & translucent green target!
    _TOP_CAM_BASE: Dict[str, Any] = {
        "lookat": np.array([0.085, -0.195, 0.235], dtype=np.float64),
        "distance": 0.58,
        "azimuth": 88.0,
        "elevation": -68.0,
        "fovy": 45.0,
    }
    _SIDE_CAM_BASE: Dict[str, Any] = {
        "lookat": np.array([0.085, -0.200, 0.230], dtype=np.float64),
        "distance": 0.56,
        "azimuth": -66.0,
        "elevation": -16.0,
        "fovy": 45.0,
    }
    _OVERVIEW_CAM_BASE: Dict[str, Any] = {
        "lookat": np.array([0.085, -0.200, 0.230], dtype=np.float64),
        "distance": 0.60,
        "azimuth": 128.0,
        "elevation": -24.0,
        "fovy": 45.0,
    }

    def __init__(
        self,
        cfg: Optional[EnvConfig] = None,
    ):
        self.cfg = cfg or EnvConfig()

        self._base_env = gym.make(
            self.cfg.env_id,
            max_episode_steps=int(self.cfg.max_episode_steps),
        )
        self._unwrapped = self._base_env.unwrapped
        self.model: mujoco.MjModel = self._unwrapped.model
        self.data: mujoco.MjData = self._unwrapped.data

        # Core body & site IDs
        self.obj_body_id: int = int(self._unwrapped.obj_body_id)
        self.target_obj_body_id: int = int(self._unwrapped.target_obj_body_id)
        self.palm_site_id: int = int(self._unwrapped.S_grasp_site_id)
        self.eps_ball_site_id: int = int(self._unwrapped.eps_ball_site_id)
        self.obj_t_site_id: int = int(self._unwrapped.obj_t_site_id)
        self.obj_b_site_id: int = int(self._unwrapped.obj_b_site_id)
        self.tar_t_site_id: int = int(self._unwrapped.tar_t_site_id)
        self.tar_b_site_id: int = int(self._unwrapped.tar_b_site_id)

        # Pure visual styling (ZERO physics effect): give translucent target barrel a clean emerald tint
        # so the translucent green target pen is crystal clear against both marble table and dark sky.
        tar_barrel_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target")
        if tar_barrel_gid >= 0:
            self.model.geom_rgba[tar_barrel_gid] = np.array([0.45, 0.85, 0.55, 0.42], dtype=np.float32)

        # Snapshot baseline visuals for exact Visual DR restoration on every reset()
        self._base_mat_rgba = self.model.mat_rgba.copy()
        self._base_geom_rgba = self.model.geom_rgba.copy()
        self._base_light_ambient = self.model.light_ambient.copy()
        self._base_light_diffuse = self.model.light_diffuse.copy()
        self._base_light_specular = self.model.light_specular.copy()
        self._base_light_pos = self.model.light_pos.copy()
        self._base_light_dir = self.model.light_dir.copy()
        self._base_global_fovy = float(self.model.vis.global_.fovy)

        # Snapshot baseline physics for exact L3 OOD restoration on every reset()
        self._base_obj_mass = float(self.model.body_mass[self.obj_body_id])
        self._base_obj_inertia = self.model.body_inertia[self.obj_body_id].copy()
        self._base_geom_friction = self.model.geom_friction.copy()

        # Identify pen geoms and hand contact geoms (scaling BOTH ensures MuJoCo max-friction scales!)
        self._pen_geom_ids = [
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == self.obj_body_id
        ]
        forearm_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "forearm")
        self._hand_contact_geom_ids = [
            gid
            for gid in range(self.model.ngeom)
            if (forearm_bid <= int(self.model.geom_bodyid[gid]) < self.obj_body_id)
            and int(self.model.geom_contype[gid]) > 0
        ]

        # Material / geom IDs safe to randomize visually (table, ground, hand — keep blue pen & green target crisp!)
        self._dr_bg_mat_ids = [
            mid
            for mname in ("groundplane", "table2d", "tablecube", "MatGnd")
            if (mid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, mname)) >= 0
        ]
        self._dr_hand_mat_ids = [
            mid
            for mname in ("MatViz",)
            if (mid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, mname)) >= 0
        ]
        table_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "table")
        self._dr_table_geom_ids = [
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == table_body_id
        ]

        # Scene options: clean visual meshes only (hide collision capsules in groups 3..5 and debug sites)
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._scene_opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]

        # Offscreen renderers (zero GUI popups)
        sz = int(self.cfg.img_size)
        self._renderer = mujoco.Renderer(self.model, height=sz, width=sz)
        self._overview_renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

        # Active cameras + per-camera FOV
        self._top_cam = self._make_cam(self._TOP_CAM_BASE)
        self._side_cam = self._make_cam(self._SIDE_CAM_BASE)
        self._overview_cam = self._make_cam(self._OVERVIEW_CAM_BASE)
        self._top_fovy = float(self._TOP_CAM_BASE["fovy"])
        self._side_fovy = float(self._SIDE_CAM_BASE["fovy"])
        self._overview_fovy = float(self._OVERVIEW_CAM_BASE["fovy"])

        # Isolated RNGs (never touch physics RNG!)
        self._dr_rng = np.random.default_rng(12345)
        self._ood_rng = np.random.default_rng(54321)

        # Active L3 physics OOD state
        self._mass_scale: float = 1.0
        self._friction_scale: float = 1.0
        self._impulse_step: int = -1
        self._impulse_lin: Optional[np.ndarray] = None
        self._impulse_ang: Optional[np.ndarray] = None
        self._action_noise_std: float = 0.0
        self._impulse_applied: bool = False

        # Optional decoy mode (strictly None in normal operation)
        self._decoy_mode: Optional[str] = None
        self._decoy_frozen_pen_qpos: Optional[np.ndarray] = None

        # Episode tracking
        self._step_count: int = 0
        self._aligned_steps: int = 0
        self._episode_return: float = 0.0
        self._min_pen_z: float = 0.25
        self._step_infos: List[Dict[str, Any]] = []
        self._closed: bool = False

    @staticmethod
    def _make_cam(spec: Dict[str, Any]) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = spec["lookat"]
        cam.distance = float(spec["distance"])
        cam.azimuth = float(spec["azimuth"])
        cam.elevation = float(spec["elevation"])
        return cam

    def _restore_visuals(self) -> None:
        self.model.mat_rgba[:] = self._base_mat_rgba
        self.model.geom_rgba[:] = self._base_geom_rgba
        self.model.light_ambient[:] = self._base_light_ambient
        self.model.light_diffuse[:] = self._base_light_diffuse
        self.model.light_specular[:] = self._base_light_specular
        self.model.light_pos[:] = self._base_light_pos
        self.model.light_dir[:] = self._base_light_dir
        self.model.vis.global_.fovy = self._base_global_fovy
        self._top_cam = self._make_cam(self._TOP_CAM_BASE)
        self._side_cam = self._make_cam(self._SIDE_CAM_BASE)
        self._overview_cam = self._make_cam(self._OVERVIEW_CAM_BASE)
        self._top_fovy = float(self._TOP_CAM_BASE["fovy"])
        self._side_fovy = float(self._SIDE_CAM_BASE["fovy"])
        self._overview_fovy = float(self._OVERVIEW_CAM_BASE["fovy"])

    def _restore_physics(self) -> None:
        self.model.body_mass[self.obj_body_id] = self._base_obj_mass
        self.model.body_inertia[self.obj_body_id] = self._base_obj_inertia
        self.model.geom_friction[:] = self._base_geom_friction
        self._mass_scale = 1.0
        self._friction_scale = 1.0
        self._impulse_step = -1
        self._impulse_lin = None
        self._impulse_ang = None
        self._action_noise_std = 0.0
        self._impulse_applied = False

    def _apply_physics_ood(
        self,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        impulse_step: int = -1,
        impulse_lin: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        impulse_ang: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        action_noise_std: float = 0.0,
        ood_rng: Optional[np.random.Generator] = None,
    ) -> None:
        rng = ood_rng if ood_rng is not None else self._ood_rng
        ms = float(max(mass_scale, 0.1))
        fs = float(max(friction_scale, 0.05))
        self._mass_scale = ms
        self._friction_scale = fs

        if abs(ms - 1.0) > 1e-6:
            self.model.body_mass[self.obj_body_id] = self._base_obj_mass * ms
            self.model.body_inertia[self.obj_body_id] = self._base_obj_inertia * ms

        if abs(fs - 1.0) > 1e-6:
            for gid in self._pen_geom_ids:
                self.model.geom_friction[gid] = self._base_geom_friction[gid] * fs
            for gid in self._hand_contact_geom_ids:
                self.model.geom_friction[gid] = self._base_geom_friction[gid] * fs

        self._impulse_step = int(impulse_step)
        self._impulse_applied = False
        if impulse_lin is not None:
            arr = np.asarray(impulse_lin, dtype=np.float64)
            if arr.ndim == 0:
                self._impulse_lin = _unit_random_vec(rng) * float(arr)
            else:
                self._impulse_lin = arr.ravel()[:3].copy()
        else:
            self._impulse_lin = None

        if impulse_ang is not None:
            arr = np.asarray(impulse_ang, dtype=np.float64)
            if arr.ndim == 0:
                self._impulse_ang = _unit_random_vec(rng) * float(arr)
            else:
                self._impulse_ang = arr.ravel()[:3].copy()
        else:
            self._impulse_ang = None

        self._action_noise_std = float(max(action_noise_std, 0.0))

    def _apply_visual_dr(self, strength: float, rng: np.random.Generator) -> None:
        s = float(np.clip(strength, 0.0, 1.5))
        if s <= 0.0:
            return

        # 1. Table & background/ground tint & brightness jitter
        bg_tint = rng.uniform(-0.15, 0.15, size=3) * s
        bg_bright = float(1.0 + rng.uniform(-0.24, 0.22) * s)
        for mid in self._dr_bg_mat_ids:
            rgb = self._base_mat_rgba[mid, :3] * bg_bright + bg_tint
            self.model.mat_rgba[mid, :3] = np.clip(rgb, 0.16, 1.0)
        for gid in self._dr_table_geom_ids:
            rgb = self._base_geom_rgba[gid, :3] * bg_bright + bg_tint * 0.7
            self.model.geom_rgba[gid, :3] = np.clip(rgb, 0.14, 1.0)

        # 2. Hand material tint/brightness shift (bounded to warm/neutral tones so pen blue & target green pop!)
        hand_tint = np.array(
            [rng.uniform(-0.08, 0.08), rng.uniform(-0.07, 0.06), rng.uniform(-0.08, 0.06)],
            dtype=np.float32,
        ) * s
        hand_bright = float(1.0 + rng.uniform(-0.18, 0.16) * s)
        for mid in self._dr_hand_mat_ids:
            rgb = self._base_mat_rgba[mid, :3] * hand_bright + hand_tint
            self.model.mat_rgba[mid, :3] = np.clip(rgb, [0.45, 0.35, 0.25], [1.0, 0.88, 0.72])

        # 3. Light ambient, diffuse, specular, color & 3D position/direction jitter
        if self.model.nlight > 0:
            amb = rng.uniform(0.0, 0.20, size=3) * s
            diff_scale = float(1.0 + rng.uniform(-0.26, 0.24) * s)
            diff_tint = rng.uniform(-0.08, 0.08, size=3) * s
            self.model.light_ambient[0] = np.clip(self._base_light_ambient[0] + amb, 0.0, 0.42)
            self.model.light_diffuse[0] = np.clip(
                self._base_light_diffuse[0] * diff_scale + diff_tint, 0.30, 1.0
            )
            self.model.light_specular[0] = np.clip(
                self._base_light_specular[0] * (1.0 + rng.uniform(-0.3, 0.7) * s), 0.0, 0.32
            )
            pos_jit = np.array(
                [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9), rng.uniform(-0.6, 0.6)],
                dtype=np.float64,
            ) * s
            self.model.light_pos[0] = self._base_light_pos[0] + pos_jit
            new_dir = np.array([0.08, -0.20, 0.23], dtype=np.float64) - self.model.light_pos[0]
            norm = float(np.linalg.norm(new_dir))
            if norm > 1e-6:
                self.model.light_dir[0] = new_dir / norm

        # 4. Mild camera extrinsics + FOV jitter (keeps pen, 5 fingers & target safely inside frame!)
        for cam, base, az_j, el_j, d_j, l_j in (
            (self._top_cam, self._TOP_CAM_BASE, 3.5, 2.5, 0.025, 0.009),
            (self._side_cam, self._SIDE_CAM_BASE, 4.0, 2.5, 0.025, 0.009),
        ):
            cam.azimuth = float(base["azimuth"] + rng.uniform(-az_j, az_j) * s)
            cam.elevation = float(base["elevation"] + rng.uniform(-el_j, el_j) * s)
            cam.distance = float(base["distance"] + rng.uniform(-d_j, d_j) * s)
            cam.lookat[:] = base["lookat"] + rng.uniform(-l_j, l_j, size=3) * s

        self._top_fovy = float(np.clip(self._TOP_CAM_BASE["fovy"] + rng.uniform(-2.6, 2.6) * s, 38.0, 54.0))
        self._side_fovy = float(np.clip(self._SIDE_CAM_BASE["fovy"] + rng.uniform(-2.6, 2.6) * s, 38.0, 54.0))

    def _apply_init_state(self, init_state: Dict[str, Any]) -> None:
        """Deterministically initialize MuJoCo state (`qpos`, `qvel`, `desired_orien`)."""
        qp = self.data.qpos.ravel().copy()
        qv = self.data.qvel.ravel().copy()

        if "desired_orien" in init_state and init_state["desired_orien"] is not None:
            q_tar = np.asarray(init_state["desired_orien"], dtype=np.float64).ravel()[:4]
            self.model.body_quat[self.target_obj_body_id] = q_tar

        if "qpos" in init_state and init_state["qpos"] is not None:
            q_in = np.asarray(init_state["qpos"], dtype=np.float64).ravel()
            n = min(len(q_in), len(qp))
            qp[:n] = q_in[:n]
        if "qvel" in init_state and init_state["qvel"] is not None:
            v_in = np.asarray(init_state["qvel"], dtype=np.float64).ravel()
            n = min(len(v_in), len(qv))
            qv[:n] = v_in[:n]

        self._unwrapped.set_state(qp, qv)
        # Recompute pen_length and tar_length for exact orientation normalization
        self._unwrapped.pen_length = float(
            np.linalg.norm(self.data.site_xpos[self.obj_t_site_id] - self.data.site_xpos[self.obj_b_site_id])
        )
        self._unwrapped.tar_length = float(
            np.linalg.norm(self.data.site_xpos[self.tar_t_site_id] - self.data.site_xpos[self.tar_b_site_id])
        )

    def set_decoy_mode(
        self,
        mode: Optional[str] = None,
        frozen_pen_qpos: Optional[np.ndarray] = None,
    ) -> None:
        """Opt-in decoy helper for anti-reward-hacking dataset generation & critic audits.

        Modes:
            None           — normal unmodified MuJoCo physics
            "empty_hand"   — pen moved far off-screen below table while hand curls/gaits freely
            "wrong_angle"  — pen frozen at `frozen_pen_qpos` (far from target angle) while hand moves
        """
        self._decoy_mode = mode
        self._decoy_frozen_pen_qpos = (
            np.asarray(frozen_pen_qpos, dtype=np.float64).ravel()[:6].copy()
            if frozen_pen_qpos is not None
            else None
        )
        self._enforce_decoy_state()

    def _enforce_decoy_state(self) -> None:
        if self._decoy_mode is None:
            return
        qp = self.data.qpos.ravel().copy()
        qv = self.data.qvel.ravel().copy()
        if self._decoy_mode == "empty_hand":
            # Note: Object body has euler="0 1.57 0" (90 deg around Y), so local +X (qpos[24]) = world -Z!
            # Setting qpos[24] = +1.5 places the pen at world z = -1.25 (1.25 m below table, 100% off-screen).
            qp[24:27] = np.array([1.5, 0.0, 0.0], dtype=np.float64)
            qp[27:30] = 0.0
            qv[24:30] = 0.0
            self._unwrapped.set_state(qp, qv)
        elif self._decoy_mode == "wrong_angle" and self._decoy_frozen_pen_qpos is not None:
            qp[24:30] = self._decoy_frozen_pen_qpos
            qv[24:30] = 0.0
            self._unwrapped.set_state(qp, qv)

    def _get_static_vel_prop(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """STRICT ANTI-CHEAT 48D proprioception:
        `static_prop` = qpos[0:24] ONLY, `vel_prop` = qvel[0:24] ONLY.
        ZERO pen pose, ZERO pen velocity, ZERO target pose!
        """
        static_prop = np.asarray(self.data.qpos[:24], dtype=np.float32).copy()
        vel_prop = np.asarray(self.data.qvel[:24], dtype=np.float32).copy()
        proprio = np.concatenate([static_prop, vel_prop], axis=0).astype(np.float32)
        return static_prop, vel_prop, proprio

    def _render_cam(self, renderer: mujoco.Renderer, cam: mujoco.MjvCamera, fovy: float) -> np.ndarray:
        self.model.vis.global_.fovy = float(fovy)
        renderer.update_scene(self.data, camera=cam, scene_option=self._scene_opt)
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)

    def render_overview(self, width: int = 480, height: int = 360) -> np.ndarray:
        """Render crisp 3/4 overview frame `(height, width, 3)` uint8 for MP4 demo videos."""
        key = (int(height), int(width))
        ren = self._overview_renderers.get(key)
        if ren is None:
            ren = mujoco.Renderer(self.model, height=key[0], width=key[1])
            self._overview_renderers[key] = ren
        return self._render_cam(ren, self._overview_cam, self._overview_fovy)

    def _build_obs(self, render: bool = True) -> Dict[str, np.ndarray]:
        static_prop, vel_prop, proprio = self._get_static_vel_prop()
        obs: Dict[str, np.ndarray] = {
            "static_prop": static_prop,
            "vel_prop": vel_prop,
            "proprio": proprio,
        }
        if render:
            obs["top_rgb"] = self._render_cam(self._renderer, self._top_cam, self._top_fovy)
            obs["wrist_rgb"] = self._render_cam(self._renderer, self._side_cam, self._side_fovy)
        return obs

    def _compute_info(self, reward: float = 0.0) -> Dict[str, Any]:
        pen_pos = np.asarray(self.data.xpos[self.obj_body_id], dtype=np.float32).copy()
        palm_pos = np.asarray(self.data.site_xpos[self.palm_site_id], dtype=np.float32).copy()
        desired_loc = np.asarray(self.data.site_xpos[self.eps_ball_site_id], dtype=np.float32).copy()
        pen_pos_rel = (pen_pos - palm_pos).astype(np.float32)

        pen_len = max(float(self._unwrapped.pen_length), 1e-6)
        tar_len = max(float(self._unwrapped.tar_length), 1e-6)
        pen_orien_raw = (self.data.site_xpos[self.obj_t_site_id] - self.data.site_xpos[self.obj_b_site_id]) / pen_len
        tar_orien_raw = (self.data.site_xpos[self.tar_t_site_id] - self.data.site_xpos[self.tar_b_site_id]) / tar_len
        pen_orien = np.asarray(pen_orien_raw, dtype=np.float32)
        target_orien = np.asarray(tar_orien_raw, dtype=np.float32)
        # Ensure exact unit length
        p_norm = float(np.linalg.norm(pen_orien))
        t_norm = float(np.linalg.norm(target_orien))
        if p_norm > 1e-6:
            pen_orien = (pen_orien / p_norm).astype(np.float32)
        if t_norm > 1e-6:
            target_orien = (target_orien / t_norm).astype(np.float32)

        orien_sim = float(np.clip(np.dot(pen_orien, target_orien), -1.0, 1.0))
        goal_dist = float(np.linalg.norm(pen_pos - desired_loc))
        palm_to_pen = float(np.linalg.norm(pen_pos_rel))
        pen_z = float(pen_pos[2])

        dropped = bool(pen_z < float(self.cfg.drop_z_thresh))
        in_hand = bool((pen_z >= 0.115) and (palm_to_pen < 0.125) and (self._decoy_mode != "empty_hand"))
        goal_achieved = bool(
            (goal_dist < float(self.cfg.goal_dist_thresh))
            and (orien_sim > float(self.cfg.orien_sim_thresh))
            and in_hand
        )
        fail_now = bool(dropped or (not in_hand))

        # Smooth pen-grounded visual progress in [0, 1] (zero when dropped or empty-handed!)
        if not in_hand:
            progress = 0.0
        else:
            orien_p = float(np.clip((orien_sim + 0.5) / 1.45, 0.0, 1.0))
            pos_gate = float(np.clip(1.0 - max(0.0, goal_dist - 0.05) / 0.10, 0.0, 1.0))
            bonus = 0.15 if goal_achieved else (0.05 if (goal_dist < 0.075 and orien_sim > 0.90) else 0.0)
            progress = float(np.clip(0.85 * orien_p * (0.35 + 0.65 * pos_gate) + bonus, 0.0, 1.0))

        return {
            "step": int(self._step_count),
            "pen_pos": pen_pos,
            "palm_pos": palm_pos,
            "desired_loc": desired_loc,
            "pen_pos_rel": pen_pos_rel,
            "pen_orien": pen_orien,
            "target_orien": target_orien,
            "orien_sim": orien_sim,
            "goal_dist": goal_dist,
            "palm_to_pen": palm_to_pen,
            "pen_z": pen_z,
            "in_hand": in_hand,
            "dropped": dropped,
            "goal_achieved": goal_achieved,
            "success": goal_achieved,
            "fail_now": fail_now,
            "progress": progress,
            "aligned_steps": int(self._aligned_steps),
            "reward": float(reward),
            "episode_return": float(self._episode_return),
            "impulse_applied": bool(self._impulse_applied),
        }

    def reset(
        self,
        seed: Optional[int] = None,
        visual_dr: float = 0.0,
        init_state: Optional[Dict[str, Any]] = None,
        render: bool = True,
        mass_scale: float = 1.0,
        friction_scale: float = 1.0,
        impulse_step: int = -1,
        impulse_lin: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        impulse_ang: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        action_noise_std: float = 0.0,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._restore_visuals()
        self._restore_physics()
        self._decoy_mode = None
        self._decoy_frozen_pen_qpos = None

        self._base_env.reset(seed=seed)

        if init_state is not None:
            self._apply_init_state(init_state)

        if seed is not None:
            dr_rng = np.random.default_rng(int(seed) * 100003 + 7919)
            ood_rng = np.random.default_rng(int(seed) * 200003 + 3571)
        else:
            dr_rng = self._dr_rng
            ood_rng = self._ood_rng
        self._ood_rng = ood_rng

        self._apply_physics_ood(
            mass_scale=mass_scale,
            friction_scale=friction_scale,
            impulse_step=impulse_step,
            impulse_lin=impulse_lin,
            impulse_ang=impulse_ang,
            action_noise_std=action_noise_std,
            ood_rng=ood_rng,
        )

        if visual_dr > 0.0:
            self._apply_visual_dr(visual_dr, dr_rng)

        self._step_count = 0
        self._aligned_steps = 0
        self._episode_return = 0.0
        self._min_pen_z = float(self.data.xpos[self.obj_body_id, 2])
        self._step_infos = []

        obs = self._build_obs(render=render)
        info = self._compute_info(reward=0.0)
        return obs, info

    def step(
        self,
        action_24d: np.ndarray,
        render: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action_24d, dtype=np.float32).ravel()[: int(self.cfg.action_dim)].copy()
        if self._action_noise_std > 0.0:
            act = act + self._ood_rng.normal(0.0, self._action_noise_std, size=act.shape).astype(np.float32)
        act = np.clip(act, -1.0, 1.0).astype(np.float32)

        # Optional L3 external impulse on the pen at `impulse_step`
        if self._impulse_step >= 0 and (not self._impulse_applied) and self._step_count == self._impulse_step:
            if self._impulse_lin is not None:
                self.data.qvel[24:27] += self._impulse_lin
            if self._impulse_ang is not None:
                self.data.qvel[27:30] += self._impulse_ang
            mujoco.mj_forward(self.model, self.data)
            self._impulse_applied = True

        _, reward, base_term, base_trunc, _ = self._base_env.step(act)
        self._step_count += 1

        # Re-enforce decoy state if an opt-in decoy mode is active
        if self._decoy_mode is not None:
            self._enforce_decoy_state()

        self._episode_return += float(reward)
        info = self._compute_info(reward=float(reward))
        if info["goal_achieved"]:
            self._aligned_steps += 1
            info["aligned_steps"] = int(self._aligned_steps)
        self._min_pen_z = min(self._min_pen_z, float(info["pen_z"]))
        self._step_infos.append(info)

        obs = self._build_obs(render=render)
        terminated = bool(base_term)
        truncated = bool(base_trunc) or (self._step_count >= int(self.cfg.max_episode_steps))
        return obs, float(reward), terminated, truncated, info

    def get_episode_metrics(self) -> Dict[str, Any]:
        return compute_episode_metrics(self._step_infos, cfg=self.cfg)

    def get_env_state(self) -> Dict[str, np.ndarray]:
        return self._unwrapped.get_env_state()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._renderer.close()
        except Exception:
            pass
        for ren in self._overview_renderers.values():
            try:
                ren.close()
            except Exception:
                pass
        self._overview_renderers.clear()
        try:
            self._base_env.close()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()
