"""Offscreen Dual-View 30-DoF Shadow Hand Environment (`AdroitHandRelocate-v1`, MuJoCo 4.2).

Features:
- Automatic headless OpenGL bootstrap on Windows virtual-display hosts (stages PySide6's Mesa
  `opengl32sw.dll` locally before MuJoCo/GLFW loads, zero GUI popups, ~60 FPS at 192x192).
- Dual stereo viewpoints (`~84 deg` orthogonal azimuth offset) for full 3D triangulation of the
  blue ball, floating green target sphere, and 24-DoF Shadow Hand fingers:
    * `top_rgb`   (192, 192, 3) uint8 — elevated front-oblique global view
    * `wrist_rgb` (192, 192, 3) uint8 — orthogonal thumb-side close-up view
    * `render_overview(width=480, height=360)` — crisp 3/4 view for 3-panel MP4 demos
- Strict Anti-Cheat 63D `proprio` (float32):
    * `[0:30]`  hand/wrist `qpos[:30]`
    * `[30:33]` palm grasp-site 3D world position (`S_grasp`)
    * `[33:63]` hand/wrist `qvel[:30]`
    * NEVER contains `ball_pos` or `target_pos`!
- Pure-visual Domain Randomization (`visual_dr in [0, 1]`) using an isolated RNG so paired
  clean vs DR evaluations share identical physics initial conditions.
- Deterministic `init_state` replay (`qpos`, `qvel`, `obj_pos`/`ball_pos`, `target_pos`).
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


_GL_BOOTSTRAPPED = False


def _windows_needs_sw_opengl() -> bool:
    """Detect whether the active Windows desktop uses a virtual/headless display adapter
    that lacks native hardware WGL OpenGL support (e.g. GameViewer, ToDesk, RDP, Basic Display).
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
    """Ensure MuJoCo 4.2 offscreen OpenGL rendering works headlessly without GUI popups."""
    global _GL_BOOTSTRAPPED
    if _GL_BOOTSTRAPPED:
        return
    _GL_BOOTSTRAPPED = True

    if not _windows_needs_sw_opengl():
        return

    gl_dir = Path(__file__).resolve().parent / "_gl"
    dst = gl_dir / "opengl32.dll"
    if not dst.exists():
        # Locate Mesa LLVMpipe `opengl32sw.dll` bundled with PySide6 / PyQt / conda
        candidates = []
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


class AdroitDualViewEnv:
    """Dual-view offscreen MuJoCo 4.2 wrapper for 30-DoF `AdroitHandRelocate-v1`."""

    # Base camera parameters (84-deg orthogonal stereo offset between global & close-up side views!)
    _TOP_CAM_BASE = {
        "lookat": np.array([0.0, 0.05, 0.16], dtype=np.float64),
        "distance": 1.02,
        "azimuth": -72.0,
        "elevation": -38.0,
    }
    _WRIST_CAM_BASE = {
        "lookat": np.array([0.0, 0.04, 0.17], dtype=np.float64),
        "distance": 0.90,
        "azimuth": 12.0,
        "elevation": -22.0,
    }
    _OVERVIEW_CAM_BASE = {
        "lookat": np.array([0.0, -0.02, 0.17], dtype=np.float64),
        "distance": 0.98,
        "azimuth": 128.0,
        "elevation": -28.0,
    }

    def __init__(
        self,
        cfg: Optional[EnvConfig] = None,
        terminate_on_success: bool = True,
    ):
        self.cfg = cfg or EnvConfig()
        self.terminate_on_success = bool(terminate_on_success)

        self._base_env = gym.make(
            self.cfg.env_id,
            max_episode_steps=int(self.cfg.max_episode_steps),
        )
        self._unwrapped = self._base_env.unwrapped
        self.model: mujoco.MjModel = self._unwrapped.model
        self.data: mujoco.MjData = self._unwrapped.data

        self.obj_body_id: int = int(self._unwrapped.obj_body_id)
        self.palm_site_id: int = int(self._unwrapped.S_grasp_site_id)
        self.target_site_id: int = int(self._unwrapped.target_obj_site_id)

        # Collect fingertip + palm site IDs for accurate table-penetration measurement
        tip_names = ("S_grasp", "S_fftip", "S_mftip", "S_rftip", "S_lftip", "S_thtip")
        self._hand_site_ids = [
            sid
            for name in tip_names
            if (sid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)) >= 0
        ]

        # Pure visual styling on sites (zero physics effect):
        # Make green target sphere clearly legible against both black background and marble table
        # while staying translucent so ball-inside-target is unmistakable.
        self.model.site_rgba[self.target_site_id] = np.array([0.05, 0.95, 0.15, 0.30], dtype=np.float32)
        self.model.site_rgba[self.palm_site_id, 3] = 0.0

        # Snapshot baseline visuals for clean Visual DR restoration on every reset()
        self._base_mat_rgba = self.model.mat_rgba.copy()
        self._base_geom_rgba = self.model.geom_rgba.copy()
        self._base_light_ambient = self.model.light_ambient.copy()
        self._base_light_diffuse = self.model.light_diffuse.copy()
        self._base_light_specular = self.model.light_specular.copy()
        self._base_light_pos = self.model.light_pos.copy()
        self._base_light_dir = self.model.light_dir.copy()

        # Material / geom IDs safe to randomize visually (table & ground only; keep ball blue & target green!)
        self._dr_mat_ids = [
            mid
            for mname in ("groundplane", "table2d", "tablecube", "MatGnd")
            if (mid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, mname)) >= 0
        ]
        table_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "table")
        self._dr_table_geom_ids = [
            gid for gid in range(self.model.ngeom) if self.model.geom_bodyid[gid] == table_body_id
        ]

        # Scene options: clean visual meshes (hide translucent collision capsules in group 4 & touch sites)
        self._scene_opt = mujoco.MjvOption()
        self._scene_opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._scene_opt.sitegroup[:] = [1, 0, 0, 0, 0, 0]

        # Offscreen renderers (zero GUI popup)
        sz = int(self.cfg.img_size)
        self._renderer = mujoco.Renderer(self.model, height=sz, width=sz)
        self._overview_renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}

        # Active MjvCamera structs
        self._top_cam = self._make_cam(self._TOP_CAM_BASE)
        self._wrist_cam = self._make_cam(self._WRIST_CAM_BASE)
        self._overview_cam = self._make_cam(self._OVERVIEW_CAM_BASE)

        # Isolated RNG for visual DR (never touches physics RNG!)
        self._dr_rng = np.random.default_rng(12345)

        # Episode tracking state
        self._step_count: int = 0
        self._init_ball_to_target: float = 0.30
        self._min_ball_to_target: float = 9.99
        self._success_hold_count: int = 0
        self._ever_lifted: bool = False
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
        self._top_cam = self._make_cam(self._TOP_CAM_BASE)
        self._wrist_cam = self._make_cam(self._WRIST_CAM_BASE)
        self._overview_cam = self._make_cam(self._OVERVIEW_CAM_BASE)

    def _apply_visual_dr(self, strength: float, rng: np.random.Generator) -> None:
        s = float(np.clip(strength, 0.0, 1.5))
        if s <= 0.0:
            return

        # 1. Table & background/ground color tint & brightness jitter
        tint = rng.uniform(-0.14, 0.14, size=3) * s
        bright = float(1.0 + rng.uniform(-0.22, 0.20) * s)
        for mid in self._dr_mat_ids:
            rgb = self._base_mat_rgba[mid, :3] * bright + tint
            self.model.mat_rgba[mid, :3] = np.clip(rgb, 0.18, 1.0)
        for gid in self._dr_table_geom_ids:
            rgb = self._base_geom_rgba[gid, :3] * bright + tint * 0.7
            self.model.geom_rgba[gid, :3] = np.clip(rgb, 0.15, 1.0)

        # 2. Light ambient, diffuse, specular & position jitter
        if self.model.nlight > 0:
            amb = rng.uniform(0.0, 0.22, size=3) * s
            diff_scale = float(1.0 + rng.uniform(-0.28, 0.24) * s)
            diff_tint = rng.uniform(-0.07, 0.07, size=3) * s
            self.model.light_ambient[0] = np.clip(self._base_light_ambient[0] + amb, 0.0, 0.45)
            self.model.light_diffuse[0] = np.clip(
                self._base_light_diffuse[0] * diff_scale + diff_tint, 0.30, 1.0
            )
            self.model.light_specular[0] = np.clip(
                self._base_light_specular[0] * (1.0 + rng.uniform(-0.3, 0.6) * s), 0.0, 0.30
            )
            pos_jit = np.array(
                [rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(-0.5, 0.5)],
                dtype=np.float64,
            ) * s
            self.model.light_pos[0] = self._base_light_pos[0] + pos_jit
            new_dir = -self.model.light_pos[0]
            norm = float(np.linalg.norm(new_dir))
            if norm > 1e-6:
                self.model.light_dir[0] = new_dir / norm

        # 3. Mild camera extrinsics jitter (keeps ball/target/hand framed safely!)
        for cam, base, az_j, el_j, d_j, l_j in (
            (self._top_cam, self._TOP_CAM_BASE, 3.5, 2.5, 0.03, 0.012),
            (self._wrist_cam, self._WRIST_CAM_BASE, 4.0, 3.0, 0.03, 0.012),
        ):
            cam.azimuth = float(base["azimuth"] + rng.uniform(-az_j, az_j) * s)
            cam.elevation = float(base["elevation"] + rng.uniform(-el_j, el_j) * s)
            cam.distance = float(base["distance"] + rng.uniform(-d_j, d_j) * s)
            cam.lookat[:] = base["lookat"] + rng.uniform(-l_j, l_j, size=3) * s

    def _apply_init_state(self, init_state: Dict[str, Any]) -> None:
        """Deterministically initialize MuJoCo state for exact replay."""
        qp = self.data.qpos.ravel().copy()
        qv = self.data.qvel.ravel().copy()

        if "obj_pos" in init_state and init_state["obj_pos"] is not None:
            self.model.body_pos[self.obj_body_id] = np.asarray(init_state["obj_pos"], dtype=np.float64).ravel()[:3]
        elif "ball_pos" in init_state and init_state["ball_pos"] is not None:
            self.model.body_pos[self.obj_body_id] = np.asarray(init_state["ball_pos"], dtype=np.float64).ravel()[:3]

        if "target_pos" in init_state and init_state["target_pos"] is not None:
            self.model.site_pos[self.target_site_id] = np.asarray(
                init_state["target_pos"], dtype=np.float64
            ).ravel()[:3]

        if "qpos" in init_state and init_state["qpos"] is not None:
            q_in = np.asarray(init_state["qpos"], dtype=np.float64).ravel()
            n = min(len(q_in), len(qp))
            qp[:n] = q_in[:n]
        if "qvel" in init_state and init_state["qvel"] is not None:
            v_in = np.asarray(init_state["qvel"], dtype=np.float64).ravel()
            n = min(len(v_in), len(qv))
            qv[:n] = v_in[:n]

        self._unwrapped.set_state(qp, qv)

    def _get_proprio(self) -> np.ndarray:
        """STRICT ANTI-CHEAT 63D proprioception:
        [0:30] hand/wrist qpos, [30:33] palm 3D world pos, [33:63] hand/wrist qvel.
        ZERO ball_pos or target_pos!
        """
        hand_qpos = np.asarray(self.data.qpos[:30], dtype=np.float32)
        palm_pos = np.asarray(self.data.site_xpos[self.palm_site_id], dtype=np.float32)
        hand_qvel = np.asarray(self.data.qvel[:30], dtype=np.float32)
        return np.concatenate([hand_qpos, palm_pos, hand_qvel], axis=0).astype(np.float32)

    def _render_cam(self, renderer: mujoco.Renderer, cam: mujoco.MjvCamera) -> np.ndarray:
        renderer.update_scene(self.data, camera=cam, scene_option=self._scene_opt)
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)

    def render_overview(self, width: int = 480, height: int = 360) -> np.ndarray:
        """Render crisp 3/4 overview frame `(height, width, 3)` uint8 for MP4 demo videos."""
        key = (int(height), int(width))
        ren = self._overview_renderers.get(key)
        if ren is None:
            ren = mujoco.Renderer(self.model, height=key[0], width=key[1])
            self._overview_renderers[key] = ren
        return self._render_cam(ren, self._overview_cam)

    def _build_obs(self) -> Dict[str, np.ndarray]:
        return {
            "top_rgb": self._render_cam(self._renderer, self._top_cam),
            "wrist_rgb": self._render_cam(self._renderer, self._wrist_cam),
            "proprio": self._get_proprio(),
        }

    def _compute_info(self, reward: float = 0.0) -> Dict[str, Any]:
        ball_pos = np.asarray(self.data.xpos[self.obj_body_id], dtype=np.float32).copy()
        target_pos = np.asarray(self.data.site_xpos[self.target_site_id], dtype=np.float32).copy()
        palm_pos = np.asarray(self.data.site_xpos[self.palm_site_id], dtype=np.float32).copy()

        ball_to_target = float(np.linalg.norm(ball_pos - target_pos))
        palm_to_ball = float(np.linalg.norm(palm_pos - ball_pos))
        palm_to_target = float(np.linalg.norm(palm_pos - target_pos))
        ball_height = float(ball_pos[2])

        self._min_ball_to_target = min(self._min_ball_to_target, ball_to_target)

        reached = bool(palm_to_ball < 0.08)
        lifted = bool(ball_height > 0.055)
        grasped = bool((ball_height > 0.055) and (palm_to_ball < 0.12))
        if lifted or grasped:
            self._ever_lifted = True

        if ball_to_target < float(self.cfg.success_dist_thresh):
            self._success_hold_count += 1
        else:
            self._success_hold_count = 0

        success = bool(self._success_hold_count >= int(self.cfg.success_hold_steps))

        dropped = bool(self._ever_lifted and (ball_height < 0.045) and (not grasped) and (not success))
        off_table = bool(ball_height < 0.01 or abs(float(ball_pos[0])) > 0.44 or abs(float(ball_pos[1])) > 0.44)
        empty_hand_decoy = bool((palm_to_target < 0.12) and (ball_height < 0.045) and (palm_to_ball > 0.14))
        fail_now = bool(dropped or off_table or empty_hand_decoy)

        # Smooth ball-grounded progress in [0, 1] (immune to empty-hand reward hacking!)
        reach_p = 0.25 * float(np.clip(1.0 - max(0.0, palm_to_ball - 0.05) / 0.45, 0.0, 1.0))
        lift_frac = float(np.clip((ball_height - 0.038) / 0.062, 0.0, 1.0))
        grasp_gate = float(np.clip(1.0 - max(0.0, palm_to_ball - 0.08) / 0.08, 0.0, 1.0))
        lift_p = 0.25 * lift_frac * grasp_gate

        init_d = max(self._init_ball_to_target, 0.16)
        dist_frac_rel = float(np.clip((init_d - ball_to_target) / max(init_d - 0.08, 0.08), 0.0, 1.0))
        dist_frac_abs = float(np.clip(1.0 - max(0.0, ball_to_target - 0.08) / 0.22, 0.0, 1.0))
        lift_gate = float(np.clip((ball_height - 0.042) / 0.025, 0.0, 1.0))
        trans_p = 0.45 * max(dist_frac_rel, dist_frac_abs) * lift_gate

        if ball_to_target < float(self.cfg.success_dist_thresh):
            hold_p = 0.05 * min(1.0, float(self._success_hold_count) / float(max(1, self.cfg.success_hold_steps)))
        else:
            hold_p = 0.0

        progress = 1.0 if success else float(np.clip(reach_p + lift_p + trans_p + hold_p, 0.0, 0.99))

        # Hand/fingertip penetration below tabletop (z = 0.0) in millimeters
        if self._hand_site_ids:
            min_z = min(float(self.data.site_xpos[sid, 2]) for sid in self._hand_site_ids)
            table_pen_mm = float(max(0.0, -min_z * 1000.0))
        else:
            table_pen_mm = 0.0

        return {
            "step": int(self._step_count),
            "ball_pos": ball_pos,
            "target_pos": target_pos,
            "palm_pos": palm_pos,
            "ball_to_target": ball_to_target,
            "palm_to_ball": palm_to_ball,
            "ball_height": ball_height,
            "grasped": grasped,
            "lifted": lifted,
            "reached": reached,
            "success": success,
            "fail_now": fail_now,
            "progress": progress,
            "min_ball_to_target": float(self._min_ball_to_target),
            "dropped": dropped,
            "table_penetration_mm": table_pen_mm,
            "reward": float(reward),
        }

    def reset(
        self,
        seed: Optional[int] = None,
        visual_dr: float = 0.0,
        init_state: Optional[Dict[str, Any]] = None,
        render: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._restore_visuals()
        self._base_env.reset(seed=seed)

        if init_state is not None:
            self._apply_init_state(init_state)

        if visual_dr > 0.0:
            if seed is not None:
                dr_rng = np.random.default_rng(int(seed) * 100003 + 7919)
            else:
                dr_rng = self._dr_rng
            self._apply_visual_dr(visual_dr, dr_rng)

        self._step_count = 0
        self._success_hold_count = 0
        self._ever_lifted = False
        b0 = np.asarray(self.data.xpos[self.obj_body_id], dtype=np.float32)
        t0 = np.asarray(self.data.site_xpos[self.target_site_id], dtype=np.float32)
        self._init_ball_to_target = float(np.linalg.norm(b0 - t0))
        self._min_ball_to_target = self._init_ball_to_target

        obs = self._build_obs() if render else {"proprio": self._get_proprio()}
        info = self._compute_info(reward=0.0)
        return obs, info

    def step(
        self,
        action_30d: np.ndarray,
        render: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action_30d, dtype=np.float32).ravel(), -1.0, 1.0)
        _, reward, base_term, base_trunc, _ = self._base_env.step(act)
        self._step_count += 1

        info = self._compute_info(reward=float(reward))
        obs = self._build_obs() if render else {"proprio": self._get_proprio()}

        terminated = bool(base_term) or (self.terminate_on_success and info["success"])
        truncated = bool(base_trunc) or (self._step_count >= int(self.cfg.max_episode_steps))
        return obs, float(reward), terminated, truncated, info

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
