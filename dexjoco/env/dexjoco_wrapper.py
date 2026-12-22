"""Strictly compliant wrapper around official unmodified DexJoCo (v1.1) environments.

Compliance Guarantees:
1. Calls Windows Mesa OpenGL bootstrap (`ensure_mujoco_gl_ready`) BEFORE importing `mujoco`.
2. Applies a read-only MuJoCo 4.x `mj_fullM` / `MjData.qM` compatibility shim ONLY when
   running on MuJoCo >= 4.0 so official unmodified `dexjoco1/` runs verbatim with zero edits
   to physics, controllers, rewards, or success checkers.
3. Instantiates official `dexjoco.envs.*` classes directly (ZERO `lerobot` dependency) with
   exact `render_mode="rgb_array"`, `action_format="quaternion"`, `render_width=640`,
   `render_height=640`, `offsamples=0`, `randomize=(regime=="rand_full")`,
   `randomize_dynamics=False`.
4. Strict Apples-to-Apples Camera Filter:
   - Single-arm tasks: ONLY `("ego", "wrist")` (drops unrandomized `ego_left`/`ego_right`).
   - Bimanual tasks:   ONLY `("ego", "wrist_left", "wrist_right")`.
5. Strict Non-Privileged Observation Contract:
   - Returns ONLY `{"images": {cam: uint8 (H, W, 3)}, "agent_pos": float32 (23 or 46)}`.
   - ZERO privileged object pose/velocity, ZERO joint velocity, ZERO contact/tactile state.
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import platform
import shutil
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import DEXJOCO_REPO_SRC, TaskSpec, get_task_spec

_GL_BOOTSTRAPPED = False
_MJ4_SHIMMED = False


def _windows_needs_sw_opengl() -> bool:
    """Detect virtual/headless Windows display adapters lacking native hardware WGL OpenGL."""
    if platform.system() != "Windows":
        return False
    if os.environ.get("DEXJOCO_FORCE_HW_GL", "0") == "1":
        return False
    if os.environ.get("DEXJOCO_FORCE_SW_GL", "0") == "1":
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
            if dd.StateFlags & 0x1:
                desc = dd.DeviceString.lower()
                if any(
                    k in desc
                    for k in ("virtual", "gameviewer", "todesk", "microsoft basic", "idd", "parsec")
                ):
                    attached_virtual = True
                elif any(
                    k in desc
                    for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "amd", "radeon", "intel")
                ):
                    attached_hw = True
            i += 1
        return attached_virtual and (not attached_hw)
    except Exception:
        return False


def ensure_mujoco_gl_ready() -> None:
    """Stage Windows Mesa LLVMpipe OpenGL into `env/_gl/opengl32.dll` if needed BEFORE importing MuJoCo."""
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
            for pkg_name in ("PySide6", "PyQt6", "PyQt5"):
                spec = importlib.util.find_spec(pkg_name)
                if spec and spec.submodule_search_locations:
                    for loc in spec.submodule_search_locations:
                        candidates.append(Path(loc) / "opengl32sw.dll")
        except Exception:
            pass
        candidates.append(Path(sys.prefix) / "Lib" / "site-packages" / "PySide6" / "opengl32sw.dll")
        candidates.append(Path(sys.prefix) / "Library" / "bin" / "opengl32sw.dll")
        sim_root = PROJECT_ROOT.parents[1]
        candidates.append(
            sim_root / "01_piper_workspace" / "bimanual_piper_hand_flip" / "env" / "_gl" / "opengl32.dll"
        )
        candidates.append(
            sim_root / "02_adroit_experiments" / "adroit_pen_dino_jepa" / "env" / "_gl" / "opengl32.dll"
        )
        candidates.append(sim_root / "DINO-JEPA" / "adroit" / "env" / "_gl" / "opengl32.dll")

        src = next((p for p in candidates if p.exists()), None)
        if src is not None:
            gl_dir.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, dst)
            except OSError:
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


# Prefer project-local official `mujoco==3.4.0` (matches DexJoCo v1.1 pyproject.toml for
# 100% replay-exact contact physics without downgrading GGYYMM's global MuJoCo 4.2.0!).
_MUJOCO34_DIR = Path(__file__).resolve().parent / "_mujoco34"
if (
    "mujoco" not in sys.modules
    and os.environ.get("DEXJOCO_USE_SYSTEM_MUJOCO", "0") != "1"
    and (_MUJOCO34_DIR / "mujoco").is_dir()
):
    sys.path.insert(0, str(_MUJOCO34_DIR))

# Bootstrap OpenGL BEFORE importing mujoco
ensure_mujoco_gl_ready()

import mujoco  # noqa: E402


def ensure_mujoco4_compat() -> None:
    """Idempotent MuJoCo 4.x compatibility shim for unmodified DexJoCo `controllers.opspace`.

    MuJoCo 3.4 calls `mujoco.mj_fullM(model, dst, data.qM)`.
    MuJoCo 4.x replaced `data.qM` with `data.M` and changed signature to `mujoco.mj_fullM(model, data, dst)`.
    This shim preserves 100% identical dense inertia matrix `M` with ZERO modifications to `dexjoco1/`.
    """
    global _MJ4_SHIMMED
    if _MJ4_SHIMMED:
        return
    _MJ4_SHIMMED = True

    if hasattr(mujoco.MjData, "qM"):
        return

    class _MuJoCo4qMProxy:
        __slots__ = ("_data",)

        def __init__(self, data: Any) -> None:
            self._data = data

    _orig_mj_fullM = mujoco.mj_fullM

    def _compat_mj_fullM(model: Any, a: Any, b: Any) -> Any:
        if isinstance(b, _MuJoCo4qMProxy):
            return _orig_mj_fullM(model, b._data, a)
        return _orig_mj_fullM(model, a, b)

    mujoco.MjData.qM = property(lambda self: _MuJoCo4qMProxy(self))  # type: ignore[attr-defined]
    mujoco.mj_fullM = _compat_mj_fullM


ensure_mujoco4_compat()

if str(DEXJOCO_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(DEXJOCO_REPO_SRC))


# Exact mapping matching official `dexjoco.env_factory.TASKS` / `TASK_IDS`, imported directly
# without pulling in optional `lerobot` dependency from `dexjoco.configs`.
TASK_ENV_MODULES: Dict[str, Tuple[str, str]] = {
    "water_plant": ("dexjoco.envs.water_plant", "WaterPlantEnv"),
    "fold_glasses": ("dexjoco.envs.fold_glasses", "FoldGlassesEnv"),
    "click_mouse": ("dexjoco.envs.click_mouse", "ClickMouseEnv"),
    "pinch_tongs": ("dexjoco.envs.pinch_tongs", "PinchTongsEnv"),
    "pick_bucket": ("dexjoco.envs.pick_bucket", "PickBucketEnv"),
    "hammer_nail": ("dexjoco.envs.hammer_nail", "HammerNailEnv"),
    "bimanual_microwave_cook": ("dexjoco.envs.bimanual_microwave_cook", "BimanualMicrowaveCookEnv"),
    "bimanual_unlock_ipad": ("dexjoco.envs.bimanual_unlock_ipad", "BimanualUnlockIpadEnv"),
    "bimanual_hanoi": ("dexjoco.envs.bimanual_hanoi", "BimanualHanoiEnv"),
    "bimanual_assembly": ("dexjoco.envs.bimanual_assembly", "BimanualAssemblyEnv"),
    "bimanual_photograph": ("dexjoco.envs.bimanual_photograph", "BimanualPhotographEnv"),
}


def _load_official_env_cls(task: str):
    if task not in TASK_ENV_MODULES:
        raise ValueError(f"Unknown DexJoCo task {task!r}. Valid: {list(TASK_ENV_MODULES.keys())}")
    mod_name, cls_name = TASK_ENV_MODULES[task]
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def resize_views(
    obs: Dict[str, Any],
    cameras: Sequence[str],
    img_size: int = 224,
) -> np.ndarray:
    """Resize obs['images'] views in exact `cameras` order -> uint8 (V, 3, img_size, img_size).

    Uses PIL BILINEAR (ZERO cv2 dependency). Index 0 is always `ego`, followed by wrist views.
    """
    images = obs["images"]
    views = []
    for cam in cameras:
        arr = np.asarray(images[cam], dtype=np.uint8)
        if arr.shape[0] != img_size or arr.shape[1] != img_size:
            pil = Image.fromarray(arr, mode="RGB").resize(
                (img_size, img_size), Image.Resampling.BILINEAR
            )
            arr = np.asarray(pil, dtype=np.uint8)
        # HWC -> CHW
        views.append(np.transpose(arr, (2, 0, 1)))
    return np.ascontiguousarray(np.stack(views, axis=0), dtype=np.uint8)


class DexJoCoEnvWrapper:
    """Strictly compliant DexJoCo v1.1 environment wrapper."""

    def __init__(
        self,
        task: str,
        regime: str = "rand_full",
        render_mode: str = "rgb_array",
        render_width: int = 640,
        render_height: int = 640,
        offsamples: int = 0,
        randomize_dynamics: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if regime not in ("rand_obj", "rand_full"):
            raise ValueError(f"Invalid regime {regime!r}; expected 'rand_obj' or 'rand_full'")
        if render_mode not in ("rgb_array", "human", "none"):
            raise ValueError(f"Invalid render_mode {render_mode!r}")

        self.task = task
        self.regime = regime
        self.spec: TaskSpec = get_task_spec(task)
        self.cameras: Tuple[str, ...] = self.spec.cameras
        self.bimanual: bool = self.spec.bimanual
        self.render_mode = render_mode
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.offsamples = int(offsamples)
        self.randomize = regime == "rand_full"
        self.randomize_dynamics = bool(randomize_dynamics)

        env_cls = _load_official_env_cls(task)
        self.env = env_cls(
            render_mode=self.render_mode,
            action_format="quaternion",
            randomize=self.randomize,
            randomize_dynamics=self.randomize_dynamics,
            render_width=self.render_width,
            render_height=self.render_height,
            seed=seed,
            offsamples=self.offsamples,
        )

        # Skip rendering excluded side cameras ("left"/"right" -> ego_left/ego_right) on single-arm tasks.
        # Official `dexjoco1/` stays 100% unmodified; physics & allowed ("front"/"handcam_rgb") pixels are bit-exact!
        if (not self.bimanual) and self.render_mode == "rgb_array" and hasattr(self.env, "render_camera"):
            _orig_render_camera = self.env.render_camera
            _excluded_mujoco_cams = frozenset(("left", "right"))

            def _filtered_render_camera(camera: str):
                if camera in _excluded_mujoco_cams:
                    return None
                return _orig_render_camera(camera)

            self.env.render_camera = _filtered_render_camera

    @property
    def max_episode_steps(self) -> int:
        return self.spec.max_episode_steps

    @property
    def raw_action_dim(self) -> int:
        return self.spec.raw_action_dim

    @property
    def raw_state_dim(self) -> int:
        return self.spec.raw_state_dim

    def _filter_obs(self, raw_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Enforce strict non-privileged observation and apples-to-apples camera filter."""
        agent_pos = np.asarray(raw_obs["agent_pos"], dtype=np.float32).copy()
        if agent_pos.shape != (self.spec.raw_state_dim,):
            raise RuntimeError(
                f"Expected agent_pos shape {(self.spec.raw_state_dim,)}, got {agent_pos.shape}"
            )
        images: Dict[str, np.ndarray] = {}
        if self.render_mode != "none":
            raw_pixels = raw_obs["pixels"]
            for cam in self.cameras:
                if cam not in raw_pixels:
                    raise KeyError(f"Required camera {cam!r} missing from env pixels {list(raw_pixels.keys())}")
                images[cam] = np.ascontiguousarray(raw_pixels[cam], dtype=np.uint8)
        return {
            "images": images,
            "agent_pos": agent_pos,
        }

    def _sanitize_action(self, raw_action_wxyz: np.ndarray) -> np.ndarray:
        action = np.asarray(raw_action_wxyz, dtype=np.float64).reshape(-1).copy()
        if action.shape != (self.spec.raw_action_dim,):
            raise ValueError(
                f"Expected raw_action_wxyz shape {(self.spec.raw_action_dim,)}, got {action.shape}"
            )
        # Ensure unit quaternions without altering already-unit actions bit-for-bit
        offsets = (0, 23) if self.bimanual else (0,)
        for off in offsets:
            q = action[off + 3 : off + 7]
            n = float(np.linalg.norm(q))
            if n < 1e-8:
                action[off + 3 : off + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            elif abs(n - 1.0) > 1e-6:
                action[off + 3 : off + 7] = q / n
        return action

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        raw_obs, info = self.env.reset(seed=seed, options=options)
        return self._filter_obs(raw_obs), dict(info)

    def step(
        self,
        raw_action_wxyz: np.ndarray,
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        action = self._sanitize_action(raw_action_wxyz)
        raw_obs, reward, terminated, truncated, info = self.env.step(action)
        return (
            self._filter_obs(raw_obs),
            float(reward),
            bool(terminated),
            bool(truncated),
            dict(info),
        )

    def resize_views(self, obs: Dict[str, Any], img_size: int = 224) -> np.ndarray:
        """Resize filtered obs['images'] -> uint8 (V, 3, img_size, img_size) in canonical camera order."""
        return resize_views(obs, self.cameras, img_size=img_size)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()

    def __enter__(self) -> "DexJoCoEnvWrapper":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def make_dexjoco_env(
    task: str,
    regime: str = "rand_full",
    render_mode: str = "rgb_array",
    render_width: int = 640,
    render_height: int = 640,
    offsamples: int = 0,
    randomize_dynamics: bool = False,
    seed: Optional[int] = None,
) -> DexJoCoEnvWrapper:
    """Convenience factory returning a strictly compliant `DexJoCoEnvWrapper`."""
    return DexJoCoEnvWrapper(
        task=task,
        regime=regime,
        render_mode=render_mode,
        render_width=render_width,
        render_height=render_height,
        offsamples=offsamples,
        randomize_dynamics=randomize_dynamics,
        seed=seed,
    )
