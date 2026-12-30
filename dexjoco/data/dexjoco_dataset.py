"""RAM-Cached Multi-Horizon DexJoCo Dataset & Asymmetric GPU Visual Augmentor for DINO-JEPA v6.2.

Key Guarantees:
1. Widened strided multi-horizon temporal window (100% backward-compatible with v6.1):
     Context: `[-64, -24, -6, 0]` (v6.2 default; explicit `context_offsets` override supports v6.1 `[-18, -9, -3, 0]`)
     Future:  `[+2, +8, +16, +32]` (4 frames)
     -> Total `T = 8` frames of shape `(8, V, 3, 224, 224)` uint8 (`V=2` single-arm, `V=3` bimanual;
        index `0` is ALWAYS `ego`, indices `1..V-1` are wrist views!), clamped strictly to `[ep_start, ep_end]`.
2. Exact Full-Episode 3-Scale Causal Frozen-`blk7` Quadrant Wrist Memory:
     - `pool_wrist_blk7_quadrants`: `(N, n_prefix+256, 384) -> 2x2 quadrants of 8x8 -> (N, 4, 384)` fp32 RMSNorm.
     - `precompute_wrist_blk7_memory`: offline exact causal EMA (`gammas=(0.960, 0.990, 0.997)`) saved as fp16
       `wrist_blk7_mem.npy` `(total_frames, 3, num_wrist_views, 4, 384)` and loaded lazily via zero-RAM `mmap`.
3. Same-Episode Early Wrist Frame (`early_wrist_imgs`, `early_progress`):
     - Samples `t_early_rel in [0, min(15, ep_len - 1)]` from the SAME episode and decodes wrist camera(s) ONLY
       for label-free empty-hand negative supervision (zero extra `ego` decoding!).
4. Strict non-privileged proprio separation:
     - `static_prop`: `(8, D_prop)` float32 (normalized 25D/50D static pose+fingers ONLY!)
     - `proprio`:     `(8, 2 * D_prop)` float32 (`[static_prop, vel_prop]`, where `vel_prop` is
       strictly for the `VelSens == 0` audit probe and NEVER fed to the policy!).
5. Training-only precision action-chunk speed warp (`s ~ U(0.95, 1.05)` with exact SLERP on rotation!)
   and tightened state-action co-jitter (`delta_p ~ N(0, 1.5mm)`, `delta_theta ~ N(0, 1.0 deg)`,
   `delta_f ~ N(0, 0.02 rad)`) compensated exactly in the local-TCP relative target chunk!
6. Fully Vectorized `AsymmetricGPUVisualAugmentor` (ZERO per-sample Python loops / ZERO `.item()` GPU syncs):
     - `ego` (index `0`): fused affine + perspective homography / 3D tilt DR (`+/-0.08`, `p=0.70`),
       strong ColorJitter/gamma/sensor noise, and vectorized cutout occlusion.
     - `wrist` views (indices `1..V-1`): crisp precision `<= 1 px` vectorized shift (NO Gaussian blur,
       NO 5-bit JPEG quantization!) + strong `rand_full` photometric/brightness/contrast/gamma/RGB-tint DR.
     - Temporally consistent across all `T` frames, ZERO horizontal flip!
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

try:
    import torchvision.io as _tvio
except Exception:  # pragma: no cover
    _tvio = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CACHE_DIR, DexJoCoModelConfig, get_task_spec
from data.action_codec import (
    encode_action_chunk,
    encode_state,
    interpolate_raw_actions,
    perturb_raw_state,
)


class JpegFrameStore:
    """Compact packed binary JPEG frame store with optional full RAM byte caching."""

    def __init__(self, bin_path: Path, idx_path: Path, cache_in_ram: bool = True):
        self.bin_path = Path(bin_path)
        self.idx_path = Path(idx_path)
        idx_arr = np.load(self.idx_path).astype(np.int64)
        if idx_arr.ndim == 1:
            self._starts = idx_arr[:-1]
            self._ends = idx_arr[1:]
        elif idx_arr.ndim == 2 and idx_arr.shape[1] == 2:
            self._starts = idx_arr[:, 0]
            self._ends = idx_arr[:, 0] + idx_arr[:, 1]
        else:
            raise ValueError(f"Unsupported idx array shape {idx_arr.shape} in {idx_path}")

        self.num_frames = int(len(self._starts))
        self.cache_in_ram = bool(cache_in_ram)
        self._ram_buf: Optional[bytes] = None
        self._fp = None

        if self.cache_in_ram:
            with open(self.bin_path, "rb") as f:
                self._ram_buf = f.read()

    def _ensure_open(self) -> None:
        if (not self.cache_in_ram) and self._fp is None:
            self._fp = open(self.bin_path, "rb")

    def read_bytes(self, frame_idx: int) -> bytes:
        s = int(self._starts[frame_idx])
        e = int(self._ends[frame_idx])
        if self._ram_buf is not None:
            return self._ram_buf[s:e]
        self._ensure_open()
        assert self._fp is not None
        self._fp.seek(s)
        return self._fp.read(e - s)

    def decode_chw(self, frame_idx: int) -> torch.Tensor:
        """Decode frame -> uint8 torch.Tensor `(3, H, W)` (uses fast C++ torchvision decode_jpeg)."""
        raw = self.read_bytes(frame_idx)
        if _tvio is not None:
            try:
                buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                return _tvio.decode_jpeg(buf)
            except Exception:
                pass
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))

    def decode_hwc(self, frame_idx: int) -> np.ndarray:
        raw = self.read_bytes(frame_idx)
        with Image.open(io.BytesIO(raw)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, frame_idx: int) -> np.ndarray:
        return self.decode_hwc(frame_idx)

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
            self._fp = None


def _resolve_task_cache_dir(cache_dir: Path | str, task: str, regime: str) -> Path:
    base = Path(cache_dir)
    if (base / "meta.json").exists():
        return base
    nested = base / regime / task
    if (nested / "meta.json").exists():
        return nested
    raise FileNotFoundError(
        f"Prepared cache not found at {nested} (or {base}). "
        f"Run `python -m data.prepare_cache --task {task} --regime {regime}` first."
    )


def pool_wrist_blk7_quadrants(tokens_blk7_wrist: torch.Tensor, n_prefix: int = 1) -> torch.Tensor:
    """Pool frozen DINOv2 `blk7` wrist patch tokens into `2x2` fp32 RMSNorm'd quadrant tokens.

    Args:
        tokens_blk7_wrist: `(N, n_prefix + 256, 384)` (or `(*lead, n_prefix + g*g, C)`).
        n_prefix: Number of leading non-patch tokens (default `1` for CLS token on DINOv2-S/14).

    Returns:
        `(N, 4, 384)` (or `(*lead, 4, C)`) `float32` tensor in `[TL, TR, BL, BR]` quadrant order,
        each normalized with per-quadrant fp32 RMSNorm `q / sqrt(mean(q^2, dim=-1) + 1e-6)`.
    """
    if tokens_blk7_wrist.ndim < 3:
        raise ValueError(
            f"Expected tokens_blk7_wrist with ndim >= 3 (N, n_prefix+256, C), got shape {tuple(tokens_blk7_wrist.shape)}"
        )
    patches = tokens_blk7_wrist[..., int(n_prefix) :, :].float()
    lead = patches.shape[:-2]
    num_patches = int(patches.shape[-2])
    dim = int(patches.shape[-1])
    grid_sz = int(math.isqrt(num_patches))
    if grid_sz * grid_sz != num_patches or (grid_sz % 2) != 0:
        raise ValueError(
            f"Expected even square patch count after stripping n_prefix={n_prefix} (e.g. 256=16x16), "
            f"got {num_patches} patches from input shape {tuple(tokens_blk7_wrist.shape)}"
        )
    half = grid_sz // 2
    # Reshape (*lead, 16, 16, C) -> (*lead, 2, 8, 2, 8, C) -> mean over (8x8) per quadrant -> (*lead, 4, C)
    q = patches.reshape(*lead, 2, half, 2, half, dim).mean(dim=(-4, -2)).reshape(*lead, 4, dim)
    q = q / torch.sqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return q


def _close_memmap(arr: Optional[np.ndarray]) -> None:
    """Safely release underlying mmap handle (prevents Windows file-lock issues on replace)."""
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def precompute_wrist_blk7_memory(
    cache_dir: Path | str,
    dino_encoder: nn.Module,
    gammas: Tuple[float, ...] = (0.960, 0.990, 0.997),
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    force: bool = False,
) -> Path:
    """Offline precompute exact full-episode 3-scale causal EMA of frozen `blk7` 2x2-quadrant wrist memory.

    Saves:
        - `cache_dir / "wrist_blk7_mem.npy"`: `float16` array `(total_frames, len(gammas), num_wrist_views, 4, 384)`
        - `cache_dir / "wrist_blk7_mem_meta.json"`: metadata (`gammas`, `num_frames`, `num_wrist_views`, ...)

    Skips immediately if `wrist_blk7_mem.npy` + metadata already exist with matching shape and `gammas`
    and `not force`.
    """
    cache_path = Path(cache_dir)
    meta_file = cache_path / "meta.json"
    ep_file = cache_path / "episodes.npz"
    if not meta_file.exists():
        raise FileNotFoundError(f"Task cache meta.json not found at {meta_file}")
    if not ep_file.exists():
        raise FileNotFoundError(f"Task cache episodes.npz not found at {ep_file}")

    with open(meta_file, "r", encoding="utf-8") as f:
        ds_meta: Dict[str, Any] = json.load(f)

    cameras = tuple(str(c) for c in ds_meta["cameras"])
    if len(cameras) < 2 or cameras[0] != "ego":
        raise ValueError(f"Expected cameras starting with 'ego' + wrist view(s), got {cameras}")
    wrist_cams = cameras[1:]
    num_wrist_views = len(wrist_cams)
    total_frames = int(ds_meta["total_frames"])

    gammas_tuple = tuple(float(g) for g in gammas)
    num_gammas = len(gammas_tuple)
    if num_gammas < 1:
        raise ValueError("gammas must contain at least one decay factor")

    enc = dino_encoder
    if not hasattr(enc, "forward_frozen_prefix") and hasattr(enc, "vis_encoder"):
        enc = enc.vis_encoder  # type: ignore[assignment]
    if not hasattr(enc, "forward_frozen_prefix"):
        raise AttributeError("dino_encoder must implement `forward_frozen_prefix(imgs_uint8)`")

    cfg_vit_dim = int(getattr(getattr(enc, "cfg", None), "vit_dim", 384))
    dino_backbone = getattr(enc, "dino", enc)
    n_prefix = 1 + int(getattr(dino_backbone, "num_register_tokens", 0))

    npy_path = cache_path / "wrist_blk7_mem.npy"
    mem_meta_path = cache_path / "wrist_blk7_mem_meta.json"

    # Fast skip if valid matching cache already exists
    if (not force) and npy_path.exists() and mem_meta_path.exists():
        try:
            saved_meta = json.loads(mem_meta_path.read_text(encoding="utf-8"))
            saved_gammas = [float(g) for g in saved_meta.get("gammas", [])]
            gammas_ok = (
                len(saved_gammas) == num_gammas
                and all(abs(a - b) <= 1e-6 for a, b in zip(saved_gammas, gammas_tuple))
            )
            meta_ok = (
                gammas_ok
                and int(saved_meta.get("num_frames", -1)) == total_frames
                and int(saved_meta.get("num_wrist_views", -1)) == num_wrist_views
            )
            if meta_ok:
                mm = np.load(str(npy_path), mmap_mode="r")
                try:
                    saved_vit_dim = int(saved_meta.get("vit_dim", cfg_vit_dim))
                    expected_shape = (total_frames, num_gammas, num_wrist_views, 4, saved_vit_dim)
                    if mm.shape == expected_shape and mm.dtype == np.float16:
                        return npy_path
                finally:
                    _close_memmap(mm)
                    del mm
        except Exception:
            pass

    ep_npz = np.load(ep_file, allow_pickle=False)
    ep_starts = ep_npz["ep_starts"].astype(np.int64)
    ep_lengths = ep_npz["ep_lengths"].astype(np.int64)

    if device is None:
        try:
            run_device = next(enc.parameters()).device
        except StopIteration:
            try:
                run_device = next(enc.buffers()).device
            except StopIteration:
                run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        run_device = torch.device(device)

    use_amp = run_device.type == "cuda"
    bs = max(1, int(batch_size))

    mem_out: Optional[np.ndarray] = None
    vit_dim_actual: int = cfg_vit_dim
    g_arr = np.asarray(gammas_tuple, dtype=np.float64).reshape(num_gammas, 1, 1)
    om_g_arr = 1.0 - g_arr

    was_training = bool(enc.training)
    enc.eval()
    try:
        for v_idx, cam in enumerate(wrist_cams):
            store = JpegFrameStore(
                cache_path / f"{cam}.bin",
                cache_path / f"{cam}.idx.npy",
                cache_in_ram=False,
            )
            try:
                if store.num_frames != total_frames:
                    raise ValueError(
                        f"Frame count mismatch for {cam}: store={store.num_frames}, meta={total_frames}"
                    )
                q_view: Optional[np.ndarray] = None
                for start in range(0, total_frames, bs):
                    end = min(total_frames, start + bs)
                    imgs_uint8 = torch.stack([store.decode_chw(i) for i in range(start, end)], dim=0)
                    imgs_uint8 = imgs_uint8.to(run_device, non_blocking=use_amp)
                    with torch.no_grad(), torch.amp.autocast(
                        device_type=run_device.type,
                        dtype=(torch.bfloat16 if use_amp else torch.float32),
                        enabled=use_amp,
                    ):
                        prefix_out = enc.forward_frozen_prefix(imgs_uint8)
                        tokens_blk7 = prefix_out[0] if isinstance(prefix_out, (tuple, list)) else prefix_out
                        q_batch = pool_wrist_blk7_quadrants(tokens_blk7, n_prefix=n_prefix)  # (B, 4, C) fp32
                    q_np = q_batch.detach().cpu().numpy()
                    if q_view is None:
                        vit_dim_actual = int(q_np.shape[-1])
                        q_view = np.empty((total_frames, 4, vit_dim_actual), dtype=np.float32)
                        if mem_out is None:
                            mem_out = np.zeros(
                                (total_frames, num_gammas, num_wrist_views, 4, vit_dim_actual),
                                dtype=np.float16,
                            )
                    q_view[start:end] = q_np

                assert q_view is not None and mem_out is not None
                # Exact per-episode causal running EMA in float64 -> stored as float16
                for ei in range(len(ep_starts)):
                    s = int(ep_starts[ei])
                    L = int(ep_lengths[ei])
                    if L <= 0:
                        continue
                    q0 = q_view[s].astype(np.float64, copy=False)  # (4, C)
                    ema = np.broadcast_to(q0[None, :, :], (num_gammas, 4, vit_dim_actual)).copy()
                    mem_out[s, :, v_idx] = ema.astype(np.float16)
                    for t_rel in range(1, L):
                        ema *= g_arr
                        ema += om_g_arr * q_view[s + t_rel][None, :, :]
                        mem_out[s + t_rel, :, v_idx] = ema.astype(np.float16)
            finally:
                store.close()
    finally:
        enc.train(was_training)

    assert mem_out is not None
    tmp_npy = cache_path / "wrist_blk7_mem.tmp.npy"
    np.save(str(tmp_npy), mem_out)
    os.replace(str(tmp_npy), str(npy_path))

    mem_meta = {
        "gammas": list(gammas_tuple),
        "num_frames": int(total_frames),
        "num_wrist_views": int(num_wrist_views),
        "wrist_cameras": list(wrist_cams),
        "num_quadrants": 4,
        "vit_dim": int(vit_dim_actual),
        "dtype": "float16",
        "shape": [int(d) for d in mem_out.shape],
    }
    tmp_meta = cache_path / "wrist_blk7_mem_meta.tmp.json"
    tmp_meta.write_text(json.dumps(mem_meta, indent=2), encoding="utf-8")
    os.replace(str(tmp_meta), str(mem_meta_path))
    return npy_path



def precompute_ego_v63_caches(
    cache_dir: Path | str,
    dino_encoder: nn.Module,
    ego_gammas: Tuple[float, ...] = (0.9867, 0.9960, 0.9987),
    precompute_blk11_4x4: bool = False,
    target_grid: int = 4,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    force: bool = False,
) -> Dict[str, Path]:
    """Offline precompute v6.3 frozen DINOv2 `ego` caches in ONE pass over `ego.bin`:
    - `ego_blk7_mem.npy`: float16 `(total_frames, 3, 4, 384)` — exact 3-scale (1.5s/5s/15s) causal ego memory (Step 1)
    - `ego_blk11_4x4.npy`: float16 `(total_frames, 16, 384)` — exact frozen pretrained blk11 4x4 RMSNorm grids (Step 2)
    """
    cache_path = Path(cache_dir)
    meta_file = cache_path / "meta.json"
    ep_file = cache_path / "episodes.npz"
    with open(meta_file, "r", encoding="utf-8") as f:
        ds_meta: Dict[str, Any] = json.load(f)
    total_frames = int(ds_meta["total_frames"])
    gammas_tuple = tuple(float(g) for g in ego_gammas)
    num_gammas = len(gammas_tuple)
    g_out = int(target_grid)
    n_sp = g_out * g_out

    enc = dino_encoder
    if not hasattr(enc, "forward_frozen_prefix") and hasattr(enc, "vis_encoder"):
        enc = enc.vis_encoder  # type: ignore[assignment]
    cfg_vit_dim = int(getattr(getattr(enc, "cfg", None), "vit_dim", 384))
    dino_backbone = getattr(enc, "dino", enc)
    n_prefix = 1 + int(getattr(dino_backbone, "num_register_tokens", 0))

    mem_npy = cache_path / "ego_blk7_mem.npy"
    mem_meta = cache_path / "ego_blk7_mem_meta.json"
    b11_npy = cache_path / "ego_blk11_4x4.npy"
    b11_meta = cache_path / "ego_blk11_4x4_meta.json"

    need_mem = bool(force) or (not mem_npy.exists()) or (not mem_meta.exists())
    if not need_mem:
        try:
            sm = json.loads(mem_meta.read_text(encoding="utf-8"))
            sg = [float(x) for x in sm.get("gammas", [])]
            ok = (
                len(sg) == num_gammas
                and all(abs(a - b) <= 1e-6 for a, b in zip(sg, gammas_tuple))
                and int(sm.get("num_frames", -1)) == total_frames
            )
            if ok:
                mm = np.load(str(mem_npy), mmap_mode="r")
                try:
                    ok = mm.shape == (total_frames, num_gammas, 4, int(sm.get("vit_dim", cfg_vit_dim))) and mm.dtype == np.float16
                finally:
                    _close_memmap(mm)
                    del mm
            need_mem = not ok
        except Exception:
            need_mem = True

    need_b11 = False
    if precompute_blk11_4x4:
        need_b11 = bool(force) or (not b11_npy.exists()) or (not b11_meta.exists())
        if not need_b11:
            try:
                sb = json.loads(b11_meta.read_text(encoding="utf-8"))
                ok = int(sb.get("num_frames", -1)) == total_frames and int(sb.get("grid_size", -1)) == g_out
                if ok:
                    mm = np.load(str(b11_npy), mmap_mode="r")
                    try:
                        ok = mm.shape == (total_frames, n_sp, int(sb.get("vit_dim", cfg_vit_dim))) and mm.dtype == np.float16
                    finally:
                        _close_memmap(mm)
                        del mm
                need_b11 = not ok
            except Exception:
                need_b11 = True

    out_paths: Dict[str, Path] = {"ego_blk7_mem": mem_npy}
    if precompute_blk11_4x4:
        out_paths["ego_blk11_4x4"] = b11_npy
    if (not need_mem) and (not need_b11):
        return out_paths

    ep_npz = np.load(ep_file, allow_pickle=False)
    ep_starts = ep_npz["ep_starts"].astype(np.int64)
    ep_lengths = ep_npz["ep_lengths"].astype(np.int64)

    if device is None:
        try:
            run_device = next(enc.parameters()).device
        except StopIteration:
            run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        run_device = torch.device(device)

    use_amp = run_device.type == "cuda"
    bs = max(1, int(batch_size))
    g_arr = np.asarray(gammas_tuple, dtype=np.float64).reshape(num_gammas, 1, 1)
    om_g_arr = 1.0 - g_arr

    q_ego: Optional[np.ndarray] = None
    b11_out: Optional[np.ndarray] = None
    vit_dim_actual = cfg_vit_dim

    was_training = bool(enc.training)
    enc.eval()
    store = JpegFrameStore(cache_path / "ego.bin", cache_path / "ego.idx.npy", cache_in_ram=False)
    try:
        if store.num_frames != total_frames:
            raise ValueError(f"Frame count mismatch for ego: store={store.num_frames}, meta={total_frames}")
        for start in range(0, total_frames, bs):
            end = min(total_frames, start + bs)
            imgs_uint8 = torch.stack([store.decode_chw(i) for i in range(start, end)], dim=0)
            imgs_uint8 = imgs_uint8.to(run_device, non_blocking=use_amp)
            with torch.no_grad(), torch.amp.autocast(
                device_type=run_device.type,
                dtype=(torch.bfloat16 if use_amp else torch.float32),
                enabled=use_amp,
            ):
                prefix_out = enc.forward_frozen_prefix(imgs_uint8)
                tokens_blk7 = prefix_out[0] if isinstance(prefix_out, (tuple, list)) else prefix_out
                if need_mem:
                    q_batch = pool_wrist_blk7_quadrants(tokens_blk7, n_prefix=n_prefix)  # (B, 4, C) fp32
                if need_b11:
                    b11_batch = enc.forward_frozen_ego_blk11_4x4(tokens_blk7, target_grid=g_out)  # (B, 16, C) fp32

            if need_mem:
                q_np = q_batch.detach().cpu().numpy()
                if q_ego is None:
                    vit_dim_actual = int(q_np.shape[-1])
                    q_ego = np.empty((total_frames, 4, vit_dim_actual), dtype=np.float32)
                q_ego[start:end] = q_np
            if need_b11:
                b11_np = b11_batch.detach().cpu().numpy()
                if b11_out is None:
                    vit_dim_actual = int(b11_np.shape[-1])
                    b11_out = np.empty((total_frames, n_sp, vit_dim_actual), dtype=np.float16)
                b11_out[start:end] = b11_np.astype(np.float16)
    finally:
        store.close()
        enc.train(was_training)

    if need_mem and q_ego is not None:
        mem_out = np.zeros((total_frames, num_gammas, 4, vit_dim_actual), dtype=np.float16)
        for ei in range(len(ep_starts)):
            s = int(ep_starts[ei])
            L = int(ep_lengths[ei])
            if L <= 0:
                continue
            q0 = q_ego[s].astype(np.float64, copy=False)
            ema = np.broadcast_to(q0[None, :, :], (num_gammas, 4, vit_dim_actual)).copy()
            mem_out[s] = ema.astype(np.float16)
            for t_rel in range(1, L):
                ema *= g_arr
                ema += om_g_arr * q_ego[s + t_rel][None, :, :]
                mem_out[s + t_rel] = ema.astype(np.float16)
        tmp_mem = cache_path / "ego_blk7_mem.tmp.npy"
        np.save(str(tmp_mem), mem_out)
        tmp_mem.replace(mem_npy)
        mem_meta.write_text(
            json.dumps(
                {"gammas": list(gammas_tuple), "num_frames": total_frames, "vit_dim": vit_dim_actual, "dtype": "float16"},
                indent=2,
            ),
            encoding="utf-8",
        )

    if need_b11 and b11_out is not None:
        tmp_b11 = cache_path / "ego_blk11_4x4.tmp.npy"
        np.save(str(tmp_b11), b11_out)
        tmp_b11.replace(b11_npy)
        b11_meta.write_text(
            json.dumps(
                {"grid_size": g_out, "num_frames": total_frames, "vit_dim": vit_dim_actual, "dtype": "float16"},
                indent=2,
            ),
            encoding="utf-8",
        )
    return out_paths


class DexJoCoMultiHorizonDataset(Dataset):
    """RAM-cached multi-horizon dataset for DexJoCo v1.1 DINO-JEPA v6.2 (100% v6.1 backward-compatible)."""

    def __init__(
        self,
        cache_dir: Path | str = CACHE_DIR,
        task: str = "water_plant",
        regime: str = "rand_full",
        split: str = "train",
        cfg: Optional[DexJoCoModelConfig] = None,
        cache_in_ram: bool = True,
        augment_actions: bool = True,
        stride: int = 1,
        speed_warp_range: Tuple[float, float] = (0.95, 1.05),
        cojitter_pos_std: float = 0.0015,
        cojitter_rot_deg: float = 1.0,
        cojitter_finger_std: float = 0.02,
        aug_seed: Optional[int] = None,
        context_offsets: Optional[Sequence[int]] = None,
        use_quadrant_wrist_mem: Optional[bool] = None,
        use_ego_mem: Optional[bool] = None,
        use_rolling_ego_planner: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.task = str(task)
        self.regime = str(regime)
        self.split = str(split).lower()
        if self.split not in ("train", "val", "all"):
            raise ValueError(f"Invalid split {split!r}; expected 'train', 'val', or 'all'")

        self.spec = get_task_spec(self.task)
        self.task_cache_dir = _resolve_task_cache_dir(cache_dir, self.task, self.regime)
        self.cache_in_ram = bool(cache_in_ram)
        self.augment_actions = bool(augment_actions) and (self.split == "train")
        self.stride = max(1, int(stride))
        self.speed_warp_range = (float(speed_warp_range[0]), float(speed_warp_range[1]))
        self.cojitter_pos_std = float(cojitter_pos_std)
        self.cojitter_rot_deg = float(cojitter_rot_deg)
        self.cojitter_finger_std = float(cojitter_finger_std)
        self._rng = np.random.default_rng(aug_seed)

        with open(self.task_cache_dir / "meta.json", "r", encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)
        self.metadata = self.meta

        self.bimanual: bool = bool(self.meta["bimanual"])
        if self.bimanual != self.spec.bimanual:
            raise ValueError(f"Cache bimanual={self.bimanual} conflicts with task spec {self.spec.bimanual}")
        self.cameras: Tuple[str, ...] = tuple(self.meta["cameras"])
        if self.cameras != self.spec.cameras:
            raise ValueError(f"Cache cameras={self.cameras} conflicts with strict protocol {self.spec.cameras}")
        self.num_wrist_views: int = len(self.cameras) - 1

        if cfg is None:
            self.cfg = DexJoCoModelConfig(bimanual=self.bimanual)
        else:
            self.cfg = cfg
            if self.cfg.bimanual != self.bimanual:
                raise ValueError(
                    f"cfg.bimanual={self.cfg.bimanual} conflicts with task {self.task!r} (bimanual={self.bimanual})"
                )

        if context_offsets is not None:
            self.context_offsets: Tuple[int, ...] = tuple(int(o) for o in context_offsets)
        else:
            self.context_offsets = tuple(int(o) for o in self.cfg.context_offsets)
        if len(self.context_offsets) < 1:
            raise ValueError("context_offsets must be non-empty")

        self.jepa_horizons: Tuple[int, ...] = tuple(int(h) for h in self.cfg.jepa_horizons)
        self.window_offsets: Tuple[int, ...] = self.context_offsets + self.jepa_horizons
        self.context_len: int = len(self.context_offsets)
        self.chunk_len: int = int(self.cfg.chunk_len)

        # Train-only normalization stats (all std >= 0.02)
        self.prop_mean = np.asarray(self.meta["prop_mean"], dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(self.meta["prop_std"], dtype=np.float32), 0.02)
        self.vel_mean = np.asarray(self.meta["vel_mean"], dtype=np.float32)
        self.vel_std = np.maximum(np.asarray(self.meta["vel_std"], dtype=np.float32), 0.02)
        self.act_mean = np.asarray(self.meta["act_mean"], dtype=np.float32)
        self.act_std = np.maximum(np.asarray(self.meta["act_std"], dtype=np.float32), 0.02)

        ep_npz = np.load(self.task_cache_dir / "episodes.npz", allow_pickle=False)
        self.ep_starts = ep_npz["ep_starts"].astype(np.int64)
        self.ep_lengths = ep_npz["ep_lengths"].astype(np.int64)
        self.ep_split = ep_npz["ep_split"].astype(np.int8)
        self.train_ep_ids = ep_npz["train_ep_ids"].astype(np.int64)
        self.val_ep_ids = ep_npz["val_ep_ids"].astype(np.int64)

        fr_npz = np.load(self.task_cache_dir / "frames.npz", allow_pickle=False)
        self.raw_state = fr_npz["raw_state"].astype(np.float64)
        self.raw_action = fr_npz["raw_action"].astype(np.float64)
        self.encoded_state = fr_npz["encoded_state"].astype(np.float32)
        self.encoded_vel = fr_npz["encoded_vel"].astype(np.float32)
        self.episode_progress = fr_npz["episode_progress"].astype(np.float32)

        # Camera JPEG stores ordered strictly as self.cameras (index 0 == "ego", 1..V-1 == wrist views)
        self.stores: Dict[str, JpegFrameStore] = {
            cam: JpegFrameStore(
                self.task_cache_dir / f"{cam}.bin",
                self.task_cache_dir / f"{cam}.idx.npy",
                cache_in_ram=self.cache_in_ram,
            )
            for cam in self.cameras
        }
        self._store_list: List[JpegFrameStore] = [self.stores[cam] for cam in self.cameras]
        self._wrist_store_list: List[JpegFrameStore] = self._store_list[1:]

        # Optional zero-RAM mmap of precomputed exact 3-scale causal frozen-blk7 quadrant wrist memory
        if use_quadrant_wrist_mem is None:
            self.use_quadrant_wrist_mem: bool = bool(getattr(self.cfg, "use_quadrant_wrist_mem", True))
        else:
            self.use_quadrant_wrist_mem = bool(use_quadrant_wrist_mem)
        self._wrist_mem_path: Optional[Path] = None
        self._wrist_mem_mmap: Optional[np.ndarray] = None
        self.reload_wrist_memory()

        # v6.3 Step 1 & Step 2: optional zero-RAM mmaps for 3-scale ego memory & frozen blk11 4x4 ego grids
        self.use_ego_mem: bool = (
            bool(getattr(self.cfg, "use_ego_mem", False)) if use_ego_mem is None else bool(use_ego_mem)
        )
        self.use_rolling_ego_planner: bool = (
            bool(getattr(self.cfg, "use_rolling_ego_planner", False))
            if use_rolling_ego_planner is None
            else bool(use_rolling_ego_planner)
        )
        self.ego_plan_horizons: Tuple[int, ...] = tuple(
            int(h) for h in getattr(self.cfg, "ego_plan_near_horizons", (4, 8, 16, 32))
        ) + tuple(
            int(h) for h in getattr(self.cfg, "ego_plan_far_horizons", (64, 128, 192))
        )
        self._ego_mem_path: Optional[Path] = None
        self._ego_mem_mmap: Optional[np.ndarray] = None
        self._ego_b11_path: Optional[Path] = None
        self._ego_b11_mmap: Optional[np.ndarray] = None
        self.reload_ego_v63_caches()

        # Build `(ep_idx, t_idx)` sample table strictly within requested split
        split_code = 0 if self.split == "train" else (1 if self.split == "val" else -1)
        samples: List[Tuple[int, int]] = []
        for ei in range(len(self.ep_starts)):
            if split_code >= 0 and int(self.ep_split[ei]) != split_code:
                continue
            L = int(self.ep_lengths[ei])
            if L < 2:
                continue
            for lt in range(0, L, self.stride):
                samples.append((ei, lt))
        self.samples = np.asarray(samples, dtype=np.int64)  # (M, 2)

    def reload_wrist_memory(self) -> bool:
        """Open `wrist_blk7_mem.npy` via `mmap_mode='r'` if enabled and present on disk."""
        _close_memmap(self._wrist_mem_mmap)
        self._wrist_mem_mmap = None
        self._wrist_mem_path = None
        if not self.use_quadrant_wrist_mem:
            return False
        mem_path = self.task_cache_dir / "wrist_blk7_mem.npy"
        if not mem_path.exists():
            return False
        mm = np.load(str(mem_path), mmap_mode="r")
        expected_scales = len(getattr(self.cfg, "quadrant_mem_gammas", (0.960, 0.990, 0.997)))
        expected_shape = (
            int(len(self.raw_state)),
            int(expected_scales),
            int(self.num_wrist_views),
            4,
            int(self.cfg.vit_dim),
        )
        if mm.shape != expected_shape:
            actual_shape = mm.shape
            _close_memmap(mm)
            del mm
            raise ValueError(
                f"wrist_blk7_mem.npy shape mismatch at {mem_path}: got {actual_shape}, "
                f"expected {expected_shape}. Re-run `precompute_wrist_blk7_memory(..., force=True)`."
            )
        self._wrist_mem_path = mem_path
        self._wrist_mem_mmap = mm
        return True

    def reload_ego_v63_caches(self) -> None:
        _close_memmap(self._ego_mem_mmap)
        _close_memmap(self._ego_b11_mmap)
        self._ego_mem_mmap = None
        self._ego_mem_path = None
        self._ego_b11_mmap = None
        self._ego_b11_path = None
        if self.use_ego_mem:
            p_mem = self.task_cache_dir / "ego_blk7_mem.npy"
            if p_mem.exists():
                mm = np.load(str(p_mem), mmap_mode="r")
                exp_s = len(getattr(self.cfg, "ego_mem_gammas", (0.9867, 0.9960, 0.9987)))
                exp = (int(len(self.raw_state)), exp_s, 4, int(self.cfg.vit_dim))
                if mm.shape != exp:
                    sh = mm.shape
                    _close_memmap(mm)
                    raise ValueError(f"ego_blk7_mem.npy shape mismatch: got {sh}, expected {exp}")
                self._ego_mem_path = p_mem
                self._ego_mem_mmap = mm
        if self.use_rolling_ego_planner:
            p_b11 = self.task_cache_dir / "ego_blk11_4x4.npy"
            if p_b11.exists():
                mm = np.load(str(p_b11), mmap_mode="r")
                g_out = int(getattr(self.cfg, "ego_plan_grid", 4))
                exp = (int(len(self.raw_state)), g_out * g_out, int(self.cfg.vit_dim))
                if mm.shape != exp:
                    sh = mm.shape
                    _close_memmap(mm)
                    raise ValueError(f"ego_blk11_4x4.npy shape mismatch: got {sh}, expected {exp}")
                self._ego_b11_path = p_b11
                self._ego_b11_mmap = mm

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_wrist_mem_mmap"] = None
        state["_ego_mem_mmap"] = None
        state["_ego_b11_mmap"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._wrist_mem_path is not None and self._wrist_mem_path.exists():
            self._wrist_mem_mmap = np.load(str(self._wrist_mem_path), mmap_mode="r")
        if self._ego_mem_path is not None and self._ego_mem_path.exists():
            self._ego_mem_mmap = np.load(str(self._ego_mem_path), mmap_mode="r")
        if self._ego_b11_path is not None and self._ego_b11_path.exists():
            self._ego_b11_mmap = np.load(str(self._ego_b11_path), mmap_mode="r")

    def _ensure_open(self) -> None:
        for st in self._store_list:
            st._ensure_open()
        if self._wrist_mem_mmap is None and self._wrist_mem_path is not None and self._wrist_mem_path.exists():
            self._wrist_mem_mmap = np.load(str(self._wrist_mem_path), mmap_mode="r")
        if self._ego_mem_mmap is None and self._ego_mem_path is not None and self._ego_mem_path.exists():
            self._ego_mem_mmap = np.load(str(self._ego_mem_path), mmap_mode="r")
        if self._ego_b11_mmap is None and self._ego_b11_path is not None and self._ego_b11_path.exists():
            self._ego_b11_mmap = np.load(str(self._ego_b11_path), mmap_mode="r")

    def decode_views(self, global_frame_idx: int) -> torch.Tensor:
        """Decode all allowed views at a single global frame -> uint8 `(V, 3, 224, 224)`."""
        return torch.stack([st.decode_chw(global_frame_idx) for st in self._store_list], dim=0)

    def decode_wrist_views(self, global_frame_idx: int) -> torch.Tensor:
        """Decode wrist view(s) ONLY at a single global frame -> uint8 `(V_w, 3, 224, 224)`."""
        return torch.stack([st.decode_chw(global_frame_idx) for st in self._wrist_store_list], dim=0)

    def decode_views_batch(self, global_indices: Sequence[int]) -> torch.Tensor:
        """Decode all allowed views for a sequence of global frames -> uint8 `(N, V, 3, 224, 224)`."""
        return torch.stack([self.decode_views(int(g)) for g in global_indices], dim=0)

    def collect_terminal_goal_indices(self, max_frames: int = 300) -> List[int]:
        """Collect global frame indices of the last 3 frames of each train expert demo (up to `max_frames`)."""
        cand: List[int] = []
        for ei in self.train_ep_ids:
            s = int(self.ep_starts[ei])
            L = int(self.ep_lengths[ei])
            if L <= 0:
                continue
            start_t = max(0, L - 3)
            for t in range(start_t, L):
                cand.append(s + t)
        if len(cand) > max_frames:
            pick = np.linspace(0, len(cand) - 1, max_frames, dtype=int)
            cand = [cand[int(i)] for i in pick]
        return cand

    def normalize_prop(self, encoded_prop: np.ndarray) -> np.ndarray:
        return np.clip((encoded_prop - self.prop_mean) / self.prop_std, -10.0, 10.0).astype(np.float32)

    def denormalize_action_chunk(self, act_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(act_norm, dtype=np.float64) * self.act_std + self.act_mean).astype(np.float64)

    def __len__(self) -> int:
        return int(len(self.samples))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ei = int(self.samples[idx, 0])
        lt = int(self.samples[idx, 1])
        s = int(self.ep_starts[ei])
        L = int(self.ep_lengths[ei])
        last_lt = L - 1
        t_abs = s + lt

        # Strided multi-horizon window (v6.2 default: [-64, -24, -6, 0, +2, +8, +16, +32]) clamped strictly to [s, s+L-1]
        win_local = [min(last_lt, max(0, lt + off)) for off in self.window_offsets]
        win_global = [s + t_loc for t_loc in win_local]

        # Deduplicate clamped frames so boundary frames only JPEG-decode once
        decoded_cache: Dict[int, torch.Tensor] = {}
        frame_tensors: List[torch.Tensor] = []
        for g in win_global:
            if g not in decoded_cache:
                decoded_cache[g] = self.decode_views(g)  # (V, 3, 224, 224) uint8
            frame_tensors.append(decoded_cache[g])
        imgs = torch.stack(frame_tensors, dim=0)  # (T, V, 3, 224, 224) uint8

        # Same-episode early wrist frame (t_early_rel in [0, min(15, ep_len - 1)]) for empty-hand negative supervision
        # Zero extra ego decoding: reuse decoded_cache if hit, else decode wrist camera(s) ONLY!
        t_early_rel = int(self._rng.integers(0, min(15, last_lt) + 1))
        t_early_abs = s + t_early_rel
        if t_early_abs in decoded_cache:
            early_wrist_imgs = decoded_cache[t_early_abs][1:].clone()  # (V_w, 3, 224, 224) uint8
        else:
            early_wrist_imgs = self.decode_wrist_views(t_early_abs)    # (V_w, 3, 224, 224) uint8
        early_progress = float(t_early_rel) / float(max(1, last_lt))

        # Static proprio & velocity (vel strictly for VelSens == 0 audit probe ONLY!)
        st_raw_clean = self.encoded_state[win_global]   # (T, D_prop) unjittered
        st_raw = st_raw_clean.copy()                    # (T, D_prop) policy-augmented copy
        vel_raw = self.encoded_vel[win_global]          # (T, D_prop)

        anchor_raw = self.raw_state[t_abs]              # (23|46,) float64
        ep_raw_actions = self.raw_action[s : s + L]     # (L, 23|46) float64

        # Always build clean (unwarped, unjittered) target aligned with imgs_fut for JEPA & IDM (T0.3 fix!)
        step_idx_clean = lt + np.arange(self.chunk_len, dtype=np.int64)
        action_is_pad_clean = (step_idx_clean >= L).astype(np.bool_)
        action_is_pad_clean[0] = False
        chunk_raw_clean = ep_raw_actions[np.minimum(step_idx_clean, last_lt)]
        rel_chunk_clean = encode_action_chunk(
            anchor_raw, chunk_raw_clean, bimanual=self.bimanual, dtype=np.float32
        )

        if self.augment_actions:
            # 1) Mild action-chunk speed warp s ~ U(0.95, 1.05) with exact SLERP on rotation (policy ONLY!)
            speed = float(self._rng.uniform(self.speed_warp_range[0], self.speed_warp_range[1]))
            frac_idx = float(lt) + np.arange(self.chunk_len, dtype=np.float64) * speed
            action_is_pad = (frac_idx >= float(L)).astype(np.bool_)
            action_is_pad[0] = False  # Always at least 1 valid step
            chunk_raw = interpolate_raw_actions(ep_raw_actions, frac_idx, bimanual=self.bimanual)

            # 2) Tightened state-action co-jitter on current state s_t (1.5mm / 1.0deg), compensated exactly in target!
            anchor_jit = perturb_raw_state(
                anchor_raw,
                self._rng,
                pos_std=self.cojitter_pos_std,
                rot_std_deg=self.cojitter_rot_deg,
                finger_std=self.cojitter_finger_std,
                bimanual=self.bimanual,
            )
            st_raw[self.context_len - 1] = encode_state(
                anchor_jit, bimanual=self.bimanual, dtype=np.float32
            )
            rel_chunk = encode_action_chunk(
                anchor_jit, chunk_raw, bimanual=self.bimanual, dtype=np.float32
            )
        else:
            action_is_pad = action_is_pad_clean
            rel_chunk = rel_chunk_clean

        static_prop_clean = np.clip(
            (st_raw_clean - self.prop_mean[None, :]) / self.prop_std[None, :], -10.0, 10.0
        ).astype(np.float32)
        if self.augment_actions:
            static_prop = np.clip(
                (st_raw - self.prop_mean[None, :]) / self.prop_std[None, :], -10.0, 10.0
            ).astype(np.float32)
        else:
            static_prop = static_prop_clean

        vel_norm = np.clip(
            (vel_raw - self.vel_mean[None, :]) / self.vel_std[None, :], -10.0, 10.0
        ).astype(np.float32)
        proprio = np.concatenate((static_prop, vel_norm), axis=-1).astype(np.float32)

        action_chunk_clean = np.clip(
            (rel_chunk_clean - self.act_mean[None, :]) / self.act_std[None, :], -10.0, 10.0
        ).astype(np.float32)
        if self.augment_actions:
            action_chunk = np.clip(
                (rel_chunk - self.act_mean[None, :]) / self.act_std[None, :], -10.0, 10.0
            ).astype(np.float32)
        else:
            action_chunk = action_chunk_clean
        progress = self.episode_progress[win_global].astype(np.float32)

        item: Dict[str, torch.Tensor] = {
            "imgs": imgs,                                                # (T, V, 3, 224, 224) uint8
            "early_wrist_imgs": early_wrist_imgs,                        # (V_w, 3, 224, 224) uint8
            "early_progress": torch.tensor(early_progress, dtype=torch.float32),
            "static_prop": torch.from_numpy(static_prop),                # (T, D_prop) float32 (policy)
            "static_prop_clean": torch.from_numpy(static_prop_clean),    # (T, D_prop) float32 (JEPA)
            "proprio": torch.from_numpy(proprio),                        # (T, 2 * D_prop) float32
            "action_chunk": torch.from_numpy(action_chunk),              # (32, D_act) float32 (policy)
            "action_chunk_clean": torch.from_numpy(action_chunk_clean),  # (32, D_act) float32 (JEPA/IDM)
            "action_is_pad": torch.from_numpy(action_is_pad),            # (32,) bool
            "action_is_pad_clean": torch.from_numpy(action_is_pad_clean),# (32,) bool
            "progress": torch.from_numpy(progress),                      # (T,) float32
            "ep_idx": torch.tensor(ei, dtype=torch.int64),
            "t_idx": torch.tensor(lt, dtype=torch.int64),
        }
        if self._wrist_mem_mmap is not None:
            item["wrist_mem_q"] = torch.from_numpy(np.array(self._wrist_mem_mmap[t_abs], dtype=np.float32))
        if self._ego_mem_mmap is not None:
            item["ego_mem_q"] = torch.from_numpy(np.array(self._ego_mem_mmap[t_abs], dtype=np.float32))
        if self._ego_b11_mmap is not None:
            ctx_len_e = len(self.context_offsets)
            ego_ctx_idx = win_global[:ctx_len_e]
            ego_fut_idx = [s + min(last_lt, max(0, lt + off)) for off in self.ego_plan_horizons]
            item["ego_ctx_blk11"] = torch.from_numpy(np.array(self._ego_b11_mmap[ego_ctx_idx], dtype=np.float32))
            item["ego_fut_blk11"] = torch.from_numpy(np.array(self._ego_b11_mmap[ego_fut_idx], dtype=np.float32))
        return item

    def close(self) -> None:
        for st in self._store_list:
            st.close()
        _close_memmap(self._wrist_mem_mmap)
        self._wrist_mem_mmap = None
        _close_memmap(self._ego_mem_mmap)
        self._ego_mem_mmap = None
        _close_memmap(self._ego_b11_mmap)
        self._ego_b11_mmap = None


DexJoCoDataset = DexJoCoMultiHorizonDataset


class AsymmetricGPUVisualAugmentor(nn.Module):
    """Fully Vectorized Chirality-Preserving Asymmetric GPU Visual DR for DexJoCo v6.2 (ZERO horizontal flip!).

    Expects `imgs` of shape `(B, T, V, C, H, W)` (or `(B, V, C, H, W)`) in float `[0, 1]`,
    where view index `0` is `ego` and indices `1..V-1` are wrist camera views.

    - `ego` (index `0`):
        Fused single-pass temporally consistent affine + perspective homography / 3D tilt DR
        (`scale in [0.90, 1.10]`, `shift <= 8%`, `rot <= 6 deg`, projective warp `+/-0.08` at `p=0.70`),
        strong ColorJitter (brightness/contrast/saturation/RGB tint), gamma jitter `[0.75, 1.35]`,
        sensor noise, and fully vectorized cutout occlusion.
    - `wrist` views (indices `1..V-1`, independently augmented per wrist view):
        Clean precision `<= 1 px` vectorized replicate-border pixel shift (preserves fingertip/contact edges!),
        NO Gaussian blur and NO 5-bit JPEG quantization, while KEEPING strong `rand_full` photometric
        (brightness/contrast/saturation/RGB-tint/gamma) DR + mild sensor noise.
    - Pure batched GPU tensor ops: ZERO `for b in range(B)` loops and ZERO `.item()` / `.any()` CPU-GPU syncs!
    - Strictly temporally consistent across all `T` frames per sample. ZERO horizontal flip!
    """

    def __init__(
        self,
        ego_max_shift_frac: float = 0.08,
        ego_scale_jitter: float = 0.10,
        ego_max_rot_deg: float = 6.0,
        wrist_max_shift_px: int = 1,
        ego_persp_strength: float = 0.08,
        ego_persp_prob: float = 0.70,
    ) -> None:
        super().__init__()
        self.ego_max_shift_frac = float(ego_max_shift_frac)
        self.ego_scale_jitter = float(ego_scale_jitter)
        self.ego_max_rot_deg = float(ego_max_rot_deg)
        self.wrist_max_shift_px = int(wrist_max_shift_px)
        self.ego_persp_strength = float(ego_persp_strength)
        self.ego_persp_prob = float(ego_persp_prob)

    @torch.no_grad()
    def _spatial_warp_ego_temporally_consistent(
        self,
        x: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        """Apply fused affine + perspective homography / 3D tilt warp across all T frames in ONE `F.grid_sample`."""
        B, T, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        # Normalized pixel-center coordinates matching align_corners=False
        u_1d = torch.linspace(-1.0 + 1.0 / float(W), 1.0 - 1.0 / float(W), W, device=device, dtype=torch.float32)
        v_1d = torch.linspace(-1.0 + 1.0 / float(H), 1.0 - 1.0 / float(H), H, device=device, dtype=torch.float32)
        u = u_1d.view(1, 1, W)  # broadcasts to (B, H, W)
        v = v_1d.view(1, H, 1)  # broadcasts to (B, H, W)

        # Affine parameters: scale, rotation, translation
        scale = 1.0 + (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (
            self.ego_scale_jitter * strength
        )
        angle = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * math.radians(
            self.ego_max_rot_deg * strength
        )
        tx = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (
            2.0 * self.ego_max_shift_frac * strength
        )
        ty = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (
            2.0 * self.ego_max_shift_frac * strength
        )

        # Perspective homography / 3D tilt DR on ego ONLY (+/-0.08 projective warp, p=0.70)
        persp_mask = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) < self.ego_persp_prob).to(torch.float32)
        persp_amp = self.ego_persp_strength * strength
        px = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * persp_amp * persp_mask
        py = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * persp_amp * persp_mask
        # Mild tilt-coupled projective shear (orientation-preserving: det >= 1 - 0.04^2 > 0.998)
        shx = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * persp_amp) * persp_mask
        shy = (torch.rand(B, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * persp_amp) * persp_mask

        denom = (px * u + py * v + 1.0).clamp_min(0.25)
        u_p = (u + shx * v) / denom
        v_p = (shy * u + v) / denom

        cos_a = torch.cos(angle) * scale
        sin_a = torch.sin(angle) * scale
        gx = cos_a * u_p - sin_a * v_p + tx
        gy = sin_a * u_p + cos_a * v_p + ty
        grid = torch.stack((gx, gy), dim=-1)  # (B, H, W, 2)

        # Fold (T, C) into channel dim -> 1 grid per sample (8x less grid memory, 100% temporally consistent!)
        flat = x.reshape(B, T * C, H, W).float()
        warped = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return warped.to(dtype).reshape(B, T, C, H, W)

    # Backward-compatible alias
    _affine_warp_temporally_consistent = _spatial_warp_ego_temporally_consistent

    @torch.no_grad()
    def _augment_ego(self, x: torch.Tensor, strength: float) -> torch.Tensor:
        """Heavy vectorized DR (affine + perspective homography + photometric + cutout) for ego `(B, T, C, H, W)`."""
        B, T, C, H, W = x.shape
        device = x.device
        dtype = x.dtype
        out = self._spatial_warp_ego_temporally_consistent(x, strength).float()

        # Strong ColorJitter: brightness, contrast, RGB tint, saturation (fused in-place on fresh warp tensor!)
        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.35 * strength)
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.35 * strength)
        tint = 1.0 + (torch.rand(B, 1, C, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.14 * strength)
        mean_l = out.mean(dim=(-2, -1), keepdim=True)
        gain = bright * tint
        out.mul_(contrast * gain).add_(mean_l * ((1.0 - contrast) * gain))

        sat = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.35 * strength)
        gray = out.mean(dim=2, keepdim=True)
        out.sub_(gray).mul_(sat).add_(gray).clamp_(1e-5, 1.0)

        # Gamma jitter in [0.75, 1.35] at strength=1.0
        log_g = (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.30 * strength)
        out.pow_(torch.exp(log_g))

        # Sensor Gaussian noise
        noise_std = torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * (0.032 * strength)
        out.add_(torch.randn_like(out).mul_(noise_std))

        # Fully vectorized random cutout occlusion (temporally consistent box per batch item, ZERO syncs!)
        if strength >= 0.3:
            p_cut = 0.25 * min(strength, 1.0)
            cut_active = torch.rand(B, 1, 1, 1, 1, device=device) < p_cut
            bh_lo, bh_hi = max(4, H // 14), max(8, H // 5)
            bw_lo, bw_hi = max(4, W // 14), max(8, W // 5)
            bh = torch.randint(bh_lo, bh_hi, (B, 1, 1, 1, 1), device=device)
            bw = torch.randint(bw_lo, bw_hi, (B, 1, 1, 1, 1), device=device)
            cy = (torch.rand(B, 1, 1, 1, 1, device=device) * (H - bh).clamp_min(1).float()).long()
            cx = (torch.rand(B, 1, 1, 1, 1, device=device) * (W - bw).clamp_min(1).float()).long()

            ys = torch.arange(H, device=device).view(1, 1, 1, H, 1)
            xs = torch.arange(W, device=device).view(1, 1, 1, 1, W)
            box_mask = cut_active & (ys >= cy) & (ys < cy + bh) & (xs >= cx) & (xs < cx + bw)
            fill = torch.rand(B, 1, C, 1, 1, device=device, dtype=torch.float32) * 0.6
            out = torch.where(box_mask, fill, out)

        return out.clamp_(0.0, 1.0).to(dtype)

    @torch.no_grad()
    def _augment_wrist(self, x: torch.Tensor, strength: float) -> torch.Tensor:
        """Clean precision wrist DR: <=1 px vectorized shift + strong rand_full photometric DR (NO blur, NO JPEG quant)."""
        B, T, C, H, W = x.shape
        device = x.device
        dtype = x.dtype

        # Exact integer pixel shift in [-pad, +pad] (default <= 1 px) with replicate border padding, 100% vectorized!
        pad = int(round(self.wrist_max_shift_px * min(strength, 1.0)))
        if pad > 0:
            sy = torch.randint(-pad, pad + 1, (B, 1, 1), device=device, dtype=torch.float32)
            sx = torch.randint(-pad, pad + 1, (B, 1, 1), device=device, dtype=torch.float32)
            u_1d = torch.linspace(-1.0 + 1.0 / float(W), 1.0 - 1.0 / float(W), W, device=device, dtype=torch.float32)
            v_1d = torch.linspace(-1.0 + 1.0 / float(H), 1.0 - 1.0 / float(H), H, device=device, dtype=torch.float32)
            gx = (u_1d.view(1, 1, W) + sx * (2.0 / float(W))).expand(B, H, W)
            gy = (v_1d.view(1, H, 1) + sy * (2.0 / float(H))).expand(B, H, W)
            grid = torch.stack((gx, gy), dim=-1)  # (B, H, W, 2)
            flat = x.reshape(B, T * C, H, W).float()
            out = F.grid_sample(flat, grid, mode="nearest", padding_mode="border", align_corners=False).reshape(
                B, T, C, H, W
            )
        else:
            out = x.float().clone()

        # Strong rand_full-aligned photometric + lighting DR on wrist (preserves sharp fingertip/contact edges!)
        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.25 * strength)
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.25 * strength)
        tint = 1.0 + (torch.rand(B, 1, C, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.12 * strength)
        mean_l = out.mean(dim=(-2, -1), keepdim=True)
        gain = bright * tint
        out.mul_(contrast * gain).add_(mean_l * ((1.0 - contrast) * gain))

        sat = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.20 * strength)
        gray = out.mean(dim=2, keepdim=True)
        out.sub_(gray).mul_(sat).add_(gray).clamp_(1e-5, 1.0)

        # rand_full-aligned gamma jitter in [0.80, 1.25]
        log_g = (torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.22 * strength)
        out.pow_(torch.exp(log_g))

        # Mild sensor noise only (NO 3x3 Gaussian blur, NO 5-bit JPEG quantization!)
        noise_std = torch.rand(B, 1, 1, 1, 1, device=device, dtype=torch.float32) * (0.015 * strength)
        out.add_(torch.randn_like(out).mul_(noise_std))

        return out.clamp_(0.0, 1.0).to(dtype)

    @torch.no_grad()
    def forward(self, imgs: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        """Augment multi-view tensor `(B, T, V, C, H, W)` or `(B, V, C, H, W)` in float `[0, 1]`."""
        if strength <= 0.0:
            return imgs
        squeezed = False
        if imgs.ndim == 5:
            # (B, V, C, H, W) -> (B, 1, V, C, H, W)
            imgs = imgs.unsqueeze(1)
            squeezed = True
        if imgs.ndim != 6:
            raise ValueError(f"Expected 5D or 6D multi-view tensor, got shape {tuple(imgs.shape)}")

        V = imgs.shape[2]
        aug_views = [self._augment_ego(imgs[:, :, 0], strength)]
        for v in range(1, V):
            aug_views.append(self._augment_wrist(imgs[:, :, v], strength))
        out = torch.stack(aug_views, dim=2)
        return out.squeeze(1) if squeezed else out
