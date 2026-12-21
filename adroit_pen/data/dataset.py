"""PyTorch Fast RAM-Cached / Mmap Dataset, Visual DR Augmentor, and Stage-2 50/50 Replay Wrapper
for Adroit-Pen DINO-JEPA v5 (24-DoF Shadow Hand In-Hand Pen Spinning).

Features:
- Compact high-fidelity PIL 4:4:4 JPEG (q=95, PSNR ~43 dB) flat binary store (~0.95 GB total for
  370 episodes / ~35.5k dual-view 192x192 frames), pre-loaded into RAM (`cache_in_ram=True`) or
  memory-mapped (`cache_in_ram=False`) and decoded via C++ `torchvision.io.decode_jpeg` (~5,000 img/s).
- Exposes `dataset.top_rgb[k]` and `dataset.wrist_rgb[k]` returning `(192, 192, 3)` uint8 arrays for
  100% drop-in compatibility with goal-template extraction and visualization scripts.
- Samples compact 7-frame multi-horizon JEPA windows `[t-2, t-1, t, t+1, t+2, t+4, t+8]` covering:
    * 3-frame context `[t-2, t-1, t]`
    * dense short-horizon targets `jepa_horizons=(1, 2, 4, 8)` for fast 100-step pen spinning
- Returns strict non-privileged `static_prop (24,)` & `vel_prop (24,)` + `proprio (48,)`,
  `action_chunk (12, 24)` (`a_macro` alias), `action_is_pad (12,)`, and privileged visual-grounding /
  critic targets (`pen_pos_rel`, `y_pen_pos_rel` scaled by `1/0.15`, `pen_orien`/`y_pen_orien`,
  `target_orien`/`y_target_orien`, `orien_sim`/`y_orien_sim`, `in_hand`/`y_in_hand`,
  `goal_achieved`, `mc_return`/`y_value`, `y_fail`, `y_has_pen`, `is_fail`, `is_decoy`).
- Supports BOTH optional CPU-in-dataset visual DR augmentation (`augment=True`: temporally consistent
  color, crop, brightness, contrast, Gaussian noise — zero horizontal flip to preserve hand chirality!)
  AND fast batch `GPUVisualAugmentor`.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

try:
    from torchvision.io import decode_jpeg as _tv_decode_jpeg
except Exception:
    _tv_decode_jpeg = None


class _JPEGFrameStore:
    """Compact flat-binary JPEG frame container supporting RAM caching or mmap & `[idx]` indexing."""

    def __init__(self, bin_path: Path, offsets_path: Path, cache_in_ram: bool = True):
        self.bin_path = Path(bin_path)
        self.offsets = np.load(offsets_path)  # int64, shape (N + 1,)
        self.num_frames = int(len(self.offsets) - 1)
        self.cache_in_ram = bool(cache_in_ram)
        if self.cache_in_ram:
            self._buf: np.ndarray = np.fromfile(self.bin_path, dtype=np.uint8)
        else:
            self._buf = np.memmap(self.bin_path, dtype=np.uint8, mode="r")

    def __len__(self) -> int:
        return self.num_frames

    def decode_chw(self, idx: int) -> torch.Tensor:
        """Decode frame `idx` directly to `(3, H, W)` uint8 PyTorch tensor."""
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        chunk = self._buf[s:e]
        if _tv_decode_jpeg is not None:
            # Make writable view or contiguous copy only when memmap is read-only
            t_in = torch.from_numpy(chunk if self.cache_in_ram else np.array(chunk, copy=True))
            return _tv_decode_jpeg(t_in)
        arr = np.asarray(Image.open(io.BytesIO(bytes(chunk))), dtype=np.uint8)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))

    def __getitem__(self, idx: int) -> np.ndarray:
        """Return `(H, W, 3)` uint8 numpy array for direct indexing compatibility."""
        return self.decode_chw(int(idx)).permute(1, 2, 0).contiguous().numpy()


def _augment_window_cpu(
    top_u8: torch.Tensor,
    wrist_u8: torch.Tensor,
    strength: float = 0.65,
    max_shift_top: int = 2,
    max_shift_wrist: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Temporally consistent CPU visual DR (color, crop, brightness, contrast, Gaussian noise).

    Operates on `(T, 3, H, W)` uint8 tensors and returns `(T, 3, H, W)` uint8 tensors.
    Never applies horizontal flip (preserves right-handed Shadow Hand chirality!).
    """
    s = float(max(strength, 0.0))
    if s <= 0.0:
        return top_u8, wrist_u8

    def _aug_one(x_u8: torch.Tensor, max_shift: int) -> torch.Tensor:
        T, C, H, W = x_u8.shape
        x = x_u8.to(dtype=torch.float32) / 255.0

        # 1. Mild random pad-crop shift (temporally consistent across window)
        pad = int(round(max_shift * min(s, 1.5)))
        if pad > 0:
            padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
            y0 = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            x0 = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            x = padded[:, :, y0 : y0 + H, x0 : x0 + W]

        # 2. Temporally consistent brightness, contrast, channel tint & saturation jitter
        bright = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * (0.22 * s)
        contrast = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * (0.20 * s)
        chan_tint = 1.0 + (torch.rand(1, 3, 1, 1) * 2.0 - 1.0) * (0.08 * s)
        mean_l = x.mean(dim=(-2, -1), keepdim=True)
        x = ((x - mean_l) * contrast + mean_l) * bright * chan_tint

        sat = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * (0.18 * s)
        gray = x.mean(dim=1, keepdim=True)
        x = gray + (x - gray) * sat

        # 3. Gaussian sensor noise
        noise_std = torch.rand(1).item() * (0.022 * s)
        if noise_std > 0.0:
            x = x + torch.randn_like(x) * noise_std

        return (x.clamp_(0.0, 1.0) * 255.0).round().to(dtype=torch.uint8)

    return _aug_one(top_u8, max_shift_top), _aug_one(wrist_u8, max_shift_wrist)


def _find_first_aligned_step(goal_ep: np.ndarray) -> int:
    idx = np.where(np.asarray(goal_ep).reshape(-1) > 0.5)[0]
    return int(idx[0]) if len(idx) > 0 else -1


def _parse_spatial_stats(meta: Dict[str, Any]) -> Dict[str, Any]:
    raw = meta.get("spatial_stats", {}) or {}
    rel_scale = float(raw.get("rel_spatial_scale", raw.get("rel_scale", 0.15)))
    pen_rel_mean = np.asarray(raw.get("pen_pos_rel_mean", [0.0, 0.0, 0.0]), dtype=np.float32)
    pen_rel_std = np.maximum(np.asarray(raw.get("pen_pos_rel_std", [0.04, 0.04, 0.04]), dtype=np.float32), 1e-3)
    return {
        "pen_pos_rel_mean": pen_rel_mean,
        "pen_pos_rel_std": pen_rel_std,
        "rel_scale": rel_scale,
        "rel_spatial_scale": rel_scale,
    }


class AdroitPenDataset(Dataset):
    """Fast RAM-cached / mmap dual-view dataset for 24-DoF `AdroitHandPen-v1` DINO-JEPA v5."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        chunk_len: int = 12,
        jepa_horizons: Sequence[int] = (1, 2, 4, 8),
        context_len: int = 3,
        cache_in_ram: bool = True,
        augment: bool = False,
        aug_strength: float = 0.65,
    ):
        self.data_dir = Path(data_dir)
        self.split = str(split)
        self.chunk_len = int(chunk_len)
        self.jepa_horizons = tuple(int(h) for h in jepa_horizons)
        self.context_len = int(context_len)
        self.cache_in_ram = bool(cache_in_ram)
        self.augment = bool(augment) and (self.split == "train")
        self.aug_strength = float(aug_strength)

        # Compact temporal offsets: [-(context_len-1), ..., 0] + jepa_horizons -> (-2, -1, 0, 1, 2, 4, 8)
        ctx_offs = tuple(range(-(self.context_len - 1), 1))  # (-2, -1, 0)
        self.seq_offsets: Tuple[int, ...] = ctx_offs + self.jepa_horizons
        self._ctx_anchor_idx = self.context_len - 1          # index 2 -> anchor t
        self._horizon_end_idx = len(self.seq_offsets) - 1    # last index -> t + max(jepa_horizons) (t + 8)

        self.meta: Dict[str, Any] = json.loads((self.data_dir / "metadata.json").read_text(encoding="utf-8"))

        self.prop_mean = np.asarray(self.meta["proprio_stats"]["mean"], dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(self.meta["proprio_stats"]["std"], dtype=np.float32), 1e-4)
        self.static_mean = self.prop_mean[:24]
        self.static_std = self.prop_std[:24]
        self.vel_mean = self.prop_mean[24:48]
        self.vel_std = self.prop_std[24:48]
        self.act_offset = np.asarray(self.meta["action_stats"]["offset"], dtype=np.float32)
        self.act_scale = np.maximum(np.asarray(self.meta["action_stats"]["scale"], dtype=np.float32), 1e-4)
        self.spatial_stats = _parse_spatial_stats(self.meta)
        self.rel_spatial_scale = float(self.spatial_stats["rel_spatial_scale"])

        self.ep_starts = np.load(self.data_dir / "ep_starts.npy")
        self.ep_ends = np.load(self.data_dir / "ep_ends.npy")
        self.ep_kind_id = np.load(self.data_dir / "ep_kind_id.npy")
        self.ep_is_expert = np.load(self.data_dir / "ep_is_expert.npy")
        self.ep_is_fail = np.load(self.data_dir / "ep_is_fail.npy")
        self.ep_is_decoy = np.load(self.data_dir / "ep_is_decoy.npy")
        self.ep_success = np.load(self.data_dir / "ep_success.npy")
        ep_w_path = self.data_dir / "ep_weight.npy"
        self.ep_weight = np.load(ep_w_path) if ep_w_path.exists() else np.ones_like(self.ep_is_expert, dtype=np.float32)
        self.ep_ids = np.load(self.data_dir / f"{self.split}_ep_ids.npy")

        # Identify first aligned step per episode for informative phase weighting & oversampling
        goal_tmp = np.load(self.data_dir / "goal_achieved.npy", mmap_mode="r")
        n_eps = len(self.ep_starts)
        self.ep_t_align = np.full(n_eps, -1, dtype=np.int32)
        for ei in range(n_eps):
            s_i, e_i = int(self.ep_starts[ei]), int(self.ep_ends[ei])
            self.ep_t_align[ei] = _find_first_aligned_step(goal_tmp[s_i:e_i])

        indices: List[Tuple[int, int]] = []
        for ei in self.ep_ids:
            ei_int = int(ei)
            L = int(self.ep_ends[ei_int] - self.ep_starts[ei_int])
            if L < 4:
                continue
            ta = int(self.ep_t_align[ei_int])
            is_exp = bool(self.ep_is_expert[ei_int] > 0.5)
            for lt in range(L - 1):
                indices.append((ei_int, lt))
                if self.split == "train" and is_exp:
                    # 2x oversample critical initial in-hand reorientation onset (t <= 6)
                    if lt <= 6:
                        indices.append((ei_int, lt))
                    # 2x oversample pre-alignment locking transition
                    elif ta >= 4 and (ta - 4) <= lt <= (ta + 2):
                        indices.append((ei_int, lt))
        self.samples = np.asarray(indices, dtype=np.int64)

        # Lazily opened / RAM-cached stores
        self._opened = False
        self.top_rgb: Optional[_JPEGFrameStore] = None
        self.wrist_rgb: Optional[_JPEGFrameStore] = None
        self.static_prop: Optional[np.ndarray] = None
        self.vel_prop: Optional[np.ndarray] = None
        self.proprio: Optional[np.ndarray] = None
        self.action: Optional[np.ndarray] = None
        self.pen_pos_rel: Optional[np.ndarray] = None
        self.pen_orien: Optional[np.ndarray] = None
        self.target_orien: Optional[np.ndarray] = None
        self.orien_sim: Optional[np.ndarray] = None
        self.in_hand: Optional[np.ndarray] = None
        self.goal_achieved: Optional[np.ndarray] = None
        self.reward: Optional[np.ndarray] = None
        self.mc_return: Optional[np.ndarray] = None
        self.progress: Optional[np.ndarray] = None
        self.fail_horizon: Optional[np.ndarray] = None
        self.ep_type: Optional[np.ndarray] = None

    def _ensure_open(self) -> None:
        if self._opened:
            return
        self.top_rgb = _JPEGFrameStore(
            self.data_dir / "top_rgb.bin",
            self.data_dir / "top_rgb_offsets.npy",
            cache_in_ram=self.cache_in_ram,
        )
        self.wrist_rgb = _JPEGFrameStore(
            self.data_dir / "wrist_rgb.bin",
            self.data_dir / "wrist_rgb_offsets.npy",
            cache_in_ram=self.cache_in_ram,
        )
        mm = None if self.cache_in_ram else "r"
        self.static_prop = np.load(self.data_dir / "static_prop.npy", mmap_mode=mm)
        self.vel_prop = np.load(self.data_dir / "vel_prop.npy", mmap_mode=mm)
        self.proprio = np.load(self.data_dir / "proprio.npy", mmap_mode=mm)
        self.action = np.load(self.data_dir / "action.npy", mmap_mode=mm)
        self.pen_pos_rel = np.load(self.data_dir / "pen_pos_rel.npy", mmap_mode=mm)
        self.pen_orien = np.load(self.data_dir / "pen_orien.npy", mmap_mode=mm)
        self.target_orien = np.load(self.data_dir / "target_orien.npy", mmap_mode=mm)
        self.orien_sim = np.load(self.data_dir / "orien_sim.npy", mmap_mode=mm)
        self.in_hand = np.load(self.data_dir / "in_hand.npy", mmap_mode=mm)
        self.goal_achieved = np.load(self.data_dir / "goal_achieved.npy", mmap_mode=mm)
        self.reward = np.load(self.data_dir / "reward.npy", mmap_mode=mm)
        self.mc_return = np.load(self.data_dir / "mc_return.npy", mmap_mode=mm)
        self.progress = np.load(self.data_dir / "progress.npy", mmap_mode=mm)
        self.fail_horizon = np.load(self.data_dir / "fail_horizon.npy", mmap_mode=mm)
        self.ep_type = np.load(self.data_dir / "ep_type.npy", mmap_mode=mm)
        self._opened = True

    def __len__(self) -> int:
        return len(self.samples)

    def _norm_actions(self, act: np.ndarray) -> np.ndarray:
        return ((act.astype(np.float32) - self.act_offset) / self.act_scale).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_open()
        assert self.top_rgb is not None and self.wrist_rgb is not None
        assert self.proprio is not None and self.action is not None

        ei, lt = int(self.samples[idx, 0]), int(self.samples[idx, 1])
        s = int(self.ep_starts[ei])
        L = int(self.ep_ends[ei] - s)

        def clamp(t_off: int) -> int:
            return s + int(np.clip(lt + t_off, 0, L - 1))

        ts = [clamp(off) for off in self.seq_offsets]  # [t-2, t-1, t, t+1, t+2, t+4, t+8]

        top_seq = torch.stack([self.top_rgb.decode_chw(k) for k in ts], dim=0)      # (7, 3, 192, 192) uint8
        wrist_seq = torch.stack([self.wrist_rgb.decode_chw(k) for k in ts], dim=0)  # (7, 3, 192, 192) uint8
        if self.augment and self.aug_strength > 0.0:
            top_seq, wrist_seq = _augment_window_cpu(top_seq, wrist_seq, strength=self.aug_strength)

        prop_raw = np.stack([self.proprio[k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0).astype(np.float32)
        static_norm = prop_norm[:, :24].copy()
        vel_norm = prop_norm[:, 24:48].copy()

        # Fine single-step actions at [t-2, t-1, t, t+1] -> (4, 24)
        fine_ts = [clamp(-2), clamp(-1), clamp(0), clamp(1)]
        a_fine = self._norm_actions(np.stack([self.action[k] for k in fine_ts], axis=0))

        # Macro action chunk [t, t+1, ..., t+chunk_len-1] -> (12, 24) + action_is_pad (12,)
        chunk_raw_offs = [lt + k for k in range(self.chunk_len)]
        action_is_pad = np.array([off >= (L - 1) for off in chunk_raw_offs], dtype=bool)
        chunk_ts = [s + int(np.clip(off, 0, L - 1)) for off in chunk_raw_offs]
        action_chunk_t = torch.from_numpy(
            self._norm_actions(np.stack([self.action[k] for k in chunk_ts], axis=0))
        )

        # Anchor frame t, multi-horizon frames [t+1, t+2, t+4, t+8], and horizon-end frame t+8
        t_cur = ts[self._ctx_anchor_idx]
        t_end = ts[self._horizon_end_idx]
        fut_ts = ts[self.context_len : self.context_len + len(self.jepa_horizons)]

        pen_pos_rel = np.asarray(self.pen_pos_rel[t_cur], dtype=np.float32).copy()
        pen_pos_rel_norm = np.clip(pen_pos_rel / max(self.rel_spatial_scale, 1e-4), -4.0, 4.0).astype(np.float32)
        pen_orien = np.asarray(self.pen_orien[t_cur], dtype=np.float32).copy()
        target_orien = np.asarray(self.target_orien[t_cur], dtype=np.float32).copy()

        orien_sim_t = float(self.orien_sim[t_cur, 0])
        in_hand_t = float(self.in_hand[t_cur, 0])
        goal_t = float(self.goal_achieved[t_cur, 0])
        mc_ret_t = float(self.mc_return[t_cur, 0])
        is_decoy_f = float(self.ep_is_decoy[ei])
        # Pen is visually present on all expert/fail frames AND wrong-angle decoys (in_hand=1),
        # and absent ONLY on empty-hand decoys (is_decoy=1 and in_hand=0).
        has_pen_t = 0.0 if (is_decoy_f > 0.5 and in_hand_t < 0.5) else 1.0

        y_orien_sim = np.array([orien_sim_t, float(self.orien_sim[t_end, 0])], dtype=np.float32)
        y_in_hand = np.array([in_hand_t, float(self.in_hand[t_end, 0])], dtype=np.float32)
        y_mc_return = np.array([mc_ret_t, float(self.mc_return[t_end, 0])], dtype=np.float32)
        y_progress = np.array([float(self.progress[t_cur, 0]), float(self.progress[t_end, 0])], dtype=np.float32)
        y_fail = np.array([float(self.fail_horizon[t_cur, 0]), float(self.fail_horizon[t_end, 0])], dtype=np.float32)

        future_orien_sim = np.array([float(self.orien_sim[k, 0]) for k in fut_ts], dtype=np.float32)
        future_in_hand = np.array([float(self.in_hand[k, 0]) for k in fut_ts], dtype=np.float32)
        future_mc_return = np.array([float(self.mc_return[k, 0]) for k in fut_ts], dtype=np.float32)
        future_fail = np.array([float(self.fail_horizon[k, 0]) for k in fut_ts], dtype=np.float32)
        future_pen_pos_rel = np.stack([self.pen_pos_rel[k] for k in fut_ts], axis=0).astype(np.float32)
        future_pen_orien = np.stack([self.pen_orien[k] for k in fut_ts], axis=0).astype(np.float32)

        # Phase-balanced weight emphasizing initial spin onset & alignment lock transitions
        ta = int(self.ep_t_align[ei])
        ep_w = float(self.ep_weight[ei])
        if lt <= 6:
            phase_w = 2.0 * ep_w
        elif ta >= 4 and (ta - 4) <= lt <= (ta + 2):
            phase_w = 1.6 * ep_w
        else:
            phase_w = 1.0 * ep_w

        y_pen_pos_rel_t = torch.from_numpy(pen_pos_rel_norm)
        pen_orien_t = torch.from_numpy(pen_orien)
        target_orien_t = torch.from_numpy(target_orien)
        y_val_t = torch.from_numpy(y_mc_return)
        y_ih_t = torch.from_numpy(y_in_hand)

        return {
            "top_imgs": top_seq,
            "wrist_imgs": wrist_seq,
            "seq_offsets": torch.tensor(self.seq_offsets, dtype=torch.int64),
            "jepa_horizons": torch.tensor(self.jepa_horizons, dtype=torch.int64),
            "static_prop": torch.from_numpy(static_norm),
            "vel_prop": torch.from_numpy(vel_norm),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "action_chunk": action_chunk_t,
            "a_macro": action_chunk_t,
            "action_is_pad": torch.from_numpy(action_is_pad),
            "pen_pos_rel": torch.from_numpy(pen_pos_rel),
            "pen_pos_rel_norm": y_pen_pos_rel_t,
            "y_pen_pos_rel": y_pen_pos_rel_t,
            "pen_orien": pen_orien_t,
            "y_pen_orien": pen_orien_t,
            "target_orien": target_orien_t,
            "y_target_orien": target_orien_t,
            "orien_sim": torch.tensor(orien_sim_t, dtype=torch.float32),
            "in_hand": torch.tensor(in_hand_t, dtype=torch.float32),
            "goal_achieved": torch.tensor(goal_t, dtype=torch.float32),
            "mc_return": torch.tensor(mc_ret_t, dtype=torch.float32),
            "y_value": y_val_t,
            "y_mc_return": y_val_t,
            "y_orien_sim": torch.from_numpy(y_orien_sim),
            "y_in_hand": y_ih_t,
            "y_grasped": y_ih_t,
            "y_progress": torch.from_numpy(y_progress),
            "y_fail": torch.from_numpy(y_fail),
            "y_has_pen": torch.tensor(has_pen_t, dtype=torch.float32),
            "future_orien_sim": torch.from_numpy(future_orien_sim),
            "future_in_hand": torch.from_numpy(future_in_hand),
            "future_mc_return": torch.from_numpy(future_mc_return),
            "future_fail": torch.from_numpy(future_fail),
            "future_pen_pos_rel": torch.from_numpy(future_pen_pos_rel),
            "future_pen_orien": torch.from_numpy(future_pen_orien),
            "is_expert": torch.tensor(float(self.ep_is_expert[ei]), dtype=torch.float32),
            "is_fail": torch.tensor(float(self.ep_is_fail[ei]), dtype=torch.float32),
            "is_decoy": torch.tensor(is_decoy_f, dtype=torch.float32),
            "ep_type": torch.tensor(int(self.ep_kind_id[ei]), dtype=torch.int64),
            "phase_weight": torch.tensor(float(phase_w), dtype=torch.float32),
        }

    def collect_terminal_goal_indices(self, max_frames: int = 256) -> List[int]:
        """Return frame indices of genuinely aligned pen frames (`goal_achieved > 0.5`) from expert episodes."""
        self._ensure_open()
        assert self.goal_achieved is not None
        idxs: List[int] = []
        for ei in self.ep_ids:
            ei_int = int(ei)
            if float(self.ep_is_expert[ei_int]) > 0.5 and float(self.ep_success[ei_int]) > 0.5:
                s = int(self.ep_starts[ei_int])
                e = int(self.ep_ends[ei_int])
                aligned = np.where(self.goal_achieved[s:e, 0] > 0.5)[0]
                if len(aligned) > 0:
                    # Pick up to 5 well-settled aligned frames from the latter half of alignment
                    chosen = aligned[-min(5, len(aligned)) :]
                    idxs.extend((s + chosen).tolist())
        if len(idxs) > max_frames:
            rng = np.random.default_rng(0)
            idxs = rng.choice(idxs, size=max_frames, replace=False).tolist()
        return idxs


class InMemoryPenRolloutDataset(Dataset):
    """Lightweight in-memory episode buffer for Stage-2 Online RL & DAgger pen rollouts."""

    def __init__(
        self,
        episodes: Sequence[Dict[str, Any]],
        prop_mean: np.ndarray,
        prop_std: np.ndarray,
        act_offset: np.ndarray,
        act_scale: np.ndarray,
        rel_spatial_scale: float = 0.15,
        chunk_len: int = 12,
        jepa_horizons: Sequence[int] = (1, 2, 4, 8),
        context_len: int = 3,
    ):
        self.episodes = list(episodes)
        self.prop_mean = np.asarray(prop_mean, dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(prop_std, dtype=np.float32), 1e-4)
        self.act_offset = np.asarray(act_offset, dtype=np.float32)
        self.act_scale = np.maximum(np.asarray(act_scale, dtype=np.float32), 1e-4)
        self.rel_spatial_scale = float(rel_spatial_scale)
        self.chunk_len = int(chunk_len)
        self.jepa_horizons = tuple(int(h) for h in jepa_horizons)
        self.context_len = int(context_len)
        self.seq_offsets = tuple(range(-(self.context_len - 1), 1)) + self.jepa_horizons

        self.samples: List[Tuple[int, int]] = []
        for ei, ep in enumerate(self.episodes):
            L = len(ep["top_rgb"])
            start_lt = int(ep.get("min_anchor", 0))
            if L < 4:
                continue
            for lt in range(start_lt, max(start_lt, L - 1)):
                self.samples.append((ei, lt))

    def __len__(self) -> int:
        return len(self.samples)

    def _norm_actions(self, act: np.ndarray) -> np.ndarray:
        return ((act.astype(np.float32) - self.act_offset) / self.act_scale).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ei, lt = self.samples[idx]
        ep = self.episodes[ei]
        L = len(ep["top_rgb"])

        def clamp(t_off: int) -> int:
            return int(np.clip(lt + t_off, 0, L - 1))

        ts = [clamp(off) for off in self.seq_offsets]
        top = np.stack([ep["top_rgb"][k] for k in ts], axis=0)
        wrist = np.stack([ep["wrist_rgb"][k] for k in ts], axis=0)
        prop_raw = np.stack([ep["proprio"][k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0).astype(np.float32)

        fine_ts = [clamp(-2), clamp(-1), clamp(0), clamp(1)]
        a_fine = self._norm_actions(np.stack([ep["action"][k] for k in fine_ts], axis=0))
        chunk_raw_offs = [lt + k for k in range(self.chunk_len)]
        action_is_pad = np.array([off >= (L - 1) for off in chunk_raw_offs], dtype=bool)
        chunk_ts = [int(np.clip(off, 0, L - 1)) for off in chunk_raw_offs]
        action_chunk_t = torch.from_numpy(self._norm_actions(np.stack([ep["action"][k] for k in chunk_ts], axis=0)))

        t_cur = ts[self.context_len - 1]
        t_mac = ts[-1]
        fut_ts = ts[self.context_len : self.context_len + len(self.jepa_horizons)]

        pen_pos_rel = np.asarray(ep["pen_pos_rel"][t_cur], dtype=np.float32).copy()
        pen_pos_rel_norm = np.clip(pen_pos_rel / max(self.rel_spatial_scale, 1e-4), -4.0, 4.0).astype(np.float32)
        pen_orien = np.asarray(ep["pen_orien"][t_cur], dtype=np.float32).copy()
        target_orien = np.asarray(ep["target_orien"][t_cur], dtype=np.float32).copy()

        def _f(arr: Any, k: int) -> float:
            v = arr[k]
            return float(v[0]) if np.ndim(v) > 0 else float(v)

        orien_sim_t = _f(ep["orien_sim"], t_cur)
        in_hand_t = _f(ep["in_hand"], t_cur)
        goal_t = _f(ep["goal_achieved"], t_cur)
        mc_ret_t = _f(ep["mc_return"], t_cur)

        y_orien_sim = np.array([orien_sim_t, _f(ep["orien_sim"], t_mac)], dtype=np.float32)
        y_in_hand = np.array([in_hand_t, _f(ep["in_hand"], t_mac)], dtype=np.float32)
        y_mc_return = np.array([mc_ret_t, _f(ep["mc_return"], t_mac)], dtype=np.float32)
        y_progress = np.array([_f(ep["progress"], t_cur), _f(ep["progress"], t_mac)], dtype=np.float32)
        y_fail = np.array([_f(ep["fail_horizon"], t_cur), _f(ep["fail_horizon"], t_mac)], dtype=np.float32)

        is_decoy_f = float(ep.get("is_decoy", 0.0))
        has_pen_t = 0.0 if (is_decoy_f > 0.5 and in_hand_t < 0.5) else 1.0
        y_pen_pos_rel_t = torch.from_numpy(pen_pos_rel_norm)
        pen_orien_t = torch.from_numpy(pen_orien)
        target_orien_t = torch.from_numpy(target_orien)
        y_val_t = torch.from_numpy(y_mc_return)
        y_ih_t = torch.from_numpy(y_in_hand)

        return {
            "top_imgs": torch.from_numpy(np.ascontiguousarray(top.transpose(0, 3, 1, 2))),
            "wrist_imgs": torch.from_numpy(np.ascontiguousarray(wrist.transpose(0, 3, 1, 2))),
            "seq_offsets": torch.tensor(self.seq_offsets, dtype=torch.int64),
            "jepa_horizons": torch.tensor(self.jepa_horizons, dtype=torch.int64),
            "static_prop": torch.from_numpy(prop_norm[:, :24].copy()),
            "vel_prop": torch.from_numpy(prop_norm[:, 24:48].copy()),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "action_chunk": action_chunk_t,
            "a_macro": action_chunk_t,
            "action_is_pad": torch.from_numpy(action_is_pad),
            "pen_pos_rel": torch.from_numpy(pen_pos_rel),
            "pen_pos_rel_norm": y_pen_pos_rel_t,
            "y_pen_pos_rel": y_pen_pos_rel_t,
            "pen_orien": pen_orien_t,
            "y_pen_orien": pen_orien_t,
            "target_orien": target_orien_t,
            "y_target_orien": target_orien_t,
            "orien_sim": torch.tensor(orien_sim_t, dtype=torch.float32),
            "in_hand": torch.tensor(in_hand_t, dtype=torch.float32),
            "goal_achieved": torch.tensor(goal_t, dtype=torch.float32),
            "mc_return": torch.tensor(mc_ret_t, dtype=torch.float32),
            "y_value": y_val_t,
            "y_mc_return": y_val_t,
            "y_orien_sim": torch.from_numpy(y_orien_sim),
            "y_in_hand": y_ih_t,
            "y_grasped": y_ih_t,
            "y_progress": torch.from_numpy(y_progress),
            "y_fail": torch.from_numpy(y_fail),
            "y_has_pen": torch.tensor(has_pen_t, dtype=torch.float32),
            "future_orien_sim": torch.tensor([_f(ep["orien_sim"], k) for k in fut_ts], dtype=torch.float32),
            "future_in_hand": torch.tensor([_f(ep["in_hand"], k) for k in fut_ts], dtype=torch.float32),
            "future_mc_return": torch.tensor([_f(ep["mc_return"], k) for k in fut_ts], dtype=torch.float32),
            "future_fail": torch.tensor([_f(ep["fail_horizon"], k) for k in fut_ts], dtype=torch.float32),
            "future_pen_pos_rel": torch.from_numpy(np.stack([ep["pen_pos_rel"][k] for k in fut_ts], axis=0).astype(np.float32)),
            "future_pen_orien": torch.from_numpy(np.stack([ep["pen_orien"][k] for k in fut_ts], axis=0).astype(np.float32)),
            "is_expert": torch.tensor(float(ep.get("is_expert", 0.0)), dtype=torch.float32),
            "is_fail": torch.tensor(float(ep.get("is_fail", 0.0)), dtype=torch.float32),
            "is_decoy": torch.tensor(is_decoy_f, dtype=torch.float32),
            "ep_type": torch.tensor(int(ep.get("ep_type", 1)), dtype=torch.int64),
            "phase_weight": torch.tensor(float(ep.get("sample_weight", 1.0)), dtype=torch.float32),
        }


class MergedAdroitPenDataset(Dataset):
    """50/50 Offline+Online Replay Mix Wrapper for Stage-2 Online RL / DAgger Finetuning."""

    def __init__(
        self,
        base_ds: AdroitPenDataset,
        online_episodes_list: Sequence[Dict[str, Any]],
        chunk_len: int = 12,
    ):
        self.base_ds = base_ds
        self.chunk_len = int(chunk_len)
        self.meta = base_ds.meta
        self.prop_mean = base_ds.prop_mean
        self.prop_std = base_ds.prop_std
        self.act_offset = base_ds.act_offset
        self.act_scale = base_ds.act_scale
        self.spatial_stats = base_ds.spatial_stats

        self.online_ds = InMemoryPenRolloutDataset(
            episodes=online_episodes_list,
            prop_mean=base_ds.prop_mean,
            prop_std=base_ds.prop_std,
            act_offset=base_ds.act_offset,
            act_scale=base_ds.act_scale,
            rel_spatial_scale=base_ds.rel_spatial_scale,
            chunk_len=self.chunk_len,
            jepa_horizons=base_ds.jepa_horizons,
            context_len=base_ds.context_len,
        )
        self._n_base = len(self.base_ds)
        self._n_online = len(self.online_ds)
        self._length = (2 * max(self._n_base, self._n_online)) if self._n_online > 0 else self._n_base

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self._n_online <= 0:
            return self.base_ds[idx % self._n_base]
        half_idx = idx // 2
        if (idx % 2) == 0:
            return self.base_ds[half_idx % self._n_base]
        return self.online_ds[half_idx % self._n_online]


class GPUVisualAugmentor(nn.Module):
    """Fast GPU-native visual Domain Randomization preserving hand chirality & 3D stereo geometry.

    - Temporally consistent across all frames of each multi-horizon JEPA window.
    - Zero horizontal flip (preserves right-handed Shadow Hand chirality!).
    - Mild random pad-crop shift, brightness/contrast/tint/saturation jitter, Gaussian sensor noise,
      and mild random cutout.
    """

    def __init__(self, max_shift_top: int = 2, max_shift_wrist: int = 2):
        super().__init__()
        self.max_shift_top = int(max_shift_top)
        self.max_shift_wrist = int(max_shift_wrist)

    @torch.no_grad()
    def _augment_stream(self, x: torch.Tensor, strength: float, max_shift: int) -> torch.Tensor:
        if strength <= 0.0:
            return x
        B, T, C, H, W = x.shape
        device = x.device
        out = x.clone()

        pad = int(round(max_shift * strength))
        if pad > 0:
            flat = out.reshape(B * T, C, H, W)
            padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate").reshape(
                B, T, C, H + 2 * pad, W + 2 * pad
            )
            dy = torch.randint(0, 2 * pad + 1, (B,), device=device)
            dx = torch.randint(0, 2 * pad + 1, (B,), device=device)
            shifted = torch.empty_like(out)
            for b in range(B):
                y0, x0 = int(dy[b].item()), int(dx[b].item())
                shifted[b] = padded[b, :, :, y0 : y0 + H, x0 : x0 + W]
            out = shifted

        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.24 * strength)
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.22 * strength)
        chan_tint = 1.0 + (torch.rand(B, 1, 3, 1, 1, device=device) * 2.0 - 1.0) * (0.09 * strength)
        mean_l = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean_l) * contrast + mean_l
        out = out * bright * chan_tint

        sat = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.20 * strength)
        gray = out.mean(dim=2, keepdim=True)
        out = gray + (out - gray) * sat

        noise_std = torch.rand(B, 1, 1, 1, 1, device=device) * (0.025 * strength)
        out = out + torch.randn_like(out) * noise_std

        if strength >= 0.4:
            p_cut = 0.18 * min(strength, 1.0)
            for b in range(B):
                if torch.rand(1, device=device).item() < p_cut:
                    bh = int(torch.randint(H // 16, H // 6, (1,)).item())
                    bw = int(torch.randint(W // 16, W // 6, (1,)).item())
                    cy = int(torch.randint(0, H - bh, (1,)).item())
                    cx = int(torch.randint(0, W - bw, (1,)).item())
                    fill = torch.rand(1, 3, 1, 1, device=device) * 0.5
                    out[b, :, :, cy : cy + bh, cx : cx + bw] = fill

        return out.clamp(0.0, 1.0)

    def forward(
        self,
        top_imgs: torch.Tensor,
        wrist_imgs: torch.Tensor,
        strength: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self._augment_stream(top_imgs, strength, self.max_shift_top),
            self._augment_stream(wrist_imgs, strength, self.max_shift_wrist),
        )
