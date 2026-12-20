"""PyTorch Memmap Dataset, GPU Visual DR Augmentor, and Stage-2 50/50 Replay Wrapper
for Adroit-DINO-JEPA v5 (30-DoF Shadow Hand Relocate).

Features:
- Zero-copy numpy memmap loading (`_ensure_open()`), 100% safe on Windows.
- Samples 6-timestep JEPA windows: `[t-2, t-1, t, t+1, t+2, t+chunk_len]`.
- Oversamples critical initial reach (`t <= 4`, 3x) & pre-grasp/first-grasp transition (2x)
  on expert episodes during `split == "train"`.
- Provides both world-frame (`y_spatial_world`) and palm-relative (`y_spatial_rel`) 3D spatial
  supervision for pure-visual DINOv2 localization heads.
- `GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2)`: temporally consistent color jitter,
  Gaussian noise, mild cutout, zero horizontal flip, zero top-view shift.
- `MergedAdroitDataset(base_ds, online_episodes_list, chunk_len=16)`: exact 50/50 offline+online
  replay mix wrapper for Stage-2 online RL / DAgger finetuning.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


def _find_first_grasp_step(grasped_ep: np.ndarray) -> int:
    """Return index of first grasped frame in an episode, or -1 if never grasped."""
    idx = np.where(np.asarray(grasped_ep) > 0.5)[0]
    return int(idx[0]) if len(idx) > 0 else -1


def _parse_spatial_stats(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized spatial grounding statistics with safe defaults."""
    raw = meta.get("spatial_stats", {}) or {}
    ball_mean = np.asarray(raw.get("ball_mean", [0.0, 0.05, 0.12]), dtype=np.float32)
    ball_std = np.maximum(np.asarray(raw.get("ball_std", [0.12, 0.14, 0.10]), dtype=np.float32), 1e-3)
    target_mean = np.asarray(raw.get("target_mean", [0.0, 0.0, 0.25]), dtype=np.float32)
    target_std = np.maximum(np.asarray(raw.get("target_std", [0.12, 0.12, 0.06]), dtype=np.float32), 1e-3)
    rel_scale = float(raw.get("rel_scale", raw.get("rel_spatial_scale", 0.25)))
    return {
        "ball_mean": ball_mean,
        "ball_std": ball_std,
        "target_mean": target_mean,
        "target_std": target_std,
        "world_std": ball_std,
        "rel_scale": rel_scale,
        "rel_spatial_scale": rel_scale,
    }


def _compute_spatial_targets(
    ball_pos: np.ndarray,
    target_pos: np.ndarray,
    palm_pos: np.ndarray,
    spatial_stats: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 6D world-frame & 6D palm-relative spatial targets at anchor timestep `t`."""
    b = np.asarray(ball_pos, dtype=np.float32)
    tgt = np.asarray(target_pos, dtype=np.float32)
    palm = np.asarray(palm_pos, dtype=np.float32)

    b_world = (b - spatial_stats["ball_mean"]) / spatial_stats["ball_std"]
    t_world = (tgt - spatial_stats["target_mean"]) / spatial_stats["target_std"]
    y_world = np.clip(np.concatenate([b_world, t_world], axis=0), -6.0, 6.0).astype(np.float32)

    rel_s = max(float(spatial_stats["rel_scale"]), 1e-4)
    b_rel = (b - palm) / rel_s
    t_rel = (tgt - palm) / rel_s
    y_rel = np.clip(np.concatenate([b_rel, t_rel], axis=0), -4.0, 4.0).astype(np.float32)
    return y_world, y_rel


class AdroitJEPADataset(Dataset):
    """Zero-copy memmap dataset for 30-DoF Adroit Shadow Hand DINO-JEPA."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        chunk_len: int = 16,
    ):
        self.data_dir = Path(data_dir)
        self.split = str(split)
        self.chunk_len = int(chunk_len)
        self.meta: Dict[str, Any] = json.loads((self.data_dir / "metadata.json").read_text(encoding="utf-8"))

        self.prop_mean = np.asarray(self.meta["proprio_stats"]["mean"], dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(self.meta["proprio_stats"]["std"], dtype=np.float32), 1e-4)
        self.act_scale = np.maximum(np.asarray(self.meta["action_stats"]["scale"], dtype=np.float32), 1e-4)
        self.act_offset = np.asarray(self.meta["action_stats"]["offset"], dtype=np.float32)
        self.spatial_stats = _parse_spatial_stats(self.meta)

        self.ep_starts = np.load(self.data_dir / "ep_starts.npy")
        self.ep_ends = np.load(self.data_dir / "ep_ends.npy")
        self.ep_is_expert = np.load(self.data_dir / "ep_is_expert.npy")
        self.ep_success = np.load(self.data_dir / "ep_success.npy")
        ep_w_path = self.data_dir / "ep_weight.npy"
        if ep_w_path.exists():
            self.ep_weight = np.load(ep_w_path)
        else:
            self.ep_weight = np.ones_like(self.ep_is_expert, dtype=np.float32)
        self.ep_ids = np.load(self.data_dir / f"{self.split}_ep_ids.npy")

        # Identify first-grasp transition step per episode for oversampling & phase weighting
        grasp_tmp = np.load(self.data_dir / "grasped.npy", mmap_mode="r")
        n_eps = len(self.ep_starts)
        self.ep_t_grasp = np.full(n_eps, -1, dtype=np.int32)
        for ei in range(n_eps):
            s_i, e_i = int(self.ep_starts[ei]), int(self.ep_ends[ei])
            self.ep_t_grasp[ei] = _find_first_grasp_step(grasp_tmp[s_i:e_i])

        indices: List[Tuple[int, int]] = []
        for ei in self.ep_ids:
            ei_int = int(ei)
            L = int(self.ep_ends[ei_int] - self.ep_starts[ei_int])
            if L < 4:
                continue
            tg = int(self.ep_t_grasp[ei_int])
            is_exp = bool(self.ep_is_expert[ei_int] > 0.5)
            for lt in range(L - 1):
                indices.append((ei_int, lt))
                if self.split == "train" and is_exp:
                    # 2x oversample pre-grasp + first-grasp transition window (t <= t_grasp + 4)
                    if tg >= 0 and lt <= tg + 4:
                        indices.append((ei_int, lt))
                    # 3x total for critical initial reach frames (t <= 4)
                    if lt <= 4:
                        indices.append((ei_int, lt))
                        if tg < 0:
                            indices.append((ei_int, lt))
        self.samples = np.asarray(indices, dtype=np.int64)

        # Lazily opened memmaps per process
        self._opened = False
        self.top_rgb: Optional[np.ndarray] = None
        self.wrist_rgb: Optional[np.ndarray] = None
        self.proprio: Optional[np.ndarray] = None
        self.actions: Optional[np.ndarray] = None
        self.ball_pos: Optional[np.ndarray] = None
        self.target_pos: Optional[np.ndarray] = None
        self.grasped: Optional[np.ndarray] = None
        self.progress: Optional[np.ndarray] = None
        self.fail_horizon: Optional[np.ndarray] = None

    def _ensure_open(self) -> None:
        if not self._opened:
            self.top_rgb = np.load(self.data_dir / "top_rgb.npy", mmap_mode="r")
            self.wrist_rgb = np.load(self.data_dir / "wrist_rgb.npy", mmap_mode="r")
            self.proprio = np.load(self.data_dir / "proprio.npy", mmap_mode="r")
            self.actions = np.load(self.data_dir / "actions.npy", mmap_mode="r")
            self.ball_pos = np.load(self.data_dir / "ball_pos.npy", mmap_mode="r")
            self.target_pos = np.load(self.data_dir / "target_pos.npy", mmap_mode="r")
            self.grasped = np.load(self.data_dir / "grasped.npy", mmap_mode="r")
            self.progress = np.load(self.data_dir / "progress.npy", mmap_mode="r")
            self.fail_horizon = np.load(self.data_dir / "fail_horizon.npy", mmap_mode="r")
            self._opened = True

    def __len__(self) -> int:
        return len(self.samples)

    def _norm_actions(self, act: np.ndarray) -> np.ndarray:
        return ((act.astype(np.float32) - self.act_offset) / self.act_scale).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_open()
        ei, lt = int(self.samples[idx, 0]), int(self.samples[idx, 1])
        s = int(self.ep_starts[ei])
        L = int(self.ep_ends[ei] - s)

        def clamp(t_off: int) -> int:
            return s + int(np.clip(lt + t_off, 0, L - 1))

        # 6 timesteps: [t-2, t-1, t, t+1, t+2, t+chunk_len]
        ts = [clamp(-2), clamp(-1), clamp(0), clamp(1), clamp(2), clamp(self.chunk_len)]

        top = np.stack([self.top_rgb[k] for k in ts], axis=0)      # (6, H, W, 3) uint8
        wrist = np.stack([self.wrist_rgb[k] for k in ts], axis=0)  # (6, H, W, 3) uint8
        prop_raw = np.stack([self.proprio[k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0).astype(np.float32)

        # Fine single-step actions at [t-2, t-1, t, t+1] -> (4, 30)
        fine_ts = ts[:4]
        a_fine_raw = np.stack([self.actions[k] for k in fine_ts], axis=0).astype(np.float32)
        a_fine = self._norm_actions(a_fine_raw)

        # Macro action chunk [t, t+1, ..., t+chunk_len-1] -> (16, 30)
        chunk_ts = [clamp(k) for k in range(self.chunk_len)]
        a_macro_raw = np.stack([self.actions[k] for k in chunk_ts], axis=0).astype(np.float32)
        a_macro = self._norm_actions(a_macro_raw)

        # Dual-horizon critic & grasped targets at [t, t+chunk_len]
        t_cur, t_mac = ts[2], ts[5]
        y_progress = np.array([self.progress[t_cur], self.progress[t_mac]], dtype=np.float32)
        y_grasped = np.array([self.grasped[t_cur], self.grasped[t_mac]], dtype=np.float32)
        y_fail = np.array([self.fail_horizon[t_cur], self.fail_horizon[t_mac]], dtype=np.float32)

        # Pure-visual 3D spatial grounding targets at current frame t
        palm_t = prop_raw[2, 30:33]
        y_spatial_world, y_spatial_rel = _compute_spatial_targets(
            self.ball_pos[t_cur], self.target_pos[t_cur], palm_t, self.spatial_stats
        )

        # Phase-balanced weight emphasizing initial reach & first-grasp transition
        tg = int(self.ep_t_grasp[ei])
        ep_w = float(self.ep_weight[ei])
        if lt <= 4:
            phase_w = 2.5 * ep_w
        elif tg >= 0 and lt <= tg + 4:
            phase_w = 1.8 * ep_w
        else:
            phase_w = 1.0 * ep_w

        return {
            "top_imgs": torch.from_numpy(np.ascontiguousarray(top.transpose(0, 3, 1, 2))),
            "wrist_imgs": torch.from_numpy(np.ascontiguousarray(wrist.transpose(0, 3, 1, 2))),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "a_macro": torch.from_numpy(a_macro),
            "y_progress": torch.from_numpy(y_progress),
            "y_grasped": torch.from_numpy(y_grasped),
            "y_fail": torch.from_numpy(y_fail),
            "y_spatial_world": torch.from_numpy(y_spatial_world),
            "y_spatial_rel": torch.from_numpy(y_spatial_rel),
            "is_expert": torch.tensor(float(self.ep_is_expert[ei]), dtype=torch.float32),
            "phase_weight": torch.tensor(float(phase_w), dtype=torch.float32),
        }

    def collect_terminal_goal_indices(self, max_frames: int = 256) -> List[int]:
        """Return frame indices of final settled relocated frames from successful episodes."""
        self._ensure_open()
        idxs: List[int] = []
        for ei in self.ep_ids:
            ei_int = int(ei)
            if float(self.ep_success[ei_int]) > 0.5:
                s = int(self.ep_starts[ei_int])
                e = int(self.ep_ends[ei_int])
                # Prefer final settled hold frames (last 5 frames of successful relocation)
                idxs.extend(range(max(s, e - 5), e))
        if len(idxs) > max_frames:
            rng = np.random.default_rng(0)
            idxs = rng.choice(idxs, size=max_frames, replace=False).tolist()
        return idxs


class InMemoryAdroitRolloutDataset(Dataset):
    """Lightweight in-memory episode buffer for Stage-2 Online RL & DAgger rollouts."""

    def __init__(
        self,
        episodes: Sequence[Dict[str, Any]],
        prop_mean: np.ndarray,
        prop_std: np.ndarray,
        act_scale: np.ndarray,
        act_offset: np.ndarray,
        spatial_stats: Dict[str, Any],
        chunk_len: int = 16,
    ):
        self.episodes = list(episodes)
        self.prop_mean = np.asarray(prop_mean, dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(prop_std, dtype=np.float32), 1e-4)
        self.act_scale = np.maximum(np.asarray(act_scale, dtype=np.float32), 1e-4)
        self.act_offset = np.asarray(act_offset, dtype=np.float32)
        self.spatial_stats = spatial_stats
        self.chunk_len = int(chunk_len)

        self.samples: List[Tuple[int, int]] = []
        self.ep_t_grasp: List[int] = []
        for ei, ep in enumerate(self.episodes):
            L = len(ep["top_rgb"])
            tg = _find_first_grasp_step(ep["grasped"])
            self.ep_t_grasp.append(tg)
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

        ts = [clamp(-2), clamp(-1), clamp(0), clamp(1), clamp(2), clamp(self.chunk_len)]
        top = np.stack([ep["top_rgb"][k] for k in ts], axis=0)
        wrist = np.stack([ep["wrist_rgb"][k] for k in ts], axis=0)
        prop_raw = np.stack([ep["proprio"][k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0).astype(np.float32)

        fine_ts = ts[:4]
        a_fine = self._norm_actions(np.stack([ep["actions"][k] for k in fine_ts], axis=0).astype(np.float32))
        chunk_ts = [clamp(k) for k in range(self.chunk_len)]
        a_macro = self._norm_actions(np.stack([ep["actions"][k] for k in chunk_ts], axis=0).astype(np.float32))

        t_cur, t_mac = ts[2], ts[5]
        y_progress = np.array([ep["progress"][t_cur], ep["progress"][t_mac]], dtype=np.float32)
        y_grasped = np.array([ep["grasped"][t_cur], ep["grasped"][t_mac]], dtype=np.float32)
        y_fail = np.array([ep["fail_horizon"][t_cur], ep["fail_horizon"][t_mac]], dtype=np.float32)

        palm_t = prop_raw[2, 30:33]
        y_spatial_world, y_spatial_rel = _compute_spatial_targets(
            ep["ball_pos"][t_cur], ep["target_pos"][t_cur], palm_t, self.spatial_stats
        )

        is_exp = float(ep.get("is_expert", 0.0))
        sample_w = float(ep.get("sample_weight", 1.0))
        tg = self.ep_t_grasp[ei]
        if lt <= 4:
            phase_w = 2.5 * sample_w
        elif tg >= 0 and lt <= tg + 4:
            phase_w = 1.8 * sample_w
        else:
            phase_w = 1.0 * sample_w

        return {
            "top_imgs": torch.from_numpy(np.ascontiguousarray(top.transpose(0, 3, 1, 2))),
            "wrist_imgs": torch.from_numpy(np.ascontiguousarray(wrist.transpose(0, 3, 1, 2))),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "a_macro": torch.from_numpy(a_macro),
            "y_progress": torch.from_numpy(y_progress),
            "y_grasped": torch.from_numpy(y_grasped),
            "y_fail": torch.from_numpy(y_fail),
            "y_spatial_world": torch.from_numpy(y_spatial_world),
            "y_spatial_rel": torch.from_numpy(y_spatial_rel),
            "is_expert": torch.tensor(is_exp, dtype=torch.float32),
            "phase_weight": torch.tensor(float(phase_w), dtype=torch.float32),
        }


class MergedAdroitDataset(Dataset):
    """50/50 Offline+Online Replay Mix Wrapper for Stage-2 Online RL Finetuning."""

    def __init__(
        self,
        base_ds: AdroitJEPADataset,
        online_episodes_list: Sequence[Dict[str, Any]],
        chunk_len: int = 16,
    ):
        self.base_ds = base_ds
        self.chunk_len = int(chunk_len)
        self.meta = base_ds.meta
        self.prop_mean = base_ds.prop_mean
        self.prop_std = base_ds.prop_std
        self.act_scale = base_ds.act_scale
        self.act_offset = base_ds.act_offset
        self.spatial_stats = base_ds.spatial_stats

        self.online_ds = InMemoryAdroitRolloutDataset(
            episodes=online_episodes_list,
            prop_mean=base_ds.prop_mean,
            prop_std=base_ds.prop_std,
            act_scale=base_ds.act_scale,
            act_offset=base_ds.act_offset,
            spatial_stats=base_ds.spatial_stats,
            chunk_len=self.chunk_len,
        )
        self._n_base = len(self.base_ds)
        self._n_online = len(self.online_ds)
        # Exact 50/50 interleaved length when online buffer is non-empty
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
    """Fast GPU-native visual Domain Randomization preserving chirality & 3D stereo geometry.

    - Temporally consistent across all 6 frames of each JEPA window.
    - Zero horizontal flip (preserves right-handed Shadow Hand chirality!).
    - Zero spatial shift on global/top view (`max_shift_top=0`), optional tiny shift on close-up
      view (`max_shift_wrist=2`).
    - Brightness/contrast/tint/saturation jitter + Gaussian sensor noise + mild cutout.
    """

    def __init__(self, max_shift_top: int = 0, max_shift_wrist: int = 2):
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

        # 1. Optional tiny pad-crop shift (strictly 0 on top/global view!)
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

        # 2. Temporally consistent color & lighting jitter
        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.24 * strength)
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.22 * strength)
        chan_tint = 1.0 + (torch.rand(B, 1, 3, 1, 1, device=device) * 2.0 - 1.0) * (0.09 * strength)
        mean_l = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean_l) * contrast + mean_l
        out = out * bright * chan_tint

        sat = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.20 * strength)
        gray = out.mean(dim=2, keepdim=True)
        out = gray + (out - gray) * sat

        # 3. Gaussian sensor noise
        noise_std = torch.rand(B, 1, 1, 1, 1, device=device) * (0.025 * strength)
        out = out + torch.randn_like(out) * noise_std

        # 4. Mild random occlusion cutout (box <= ~6% image area, consistent across window)
        if strength >= 0.4:
            p_cut = 0.20 * min(strength, 1.0)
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
