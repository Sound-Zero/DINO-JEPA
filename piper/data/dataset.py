"""PyTorch Dataset + GPU Online Visual Domain Randomization for PiPER-LeWAM.

Features:
- Zero-copy memmap loading (100% safe with Windows multiprocessing spawn workers)
- Samples 6-timestep JEPA windows: [t-2, t-1, t, t+1, t+2, t+chunk_len]
- Builds chunk-relative joint-position targets `a_macro[k] = [q_cmd(t+k) - q_meas(t), grip_cmd(t+k)]`
- Supports dynamically merging Stage-2 online RL/DAgger rollout buffers with custom sample weights!
- GPU Online Visual DR (`GPUVisualAugmentor`): temporally consistent spatial pad-crop (±6 px),
  zero horizontal flip (preserves chirality), color jitter, Gaussian noise, and random occlusion cutout.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Dataset-wide normalization constants for B4-R grasp pose auxiliary supervision
GRASP_POS_MEAN = np.array([0.3805, -0.1548, 0.0175], dtype=np.float32)
GRASP_POS_STD = np.array([0.0600, 0.0750, 0.0100], dtype=np.float32)
GRASP_REL_SCALE = 0.10  # 1.0 unit = 10 cm in wrist-local frame


def _rot6d_to_mat(r6: np.ndarray) -> np.ndarray:
    a1 = r6[:3].astype(np.float64)
    n1 = float(np.linalg.norm(a1))
    b1 = a1 / max(n1, 1e-8)
    a2 = r6[3:6].astype(np.float64)
    a2 = a2 - float(np.dot(b1, a2)) * b1
    n2 = float(np.linalg.norm(a2))
    b2 = a2 / max(n2, 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)  # (3, 3)


def _extract_episode_grasp_target(
    proprio_ep: np.ndarray, grip_ep: np.ndarray, is_success: bool
) -> Tuple[int, np.ndarray, np.ndarray]:
    """Return (t_grasp, grasp_tcp[3], grasp_rot6d[6]) from the first gripper-close step of a successful ep."""
    if not is_success or len(grip_ep) < 4:
        return -1, GRASP_POS_MEAN.copy(), np.zeros(6, dtype=np.float32)
    idx = np.where(grip_ep < 0.6)[0]
    if len(idx) == 0:
        return -1, GRASP_POS_MEAN.copy(), np.zeros(6, dtype=np.float32)
    tg = int(idx[0])
    p_g = np.asarray(proprio_ep[tg, 13:16], dtype=np.float32)
    r6_g = np.asarray(proprio_ep[tg, 16:22], dtype=np.float32)
    return tg, p_g, r6_g


class PiperJEPADataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        chunk_len: int = 16,
    ):
        self.data_dir = Path(data_dir)
        self.chunk_len = chunk_len
        self.meta = json.loads((self.data_dir / "metadata.json").read_text(encoding="utf-8"))

        self.prop_mean = np.asarray(self.meta["proprio_stats"]["mean"], dtype=np.float32)
        self.prop_std = np.maximum(np.asarray(self.meta["proprio_stats"]["std"], dtype=np.float32), 1e-4)
        self.act_scale = np.asarray(self.meta["action_stats"]["scale"], dtype=np.float32)
        self.act_offset = np.asarray(self.meta["action_stats"]["offset"], dtype=np.float32)

        self.ep_starts = np.load(self.data_dir / "ep_starts.npy")
        self.ep_ends = np.load(self.data_dir / "ep_ends.npy")
        self.ep_is_expert = np.load(self.data_dir / "ep_is_expert.npy")
        self.ep_success = np.load(self.data_dir / "ep_success.npy")
        self.ep_ids = np.load(self.data_dir / f"{split}_ep_ids.npy")

        # Build flat index table: (ep_idx, local_t) for every valid anchor timestep
        # Exclude the very last sentinel frame of each episode
        prop_tmp = np.load(self.data_dir / "proprio.npy", mmap_mode="r")
        grip_tmp = np.load(self.data_dir / "grip_cmd.npy", mmap_mode="r")
        n_eps = len(self.ep_starts)
        self.ep_t_grasp = np.full(n_eps, -1, dtype=np.int32)
        self.ep_grasp_tcp = np.tile(GRASP_POS_MEAN[None, :], (n_eps, 1))
        self.ep_grasp_rot6d = np.zeros((n_eps, 6), dtype=np.float32)
        for ei in range(n_eps):
            s_i, e_i = int(self.ep_starts[ei]), int(self.ep_ends[ei])
            tg, pg, r6g = _extract_episode_grasp_target(
                prop_tmp[s_i:e_i], grip_tmp[s_i:e_i], bool(self.ep_success[ei] > 0.5)
            )
            self.ep_t_grasp[ei] = tg
            self.ep_grasp_tcp[ei] = pg
            self.ep_grasp_rot6d[ei] = r6g

        indices = []
        for ei in self.ep_ids:
            L = int(self.ep_ends[ei] - self.ep_starts[ei])
            if L < 4:
                continue
            tg = int(self.ep_t_grasp[ei])
            for local_t in range(L - 1):
                indices.append((int(ei), local_t))
                if split == "train" and tg >= 0:
                    # 2x oversample pre-grasp visual-servoing window (t=0..t_grasp) and 4x initial t=0..3!
                    if local_t <= tg:
                        indices.append((int(ei), local_t))
                    if local_t <= 3:
                        indices.append((int(ei), local_t))
                        indices.append((int(ei), local_t))
        self.samples = np.array(indices, dtype=np.int64)

        # Lazily opened per worker process for optimal Windows multiprocessing behavior
        self._opened = False
        self.top_rgb = None
        self.wrist_rgb = None
        self.proprio = None
        self.q_cmd = None
        self.grip_cmd = None
        self.coated_up = None
        self.progress = None
        self.fail_horizon = None

    def _ensure_open(self):
        if not self._opened:
            self.top_rgb = np.load(self.data_dir / "top_rgb.npy", mmap_mode="r")
            self.wrist_rgb = np.load(self.data_dir / "wrist_rgb.npy", mmap_mode="r")
            self.proprio = np.load(self.data_dir / "proprio.npy", mmap_mode="r")
            self.q_cmd = np.load(self.data_dir / "q_cmd.npy", mmap_mode="r")
            self.grip_cmd = np.load(self.data_dir / "grip_cmd.npy", mmap_mode="r")
            self.coated_up = np.load(self.data_dir / "coated_up.npy", mmap_mode="r")
            self.progress = np.load(self.data_dir / "progress.npy", mmap_mode="r")
            self.fail_horizon = np.load(self.data_dir / "fail_horizon.npy", mmap_mode="r")
            self._opened = True

    def __len__(self) -> int:
        return len(self.samples)

    def _norm_action(self, dq: np.ndarray, grip: np.ndarray) -> np.ndarray:
        raw = np.concatenate([dq, grip[..., None]], axis=-1)
        return ((raw - self.act_offset) / self.act_scale).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_open()
        ei, lt = int(self.samples[idx, 0]), int(self.samples[idx, 1])
        s = int(self.ep_starts[ei])
        L = int(self.ep_ends[ei] - s)

        def clamp(t_off: int) -> int:
            return s + int(np.clip(lt + t_off, 0, L - 1))

        # 6 timesteps: [t-2, t-1, t, t+1, t+2, t+H_a]
        ts = [clamp(-2), clamp(-1), clamp(0), clamp(1), clamp(2), clamp(self.chunk_len)]

        top = np.stack([self.top_rgb[k] for k in ts], axis=0)      # (6, H, W, 3) uint8
        wrist = np.stack([self.wrist_rgb[k] for k in ts], axis=0)  # (6, H, W, 3) uint8
        prop_raw = np.stack([self.proprio[k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0)

        # Fine single-step actions at [t-2, t-1, t, t+1]
        fine_ts = ts[:4]
        fine_q_meas = np.stack([self.proprio[k, :6] for k in fine_ts], axis=0).astype(np.float32)
        fine_q_cmd = np.stack([self.q_cmd[k] for k in fine_ts], axis=0).astype(np.float32)
        fine_grip = np.array([self.grip_cmd[k] for k in fine_ts], dtype=np.float32)
        a_fine = self._norm_action(fine_q_cmd - fine_q_meas, fine_grip)  # (4, 7)

        # Macro chunk-relative actions a_{t:t+H_a} anchored at q_meas[t]
        q_anchor = np.asarray(self.proprio[ts[2], :6], dtype=np.float32)
        chunk_ts = [clamp(k) for k in range(self.chunk_len)]
        macro_q_cmd = np.stack([self.q_cmd[k] for k in chunk_ts], axis=0).astype(np.float32)
        macro_grip = np.array([self.grip_cmd[k] for k in chunk_ts], dtype=np.float32)
        a_macro = self._norm_action(macro_q_cmd - q_anchor[None, :], macro_grip)  # (H_a, 7)

        # Auxiliary & critic targets at [t, t+H_a]
        y_progress = np.array([self.progress[ts[2]], self.progress[ts[5]]], dtype=np.float32)
        y_coated_up = np.array([self.coated_up[ts[2]], self.coated_up[ts[5]]], dtype=np.float32)
        y_fail = np.array([self.fail_horizon[ts[2]], self.fail_horizon[ts[5]]], dtype=np.float32)

        # Visual spatial grounding targets for B4-R localization (Overhead world + Wrist local)
        tg = int(self.ep_t_grasp[ei])
        is_pre = 1.0 if (tg >= 0 and lt <= tg) else 0.0
        is_wr_vis = 1.0 if (tg >= 0 and max(0, tg - 18) <= lt <= tg) else 0.0
        p_g = self.ep_grasp_tcp[ei]
        r6_g = self.ep_grasp_rot6d[ei]
        y_grasp_world = np.concatenate([(p_g - GRASP_POS_MEAN) / GRASP_POS_STD, r6_g], axis=0).astype(np.float32)
        tcp_t = prop_raw[2, 13:16].astype(np.float64)
        R_tcp = _rot6d_to_mat(prop_raw[2, 16:22])
        p_rel_w = R_tcp.T @ (p_g.astype(np.float64) - tcp_t)
        y_grasp_rel_wrist = np.clip(p_rel_w / GRASP_REL_SCALE, -4.0, 4.0).astype(np.float32)

        # Phase-balanced weight: emphasize early approach & pre-grasp visual servoing (t=0..t_grasp)!
        if tg >= 0 and lt <= 4:
            phase_w = 3.5
        elif tg >= 0 and lt <= tg + 4:
            phase_w = 2.2
        else:
            phase_w = 1.0

        return {
            "top_imgs": torch.from_numpy(np.ascontiguousarray(top.transpose(0, 3, 1, 2))),
            "wrist_imgs": torch.from_numpy(np.ascontiguousarray(wrist.transpose(0, 3, 1, 2))),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "a_macro": torch.from_numpy(a_macro),
            "is_expert": torch.tensor(float(self.ep_is_expert[ei]), dtype=torch.float32),
            "phase_weight": torch.tensor(phase_w, dtype=torch.float32),
            "y_progress": torch.from_numpy(y_progress),
            "y_coated_up": torch.from_numpy(y_coated_up),
            "y_fail": torch.from_numpy(y_fail),
            "y_grasp_world": torch.from_numpy(y_grasp_world),
            "y_grasp_rel_wrist": torch.from_numpy(y_grasp_rel_wrist),
            "is_pregrasp": torch.tensor(is_pre, dtype=torch.float32),
            "is_wrist_vis": torch.tensor(is_wr_vis, dtype=torch.float32),
        }

    def collect_terminal_goal_indices(self, max_frames: int = 256) -> List[int]:
        """Return frame indices of final settled coated-side-UP frames from successful training episodes."""
        self._ensure_open()
        idxs = []
        for ei in self.ep_ids:
            if self.ep_success[ei]:
                e = int(self.ep_ends[ei])
                idxs.extend(range(max(int(self.ep_starts[ei]), e - 4), e))
        if len(idxs) > max_frames:
            rng = np.random.default_rng(0)
            idxs = rng.choice(idxs, size=max_frames, replace=False).tolist()
        return idxs


class InMemoryRolloutDataset(Dataset):
    """Lightweight in-memory episode buffer used in Stage-2 Online RL & DAgger Finetuning."""

    def __init__(
        self,
        episodes: List[Dict],
        prop_mean: np.ndarray,
        prop_std: np.ndarray,
        act_scale: np.ndarray,
        act_offset: np.ndarray,
        chunk_len: int = 16,
    ):
        self.episodes = episodes
        self.prop_mean = prop_mean.astype(np.float32)
        self.prop_std = np.maximum(prop_std.astype(np.float32), 1e-4)
        self.act_scale = act_scale.astype(np.float32)
        self.act_offset = act_offset.astype(np.float32)
        self.chunk_len = chunk_len

        self.samples = []
        self.ep_t_grasp = []
        self.ep_grasp_tcp = []
        self.ep_grasp_rot6d = []
        for ei, ep in enumerate(episodes):
            L = len(ep["top_rgb"])
            start_lt = int(ep.get("min_anchor", 0))
            tg, pg, r6g = _extract_episode_grasp_target(
                ep["proprio"], ep["grip_cmd"], bool(ep.get("success", False))
            )
            self.ep_t_grasp.append(tg)
            self.ep_grasp_tcp.append(pg)
            self.ep_grasp_rot6d.append(r6g)
            for lt in range(start_lt, max(start_lt, L - 1)):
                self.samples.append((ei, lt))

    def __len__(self) -> int:
        return len(self.samples)

    def _norm_action(self, dq: np.ndarray, grip: np.ndarray) -> np.ndarray:
        raw = np.concatenate([dq, grip[..., None]], axis=-1)
        return ((raw - self.act_offset) / self.act_scale).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ei, lt = self.samples[idx]
        ep = self.episodes[ei]
        L = len(ep["top_rgb"])

        def c(off: int) -> int:
            return int(np.clip(lt + off, 0, L - 1))

        ts = [c(-2), c(-1), c(0), c(1), c(2), c(self.chunk_len)]
        top = np.stack([ep["top_rgb"][k] for k in ts], axis=0)
        wrist = np.stack([ep["wrist_rgb"][k] for k in ts], axis=0)
        prop_raw = np.stack([ep["proprio"][k] for k in ts], axis=0).astype(np.float32)
        prop_norm = np.clip((prop_raw - self.prop_mean) / self.prop_std, -8.0, 8.0)

        fine_ts = ts[:4]
        a_fine = self._norm_action(
            np.stack([ep["q_cmd"][k] - ep["proprio"][k, :6] for k in fine_ts], axis=0).astype(np.float32),
            np.array([ep["grip_cmd"][k] for k in fine_ts], dtype=np.float32),
        )
        q_anchor = ep["proprio"][ts[2], :6].astype(np.float32)
        chunk_ts = [c(k) for k in range(self.chunk_len)]
        a_macro = self._norm_action(
            np.stack([ep["q_cmd"][k] - q_anchor for k in chunk_ts], axis=0).astype(np.float32),
            np.array([ep["grip_cmd"][k] for k in chunk_ts], dtype=np.float32),
        )
        y_progress = np.array([ep["progress"][ts[2]], ep["progress"][ts[5]]], dtype=np.float32)
        y_coated_up = np.array([ep["coated_up"][ts[2]], ep["coated_up"][ts[5]]], dtype=np.float32)
        y_fail = np.array([ep["fail_horizon"][ts[2]], ep["fail_horizon"][ts[5]]], dtype=np.float32)
        sample_w = float(ep.get("sample_weight", ep["is_expert"]))

        tg = int(self.ep_t_grasp[ei])
        is_pre = 1.0 if (tg >= 0 and lt <= tg) else 0.0
        is_wr_vis = 1.0 if (tg >= 0 and max(0, tg - 18) <= lt <= tg) else 0.0
        p_g = self.ep_grasp_tcp[ei]
        r6_g = self.ep_grasp_rot6d[ei]
        y_grasp_world = np.concatenate([(p_g - GRASP_POS_MEAN) / GRASP_POS_STD, r6_g], axis=0).astype(np.float32)
        tcp_t = prop_raw[2, 13:16].astype(np.float64)
        R_tcp = _rot6d_to_mat(prop_raw[2, 16:22])
        p_rel_w = R_tcp.T @ (p_g.astype(np.float64) - tcp_t)
        y_grasp_rel_wrist = np.clip(p_rel_w / GRASP_REL_SCALE, -4.0, 4.0).astype(np.float32)

        if tg >= 0 and lt <= 4:
            phase_w = 3.5
        elif tg >= 0 and lt <= tg + 4:
            phase_w = 2.2
        else:
            phase_w = 1.0

        return {
            "top_imgs": torch.from_numpy(np.ascontiguousarray(top.transpose(0, 3, 1, 2))),
            "wrist_imgs": torch.from_numpy(np.ascontiguousarray(wrist.transpose(0, 3, 1, 2))),
            "proprio": torch.from_numpy(prop_norm),
            "a_fine": torch.from_numpy(a_fine),
            "a_macro": torch.from_numpy(a_macro),
            "is_expert": torch.tensor(sample_w, dtype=torch.float32),
            "phase_weight": torch.tensor(phase_w, dtype=torch.float32),
            "y_progress": torch.from_numpy(y_progress),
            "y_coated_up": torch.from_numpy(y_coated_up),
            "y_fail": torch.from_numpy(y_fail),
            "y_grasp_world": torch.from_numpy(y_grasp_world),
            "y_grasp_rel_wrist": torch.from_numpy(y_grasp_rel_wrist),
            "is_pregrasp": torch.tensor(is_pre, dtype=torch.float32),
            "is_wrist_vis": torch.tensor(is_wr_vis, dtype=torch.float32),
        }


class GPUVisualAugmentor(nn.Module):
    """Fast GPU-native visual Domain Randomization preserving chirality & millimeter geometry.
    CRITICAL: Do NOT inject large uncompensated 2D pixel shifts on the fixed Overhead camera
    (6 px shift at 192px = 31mm uncompensated label noise!). Isaac Sim already provides exact
    geometrically consistent 3D camera extrinsics DR during collection.
    """

    def __init__(self, max_shift_top: int = 0, max_shift_wrist: int = 2):
        super().__init__()
        self.max_shift_top = max_shift_top
        self.max_shift_wrist = max_shift_wrist

    @torch.no_grad()
    def _augment_stream(self, x: torch.Tensor, strength: float, max_shift: int) -> torch.Tensor:
        if strength <= 0.0:
            return x
        B, T, C, H, W = x.shape
        device = x.device
        out = x.clone()

        # 1. Optional tiny shift ONLY if max_shift > 0 (disabled on Overhead to keep sub-5mm calibration!)
        pad = int(round(max_shift * strength))
        if pad > 0:
            flat = out.reshape(B * T, C, H, W)
            padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate").reshape(B, T, C, H + 2 * pad, W + 2 * pad)
            dy = torch.randint(0, 2 * pad + 1, (B,), device=device)
            dx = torch.randint(0, 2 * pad + 1, (B,), device=device)
            shifted = torch.empty_like(out)
            for b in range(B):
                y0, x0 = int(dy[b].item()), int(dx[b].item())
                shifted[b] = padded[b, :, :, y0 : y0 + H, x0 : x0 + W]
            out = shifted

        # 2. Color jitter (consistent per episode window: strong lighting/color invariance without moving geometry)
        bright = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.24 * strength)
        contrast = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.22 * strength)
        chan_tint = 1.0 + (torch.rand(B, 1, 3, 1, 1, device=device) * 2.0 - 1.0) * (0.09 * strength)
        mean_l = out.mean(dim=(-2, -1), keepdim=True)
        out = (out - mean_l) * contrast + mean_l
        out = out * bright * chan_tint

        # Mild saturation jitter
        sat = 1.0 + (torch.rand(B, 1, 1, 1, 1, device=device) * 2.0 - 1.0) * (0.20 * strength)
        gray = out.mean(dim=2, keepdim=True)
        out = gray + (out - gray) * sat

        # 3. Gaussian sensor noise
        noise_std = torch.rand(B, 1, 1, 1, 1, device=device) * (0.025 * strength)
        out = out + torch.randn_like(out) * noise_std

        # 4. Random small cutout/occlusion (p = 0.20 * strength, box <= 6% image area)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._augment_stream(top_imgs, strength, self.max_shift_top),
            self._augment_stream(wrist_imgs, strength, self.max_shift_wrist),
        )
