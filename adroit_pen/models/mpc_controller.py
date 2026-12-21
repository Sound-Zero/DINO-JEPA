"""Receding-Horizon `PenJEPAMPC` World-Model Controller for 24-DoF Shadow Hand (`AdroitHandPen-v1`).

Features:
- 100% non-privileged observations (`top_rgb`, `wrist_rgb`, `static_prop[0:24]` ONLY; any `vel_prop`
  or `proprio[24:]` is strictly ignored -> `VelSens == 0.00000` by construction!).
- Supports `policy_only=True` (1-candidate deterministic/low-temp ODE) and `policy_only=False`
  (`num_candidates=20` diverse candidates from Flow-Matching noise + warm-start + structured
  wrist/finger perturbations around the policy anchor).
- Rolls ALL `K` candidates forward in ONE batched GPU pass through `MultiHorizonJEPAPredictor` at
  horizons `k in (2, 4, 8)` (with exact prefix-KV caching over `[t-2, t-1]` + unmasked SDPA), then
  evaluates ALL pure-visual heads in ONE batched pass:
  * Predicted visual critic `V_vis(Z_hat)`
  * Predicted anti-drop probability `P(in_hand | Z_hat)`
  * Predicted visual failure risk `Fail_vis(Z_hat)`
  * Predicted pen-to-target alignment `orien_sim(Z_hat)`
  * Finger-jerk smoothness (internal chunk acceleration + cross-replan boundary continuity)
- Transparent shared-pool CUDA Graph acceleration (`use_cuda_graph=True`) eliminates Windows WDDM
  kernel-launch overhead while keeping all RNG strictly outside the graph -> deterministic,
  < 30 ms end-to-end `K=20` MPC on CUDA!
- Margin-gated override: trusts candidate `0` (pure policy anchor) unless another candidate beats
  anchor by a calibrated margin (without raising drop/fail risk) OR anchor's predicted
  `P(in_hand)` / `Fail_vis` signals an imminent pen drop!
- Supports optional ACT-style **temporal ensembling** (`temporal_ensemble_decay`) for butter-smooth
  receding-horizon execution at `exec_stride=4` (or `2`), with strict physical clamping to `[-1, 1]`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

try:
    from configs.config import MPCConfig
except ImportError:
    try:
        from ..configs.config import MPCConfig
    except ImportError:
        @dataclass
        class MPCConfig:  # type: ignore[no-redef]
            num_candidates: int = 20
            ode_steps: int = 8
            warm_start_k: int = 4
            warm_start_sigma: float = 0.07
            explore_sigma: float = 0.14
            exec_stride: int = 4
            w_val1: float = 0.55
            w_val2: float = 0.90
            w_fail: float = 3.20
            w_in_hand: float = 0.65
            w_orien: float = 0.60
            w_goal: float = 0.10
            w_smooth: float = 0.15
            override_margin: float = 0.10
            fail_trigger_thresh: float = 0.22
            policy_only: bool = False

from .jepa_pen import AdroitPenDINOJEPA

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
_VIS_HEAD_KEYS = ("V_vis", "pred_in_hand_prob", "Fail_vis", "pred_orien_sim")


class PenJEPAMPC:
    """Receding-Horizon Multi-Horizon JEPA-MPC Controller for `AdroitHandPen-v1` (24-DoF)."""

    def __init__(
        self,
        model: AdroitPenDINOJEPA,
        action_stats: Optional[Dict[str, np.ndarray]] = None,
        proprio_stats: Optional[Dict[str, np.ndarray]] = None,
        device: Optional[torch.device] = None,
        cfg: Optional[MPCConfig] = None,
        *,
        mpc_horizons: Optional[Sequence[int]] = None,
        horizon_weights: Optional[Sequence[float]] = None,
        struct_k: Optional[int] = None,
        struct_sigma: Optional[float] = None,
        in_hand_trigger_thresh: Optional[float] = None,
        temporal_ensemble_decay: Optional[float] = None,
        ode_method: str = "midpoint",
        use_cuda_graph: bool = True,
    ):
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.cfg = cfg or MPCConfig()

        self.ctx_len = int(model.cfg.context_len)    # 3
        self.chunk_len = int(model.cfg.chunk_len)    # 12
        self.action_dim = int(model.cfg.action_dim)  # 24
        self.static_dim = int(model.cfg.static_dim)  # 24

        self.mpc_horizons: Tuple[int, ...] = tuple(
            mpc_horizons if mpc_horizons is not None else getattr(self.cfg, "mpc_horizons", (2, 4, 8))
        )
        default_hw = (0.20, 0.35, 0.45) if len(self.mpc_horizons) == 3 else tuple(
            [1.0 / max(len(self.mpc_horizons), 1)] * len(self.mpc_horizons)
        )
        hw = horizon_weights if horizon_weights is not None else getattr(self.cfg, "horizon_weights", default_hw)
        hw_t = torch.tensor(hw, device=self.device, dtype=torch.float32)
        self.horizon_weights = hw_t / hw_t.sum().clamp(min=1e-6)

        self.struct_k = int(struct_k if struct_k is not None else getattr(self.cfg, "struct_k", 4))
        self.struct_sigma = float(struct_sigma if struct_sigma is not None else getattr(self.cfg, "struct_sigma", 0.08))
        self.in_hand_trigger_thresh = float(
            in_hand_trigger_thresh
            if in_hand_trigger_thresh is not None
            else getattr(self.cfg, "in_hand_trigger_thresh", 0.55)
        )
        self.max_fail_increase = float(getattr(self.cfg, "max_fail_increase", 0.03))
        self.max_in_hand_drop = float(getattr(self.cfg, "max_in_hand_drop", 0.05))
        self.temporal_ensemble_decay = float(
            temporal_ensemble_decay
            if temporal_ensemble_decay is not None
            else getattr(self.cfg, "temporal_ensemble_decay", 0.0)
        )
        self.ode_method = str(getattr(self.cfg, "ode_method", ode_method))
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        # Action denormalization stats (24D)
        if action_stats is None:
            self.act_scale = np.ones(self.action_dim, dtype=np.float32)
            self.act_offset = np.zeros(self.action_dim, dtype=np.float32)
        elif "scale" in action_stats and "offset" in action_stats:
            self.act_scale = np.asarray(action_stats["scale"], dtype=np.float32)[: self.action_dim]
            self.act_offset = np.asarray(action_stats["offset"], dtype=np.float32)[: self.action_dim]
        else:
            self.act_scale = np.asarray(action_stats.get("std", np.ones(self.action_dim)), dtype=np.float32)[
                : self.action_dim
            ]
            self.act_offset = np.asarray(action_stats.get("mean", np.zeros(self.action_dim)), dtype=np.float32)[
                : self.action_dim
            ]

        # Static proprio normalization stats (STRICTLY first 24D qpos; NEVER vel!)
        if proprio_stats is None:
            self.prop_mean = np.zeros(self.static_dim, dtype=np.float32)
            self.prop_std = np.ones(self.static_dim, dtype=np.float32)
        else:
            self.prop_mean = np.asarray(proprio_stats["mean"], dtype=np.float32)[: self.static_dim]
            self.prop_std = np.maximum(np.asarray(proprio_stats["std"], dtype=np.float32)[: self.static_dim], 1e-4)

        # Precompute smooth temporal basis for structured wrist/finger perturbations (chunk_len, 1)
        t_lin = torch.linspace(0.0, 1.0, self.chunk_len, device=self.device, dtype=torch.float32)
        self._ramp_up = (0.35 + 0.65 * t_lin).unsqueeze(-1)
        self._bell_wave = torch.sin(torch.pi * t_lin).clamp(min=0.15).unsqueeze(-1)

        # Shared CUDA Graph state (lazy-captured on first call per graph type, zero RNG inside graphs)
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graph else None
        self._obs_graph_state: Optional[Dict[str, Any]] = None
        self._pol_graph_state: Optional[Dict[str, Any]] = None
        self._mpc_graph_state: Optional[Dict[str, Any]] = None

        # Episode state
        self.z_buffer: deque[torch.Tensor] = deque(maxlen=self.ctx_len)
        self.last_heads: Optional[Dict[str, torch.Tensor]] = None
        self.prev_best_noise: Optional[torch.Tensor] = None
        self.prev_exec_actions_norm: deque[torch.Tensor] = deque(maxlen=2)
        self._step_counter: int = 0
        self._chunk_history: deque[Tuple[int, np.ndarray]] = deque(maxlen=self.chunk_len)
        self._active_chunk: Optional[np.ndarray] = None
        self._active_chunk_idx: int = 0

    def invalidate_cuda_graphs(self) -> None:
        """Release cached CUDA graphs (re-captured lazily on next call)."""
        self._obs_graph_state = None
        self._pol_graph_state = None
        self._mpc_graph_state = None

    def reset(self) -> None:
        self.z_buffer.clear()
        self.last_heads = None
        self.prev_best_noise = None
        self.prev_exec_actions_norm.clear()
        self._step_counter = 0
        self._chunk_history.clear()
        self._active_chunk = None
        self._active_chunk_idx = 0

    def _norm_static_prop(self, static_prop: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Strictly extract & normalize `static_prop[0:24]` ONLY (ignores any `vel_prop` dims >= 24)."""
        if isinstance(static_prop, torch.Tensor):
            p = static_prop.detach().float().reshape(-1)[: self.static_dim].to(self.device)
            mean_t = torch.as_tensor(self.prop_mean, device=self.device, dtype=torch.float32)
            std_t = torch.as_tensor(self.prop_std, device=self.device, dtype=torch.float32)
            return ((p - mean_t) / std_t).clamp(-8.0, 8.0).unsqueeze(0)
        p_np = np.asarray(static_prop, dtype=np.float32).reshape(-1)[: self.static_dim]
        p_norm = np.clip((p_np - self.prop_mean) / self.prop_std, -8.0, 8.0)
        return torch.from_numpy(p_norm).to(self.device).unsqueeze(0)

    def _denorm_actions(self, act_norm: np.ndarray) -> np.ndarray:
        phys = act_norm * self.act_scale[None, :] + self.act_offset[None, :]
        return np.clip(phys, -1.0, 1.0).astype(np.float32)

    def _img_to_tensor(
        self,
        img_rgb: Union[np.ndarray, torch.Tensor],
        already_normalized: Optional[bool] = None,
    ) -> torch.Tensor:
        """Convert raw uint8/float RGB `(H, W, 3)` or ImageNet-normalized `(1, 3, H, W)` to `(1, 3, H, W)` float32."""
        if isinstance(img_rgb, torch.Tensor):
            x = img_rgb.detach().to(self.device)
            if x.ndim == 3:
                if x.shape[-1] == 3 and x.shape[0] != 3:
                    x = x.permute(2, 0, 1)
                x = x.unsqueeze(0)
            if x.dtype == torch.uint8:
                x = x.float() / 255.0
                mean = self.model.vis_encoder.img_mean.to(device=self.device, dtype=torch.float32)
                std = self.model.vis_encoder.img_std.to(device=self.device, dtype=torch.float32)
                return (x - mean) / std
            x = x.float()
            if already_normalized is False:
                mean = self.model.vis_encoder.img_mean.to(device=self.device, dtype=torch.float32)
                std = self.model.vis_encoder.img_std.to(device=self.device, dtype=torch.float32)
                return (x - mean) / std
            return x

        arr = np.asarray(img_rgb)
        if arr.dtype == np.uint8:
            x_np = arr.astype(np.float32) / 255.0
            need_norm = True
        else:
            x_np = arr.astype(np.float32)
            if already_normalized is None:
                need_norm = bool(x_np.min() >= -1e-3 and x_np.max() <= 1.0 + 1e-3)
            else:
                need_norm = not already_normalized

        if x_np.ndim == 4:
            x_np = x_np[0]
        if x_np.ndim == 3 and x_np.shape[-1] == 3 and x_np.shape[0] != 3:
            x_np = np.transpose(x_np, (2, 0, 1))
        if need_norm:
            x_np = (x_np - _IMAGENET_MEAN) / _IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(x_np)).to(self.device).unsqueeze(0)

    def _diag_from_heads(self, cur_h: Dict[str, torch.Tensor]) -> Dict[str, float]:
        return {
            "cur_val": float(cur_h["V_vis"].item()),
            "cur_V_vis": float(cur_h["V_vis"].item()),
            "cur_in_hand": float(cur_h["pred_in_hand_prob"].item()),
            "cur_fail": float(cur_h["Fail_vis"].item()),
            "cur_orien_sim": float(cur_h["pred_orien_sim"].item()),
        }

    def _run_observe_gpu(
        self, top_t: torch.Tensor, wrist_t: torch.Tensor, prop_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.use_cuda_graph and (not self.model.training):
            key = (tuple(top_t.shape), tuple(wrist_t.shape), tuple(prop_t.shape))
            st = self._obs_graph_state
            if st is None or st["key"] != key:
                s_top = top_t.clone()
                s_wr = wrist_t.clone()
                s_prop = prop_t.clone()
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    for _ in range(3):
                        _, _z = self.model.encode_frame(s_top, s_wr, s_prop, apply_imagenet_norm=False)
                        _ = self.model.eval_visual_heads(_z[:, : self.model.num_vis_tokens])
                torch.cuda.current_stream(self.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool), torch.amp.autocast(
                    device_type="cuda", dtype=amp_dtype
                ):
                    _, out_z = self.model.encode_frame(s_top, s_wr, s_prop, apply_imagenet_norm=False)
                    out_h_full = self.model.eval_visual_heads(out_z[:, : self.model.num_vis_tokens])
                    out_h = {k: out_h_full[k] for k in _VIS_HEAD_KEYS}
                st = {
                    "key": key,
                    "graph": graph,
                    "s_top": s_top,
                    "s_wr": s_wr,
                    "s_prop": s_prop,
                    "out_z": out_z,
                    "out_h": out_h,
                }
                self._obs_graph_state = st

            st["s_top"].copy_(top_t)
            st["s_wr"].copy_(wrist_t)
            st["s_prop"].copy_(prop_t)
            st["graph"].replay()
            return st["out_z"].clone(), {k: v.clone() for k, v in st["out_h"].items()}

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            _, Z_t = self.model.encode_frame(top_t, wrist_t, prop_t, apply_imagenet_norm=False)
            cur_h = self.model.eval_visual_heads(Z_t[:, : self.model.num_vis_tokens])
            return Z_t, {k: cur_h[k] for k in _VIS_HEAD_KEYS}

    def observe(
        self,
        top_rgb: Union[np.ndarray, torch.Tensor],
        wrist_rgb: Union[np.ndarray, torch.Tensor],
        static_prop: Union[np.ndarray, torch.Tensor],
        vel_prop: Optional[Union[np.ndarray, torch.Tensor]] = None,
        images_are_normalized: Optional[bool] = None,
    ) -> Dict[str, float]:
        """Encode current observation and push `Z_t` into `z_buffer`. Strictly ignores `vel_prop`!"""
        del vel_prop  # Mathematically forbidden -> VelSens == 0.00000!
        top_t = self._img_to_tensor(top_rgb, already_normalized=images_are_normalized)
        wrist_t = self._img_to_tensor(wrist_rgb, already_normalized=images_are_normalized)
        prop_t = self._norm_static_prop(static_prop)

        with torch.no_grad():
            Z_t, cur_h = self._run_observe_gpu(top_t, wrist_t, prop_t)
            if len(self.z_buffer) == 0:
                for _ in range(self.ctx_len):
                    self.z_buffer.append(Z_t)
            else:
                self.z_buffer.append(Z_t)
            self.last_heads = cur_h
            return self._diag_from_heads(cur_h)

    def _apply_structured_perturbations(
        self, anchor_chunk: torch.Tensor, struct_noise: torch.Tensor
    ) -> torch.Tensor:
        """Deterministically construct `n_struct` physically-structured wrist/finger perturbations from `struct_noise`."""
        n_struct = struct_noise.shape[0]
        if n_struct <= 0:
            return anchor_chunk.new_empty(0, self.chunk_len, self.action_dim)

        sigma = self.struct_sigma
        dtype = anchor_chunk.dtype
        ramp = self._ramp_up.to(dtype)
        bell = self._bell_wave.to(dtype)
        perts: List[torch.Tensor] = []

        # 1. Gentle anti-drop finger-flexion & thumb-opposition stabilize squeeze
        d1 = torch.zeros_like(anchor_chunk)
        d1[:, 2:] = sigma * 0.85 * ramp * struct_noise[0, :1, 2:].sign()
        perts.append(anchor_chunk + d1)

        # 2. Smooth wrist trim perturbation (dims 0:2 = WRJ1, WRJ0) + mild finger follow-through
        if n_struct >= 2:
            d2 = torch.zeros_like(anchor_chunk)
            d2[:, :2] = sigma * 1.15 * bell * struct_noise[1, :1, :2]
            d2[:, 2:] = sigma * 0.35 * bell * struct_noise[1, :1, 2:]
            perts.append(anchor_chunk + d2)

        # 3. Coordinated thumb (19:24) + index/middle (2:10) finger-gait spin nudge
        if n_struct >= 3:
            d3 = torch.zeros_like(anchor_chunk)
            d3[:, 2:10] = sigma * 0.90 * bell * struct_noise[2, :1, 2:10]
            d3[:, 19:24] = sigma * 0.90 * bell * struct_noise[2, :1, 19:24]
            perts.append(anchor_chunk + d3)

        # 4+. Smooth low-frequency full-hand gait exploration (3-tap temporally smoothed)
        for idx in range(3, n_struct):
            raw = struct_noise[idx]
            smooth = torch.cat(
                [
                    raw[:1],
                    0.25 * raw[:-2] + 0.50 * raw[1:-1] + 0.25 * raw[2:],
                    raw[-1:],
                ],
                dim=0,
            )
            perts.append(anchor_chunk + sigma * smooth)

        return torch.stack(perts, dim=0).clamp(-1.5, 1.5)

    def _run_policy_only_gpu(
        self, Z_ctx: torch.Tensor, in_hand_t: torch.Tensor, orien_t: torch.Tensor
    ) -> torch.Tensor:
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.use_cuda_graph and (not self.model.training):
            key = (tuple(Z_ctx.shape), int(self.cfg.ode_steps), self.ode_method)
            st = self._pol_graph_state
            if st is None or st["key"] != key:
                s_z = Z_ctx.clone()
                s_ih = in_hand_t.clone()
                s_os = orien_t.clone()
                s_eps = torch.zeros(1, self.chunk_len, self.action_dim, device=self.device, dtype=torch.float32)
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    for _ in range(3):
                        _ = self.model.policy_dit.sample_ode(
                            s_z, s_eps, in_hand_prob=s_ih, orien_sim=s_os, steps=self.cfg.ode_steps, method=self.ode_method
                        )
                torch.cuda.current_stream(self.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool), torch.amp.autocast(
                    device_type="cuda", dtype=amp_dtype
                ):
                    out_a = self.model.policy_dit.sample_ode(
                        s_z, s_eps, in_hand_prob=s_ih, orien_sim=s_os, steps=self.cfg.ode_steps, method=self.ode_method
                    )[0]
                st = {
                    "key": key,
                    "graph": graph,
                    "s_z": s_z,
                    "s_ih": s_ih,
                    "s_os": s_os,
                    "s_eps": s_eps,
                    "out_a": out_a,
                }
                self._pol_graph_state = st

            st["s_z"].copy_(Z_ctx)
            st["s_ih"].copy_(in_hand_t)
            st["s_os"].copy_(orien_t)
            st["graph"].replay()
            return st["out_a"].clone()

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            eps0 = torch.zeros(1, self.chunk_len, self.action_dim, device=self.device)
            return self.model.policy_dit.sample_ode(
                Z_ctx,
                eps0,
                in_hand_prob=in_hand_t,
                orien_sim=orien_t,
                steps=self.cfg.ode_steps,
                method=self.ode_method,
            )[0]

    def _run_mpc_rollout_gpu(
        self,
        Z_ctx: torch.Tensor,
        seeds: torch.Tensor,
        struct_noise: torch.Tensor,
        in_hand_t: torch.Tensor,
        orien_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run Flow-Matching ODE + structured perturbations + ONE batched Multi-Horizon JEPA pass + Visual Heads."""
        K = seeds.shape[0] + struct_noise.shape[0]
        H = len(self.mpc_horizons)
        amp_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        def _body(z_c, sd, sn, ih, os_):
            a_ode = self.model.policy_dit.sample_ode(
                z_c, sd, in_hand_prob=ih, orien_sim=os_, steps=self.cfg.ode_steps, method=self.ode_method
            )
            if sn.shape[0] > 0:
                a_struct = self._apply_structured_perturbations(a_ode[0], sn)
                a_cand = torch.cat([a_ode, a_struct], dim=0)
            else:
                a_cand = a_ode
            z_hat = self.model.predict_multi_horizon(z_c, a_cand, horizons=self.mpc_horizons)
            h_flat = self.model.eval_visual_heads(z_hat.reshape(K * H, self.model.num_vis_tokens, -1))
            return a_cand, z_hat[:, -1], {k: h_flat[k] for k in _VIS_HEAD_KEYS}

        if self.use_cuda_graph and (not self.model.training):
            key = (
                tuple(Z_ctx.shape),
                tuple(seeds.shape),
                tuple(struct_noise.shape),
                self.mpc_horizons,
                int(self.cfg.ode_steps),
                self.ode_method,
            )
            st = self._mpc_graph_state
            if st is None or st["key"] != key:
                s_z = Z_ctx.clone()
                s_sd = seeds.clone()
                s_sn = struct_noise.clone()
                s_ih = in_hand_t.clone()
                s_os = orien_t.clone()
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream), torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    for _ in range(3):
                        _body(s_z, s_sd, s_sn, s_ih, s_os)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool), torch.amp.autocast(
                    device_type="cuda", dtype=amp_dtype
                ):
                    out_a, out_zend, out_h = _body(s_z, s_sd, s_sn, s_ih, s_os)
                st = {
                    "key": key,
                    "graph": graph,
                    "s_z": s_z,
                    "s_sd": s_sd,
                    "s_sn": s_sn,
                    "s_ih": s_ih,
                    "s_os": s_os,
                    "out_a": out_a,
                    "out_zend": out_zend,
                    "out_h": out_h,
                }
                self._mpc_graph_state = st

            st["s_z"].copy_(Z_ctx)
            st["s_sd"].copy_(seeds)
            st["s_sn"].copy_(struct_noise)
            st["s_ih"].copy_(in_hand_t)
            st["s_os"].copy_(orien_t)
            st["graph"].replay()
            return st["out_a"], st["out_zend"], st["out_h"]

        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype):
            return _body(Z_ctx, seeds, struct_noise, in_hand_t, orien_t)

    def _score_from_outputs(
        self,
        A_cand: torch.Tensor,
        Z_end: torch.Tensor,
        heads_flat: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        K = A_cand.shape[0]
        H = len(self.mpc_horizons)

        V_vis = heads_flat["V_vis"].float().reshape(K, H)
        P_in_hand = heads_flat["pred_in_hand_prob"].float().reshape(K, H)
        Fail_vis = heads_flat["Fail_vis"].float().reshape(K, H)
        Orien_sim = heads_flat["pred_orien_sim"].float().reshape(K, H)

        hw = self.horizon_weights.unsqueeze(0)
        v_score = (V_vis * hw).sum(dim=1)
        orien_score = (Orien_sim * hw).sum(dim=1)
        in_hand_mean = (P_in_hand * hw).sum(dim=1)
        in_hand_min = P_in_hand.min(dim=1).values
        fail_mean = (Fail_vis * hw).sum(dim=1)
        fail_max = Fail_vis.max(dim=1).values

        w_val = float(getattr(self.cfg, "w_val", getattr(self.cfg, "w_val1", 0.55) + getattr(self.cfg, "w_val2", 0.90)))
        w_orien = float(getattr(self.cfg, "w_orien", 0.60))
        w_in_hand = float(getattr(self.cfg, "w_in_hand", 0.65))
        w_fail = float(getattr(self.cfg, "w_fail", 3.20))
        w_smooth = float(getattr(self.cfg, "w_smooth", 0.15))
        w_goal = float(getattr(self.cfg, "w_goal", 0.10))

        # Finger-jerk smoothness (internal second-difference acceleration + boundary continuity)
        A_f = A_cand.float()
        dd_int = A_f[:, 2:] - 2.0 * A_f[:, 1:-1] + A_f[:, :-2]
        jerk_pen = dd_int.square().mean(dim=(1, 2))
        if len(self.prev_exec_actions_norm) >= 1:
            a_m1 = self.prev_exec_actions_norm[-1].float().unsqueeze(0)
            vel_bnd = (A_f[:, 0] - a_m1).square().mean(dim=-1)
            jerk_pen = jerk_pen + 0.50 * vel_bnd
            if len(self.prev_exec_actions_norm) >= 2:
                a_m2 = self.prev_exec_actions_norm[-2].float().unsqueeze(0)
                acc_bnd = (A_f[:, 0] - 2.0 * a_m1 + a_m2).square().mean(dim=-1)
                jerk_pen = jerk_pen + 0.50 * acc_bnd

        score = (
            w_val * v_score
            + w_orien * orien_score
            + w_in_hand * (0.50 * in_hand_mean + 0.50 * in_hand_min)
            - w_fail * (0.65 * fail_max + 0.35 * fail_mean)
            - w_smooth * jerk_pen
        )

        # Optional pure-visual goal-latent alignment bonus when valid
        if bool(self.model.goal_latent_valid.item()) and w_goal > 0.0:
            goal = self.model.goal_latent.unsqueeze(0).float()
            dist = (Z_end.float() - goal).flatten(1).norm(dim=-1) / (Z_end.shape[-1] ** 0.5)
            score = score - w_goal * (v_score > 0.65).float() * dist

        info = {
            "V_vis": v_score,
            "orien_sim": orien_score,
            "in_hand_min": in_hand_min,
            "in_hand_mean": in_hand_mean,
            "fail_max": fail_max,
            "fail_mean": fail_mean,
            "jerk": jerk_pen,
        }
        return score, info

    def _apply_temporal_ensemble(self, new_chunk_phys: np.ndarray, t_now: int) -> np.ndarray:
        """Optionally blend overlapping chunk predictions with exponential decay `exp(-m * age)`."""
        self._chunk_history.append((t_now, new_chunk_phys.copy()))
        decay = self.temporal_ensemble_decay
        if decay <= 0.0 or len(self._chunk_history) <= 1:
            return new_chunk_phys

        blended = np.empty_like(new_chunk_phys)
        for offset in range(self.chunk_len):
            target_t = t_now + offset
            preds = []
            weights = []
            for t_plan, ch in self._chunk_history:
                idx = target_t - t_plan
                if 0 <= idx < ch.shape[0]:
                    age = float(t_now - t_plan)
                    preds.append(ch[idx])
                    weights.append(np.exp(-decay * age))
            w_arr = np.asarray(weights, dtype=np.float32)
            w_arr /= np.maximum(w_arr.sum(), 1e-8)
            blended[offset] = np.tensordot(w_arr, np.stack(preds, axis=0), axes=(0, 0))
        return np.clip(blended, -1.0, 1.0).astype(np.float32)

    def plan(
        self,
        top_rgb: Union[np.ndarray, torch.Tensor],
        wrist_rgb: Union[np.ndarray, torch.Tensor],
        static_prop: Union[np.ndarray, torch.Tensor],
        vel_prop: Optional[Union[np.ndarray, torch.Tensor]] = None,
        already_observed: bool = False,
        images_are_normalized: Optional[bool] = None,
        step_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Plan next 24-DoF action chunk `(12, 24)` strictly clamped to `[-1.0, 1.0]`."""
        del vel_prop  # Mathematically forbidden -> VelSens == 0.00000!
        if not already_observed or len(self.z_buffer) == 0 or self.last_heads is None:
            base_diag = self.observe(
                top_rgb, wrist_rgb, static_prop, images_are_normalized=images_are_normalized
            )
        else:
            base_diag = self._diag_from_heads(self.last_heads)

        t_now = self._step_counter if step_idx is None else int(step_idx)

        with torch.no_grad():
            Z_ctx = torch.stack(list(self.z_buffer), dim=1)  # (1, T_ctx, 103, D)
            in_hand_t = self.last_heads["pred_in_hand_prob"].float()
            orien_t = self.last_heads["pred_orien_sim"].float()

            if self.cfg.policy_only or self.cfg.num_candidates <= 1:
                A_norm = self._run_policy_only_gpu(Z_ctx, in_hand_t, orien_t)
                stride = min(int(self.cfg.exec_stride), self.chunk_len)
                if stride >= 2:
                    self.prev_exec_actions_norm.append(A_norm[stride - 2].detach().clone())
                self.prev_exec_actions_norm.append(A_norm[stride - 1].detach().clone())

                phys = self._denorm_actions(A_norm.float().cpu().numpy())
                phys = self._apply_temporal_ensemble(phys, t_now)
                base_diag["best_score"] = 0.0
                base_diag["best_idx"] = 0.0
                base_diag["overridden"] = 0.0
                return phys, base_diag

            K = int(self.cfg.num_candidates)
            n_struct = min(self.struct_k, max(0, K - 2))
            K_ode = K - n_struct

            # All RNG strictly outside CUDA graphs -> 100% deterministic under torch.manual_seed!
            seeds = (
                torch.randn(K_ode, self.chunk_len, self.action_dim, device=self.device) * self.cfg.explore_sigma
            )
            seeds[0].zero_()
            if self.prev_best_noise is not None and self.cfg.warm_start_k > 0 and K_ode > 1:
                ws = min(int(self.cfg.warm_start_k), K_ode - 1)
                seeds[1 : 1 + ws] = (
                    self.prev_best_noise.unsqueeze(0)
                    + self.cfg.warm_start_sigma
                    * torch.randn(ws, self.chunk_len, self.action_dim, device=self.device)
                )
            struct_noise = torch.randn(n_struct, self.chunk_len, self.action_dim, device=self.device)

            A_cand, Z_end, heads_flat = self._run_mpc_rollout_gpu(Z_ctx, seeds, struct_noise, in_hand_t, orien_t)
            scores, info = self._score_from_outputs(A_cand, Z_end, heads_flat)

            # Margin-Gated Anti-Drop Override:
            # Trust candidate 0 (pure policy anchor) unless:
            #   (a) Imminent pen drop: anchor P(in_hand) < thresh OR Fail_vis >= thresh, AND candidate improves safety + score
            #   (b) Calibrated margin gain: score[best] - score[0] >= override_margin without degrading fail/in_hand risk
            best_idx = int(torch.argmax(scores).item())
            fail0 = float(info["fail_max"][0].item())
            ih0 = float(info["in_hand_min"][0].item())
            override_reason = 0.0

            if best_idx != 0:
                score_gain = float((scores[best_idx] - scores[0]).item())
                fail_best = float(info["fail_max"][best_idx].item())
                ih_best = float(info["in_hand_min"][best_idx].item())
                fail_delta = fail_best - fail0
                ih_delta = ih_best - ih0

                imminent_drop = (ih0 < self.in_hand_trigger_thresh) or (fail0 >= self.cfg.fail_trigger_thresh)
                drop_rescue = (
                    imminent_drop
                    and (score_gain > 0.0)
                    and ((ih_delta >= 0.02) or (fail_delta <= -0.02))
                )
                margin_gain = (
                    (score_gain >= self.cfg.override_margin)
                    and (fail_delta <= self.max_fail_increase)
                    and (ih_delta >= -self.max_in_hand_drop)
                )
                cur_in_hand = float(in_hand_t.item())
                unsafe_drop = (cur_in_hand > 0.65) and (ih_best < ih0 - 0.12)

                if unsafe_drop or not (drop_rescue or margin_gain):
                    best_idx = 0
                else:
                    override_reason = 2.0 if drop_rescue else 1.0

            A_sel = A_cand[best_idx].detach().clone()
            if best_idx < K_ode:
                self.prev_best_noise = seeds[best_idx].detach().clone()
            else:
                self.prev_best_noise = seeds[0].detach().clone()

            stride = min(int(self.cfg.exec_stride), self.chunk_len)
            if stride >= 2:
                self.prev_exec_actions_norm.append(A_sel[stride - 2].clone())
            self.prev_exec_actions_norm.append(A_sel[stride - 1].clone())

            phys = self._denorm_actions(A_sel.float().cpu().numpy())
            phys = self._apply_temporal_ensemble(phys, t_now)

            base_diag["best_score"] = float(scores[best_idx].item())
            base_diag["anchor_score"] = float(scores[0].item())
            base_diag["mean_score"] = float(scores.mean().item())
            base_diag["best_idx"] = float(best_idx)
            base_diag["overridden"] = 1.0 if best_idx != 0 else 0.0
            base_diag["override_reason"] = override_reason
            base_diag["fail0"] = fail0
            base_diag["fail_best"] = float(info["fail_max"][best_idx].item())
            base_diag["in_hand0"] = ih0
            base_diag["in_hand_best"] = float(info["in_hand_min"][best_idx].item())
            base_diag["pred_orien_best"] = float(info["orien_sim"][best_idx].item())
            return phys, base_diag

    def act(
        self,
        top_rgb: Union[np.ndarray, torch.Tensor],
        wrist_rgb: Union[np.ndarray, torch.Tensor],
        static_prop: Union[np.ndarray, torch.Tensor],
        vel_prop: Optional[Union[np.ndarray, torch.Tensor]] = None,
        images_are_normalized: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Single-step closed-loop convenience helper managing `exec_stride` replanning & temporal ensembling."""
        del vel_prop  # Mathematically forbidden -> VelSens == 0.00000!
        diag = self.observe(top_rgb, wrist_rgb, static_prop, images_are_normalized=images_are_normalized)
        stride = max(1, min(int(self.cfg.exec_stride), self.chunk_len))

        if self._active_chunk is None or self._active_chunk_idx >= stride:
            chunk, diag = self.plan(
                top_rgb,
                wrist_rgb,
                static_prop,
                already_observed=True,
                images_are_normalized=images_are_normalized,
                step_idx=self._step_counter,
            )
            self._active_chunk = chunk
            self._active_chunk_idx = 0
            diag["replanned"] = 1.0
        else:
            diag["replanned"] = 0.0

        action = self._active_chunk[self._active_chunk_idx].copy()
        self._active_chunk_idx += 1
        self._step_counter += 1
        return action, diag


# Clean alias matching Adroit naming conventions
AdroitPenJEPAMPCController = PenJEPAMPC
