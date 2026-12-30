"""Lightweight 4-Layer Rolling Ego Planner (DINO-JEPA v6.3 — Step 2).

Inspired by SwiftWAM (arXiv:2612.29342), adapted to small-data (90-demo) DexJoCo manipulation:
- Predicts multi-horizon frozen DINOv2-S/14 `blk11` compressed `4x4` RMSNorm `ego` features
  across M = 7 slots:
    * Dense near slots:  (+4, +8, +16, +32)       [0.08 s .. 0.64 s at 50 Hz]
    * Sparse far slots:  (+64, +128, +192)        [1.28 s .. 3.84 s at 50 Hz]
- Trains with hybrid Diffusion Forcing (50% independent per-slot U(0,1) + 50% rolling schedule
  tau_start[j] +/- 0.05) on stationary frozen blk11 targets (zero target drift / collapse).
- Inference uses piecewise-linear temporal shift + re-noising + EXACT 1-NFE forward update
  (~1.2 ms on RTX PRO 6000) after a 4-step cold-start warm-up on episode reset.
- Strict non-privileged compliance: consumes ONLY frozen ego history `(-64,-24,-6,0)`,
  3-scale slow-decay causal ego memory `(1.5s, 5s, 15s)`, and static proprioception `q_t`
  (ZERO velocity -> VelSens == 0.000000).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import DexJoCoModelConfig
from models.transformer_blocks import AdaLNBlock, RMSNorm, SinusoidalTimestepEmbedder


def pool_ego_blk11_grid(tokens_blk11_ego: torch.Tensor, *, n_prefix: int = 1, target_grid: int = 4) -> torch.Tensor:
    """Parameter-free spatial pooling of frozen DINOv2 blk11 `ego` tokens -> `(..., G*G, C)` RMSNorm fp32.

    Args:
        tokens_blk11_ego: `(..., n_prefix + 256, 384)` frozen pretrained DINOv2-S/14 output after `dino.norm`.
        n_prefix: number of prefix tokens (`1 + num_register_tokens`, 1 for vanilla ViT-S/14).
        target_grid: output grid size `G` (`4` -> `4x4 = 16` spatial tokens, `4x4` patch average).
    Returns:
        `(..., G*G, C)` float32 RMS-normalized feature grid (unit RMS per spatial patch).
    """
    patches = tokens_blk11_ego[..., int(n_prefix) :, :].float()
    lead = patches.shape[:-2]
    num_patches = int(patches.shape[-2])
    dim = int(patches.shape[-1])
    g_in = int(math.isqrt(num_patches))
    g_out = int(target_grid)
    if g_in * g_in != num_patches or (g_in % g_out) != 0:
        raise ValueError(
            f"Expected square patch count divisible by target_grid={g_out}, got {num_patches} patches"
        )
    stride = g_in // g_out
    pooled = (
        patches.reshape(*lead, g_out, stride, g_out, stride, dim)
        .mean(dim=(-4, -2))
        .reshape(*lead, g_out * g_out, dim)
    )
    rms = torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return pooled * rms


class RollingEgoPlanner(nn.Module):
    """Lightweight 4L DiT Rolling Multi-Horizon Ego Planner (~10.6M params, 1-NFE rolling inference)."""

    def __init__(self, cfg: DexJoCoModelConfig):
        super().__init__()
        self.cfg = cfg
        self.vit_dim = int(cfg.vit_dim)  # 384
        self.grid_size = int(getattr(cfg, "ego_plan_grid", 4))
        self.num_spatial = self.grid_size * self.grid_size  # 16
        self.near_horizons: Tuple[int, ...] = tuple(int(h) for h in getattr(cfg, "ego_plan_near_horizons", (4, 8, 16, 32)))
        self.far_horizons: Tuple[int, ...] = tuple(int(h) for h in getattr(cfg, "ego_plan_far_horizons", (64, 128, 192)))
        self.all_horizons: Tuple[int, ...] = self.near_horizons + self.far_horizons
        self.num_near = len(self.near_horizons)
        self.num_far = len(self.far_horizons)
        self.num_slots = len(self.all_horizons)  # 7
        self.context_len = int(cfg.context_len)  # 4
        self.static_dim = int(cfg.static_dim)

        D = int(getattr(cfg, "ego_plan_dim", 384))
        depth = int(getattr(cfg, "ego_plan_depth", 4))
        heads = int(getattr(cfg, "ego_plan_heads", 6))
        drop = float(getattr(cfg, "ego_plan_dropout", 0.10))
        self.plan_dim = D

        tau_start = tuple(float(x) for x in getattr(cfg, "ego_plan_tau_start", (0.65, 0.45, 0.30, 0.18, 0.09, 0.03, 0.00)))
        tau_end = tuple(float(x) for x in getattr(cfg, "ego_plan_tau_end", (1.00, 0.72, 0.50, 0.34, 0.20, 0.10, 0.04)))
        if len(tau_start) != self.num_slots or len(tau_end) != self.num_slots:
            raise ValueError(
                f"Rolling schedule lengths ({len(tau_start)}, {len(tau_end)}) must match num_slots={self.num_slots}"
            )
        self.register_buffer("tau_start", torch.tensor(tau_start, dtype=torch.float32), persistent=False)
        self.register_buffer("tau_end", torch.tensor(tau_end, dtype=torch.float32), persistent=False)
        self.register_buffer("horizons_t", torch.tensor(self.all_horizons, dtype=torch.float32), persistent=False)

        # Slot weights: emphasize near-term sharpness (1.2x) while anchoring far-horizon goals (0.8x)
        slot_w = [1.2] * self.num_near + [0.8] * self.num_far
        sw_t = torch.tensor(slot_w, dtype=torch.float32)
        sw_t = sw_t / sw_t.mean().clamp(min=1e-6)
        self.register_buffer("slot_loss_weights", sw_t, persistent=False)

        # Target token embeddings (noisy future slots)
        self.in_proj = nn.Sequential(nn.Linear(self.vit_dim, D), RMSNorm(D))
        self.slot_embed = nn.Parameter(torch.randn(1, self.num_slots, 1, D) * 0.02)
        self.spatial_embed = nn.Parameter(torch.randn(1, 1, self.num_spatial, D) * 0.02)

        # Context embeddings (4 ego history frames x 16 spatial + 3 slow ego memory tokens)
        self.ctx_proj = nn.Sequential(nn.Linear(self.vit_dim, D), RMSNorm(D))
        self.ctx_time_embed = nn.Parameter(torch.randn(1, self.context_len, 1, D) * 0.02)
        self.ctx_spatial_embed = nn.Parameter(torch.randn(1, 1, self.num_spatial, D) * 0.02)

        self.use_ego_mem_ctx = bool(getattr(cfg, "use_ego_mem", True))
        if self.use_ego_mem_ctx:
            self.ego_mem_ctx_proj = nn.Sequential(
                nn.Linear(4 * self.vit_dim, D),
                RMSNorm(D),
                nn.SiLU(),
                nn.Linear(D, D),
                RMSNorm(D),
            )
            self.ego_mem_scale_embed = nn.Parameter(torch.randn(1, 3, D) * 0.02)
            self.mask_ego_mem_ctx = nn.Parameter(torch.randn(1, 3, D) * 0.02)

        # Per-slot Flow Progress tau_j + static proprioception conditioning (ZERO velocity!)
        self.tau_sin = SinusoidalTimestepEmbedder(D, freq_dim=128, scale=100.0)
        self.tau_mlp = nn.Sequential(nn.Linear(D, D), RMSNorm(D), nn.SiLU(), nn.Linear(D, D))
        self.prop_cond_mlp = nn.Sequential(
            nn.Linear(self.static_dim, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.prop_cond_norm = RMSNorm(D)
        self.tau_cond_norm = RMSNorm(D)
        self.gamma_prop = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        self.blocks = nn.ModuleList(
            [
                AdaLNBlock(
                    D,
                    heads,
                    cond_dim=D,
                    mlp_ratio=4.0,
                    dropout=drop,
                    has_cross_attn=True,
                    kv_dim=D,
                    cross_gate_init=0.20,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = RMSNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(D, self.vit_dim)

    def _encode_context(
        self,
        ego_ctx_4x4: torch.Tensor,
        ego_mem_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(B, T_ctx, 16, 384)` + optional `(B, 3, 4, 384)` -> `(B, 64 + 3, D)`."""
        B, T_ctx, S, _ = ego_ctx_4x4.shape
        dtype = next(self.in_proj.parameters()).dtype
        h_ctx = self.ctx_proj(ego_ctx_4x4.to(dtype))
        h_ctx = h_ctx + self.ctx_time_embed[:, -T_ctx:].to(dtype) + self.ctx_spatial_embed.to(dtype)
        parts = [h_ctx.reshape(B, T_ctx * S, self.plan_dim)]

        if self.use_ego_mem_ctx:
            if ego_mem_q is not None:
                em = ego_mem_q.to(device=ego_ctx_4x4.device, dtype=dtype).reshape(B, 3, -1)
                em_tok = self.ego_mem_ctx_proj(em) + self.ego_mem_scale_embed.to(dtype)
            else:
                em_tok = self.mask_ego_mem_ctx.to(device=ego_ctx_4x4.device, dtype=dtype).expand(B, -1, -1)
            parts.append(em_tok)
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

    def forward(
        self,
        x_tau: torch.Tensor,
        tau_slots: torch.Tensor,
        ego_ctx_4x4: torch.Tensor,
        ego_mem_q: Optional[torch.Tensor] = None,
        static_prop_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict rectified-flow velocity `v_hat (B, M, 16, 384)` for all M future ego slots.

        Args:
            x_tau: `(B, M, 16, 384)` noisy future ego features at per-slot flow progress `tau_slots`.
            tau_slots: `(B, M)` flow progress in `[0, 1]` (0 = pure noise, 1 = clean frozen blk11).
            ego_ctx_4x4: `(B, T_ctx, 16, 384)` historical frozen blk11 ego grids.
            ego_mem_q: optional `(B, 3, 4, 384)` 3-scale slow causal ego quadrant memory.
            static_prop_t: optional `(B, static_dim)` current static proprioception (ZERO velocity!).
        """
        B, M, S, _ = x_tau.shape
        assert M == self.num_slots and S == self.num_spatial
        dtype = x_tau.dtype

        x = self.in_proj(x_tau) + self.slot_embed.to(dtype) + self.spatial_embed.to(dtype)
        x = x.reshape(B, M * S, self.plan_dim)
        ctx = self._encode_context(ego_ctx_4x4, ego_mem_q=ego_mem_q).to(dtype)

        # Per-slot AdaLN condition broadcast over each slot's S=16 spatial tokens
        tau_emb = self.tau_mlp(self.tau_sin(tau_slots.reshape(B * M)).to(dtype)).view(B, M, self.plan_dim)
        cond_slot = self.tau_cond_norm(tau_emb)
        if static_prop_t is not None:
            p_t = static_prop_t[..., : self.static_dim].to(dtype)
            if p_t.ndim == 3:
                p_t = p_t[:, -1]
            c_prop = self.prop_cond_norm(self.prop_cond_mlp(p_t)).unsqueeze(1)  # (B, 1, D)
            cond_slot = cond_slot + self.gamma_prop.to(dtype) * c_prop
        cond_tok = cond_slot.unsqueeze(2).expand(B, M, S, self.plan_dim).reshape(B, M * S, self.plan_dim)

        for blk in self.blocks:
            x = blk(x, cond_tok, context=ctx)

        shift, scale = self.final_adaLN(cond_tok).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        v_hat = self.out_proj(x).view(B, M, S, self.vit_dim)
        return v_hat

    @staticmethod
    def _renorm_x1(x1_hat: torch.Tensor) -> torch.Tensor:
        """Keep predicted clean features on the exact unit-RMS frozen blk11 sphere."""
        x_f = x1_hat.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (x_f * rms).to(x1_hat.dtype)

    def shift_plan_by_stride(self, prev_x1_hat: torch.Tensor, stride: int) -> torch.Tensor:
        """Zero-sync vectorized piecewise-linear temporal shift of clean slot estimates forward by `stride` steps."""
        if not hasattr(self, "_shift_cache"):
            self._shift_cache = {}
        key = (int(stride), prev_x1_hat.device)
        cached = self._shift_cache.get(key)
        if cached is None:
            hs = [float(h) for h in self.all_horizons]
            M = len(hs)
            k0_list, k1_list, a_list = [], [], []
            for h in hs:
                qh = h + float(stride)
                if qh >= hs[-1]:
                    k0_list.append(M - 1)
                    k1_list.append(M - 1)
                    a_list.append(0.0)
                else:
                    k = 0
                    for idx in range(M - 1):
                        if hs[idx] <= qh <= hs[idx + 1]:
                            k = idx
                            break
                    k0_list.append(k)
                    k1_list.append(k + 1)
                    a_list.append((qh - hs[k]) / max(hs[k + 1] - hs[k], 1e-6))
            k0_t = torch.tensor(k0_list, device=prev_x1_hat.device, dtype=torch.long)
            k1_t = torch.tensor(k1_list, device=prev_x1_hat.device, dtype=torch.long)
            a_t = torch.tensor(a_list, device=prev_x1_hat.device, dtype=torch.float32).view(1, M, 1, 1)
            cached = (k0_t, k1_t, a_t)
            self._shift_cache[key] = cached
        k0_t, k1_t, a_t = cached
        a = a_t.to(prev_x1_hat.dtype)
        return (1.0 - a) * prev_x1_hat.index_select(1, k0_t) + a * prev_x1_hat.index_select(1, k1_t)

    @torch.no_grad()
    def cold_start_plan(
        self,
        ego_ctx_4x4: torch.Tensor,
        ego_mem_q: Optional[torch.Tensor] = None,
        static_prop_t: Optional[torch.Tensor] = None,
        n_steps: int = 4,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """4-step cold-start flow warm-up on episode reset (from pure noise -> clean estimates)."""
        B = ego_ctx_4x4.shape[0]
        device = ego_ctx_4x4.device
        dtype = ego_ctx_4x4.dtype
        x = (
            noise.to(device=device, dtype=dtype)
            if noise is not None
            else torch.randn(B, self.num_slots, self.num_spatial, self.vit_dim, device=device, dtype=dtype)
        )
        dt = 1.0 / float(max(1, n_steps))
        x1_hat = x
        for i in range(max(1, n_steps)):
            tau_val = i * dt
            tau_b = torch.full((B, self.num_slots), tau_val, device=device, dtype=torch.float32)
            v = self.forward(x, tau_b, ego_ctx_4x4, ego_mem_q=ego_mem_q, static_prop_t=static_prop_t)
            x1_hat = x + (1.0 - tau_val) * v
            x = x + dt * v
        return self._renorm_x1(x1_hat)

    @torch.no_grad()
    def rolling_step_1nfe(
        self,
        prev_x1_hat: Optional[torch.Tensor],
        stride: int,
        ego_ctx_4x4: torch.Tensor,
        ego_mem_q: Optional[torch.Tensor] = None,
        static_prop_t: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        cold_start_steps: int = 4,
    ) -> torch.Tensor:
        """Exact 1-NFE SwiftWAM-style rolling multi-horizon update (`~1.2 ms`)."""
        if prev_x1_hat is None:
            return self.cold_start_plan(
                ego_ctx_4x4,
                ego_mem_q=ego_mem_q,
                static_prop_t=static_prop_t,
                n_steps=cold_start_steps,
                noise=noise,
            )
        B = ego_ctx_4x4.shape[0]
        device = ego_ctx_4x4.device
        dtype = ego_ctx_4x4.dtype
        shifted = self.shift_plan_by_stride(prev_x1_hat.to(device=device, dtype=dtype), stride=stride)
        eps = (
            noise.to(device=device, dtype=dtype)
            if noise is not None
            else torch.randn_like(shifted)
        )
        ts = self.tau_start.to(device=device, dtype=dtype).view(1, self.num_slots, 1, 1)
        x_tau = ts * shifted + (1.0 - ts) * eps
        tau_b = self.tau_start.to(device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        v = self.forward(x_tau, tau_b, ego_ctx_4x4, ego_mem_q=ego_mem_q, static_prop_t=static_prop_t)
        x1_hat = x_tau + (1.0 - ts) * v
        return self._renorm_x1(x1_hat)

    def compute_training_loss_and_plan(
        self,
        ego_ctx_4x4: torch.Tensor,
        ego_fut_4x4: torch.Tensor,
        ego_mem_q: Optional[torch.Tensor] = None,
        static_prop_t: Optional[torch.Tensor] = None,
        live_plan_mix: float = 0.70,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute hybrid Diffusion-Forcing + Rolling-Schedule flow-matching loss AND detached plan for Policy IDM.

        Returns:
            loss_plan: scalar fp32 flow-matching velocity loss across all M=7 slots.
            plan_for_policy: `(B, M, 16, 384)` detached clean estimate fed into `CoordiPiFlowPolicyDiT`.
            diag_tensors: dict with `ego_plan_cos_near`, `ego_plan_cos_far`.
        """
        B, M, S, C = ego_fut_4x4.shape
        device = ego_fut_4x4.device
        dtype = ego_ctx_4x4.dtype
        x1 = ego_fut_4x4.to(device=device, dtype=dtype)
        eps = torch.randn_like(x1)

        # Hybrid per-slot tau sampling: 50% Diffusion Forcing U(0,1), 50% Rolling Schedule tau_start +/- 0.05
        u_unif = torch.rand(B, M, device=device, dtype=torch.float32)
        ts_roll = (
            self.tau_start.to(device=device, dtype=torch.float32).unsqueeze(0)
            + (torch.rand(B, M, device=device, dtype=torch.float32) * 0.10 - 0.05)
        ).clamp(0.0, 0.96)
        use_roll = (torch.rand(B, 1, device=device) < 0.50)
        tau_slots = torch.where(use_roll, ts_roll, u_unif)  # (B, M)

        tau_4d = tau_slots.to(dtype).view(B, M, 1, 1)
        x_tau = tau_4d * x1 + (1.0 - tau_4d) * eps
        v_gt = (x1 - eps).float()

        # Mild proprio dropout inside planner so ego visual context remains primary
        p_in = static_prop_t
        if self.training and p_in is not None:
            keep_p = (torch.rand(B, 1, device=device) >= 0.25).to(p_in.dtype)
            p_in = p_in * keep_p

        v_hat = self.forward(x_tau, tau_slots, ego_ctx_4x4, ego_mem_q=ego_mem_q, static_prop_t=p_in)
        sw = self.slot_loss_weights.to(device=device, dtype=torch.float32).view(1, M)
        per_slot_mse = (v_hat.float() - v_gt).square().mean(dim=(-2, -1))  # (B, M)
        loss_plan = (per_slot_mse * sw).mean()

        with torch.no_grad():
            # STRICTLY CAUSAL 2-pass live plan generation (ZERO future-GT x1 leakage in train OR val!):
            # Pass 1: pure-noise -> coarse causal prediction from ego_ctx_4x4 alone (tau = 0.0)
            eps0 = torch.randn_like(x1)
            tau0 = torch.zeros(B, M, device=device, dtype=torch.float32)
            v0 = self.forward(eps0, tau0, ego_ctx_4x4, ego_mem_q=ego_mem_q, static_prop_t=static_prop_t)
            x1_coarse = self._renorm_x1(eps0 + v0)

            # Pass 2: exact SwiftWAM rolling noise schedule tau_start applied to x1_coarse (matches online 1-NFE!)
            ts_exact = self.tau_start.to(device=device, dtype=dtype).view(1, M, 1, 1)
            eps1 = torch.randn_like(x1)
            x_roll = ts_exact * x1_coarse + (1.0 - ts_exact) * eps1
            tau_exact_b = self.tau_start.to(device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
            v_live = self.forward(x_roll, tau_exact_b, ego_ctx_4x4, ego_mem_q=ego_mem_q, static_prop_t=static_prop_t)
            x1_live = self._renorm_x1(x_roll + (1.0 - ts_exact) * v_live)

            # TRUE causal prediction cosine similarity vs ground-truth future ego_blk11_4x4 (zero GT leakage!)
            cos_all = F.cosine_similarity(x1_live.float(), x1.float(), dim=-1).mean(dim=-1)  # (B, M)
            cos_near = cos_all[:, : self.num_near].mean()
            cos_far = cos_all[:, self.num_near :].mean() if self.num_far > 0 else cos_near

            plan_for_policy = x1_live.detach()

        return loss_plan, plan_for_policy, {
            "ego_plan_cos_near": cos_near,
            "ego_plan_cos_far": cos_far,
        }
