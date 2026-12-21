"""Adroit-Pen DINO-JEPA v5 (~45M Pure-Transformer World-Action Model for 24-DoF Shadow Hand Pen Spinning).

Frozen Contract Invariants:
1. ZERO BatchNorm anywhere (strict LayerNorm + QK-Norm throughout).
2. 100% non-privileged inference inputs:
   - `top_rgb`:   (B, 3, 192, 192) ImageNet-normalized float32
   - `wrist_rgb`: (B, 3, 192, 192) ImageNet-normalized float32 (side close-up view)
   - `static_prop`: (B, 24) static 24-DoF Shadow Hand `qpos[0:24]` ONLY!
   - `vel_prop`: (B, 24) NEVER enters `encode_visual`, `SpatialGridProjector`, `MultiHorizonJEPAPredictor`,
     `FlowMatchingPolicyDiT`, `V_vis`, `Fail_vis`, or `PenJEPAMPC` -> `VelSens == 0.00000` by strict construction!
3. Lossless 2x2 Swin Spatial Bottleneck + Spatial-Softmax Keypoints:
   - `14x14 -> 7x7 = 49` spatial tokens/view + `2` Spatial-Softmax KP tokens (`num_kp=16`) per view
     -> `102` pure visual tokens `Z_vis` (slots `0..101`) processed by 2L Cross-View Spatial Mixer.
   - Strictly isolated `static_prop` (24D) token at slot `102` (computed independently from `Z_vis`
     for exact bit-for-bit `0.00e+00` proprio leakage into slots `0..101`!).
   - Total latent tokens `Z`: `(B, 103, 256)` (`0..101` pure visual `Z_vis`, `102` `static_prop`).
4. Pen-Specific Pure-Visual Auxiliary Heads (attached strictly to `Z_vis` ONLY — zero proprio!):
   - `pred_pen_pos_rel`:    (B, 3) palm-relative pen 3D position (scaled by `1/0.15`)
   - `pred_pen_orien`:      (B, 3) L2-normalized unit vector of pen 3D axis
   - `pred_target_orien`:   (B, 3) L2-normalized unit vector of green target pen 3D axis
   - `pred_orien_sim`:      (B, 1) alignment scalar in `[-1, 1]` (+ `geo_orien_sim = dot(pen, target)`)
   - `pred_in_hand_logit`:  (B, 1) binary logit for pen in-hand (`pen_z >= 0.075`)
5. Anti-Reward-Hacking Decoupled Dual Critic:
   - `V_vis` & `Fail_vis` strictly from `Z_vis` ONLY (zero proprio!).
   - `V_full` from `(Z_vis, static_prop)` for diagnostic comparison only.
6. Multi-Horizon JEPA Latent World Model (`6L` AdaLN-Zero Predictor):
   - Conditioned on causally-masked `action_chunk (B, 12, 24)` and horizon `k in {1, 2, 4, 8}`,
     predicts future pure-visual latent `Z_vis_{t+k}` `(B, 102, 256)` — supports single-pass batched
     multi-horizon rollout for both training and fast `K=20` MPC!
7. Anti-Copycat Flow-Matching Action-Chunking DiT (`6L` Cross-Attn AdaLN-Zero):
   - Predicts `chunk_len=12 x 24-D` actions in `[-1, 1]`.
   - Cross-attends strictly to `T_ctx * 102` pure visual tokens + ONLY current-frame `static_prop`
     (blocks `[t-2, t-1]` proprio history & never sees `vel_prop`), with training noise (`std=0.25`)
     and full proprio drop (`p=0.20`), plus fast KV-cached 8-step midpoint/Euler ODE sampling.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, ModelConfig
except ImportError:
    try:
        from ..configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, ModelConfig
    except ImportError:
        DINOV2_HUB_CACHE = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
        DEPLOY_VENDOR_DINO = (
            Path(__file__).resolve().parents[2] / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local"
        )

        @dataclass
        class ModelConfig:  # type: ignore[no-redef]
            img_size: int = 192
            dino_img_size: int = 196
            vit_dim: int = 384
            freeze_dino_blocks: int = 8
            spatial_grid: int = 7
            num_kp: int = 16
            kp_tokens_per_view: int = 2
            latent_dim: int = 256
            spatial_mixer_depth: int = 2
            spatial_heads: int = 4
            static_dim: int = 24
            vel_dim: int = 24
            proprio_dim: int = 48
            policy_prop_noise_std: float = 0.25
            policy_prop_drop_prob: float = 0.20
            pred_depth: int = 6
            pred_heads: int = 4
            pred_dropout: float = 0.08
            action_dim: int = 24
            chunk_len: int = 12
            exec_stride: int = 4
            context_len: int = 3
            policy_depth: int = 6
            policy_heads: int = 4
            policy_dropout: float = 0.03
            proj_hidden: int = 1024
            ode_steps: int = 8
            jepa_horizons: Tuple[int, ...] = (1, 2, 4, 8)
            inputs_imagenet_normalized: bool = True

from .transformer_blocks import (
    AdaLNZeroBlock,
    CrossAdaLNZeroDiTBlock,
    MultiHeadAttention,
    SinusoidalTimestepEmbedder,
    ViTBlock,
    build_1d_rope,
)


def _resolve_token_counts(cfg: ModelConfig) -> tuple[int, int, int, int]:
    """Resolve frozen-contract token counts regardless of legacy config property formulas.

    Returns:
        (n_per_view_grid=49, kp_per_view=2, n_vis=102, n_total=103)
    """
    grid = int(getattr(cfg, "spatial_grid", 7))
    n_per_view = grid * grid  # 49
    kp_per_view = int(getattr(cfg, "kp_tokens_per_view", 2))  # 2 KP tokens per view
    n_vis = 2 * n_per_view + 2 * kp_per_view  # 49*2 + 2*2 = 102 pure visual tokens (slots 0..101)
    n_total = n_vis + 1  # +1 isolated static_prop token (slot 102) -> 103 total
    return n_per_view, kp_per_view, n_vis, n_total


def _find_local_dino_weights() -> Optional[Path]:
    project_root = Path(__file__).resolve().parents[1]
    candidates = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth",
        DEPLOY_VENDOR_DINO / "dinov2_vits14_pretrain.pth",
        DINOV2_HUB_CACHE / "dinov2_vits14_pretrain.pth",
        project_root.parent / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local" / "dinov2_vits14_pretrain.pth",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_dinov2_vits14(pretrained: bool = True) -> nn.Module:
    """Load DINOv2-S/14 strictly offline from local torch.hub cache or vendored dinov2_local."""
    dino: Optional[nn.Module] = None

    if DINOV2_HUB_CACHE.exists():
        dino = torch.hub.load(
            str(DINOV2_HUB_CACHE),
            "dinov2_vits14",
            source="local",
            pretrained=False,
            verbose=False,
        )
    elif DEPLOY_VENDOR_DINO.exists():
        v_str = str(DEPLOY_VENDOR_DINO)
        if v_str not in sys.path:
            sys.path.insert(0, v_str)
        from dinov2.hub.backbones import dinov2_vits14

        dino = dinov2_vits14(pretrained=False)
    else:
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained, verbose=False)

    if pretrained:
        ckpt_path = _find_local_dino_weights()
        if ckpt_path is not None:
            try:
                state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(str(ckpt_path), map_location="cpu")
            dino.load_state_dict(state, strict=True)
        elif DINOV2_HUB_CACHE.exists():
            dino = torch.hub.load(
                str(DINOV2_HUB_CACHE),
                "dinov2_vits14",
                source="local",
                pretrained=True,
                verbose=False,
            )
        else:
            raise FileNotFoundError(
                "Local DINOv2-S/14 weights (dinov2_vits14_pretrain.pth) not found in hub cache or vendor dir."
            )
    return dino


class DINOv2DualViewEncoder(nn.Module):
    """Shared DINOv2-S/14 Pure-Transformer encoder for Top + Side/Wrist Close-Up RGB.

    Frozen contract:
    - Accepts `(N, 3, 192, 192)` ImageNet-normalized float32 tensors by default
      (`inputs_imagenet_normalized=True`). If `uint8` tensors or `apply_imagenet_norm=True`
      are provided, automatically scales and applies ImageNet normalization cleanly.
    - Blocks `0..7` (plus patch/pos/cls/mask embeddings) frozen; blocks `8..11` + `norm` finetuned.
    """

    def __init__(self, cfg: ModelConfig, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        self.inputs_imagenet_normalized = bool(getattr(cfg, "inputs_imagenet_normalized", True))
        self.dino = _load_dinov2_vits14(pretrained=pretrained)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._configure_freezing(cfg.freeze_dino_blocks)

    def _configure_freezing(self, freeze_blocks: int) -> None:
        for p in self.dino.parameters():
            p.requires_grad_(False)
        n_total = len(self.dino.blocks)
        for i in range(max(0, freeze_blocks), n_total):
            for p in self.dino.blocks[i].parameters():
                p.requires_grad_(True)
        for p in self.dino.norm.parameters():
            p.requires_grad_(True)

    def forward(
        self,
        top_imgs: torch.Tensor,
        wrist_imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch both views through shared DINOv2-S/14 -> (top_grid, wrist_grid), each (N, 14, 14, 384)."""
        N = top_imgs.shape[0]
        both = torch.cat([top_imgs, wrist_imgs], dim=0)

        need_norm = (not self.inputs_imagenet_normalized) if apply_imagenet_norm is None else bool(apply_imagenet_norm)
        if both.dtype == torch.uint8:
            both = both.float() / 255.0
            need_norm = True

        sz = self.cfg.dino_img_size
        if both.shape[-2] != sz or both.shape[-1] != sz:
            both = F.interpolate(both, size=(sz, sz), mode="bilinear", align_corners=False)

        if need_norm:
            x = (both - self.img_mean.to(dtype=both.dtype)) / self.img_std.to(dtype=both.dtype)
        else:
            x = both

        feats = self.dino.forward_features(x)["x_norm_patchtokens"]  # (2N, 196, 384)
        g = sz // 14
        feats = feats.view(2 * N, g, g, self.cfg.vit_dim)
        return feats[:N], feats[N:]


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax over full 14x14 DINOv2 patch grid -> 1 keypoint token."""

    def __init__(self, in_dim: int, num_kp: int, out_dim: int, grid_hw: int = 14):
        super().__init__()
        self.num_kp = num_kp
        self.logits = nn.Linear(in_dim, num_kp)
        self.log_temp = nn.Parameter(torch.zeros(1))
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_hw),
            torch.linspace(-1.0, 1.0, grid_hw),
            indexing="ij",
        )
        self.register_buffer("grid_x", xs.reshape(1, 1, -1))
        self.register_buffer("grid_y", ys.reshape(1, 1, -1))
        self.out_proj = nn.Sequential(
            nn.Linear(2 * num_kp + in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, grid_feats: torch.Tensor) -> torch.Tensor:
        # grid_feats: (N, H, W, C) -> (N, out_dim)
        N, H, W, C = grid_feats.shape
        flat = grid_feats.reshape(N, H * W, C)
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        attn_logits = self.logits(flat).transpose(1, 2) / temp  # (N, K, HW)
        probs = F.softmax(attn_logits.float(), dim=-1).to(flat.dtype)  # (N, K, HW)
        ex = (probs * self.grid_x.to(flat.dtype)).sum(dim=-1)  # (N, K)
        ey = (probs * self.grid_y.to(flat.dtype)).sum(dim=-1)  # (N, K)
        coords = torch.cat([ex, ey], dim=-1)  # (N, 2K)
        pooled_feat = (probs.mean(dim=1, keepdim=True) @ flat).squeeze(1)  # (N, C)
        return self.out_proj(torch.cat([coords, pooled_feat], dim=-1))


class SpatialGridProjector(nn.Module):
    """Full-Rank 2D-Topography-Preserving Visual-Proprioceptive Bottleneck (ZERO BatchNorm!).

    Token Layout (`103` total latent tokens):
    - Slots `0..48`   (49): Top-view lossless 2x2 Swin spatial tokens (`14x14 -> 7x7`) + `(u, v)` coords
    - Slots `49..97`  (49): Side/Wrist-view lossless 2x2 Swin spatial tokens (`14x14 -> 7x7`) + `(u, v)` coords
    - Slots `98..99`  (2):  Top-view Spatial-Softmax KP tokens (`num_kp=16` each: e.g. pen & target/hand)
    - Slots `100..101`(2):  Side/Wrist-view Spatial-Softmax KP tokens (`num_kp=16` each)
      => `Z_vis` = slots `0..101` (102 pure visual tokens), fused by a 2L Cross-View Spatial Mixer.
    - Slot  `102`     (1):  Strictly isolated `static_prop` (24D `qpos[0:24]` ONLY).
      Computed independently through the shared per-token residual LayerNorm MLP so `Z_vis` has
      exact bit-for-bit `0.00e+00` sensitivity to `static_prop` AND `vel_prop` never enters!
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.grid = cfg.spatial_grid
        self.n_per_view, self.kp_per_view, self.n_vis, self.n_total = _resolve_token_counts(cfg)
        self.static_dim = cfg.static_dim  # 24

        g14 = cfg.dino_img_size // 14
        self.use_swin_merge = g14 == (2 * self.grid)
        in_dim = (4 * cfg.vit_dim) if self.use_swin_merge else cfg.vit_dim

        self.vis_in = nn.Linear(in_dim + 2, D)
        nn.init.orthogonal_(self.vis_in.weight)
        nn.init.zeros_(self.vis_in.bias)
        self.vis_in_norm = nn.LayerNorm(D)

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.grid),
            torch.linspace(-1.0, 1.0, self.grid),
            indexing="ij",
        )
        self.register_buffer("cell_xy", torch.stack([xs, ys], dim=-1).reshape(1, self.grid * self.grid, 2))

        # 2 explicit 14x14 Differentiable Spatial-Softmax Keypoint Tokens per view (num_kp=16 each)
        self.top_kps = nn.ModuleList(
            [SpatialSoftmax2D(cfg.vit_dim, cfg.num_kp, D, grid_hw=g14) for _ in range(self.kp_per_view)]
        )
        self.wrist_kps = nn.ModuleList(
            [SpatialSoftmax2D(cfg.vit_dim, cfg.num_kp, D, grid_hw=g14) for _ in range(self.kp_per_view)]
        )

        self.vis_pos_embed = nn.Parameter(torch.randn(1, self.n_vis, D) * 0.02)
        self.vis_mixer = nn.ModuleList(
            [ViTBlock(D, cfg.spatial_heads, mlp_ratio=4.0, dropout=0.0) for _ in range(cfg.spatial_mixer_depth)]
        )
        self.vis_out_norm = nn.LayerNorm(D)

        # Strictly isolated Static-Pose encoder (24D Shadow Hand qpos ONLY; ZERO velocity!)
        self.pos_enc = nn.Sequential(
            nn.Linear(self.static_dim, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )

        self.slot_embed = nn.Parameter(torch.randn(1, self.n_total, D) * 0.02)

        # Per-token Residual LayerNorm MLP projector (preserves full rank & bit-exact zero cross-slot leakage!)
        self.proj_norm = nn.LayerNorm(D)
        self.proj_mlp = nn.Sequential(
            nn.Linear(D, cfg.proj_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(cfg.proj_hidden, D),
        )
        nn.init.zeros_(self.proj_mlp[-1].weight)
        nn.init.zeros_(self.proj_mlp[-1].bias)
        self.final_norm = nn.LayerNorm(D)

    def _pool_view(self, grid_feats: torch.Tensor) -> torch.Tensor:
        N = grid_feats.shape[0]
        if self.use_swin_merge:
            x00 = grid_feats[:, 0::2, 0::2, :]
            x01 = grid_feats[:, 0::2, 1::2, :]
            x10 = grid_feats[:, 1::2, 0::2, :]
            x11 = grid_feats[:, 1::2, 1::2, :]
            merged = torch.cat([x00, x01, x10, x11], dim=-1).reshape(N, self.grid * self.grid, -1)
        else:
            x = grid_feats.permute(0, 3, 1, 2)
            merged = F.adaptive_avg_pool2d(x, (self.grid, self.grid)).flatten(2).transpose(1, 2)
        xy = self.cell_xy.to(merged.dtype).expand(N, -1, -1)
        return torch.cat([merged, xy], dim=-1)

    def _project_tokens(self, H_tokens: torch.Tensor, slot_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H_s = H_tokens + slot_emb
        Z_s = self.final_norm(H_s + self.proj_mlp(self.proj_norm(H_s)))
        return H_s, Z_s

    def forward_visual(
        self,
        top_grid: torch.Tensor,
        wrist_grid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-visual encoding -> (H_vis, Z_vis), each (N, 102, D). Zero proprioceptive inputs."""
        top_tok = self._pool_view(top_grid)
        wrist_tok = self._pool_view(wrist_grid)
        vis_grid_base = self.vis_in_norm(self.vis_in(torch.cat([top_tok, wrist_tok], dim=1)))  # (N, 98, D)

        kp_top = torch.stack([kp(top_grid) for kp in self.top_kps], dim=1)       # (N, 2, D)
        kp_wrist = torch.stack([kp(wrist_grid) for kp in self.wrist_kps], dim=1) # (N, 2, D)
        vis_base = torch.cat([vis_grid_base, kp_top, kp_wrist], dim=1)           # (N, 102, D)

        vis = vis_base + self.vis_pos_embed
        for blk in self.vis_mixer:
            vis = blk(vis)
        # Residual anchor to raw orthogonal-projected DINOv2 + Spatial-Softmax KP features
        H_vis_raw = self.vis_out_norm(vis + 0.5 * vis_base)
        return self._project_tokens(H_vis_raw, self.slot_embed[:, : self.n_vis])

    def forward_static_prop(self, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode strictly static 24-DoF Shadow Hand qpos[0:24] -> (H_prop, Z_prop), each (N, 1, D)."""
        prop_24 = static_prop[..., : self.static_dim]
        H_prop_raw = self.pos_enc(prop_24).unsqueeze(1)  # (N, 1, D)
        return self._project_tokens(H_prop_raw, self.slot_embed[:, self.n_vis : self.n_total])

    def forward(
        self,
        top_grid: torch.Tensor,
        wrist_grid: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (H, Z) of shape (N, 103, D) with exact 0.00e+00 proprio leakage into slots 0..101."""
        H_vis, Z_vis = self.forward_visual(top_grid, wrist_grid)
        H_prop, Z_prop = self.forward_static_prop(static_prop)
        H = torch.cat([H_vis, H_prop], dim=1)  # (N, 103, D)
        Z = torch.cat([Z_vis, Z_prop], dim=1)  # (N, 103, D)
        return H, Z


class MultiHorizonJEPAPredictor(nn.Module):
    """6L AdaLN-Zero Block-Causal Multi-Horizon JEPA Latent World Model.

    - Input: context latents `Z_ctx` `(B, T_ctx, 103, D)` (visual history + static_prop; ZERO vel_prop!),
      action chunk `action_chunk` `(B, 12, 24)`, and requested horizon `k in {1, 2, 4, 8}` (any `1 <= k <= chunk_len`).
    - Causal Action Prefix Masking: predicting `Z_vis_{t+k}` ONLY sees actions `a[:, 0:k, :]` (actions `k..11`
      are strictly zero-masked, with explicit binary step-active mask fed into the action encoder).
    - Output: predicted future pure-visual latent `Z_vis_{t+k}` of shape `(B, 102, D)`.
    - Supports `predict_multi_horizon(Z_ctx, action_chunk, horizons=(2, 4, 8))` executing ALL `(B * H)`
      predictions in ONE batched GPU forward pass!
    """

    def __init__(self, cfg: ModelConfig, max_horizon: int = 16):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        _, _, self.n_vis, self.num_tokens = _resolve_token_counts(cfg)  # n_vis=102, num_tokens=103
        self.chunk_len = cfg.chunk_len  # 12
        self.action_dim = cfg.action_dim  # 24
        self.max_horizon = max(max_horizon, cfg.chunk_len)

        self.slot_embed = nn.Parameter(torch.randn(1, 1, self.num_tokens, D) * 0.02)
        self.horizon_embed = nn.Embedding(self.max_horizon + 1, D)
        nn.init.normal_(self.horizon_embed.weight, std=0.02)
        self.horizon_sin = SinusoidalTimestepEmbedder(D, scale=10.0)

        # Action-chunk encoder receives masked actions (12 x 24) + explicit causal activity mask (12 x 1)
        act_in_dim = self.chunk_len * (self.action_dim + 1)
        self.action_chunk_enc = nn.Sequential(
            nn.Linear(act_in_dim, D * 2),
            nn.SiLU(),
            nn.Linear(D * 2, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.ctx_pad_cond = nn.Parameter(torch.zeros(D))

        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(D, cfg.pred_heads, cond_dim=D, mlp_ratio=4.0, dropout=cfg.pred_dropout)
                for _ in range(cfg.pred_depth)
            ]
        )
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(D, D)

        self.register_buffer(
            "step_indices", torch.arange(self.chunk_len, dtype=torch.long).unsqueeze(0), persistent=False
        )
        self._mask_rope_cache: Dict[
            tuple[int, int, torch.device], tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self._horizon_vec_cache: Dict[tuple[Tuple[int, ...], torch.device], torch.Tensor] = {}

    def _block_causal_mask_and_rope(
        self, T: int, N_tok: int, device: torch.device
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        key = (T, N_tok, device)
        cached = self._mask_rope_cache.get(key)
        if cached is not None:
            return cached
        t_idx = torch.arange(T, device=device).repeat_interleave(N_tok)
        mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
        rope = build_1d_rope(t_idx, self.cfg.latent_dim // self.cfg.pred_heads)
        self._mask_rope_cache[key] = (mask, rope)
        return mask, rope

    def _get_horizon_vec(self, horizons: Sequence[int], device: torch.device) -> torch.Tensor:
        key = (tuple(int(h) for h in horizons), device)
        cached = self._horizon_vec_cache.get(key)
        if cached is None:
            cached = torch.tensor(list(key[0]), device=device, dtype=torch.long)
            self._horizon_vec_cache[key] = cached
        return cached

    def _encode_action_horizon(
        self, action_chunk: torch.Tensor, horizon: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        """Causally mask `action_chunk (B, 12, 24)` to `[0:k]` and fuse with horizon embedding."""
        B, L_a, D_a = action_chunk.shape
        device = action_chunk.device
        if isinstance(horizon, int):
            h_idx = torch.full((B,), horizon, device=device, dtype=torch.long)
        else:
            h_idx = horizon.to(device=device, dtype=torch.long).reshape(-1)
            if h_idx.numel() == 1 and B > 1:
                h_idx = h_idx.expand(B)
        h_clamped = h_idx.clamp(0, self.max_horizon)

        # Pad or slice action chunk to self.chunk_len if needed
        if L_a < self.chunk_len:
            pad = action_chunk.new_zeros(B, self.chunk_len - L_a, D_a)
            a_chunk = torch.cat([action_chunk, pad], dim=1)
        elif L_a > self.chunk_len:
            a_chunk = action_chunk[:, : self.chunk_len]
        else:
            a_chunk = action_chunk

        # Causal mask: step j < horizon is active (1.0), future steps j >= horizon are masked (0.0)
        act_mask = (self.step_indices.to(device) < h_clamped.unsqueeze(1)).to(a_chunk.dtype).unsqueeze(-1)
        a_masked = a_chunk * act_mask
        a_feat = torch.cat([a_masked, act_mask], dim=-1).reshape(B, -1)

        h_emb = self.horizon_embed(h_clamped) + self.horizon_sin(h_clamped.float() / float(self.max_horizon))
        return self.action_chunk_enc(a_feat) + h_emb.to(a_feat.dtype)

    def forward(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizon: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """Predict future visual latent `Z_vis_{t+k}` of shape `(B, 102, D)`.

        Args:
            Z_ctx: `(B, T_ctx, 103, D)` (or `(B, 103, D)` single-frame context)
            action_chunk: `(B, 12, 24)` action chunk starting at step `t`
            horizon: integer `k` or `(B,)` LongTensor of horizons `k in {1, 2, 4, 8}`
        """
        if Z_ctx.ndim == 3:
            Z_ctx = Z_ctx.unsqueeze(1)
        B, T_ctx, N_tok, D = Z_ctx.shape
        x = (Z_ctx + self.slot_embed[:, :, :N_tok, :]).reshape(B, T_ctx * N_tok, D)

        pred_cond = self._encode_action_horizon(action_chunk, horizon)  # (B, D)
        if T_ctx > 1:
            hist_cond = self.ctx_pad_cond.to(pred_cond.dtype).view(1, 1, D).expand(B, T_ctx - 1, D)
            cond_t = torch.cat([hist_cond, pred_cond.unsqueeze(1)], dim=1)
        else:
            cond_t = pred_cond.unsqueeze(1)
        cond = cond_t.unsqueeze(2).expand(B, T_ctx, N_tok, D).reshape(B, T_ctx * N_tok, D)

        mask, rope = self._block_causal_mask_and_rope(T_ctx, N_tok, x.device)
        for blk in self.blocks:
            x = blk(x, cond, attn_mask=mask, rope=rope)

        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        last_vis = x.reshape(B, T_ctx, N_tok, D)[:, -1, : self.n_vis]
        return Z_ctx[:, -1, : self.n_vis] + self.out_proj(last_vis)

    def predict_multi_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizons: Sequence[int] = (1, 2, 4, 8),
    ) -> torch.Tensor:
        """Predict `Z_vis_{t+k}` for ALL requested horizons in ONE batched GPU forward pass!

        Uses exact block-causal prefix-KV caching for history frames `[t-2, t-1]` (which depend only
        on `ctx_pad_cond` and are identical across all horizons & shared-context MPC candidates),
        then runs unmasked FlashAttention SDPA on the final frame `t` — 100% mathematically equivalent
        to full block-causal `forward()` while cutting FLOPs ~3x and eliminating attention masks!

        Supports both:
        - Shared context `Z_ctx (1, T_ctx, 103, D)` with `action_chunk (K, 12, 24)` (MPC)
        - Per-sample context `Z_ctx (B, T_ctx, 103, D)` with `action_chunk (B, 12, 24)` (Training)

        Returns:
            `Z_vis_hats` of shape `(K, len(horizons), 102, D)`.
        """
        if Z_ctx.ndim == 3:
            Z_ctx = Z_ctx.unsqueeze(1)
        B_ctx, T_ctx, N_tok, D = Z_ctx.shape
        K = action_chunk.shape[0]
        H = len(horizons)
        B_eff = K * H

        h_vec = self._get_horizon_vec(horizons, action_chunk.device)
        h_rep = h_vec.unsqueeze(0).expand(K, H).reshape(B_eff)
        A_rep = action_chunk.unsqueeze(1).expand(K, H, -1, -1).reshape(B_eff, *action_chunk.shape[1:])

        if T_ctx == 1:
            if B_ctx == 1 and K > 1:
                Z_rep = Z_ctx.expand(B_eff, -1, -1, -1)
            else:
                Z_rep = Z_ctx.unsqueeze(1).expand(K, H, -1, -1, -1).reshape(B_eff, 1, N_tok, D)
            return self.forward(Z_rep, A_rep, h_rep).reshape(K, H, self.n_vis, D)

        # Exact prefix-KV path: frames [0 .. T_ctx-2] run ONCE at batch size B_ctx (1 in MPC, B in train)
        slot_emb = self.slot_embed[:, :, :N_tok, :]
        x_hist = (Z_ctx[:, :-1] + slot_emb).reshape(B_ctx, (T_ctx - 1) * N_tok, D)
        cond_hist = self.ctx_pad_cond.to(x_hist.dtype).view(1, 1, D).expand(B_ctx, 1, D)

        # Full-sequence RoPE split into history slice [0 : (T_ctx-1)*N_tok] and current slice [(T_ctx-1)*N_tok :]
        _, full_rope = self._block_causal_mask_and_rope(T_ctx, N_tok, x_hist.device)
        L_hist = (T_ctx - 1) * N_tok
        mask_hist, rope_hist = self._block_causal_mask_and_rope(T_ctx - 1, N_tok, x_hist.device)
        rope_cur = (full_rope[0][:, :, L_hist:, :], full_rope[1][:, :, L_hist:, :])

        # Current frame `t` repeated for all (K * H) action-horizon pairs
        z_cur_raw = Z_ctx[:, -1]  # (B_ctx, N_tok, D)
        if B_ctx == 1 and K > 1:
            z_cur_rep = z_cur_raw.expand(B_eff, N_tok, D)
            repeat_factor = B_eff
        else:
            z_cur_rep = z_cur_raw.unsqueeze(1).expand(K, H, N_tok, D).reshape(B_eff, N_tok, D)
            repeat_factor = H

        x_cur = z_cur_rep + slot_emb.squeeze(1)
        cond_cur = self._encode_action_horizon(A_rep, h_rep).unsqueeze(1)  # (B_eff, 1, D)

        for blk in self.blocks:
            x_hist, prefix_kv = blk.forward_prefix_with_kv(
                x_hist, cond_hist, attn_mask=mask_hist, rope=rope_hist
            )
            x_cur = blk.forward_with_prefix_kv(
                x_cur, cond_cur, prefix_kv=prefix_kv, rope_cur=rope_cur, repeat_factor=repeat_factor
            )

        shift, scale = self.final_adaLN(cond_cur).chunk(2, dim=-1)
        x_cur = self.final_norm(x_cur) * (1.0 + scale) + shift
        z_vis_hat = z_cur_rep[:, : self.n_vis] + self.out_proj(x_cur[:, : self.n_vis])
        return z_vis_hat.reshape(K, H, self.n_vis, D)

    def forward_fine(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Convenience wrapper for horizon k=1."""
        return self.forward(Z_ctx, action_chunk, horizon=1)

    def forward_macro(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Convenience wrapper for max horizon (default k=8)."""
        max_h = max(self.cfg.jepa_horizons) if getattr(self.cfg, "jepa_horizons", None) else 8
        return self.forward(Z_ctx, action_chunk, horizon=int(max_h))


class FlowMatchingPolicyDiT(nn.Module):
    """Anti-Copycat Conditional Flow-Matching Action-Chunking DiT (`chunk_len=12`, `action_dim=24`).

    - Cross-Attn KV = `T_ctx * 102` pure visual tokens (`Z_ctx[:, :, :102]`) + ONLY current-frame
      static pose `Z_ctx[:, -1, 102]` (with stochastic training noise `std=0.25` & full drop `p=0.20`).
    - STRICTLY blocks `[t-2, t-1]` proprio history (`Z_ctx[:, :-1, 102]`) and NEVER touches `vel_prop`!
    - Global AdaLN cond = `time_embed(tau) + global_cond_proj([top_kp0, top_kp1, wrist_kp0, wrist_kp1, z_pos_cur, in_hand_prob, orien_sim])`.
    - Precomputes cross-attention KV projections once for ultra-fast 8-step midpoint/Euler ODE sampling.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        _, self.kp_per_view, self.n_vis, _ = _resolve_token_counts(cfg)  # n_vis=102, kp_per_view=2
        self.n_kp_total = 2 * self.kp_per_view  # 4 KP tokens (slots 98..101)
        self.prop_slot = self.n_vis  # slot 102

        self.action_in = nn.Linear(cfg.action_dim, D)
        self.chunk_pos_embed = nn.Parameter(torch.randn(1, cfg.chunk_len, D) * 0.02)
        self.ctx_time_embed = nn.Parameter(torch.randn(1, cfg.context_len, 1, D) * 0.02)
        self.ctx_vis_slot_embed = nn.Parameter(torch.randn(1, 1, self.n_vis, D) * 0.02)
        self.ctx_pos_slot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        self.time_embed = SinusoidalTimestepEmbedder(D)
        # Condition on [4 current-frame Spatial-Softmax KP tokens, current static_prop token, P(in_hand), orien_sim]
        cond_in_dim = (self.n_kp_total + 1) * D + 2
        self.global_cond_proj = nn.Sequential(nn.Linear(cond_in_dim, D), nn.SiLU(), nn.Linear(D, D))

        self.blocks = nn.ModuleList(
            [
                CrossAdaLNZeroDiTBlock(
                    D, cfg.policy_heads, cond_dim=D, mlp_ratio=4.0, dropout=cfg.policy_dropout
                )
                for _ in range(cfg.policy_depth)
            ]
        )
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(D, cfg.action_dim)
        self._ode_t_cache: Dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_ode_times(self, B: int, steps: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (B, steps, device)
        cached = self._ode_t_cache.get(key)
        if cached is None:
            dt = 1.0 / float(steps)
            t0_all = torch.arange(steps, device=device, dtype=torch.float32).unsqueeze(1).expand(steps, B) * dt
            tmid_all = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5).unsqueeze(1).expand(steps, B) * dt
            cached = (t0_all.contiguous(), tmid_all.contiguous())
            self._ode_t_cache[key] = cached
        return cached

    def _encode_context_and_cond(
        self,
        Z_ctx: torch.Tensor,
        in_hand_prob: Optional[torch.Tensor] = None,
        orien_sim: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if Z_ctx.ndim == 3:
            Z_ctx = Z_ctx.unsqueeze(1)
        B, T_ctx, N_tok, D = Z_ctx.shape

        # Pure visual history tokens across [t-2, t-1, t]: (B, T_ctx * 102, D)
        Z_vis_ctx = (
            Z_ctx[:, :, : self.n_vis] + self.ctx_time_embed[:, -T_ctx:] + self.ctx_vis_slot_embed
        ).reshape(B, T_ctx * self.n_vis, D)

        # Strictly current-frame static_prop token ONLY (slot 102; ZERO history, ZERO velocity!)
        if N_tok > self.prop_slot:
            z_pos_cur = Z_ctx[:, -1, self.prop_slot]  # (B, D)
        else:
            z_pos_cur = Z_ctx.new_zeros(B, D)

        if self.training:
            if self.cfg.policy_prop_noise_std > 0.0:
                noise_mask = (torch.rand(B, 1, device=Z_ctx.device) < 0.75).to(z_pos_cur.dtype)
                z_pos_cur = z_pos_cur + noise_mask * (
                    torch.randn_like(z_pos_cur) * self.cfg.policy_prop_noise_std
                )
            if self.cfg.policy_prop_drop_prob > 0.0:
                keep_mask = (
                    torch.rand(B, 1, device=Z_ctx.device) >= self.cfg.policy_prop_drop_prob
                ).to(z_pos_cur.dtype)
                z_pos_cur = z_pos_cur * keep_mask

        pos_tok = z_pos_cur.unsqueeze(1) + self.ctx_pos_slot_embed  # (B, 1, D)
        ctx = torch.cat([Z_vis_ctx, pos_tok], dim=1)  # (B, T_ctx*102 + 1, D)

        # 4 current-frame 14x14 Spatial-Softmax KP tokens (slots 98..101)
        z_kps = Z_ctx[:, -1, self.n_vis - self.n_kp_total : self.n_vis].reshape(B, self.n_kp_total * D)

        if in_hand_prob is None:
            ihp = torch.full((B, 1), 0.5, device=Z_ctx.device, dtype=Z_ctx.dtype)
        else:
            ihp = in_hand_prob.reshape(B, 1).to(Z_ctx.dtype)

        if orien_sim is None:
            osim = torch.zeros((B, 1), device=Z_ctx.device, dtype=Z_ctx.dtype)
        else:
            osim = orien_sim.reshape(B, 1).to(Z_ctx.dtype)

        global_cond = self.global_cond_proj(torch.cat([z_kps, z_pos_cur, ihp, osim], dim=-1))
        return ctx, global_cond

    def _forward_with_cached(
        self,
        A_tau: torch.Tensor,
        tau: torch.Tensor,
        global_cond: torch.Tensor,
        cached_kvs: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        cond = self.time_embed(tau) + global_cond
        x = self.action_in(A_tau) + self.chunk_pos_embed
        for blk, kv in zip(self.blocks, cached_kvs):
            x = blk(x, None, cond, cached_kv=kv)
        shift, scale = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.out_proj(x)

    def forward(
        self,
        A_tau: torch.Tensor,
        tau: torch.Tensor,
        Z_ctx: torch.Tensor,
        in_hand_prob: Optional[torch.Tensor] = None,
        orien_sim: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx, global_cond = self._encode_context_and_cond(
            Z_ctx, in_hand_prob=in_hand_prob, orien_sim=orien_sim
        )
        cond = self.time_embed(tau) + global_cond
        x = self.action_in(A_tau) + self.chunk_pos_embed
        for blk in self.blocks:
            x = blk(x, ctx, cond)

        shift, scale = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self.out_proj(x)

    def sample_ode(
        self,
        Z_ctx: torch.Tensor,
        noise: torch.Tensor,
        in_hand_prob: Optional[torch.Tensor] = None,
        orien_sim: Optional[torch.Tensor] = None,
        steps: int = 8,
        method: str = "midpoint",
        clamp_output: bool = False,
    ) -> torch.Tensor:
        """Integrate flow ODE from tau=0 -> 1 to sample action chunk `(B, 12, 24)`.

        Precomputes cross-attention KV projections and global context ONCE across all ODE steps!
        Supports shared context `Z_ctx` of shape `(1, T_ctx, 103, D)` with batched `noise (K, 12, 24)`.
        """
        B = noise.shape[0]
        ctx, global_cond = self._encode_context_and_cond(
            Z_ctx, in_hand_prob=in_hand_prob, orien_sim=orien_sim
        )
        cached_kvs = [blk.precompute_kv(ctx) for blk in self.blocks]
        if global_cond.shape[0] == 1 and B > 1:
            global_cond = global_cond.expand(B, -1)

        A = noise
        dt = 1.0 / float(steps)
        t0_all, tmid_all = self._get_ode_times(B, steps, A.device)
        for i in range(steps):
            v0 = self._forward_with_cached(A, t0_all[i], global_cond, cached_kvs)
            if method == "midpoint":
                A_mid = A + 0.5 * dt * v0
                v_mid = self._forward_with_cached(A_mid, tmid_all[i], global_cond, cached_kvs)
                A = A + dt * v_mid
            else:
                A = A + dt * v0
        return A.clamp(-1.0, 1.0) if clamp_output else A


class LatentCriticsAndAuxHeads(nn.Module):
    """Pen-Specific Pure-Visual Auxiliary Heads & Anti-Reward-Hacking Decoupled Dual Critic.

    Pure-Visual Branch (`eval_visual`, strictly `Z[:, :102]`, ZERO proprio!):
    - `pred_pen_pos_rel`:    (B, 3) palm-relative pen 3D position (scaled by `1/0.15`)
    - `pred_pen_orien`:      (B, 3) L2-normalized unit vector of pen 3D axis
    - `pred_target_orien`:   (B, 3) L2-normalized unit vector of green target pen 3D axis
    - `pred_orien_sim`:      (B, 1) alignment scalar in `[-1, 1]` (+ `geo_orien_sim = dot(pen, target)`)
    - `pred_in_hand_logit`:  (B, 1) binary logit for pen in-hand (`pen_z >= 0.075`)
    - `pred_in_hand_prob`:   (B, 1) `sigmoid(pred_in_hand_logit)`
    - `V_vis`:               (B, 1) pure-visual critic value in `[0, 1]`
    - `Fail_vis_logit`:      (B, 1) pure-visual failure logit (+ `Fail_vis = sigmoid(Fail_vis_logit)`)

    Diagnostic Full Branch (`Z[:, :103]` = `(Z_vis, static_prop)`):
    - `V_full`:              (B, 1) diagnostic critic value in `[0, 1]`
    - `Fail_full_logit`:     (B, 1) & `Fail_full`: (B, 1)
    - `a_idm`:               (B, 24) optional inverse-dynamics action when `Z_t1` is supplied
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D = cfg.latent_dim
        self.n_per_view, self.kp_per_view, self.n_vis, self.n_total = _resolve_token_counts(cfg)
        self.use_vel_in_vfull = bool(getattr(cfg, "use_vel_in_vfull", False))

        # 1. Global pure-visual attention pooler (strictly slots 0..101)
        self.vis_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.vis_nq = nn.LayerNorm(D)
        self.vis_nkv = nn.LayerNorm(D)
        self.vis_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.vis_out_norm = nn.LayerNorm(D)

        # 2. Dedicated Top-view & Side/Wrist-view poolers for stereo 3D pen pose/axis triangulation
        self.top_geo_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.top_geo_nq = nn.LayerNorm(D)
        self.top_geo_nkv = nn.LayerNorm(D)
        self.top_geo_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.top_geo_norm = nn.LayerNorm(D)

        self.wr_geo_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.wr_geo_nq = nn.LayerNorm(D)
        self.wr_geo_nkv = nn.LayerNorm(D)
        self.wr_geo_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.wr_geo_norm = nn.LayerNorm(D)

        # Pure-visual 3D Pen Geometry Heads (stereo fused [zv, z_top, z_wrist] -> 3*D)
        self.pen_pos_rel_head = nn.Sequential(
            nn.Linear(3 * D, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, 3),
        )
        self.pen_orien_head = nn.Sequential(
            nn.Linear(3 * D, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, 3),
        )
        self.target_orien_head = nn.Sequential(
            nn.Linear(3 * D, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, 3),
        )
        # Orientation similarity head combines visual context + predicted axes + geometric dot product
        self.orien_sim_head = nn.Sequential(
            nn.Linear(D + 7, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, 1),
        )

        # Pure-visual Anti-Drop & Decoupled Visual Critic Heads (strictly from Z_vis!)
        self.in_hand_head = nn.Sequential(nn.Linear(D, D), nn.GELU(approximate="tanh"), nn.Linear(D, 1))
        self.v_vis_head = nn.Sequential(nn.Linear(D, D), nn.GELU(approximate="tanh"), nn.Linear(D, 1))
        self.fail_vis_head = nn.Sequential(nn.Linear(D, D), nn.GELU(approximate="tanh"), nn.Linear(D, 1))

        # 3. Diagnostic Full Branch ((Z_vis, static_prop) = slots 0..102)
        self.full_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.full_nq = nn.LayerNorm(D)
        self.full_nkv = nn.LayerNorm(D)
        self.full_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.full_out_norm = nn.LayerNorm(D)

        vfull_in = D + (cfg.vel_dim if self.use_vel_in_vfull else 0)
        self.v_full_head = nn.Sequential(nn.Linear(vfull_in, D), nn.GELU(approximate="tanh"), nn.Linear(D, 1))
        self.fail_full_head = nn.Sequential(nn.Linear(D, D), nn.GELU(approximate="tanh"), nn.Linear(D, 1))
        self.idm_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(approximate="tanh"), nn.Linear(D, cfg.action_dim))

    def pool_vis(self, Z: torch.Tensor) -> torch.Tensor:
        Z_vis = Z[:, : self.n_vis]
        q = self.vis_q.expand(Z.shape[0], -1, -1)
        out = q + self.vis_attn(self.vis_nq(q), self.vis_nkv(Z_vis))
        return self.vis_out_norm(out.squeeze(1))

    def pool_full(self, Z: torch.Tensor) -> torch.Tensor:
        Z_full = Z[:, : self.n_total]
        q = self.full_q.expand(Z.shape[0], -1, -1)
        out = q + self.full_attn(self.full_nq(q), self.full_nkv(Z_full))
        return self.full_out_norm(out.squeeze(1))

    def eval_visual(self, Z_or_Zvis: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate ALL pure-visual heads strictly from `Z_vis = Z[:, :102]` (ZERO proprio!)."""
        B = Z_or_Zvis.shape[0]
        Z_vis = Z_or_Zvis[:, : self.n_vis]

        zv = self.pool_vis(Z_vis)  # (B, D)

        pv = self.n_per_view  # 49
        kp_start = 2 * pv     # 98
        kp_mid = kp_start + self.kp_per_view  # 100

        Z_top = torch.cat([Z_vis[:, :pv], Z_vis[:, kp_start:kp_mid]], dim=1)       # (B, 51, D)
        Z_wr = torch.cat([Z_vis[:, pv : 2 * pv], Z_vis[:, kp_mid : self.n_vis]], dim=1)  # (B, 51, D)

        qt = self.top_geo_q.expand(B, -1, -1)
        z_top = self.top_geo_norm((qt + self.top_geo_attn(self.top_geo_nq(qt), self.top_geo_nkv(Z_top))).squeeze(1))

        qw = self.wr_geo_q.expand(B, -1, -1)
        z_wr = self.wr_geo_norm((qw + self.wr_geo_attn(self.wr_geo_nq(qw), self.wr_geo_nkv(Z_wr))).squeeze(1))

        z_geo = torch.cat([zv, z_top, z_wr], dim=-1)  # (B, 3*D)

        pred_pen_pos_rel = self.pen_pos_rel_head(z_geo)                                    # (B, 3)
        pred_pen_orien = F.normalize(self.pen_orien_head(z_geo).float(), p=2, dim=-1, eps=1e-6).to(z_geo.dtype)
        pred_target_orien = F.normalize(self.target_orien_head(z_geo).float(), p=2, dim=-1, eps=1e-6).to(z_geo.dtype)
        geo_orien_sim = (pred_pen_orien * pred_target_orien).sum(dim=-1, keepdim=True)     # (B, 1)

        sim_in = torch.cat([zv, pred_pen_orien, pred_target_orien, geo_orien_sim], dim=-1)
        pred_orien_sim = torch.tanh(self.orien_sim_head(sim_in))                           # (B, 1) in [-1, 1]

        pred_in_hand_logit = self.in_hand_head(zv)                                         # (B, 1)
        v_vis_logit = self.v_vis_head(zv)                                                  # (B, 1)
        fail_vis_logit = self.fail_vis_head(zv)                                            # (B, 1)

        return {
            "vis_pooled": zv,
            "pred_pen_pos_rel": pred_pen_pos_rel,
            "pred_pen_orien": pred_pen_orien,
            "pred_target_orien": pred_target_orien,
            "pred_orien_sim": pred_orien_sim,
            "geo_orien_sim": geo_orien_sim,
            "pred_in_hand_logit": pred_in_hand_logit,
            "pred_in_hand_prob": torch.sigmoid(pred_in_hand_logit),
            "V_vis": torch.sigmoid(v_vis_logit),
            "Fail_vis_logit": fail_vis_logit,
            "Fail_vis": torch.sigmoid(fail_vis_logit),
        }

    def forward(
        self,
        Z_t: torch.Tensor,
        Z_t1: Optional[torch.Tensor] = None,
        vel_prop: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate pure-visual heads on `Z_t[:, :102]` plus optional diagnostic `V_full` on `Z_t[:, :103]`."""
        res = self.eval_visual(Z_t)

        if Z_t.shape[1] >= self.n_total:
            zf = self.pool_full(Z_t)
            if self.use_vel_in_vfull:
                v_in = (
                    torch.cat([zf, vel_prop.to(zf.dtype)], dim=-1)
                    if vel_prop is not None
                    else torch.cat([zf, zf.new_zeros(zf.shape[0], self.v_full_head[0].in_features - zf.shape[-1])], dim=-1)
                )
            else:
                v_in = zf
            v_full_logit = self.v_full_head(v_in)
            fail_full_logit = self.fail_full_head(zf)
            res["full_pooled"] = zf
            res["V_full"] = torch.sigmoid(v_full_logit)
            res["Fail_full_logit"] = fail_full_logit
            res["Fail_full"] = torch.sigmoid(fail_full_logit)

            if Z_t1 is not None and Z_t1.shape[1] >= self.n_total:
                zf1 = self.pool_full(Z_t1)
                res["a_idm"] = self.idm_head(torch.cat([zf, zf1], dim=-1))
        return res


class AdroitPenDINOJEPA(nn.Module):
    """Unified ~45M Pure-Transformer DINOv2-JEPA World-Action Model for 24-DoF AdroitHandPen-v1."""

    def __init__(self, cfg: Optional[ModelConfig] = None, pretrained_dino: bool = True):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.n_per_view, self.kp_per_view, self.num_vis_tokens, self.num_latent_tokens = _resolve_token_counts(
            self.cfg
        )
        self.static_prop_slot = self.num_vis_tokens  # 102

        self.vis_encoder = DINOv2DualViewEncoder(self.cfg, pretrained=pretrained_dino)
        self.spatial_proj = SpatialGridProjector(self.cfg)
        self.predictor = MultiHorizonJEPAPredictor(self.cfg)
        self.policy_dit = FlowMatchingPolicyDiT(self.cfg)
        self.heads = LatentCriticsAndAuxHeads(self.cfg)

        # Pure-visual goal latent buffer (102, 256)
        self.register_buffer("goal_latent", torch.zeros(self.num_vis_tokens, self.cfg.latent_dim))
        self.register_buffer("goal_latent_valid", torch.tensor(False, dtype=torch.bool))

    def set_goal_latent(self, goal: torch.Tensor) -> None:
        """Store a pure-visual goal latent template `(102, D)` (auto-slices if `(103, D)` is passed)."""
        g = goal.detach()
        if g.ndim == 3:
            g = g.mean(dim=0)
        if g.shape[0] > self.num_vis_tokens:
            g = g[: self.num_vis_tokens]
        if tuple(g.shape) == tuple(self.goal_latent.shape):
            self.goal_latent.copy_(g.to(device=self.goal_latent.device, dtype=self.goal_latent.dtype))
            self.goal_latent_valid.fill_(True)

    def encode_visual(
        self,
        top_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-visual encoding -> `(H_vis, Z_vis)`, each `(N, 102, 256)`. ZERO proprio inputs."""
        top_grid, wrist_grid = self.vis_encoder(top_rgb, wrist_rgb, apply_imagenet_norm=apply_imagenet_norm)
        return self.spatial_proj.forward_visual(top_grid, wrist_grid)

    def encode_frame(
        self,
        top_rgb: torch.Tensor,
        wrist_rgb: torch.Tensor,
        static_prop: torch.Tensor,
        vel_prop: Optional[torch.Tensor] = None,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode single frame `(top_rgb, wrist_rgb, static_prop)` -> `(H, Z)`, each `(N, 103, 256)`.

        Note: `vel_prop` is strictly ignored (and if 48D `proprio` is passed as `static_prop`,
        only `static_prop[..., :24]` is read) -> `VelSens == 0.00000` by construction.
        """
        del vel_prop  # Mathematically forbidden from entering visual/latent/policy representation!
        top_grid, wrist_grid = self.vis_encoder(top_rgb, wrist_rgb, apply_imagenet_norm=apply_imagenet_norm)
        return self.spatial_proj(top_grid, wrist_grid, static_prop)

    def encode_sequence(
        self,
        top_imgs: torch.Tensor,
        wrist_imgs: torch.Tensor,
        static_prop: torch.Tensor,
        vel_prop: Optional[torch.Tensor] = None,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode sequence `(B, T, ...)` -> `(H_seq, Z_seq)`, each `(B, T, 103, 256)`."""
        del vel_prop  # Mathematically forbidden!
        B, T = top_imgs.shape[:2]
        top_flat = top_imgs.reshape(B * T, *top_imgs.shape[2:])
        wrist_flat = wrist_imgs.reshape(B * T, *wrist_imgs.shape[2:])
        prop_flat = static_prop.reshape(B * T, static_prop.shape[-1])
        H_flat, Z_flat = self.encode_frame(
            top_flat, wrist_flat, prop_flat, apply_imagenet_norm=apply_imagenet_norm
        )
        N_tok, D = Z_flat.shape[1], Z_flat.shape[2]
        return H_flat.reshape(B, T, N_tok, D), Z_flat.reshape(B, T, N_tok, D)

    def predict_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizon: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """Predict future pure-visual latent `Z_vis_{t+k}` `(B, 102, 256)`."""
        return self.predictor(Z_ctx, action_chunk, horizon)

    def predict_multi_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizons: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Predict `Z_vis_{t+k}` across all requested horizons in ONE batched GPU forward pass."""
        hs = tuple(horizons) if horizons is not None else tuple(getattr(self.cfg, "jepa_horizons", (1, 2, 4, 8)))
        return self.predictor.predict_multi_horizon(Z_ctx, action_chunk, horizons=hs)

    def predict_fine(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        return self.predictor.forward_fine(Z_ctx, action_chunk)

    def predict_macro(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        return self.predictor.forward_macro(Z_ctx, action_chunk)

    def eval_visual_heads(self, Z_or_Zvis: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate all pure-visual pen aux & critic heads strictly on `Z_vis` (slots 0..101)."""
        return self.heads.eval_visual(Z_or_Zvis)

    def eval_heads(
        self,
        Z_t: torch.Tensor,
        Z_t1: Optional[torch.Tensor] = None,
        vel_prop: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.heads(Z_t, Z_t1=Z_t1, vel_prop=vel_prop)

    def sample_actions(
        self,
        Z_ctx: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        in_hand_prob: Optional[torch.Tensor] = None,
        orien_sim: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        method: str = "midpoint",
        clamp_output: bool = True,
    ) -> torch.Tensor:
        """Convenience ODE action-chunk sampler `(B, 12, 24)` in `[-1, 1]`."""
        B = Z_ctx.shape[0] if noise is None else noise.shape[0]
        if noise is None:
            noise = torch.zeros(B, self.cfg.chunk_len, self.cfg.action_dim, device=Z_ctx.device, dtype=Z_ctx.dtype)
        n_steps = int(steps if steps is not None else getattr(self.cfg, "ode_steps", 8))
        return self.policy_dit.sample_ode(
            Z_ctx,
            noise,
            in_hand_prob=in_hand_prob,
            orien_sim=orien_sim,
            steps=n_steps,
            method=method,
            clamp_output=clamp_output,
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        vis_tot = sum(p.numel() for p in self.vis_encoder.parameters())
        vis_tr = sum(p.numel() for p in self.vis_encoder.parameters() if p.requires_grad)
        return {
            "vis_encoder_total": vis_tot,
            "vis_encoder_trainable": vis_tr,
            "spatial_proj": sum(p.numel() for p in self.spatial_proj.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "policy_dit": sum(p.numel() for p in self.policy_dit.parameters()),
            "heads": sum(p.numel() for p in self.heads.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
            "trainable_total": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
