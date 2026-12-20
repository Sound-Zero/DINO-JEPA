"""Adroit-DINO-JEPA v5 (~45M Pure-Transformer World-Action Model for 30-DoF Shadow Hand Relocate).

Architecture adapted from proven PiPER-DINO-JEPA v5 to `AdroitHandRelocate-v1`:
1. `DINOv2DualViewEncoder`: Shared DINOv2-S/14 backbone (blocks 0..7 frozen, blocks 8..11 + norm
   fine-tuned end-to-end; 100% offline loading from local hub cache with vendor fallback).
2. `SpatialGridProjector`: Lossless 2x2 Swin merge (14x14 -> 7x7 = 49 tok/view = 98) + 2 explicit
   14x14 differentiable Spatial-Softmax Keypoint tokens (slots 98, 99) + 2L ViT Spatial Mixer +
   PURE LayerNorm (ZERO BatchNorm1d!) + split Static-Pose token (slot 100: 33D static qpos+palm)
   and Velocity token (slot 101: 30D qvel) -> 102 tokens Z_t (100 pure visual + 2 proprio).
3. `MultiHorizonJEPAPredictor`: 6L AdaLN-Zero Block-Causal Transformer Predictor with 1D-RoPE
   over all 102 tokens (`forward_fine` for dt=1 with 30D action; `forward_macro` for dT=16 with
   16*30=480D action chunk).
4. `FlowMatchingPolicyDiT`: Anti-Copycat 6L Cross-Attn AdaLN-Zero DiT (`action_dim=30`,
   `chunk_len=16`). Cross-attends strictly to 3x100=300 visual tokens + ONLY current-frame static
   pose `Z_ctx[:, -1, 100]` (with stochastic training noise & dropout). Mathematically blocks
   `[t-2, t-1]` proprio history and ALL velocity tokens `Z_ctx[:, :, 101]`!
5. `LatentCriticsAndAuxHeads`: Dual-branch Critics & Visual-Spatial Grounding Heads:
   - Pure-Visual Branch (strictly `Z[:, :100]`, ZERO proprio!): `grasped_logit`, `vis_value`,
     `vis_fail_logit`, `spatial_world_pred` (6D: top-view global `[ball_pos(3), target_pos(3)]`),
     `spatial_rel_pred` (6D: close-up/wrist-view `[ball_rel_palm(3), target_rel_palm(3)]`).
   - Full Branch (`Z[:, :102]`): `value`, `fail_logit`, `a_idm (30D)`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, ModelConfig
except ImportError:
    from ..configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, ModelConfig

from .transformer_blocks import (
    AdaLNZeroBlock,
    CrossAdaLNZeroDiTBlock,
    MultiHeadAttention,
    SinusoidalTimestepEmbedder,
    ViTBlock,
    build_1d_rope,
)


def _find_local_dino_weights() -> Optional[Path]:
    candidates = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth",
        DEPLOY_VENDOR_DINO / "dinov2_vits14_pretrain.pth",
        DINOV2_HUB_CACHE / "dinov2_vits14_pretrain.pth",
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
    """Shared DINOv2-S/14 Pure-Transformer encoder for Top/Global + Wrist/Close-Up RGB."""

    def __init__(self, cfg: ModelConfig, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        self.dino = _load_dinov2_vits14(pretrained=pretrained)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._configure_freezing(cfg.freeze_dino_blocks)

    def _configure_freezing(self, freeze_blocks: int) -> None:
        # Freeze patch_embed, pos_embed, cls_token, mask_token, and early blocks [0..freeze_blocks-1]
        for p in self.dino.parameters():
            p.requires_grad_(False)
        n_total = len(self.dino.blocks)
        for i in range(max(0, freeze_blocks), n_total):
            for p in self.dino.blocks[i].parameters():
                p.requires_grad_(True)
        for p in self.dino.norm.parameters():
            p.requires_grad_(True)

    def forward(self, top_imgs: torch.Tensor, wrist_imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch both views through shared DINOv2-S/14 -> (top_grid, wrist_grid), each (N, 14, 14, 384)."""
        N = top_imgs.shape[0]
        both = torch.cat([top_imgs, wrist_imgs], dim=0)
        sz = self.cfg.dino_img_size
        if both.shape[-2] != sz or both.shape[-1] != sz:
            both = F.interpolate(both, size=(sz, sz), mode="bilinear", align_corners=False)
        x = (both - self.img_mean.to(both.dtype)) / self.img_std.to(both.dtype)

        feats = self.dino.forward_features(x)["x_norm_patchtokens"]  # (2N, 196, 384)
        g = sz // 14
        feats = feats.view(2 * N, g, g, self.cfg.vit_dim)
        return feats[:N], feats[N:]


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax over full 14x14 DINOv2 patch grids for sub-pixel keypoint coords."""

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
        # (1, 1, H*W)
        self.register_buffer("grid_x", xs.reshape(1, 1, -1))
        self.register_buffer("grid_y", ys.reshape(1, 1, -1))
        # Combine exact (u, v) coords (2*K) + attention-pooled feature summary (in_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * num_kp + in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, grid_feats: torch.Tensor) -> torch.Tensor:
        # grid_feats: (N, H, W, C)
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
    """Full-Rank 2D-Topography-Preserving Bottleneck (Swin 7x7 + 14x14 Spatial-Softmax + Split Pos/Vel):
    - Merges 14x14 DINOv2 grid -> 7x7 (49 spatial tokens/view = 98) via lossless 2x2 quadrant concat + 2D coords.
    - Extracts 2 explicit 14x14 Spatial-Softmax Keypoint Tokens (slot 98 = Top KP, slot 99 = Wrist KP).
    - 2L ViT Spatial Mixer over the 100 visual tokens ONLY (strictly ZERO proprio leakage into slots 0..99!).
    - PURE LayerNorm throughout (ZERO BatchNorm1d).
    - Appends split Static-Pose token (slot 100: proprio[:, :static_dim], 33D) and Velocity token
      (slot 101: proprio[:, static_dim:], 30D) -> 102 tokens H -> per-token Residual LayerNorm MLP -> Z (N, 102, 256).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.grid = cfg.spatial_grid
        self.n_grid_vis = 2 * self.grid * self.grid  # 98
        self.n_vis = cfg.num_vis_tokens  # 100
        self.static_dim = cfg.static_dim  # 33
        self.vel_dim = cfg.vel_dim  # 30

        g14 = cfg.dino_img_size // 14
        self.use_swin_merge = g14 == (2 * self.grid)
        in_dim = (4 * cfg.vit_dim) if self.use_swin_merge else cfg.vit_dim
        # Explicit 2D normalized coordinates (u, v) appended to every spatial cell before projection
        self.vis_in = nn.Linear(in_dim + 2, D)
        nn.init.orthogonal_(self.vis_in.weight)
        nn.init.zeros_(self.vis_in.bias)
        self.vis_in_norm = nn.LayerNorm(D)

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.grid),
            torch.linspace(-1.0, 1.0, self.grid),
            indexing="ij",
        )
        # (1, G*G, 2)
        self.register_buffer("cell_xy", torch.stack([xs, ys], dim=-1).reshape(1, self.grid * self.grid, 2))

        # 14x14 Differentiable Spatial-Softmax Keypoint Tokens (pure visual!)
        self.top_kp = SpatialSoftmax2D(cfg.vit_dim, cfg.num_kp, D, grid_hw=g14)
        self.wrist_kp = SpatialSoftmax2D(cfg.vit_dim, cfg.num_kp, D, grid_hw=g14)

        self.vis_pos_embed = nn.Parameter(torch.randn(1, self.n_vis, D) * 0.02)
        self.vis_mixer = nn.ModuleList(
            [ViTBlock(D, cfg.spatial_heads, mlp_ratio=4.0, dropout=0.0) for _ in range(cfg.spatial_mixer_depth)]
        )
        self.vis_out_norm = nn.LayerNorm(D)

        # Split proprioception: Static Pose (33D: qpos[0:30] + palm_pos[30:33]) vs Velocity (30D: qvel)
        self.pos_enc = nn.Sequential(
            nn.Linear(cfg.static_dim, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.vel_enc = nn.Sequential(
            nn.Linear(cfg.vel_dim, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.slot_embed = nn.Parameter(torch.randn(1, cfg.num_latent_tokens, D) * 0.02)

        # Per-token Residual LayerNorm MLP projector (preserves full rank & zero cross-slot leakage!)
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

    def forward(
        self,
        top_grid: torch.Tensor,
        wrist_grid: torch.Tensor,
        proprio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_tok = self._pool_view(top_grid)
        wrist_tok = self._pool_view(wrist_grid)
        vis_grid_base = self.vis_in_norm(self.vis_in(torch.cat([top_tok, wrist_tok], dim=1)))  # (N, 98, D)
        kp_top = self.top_kp(top_grid).unsqueeze(1)  # (N, 1, D)
        kp_wrist = self.wrist_kp(wrist_grid).unsqueeze(1)  # (N, 1, D)
        vis_base = torch.cat([vis_grid_base, kp_top, kp_wrist], dim=1)  # (N, 100, D)

        vis = vis_base + self.vis_pos_embed
        for blk in self.vis_mixer:
            vis = blk(vis)
        # Residual anchor to raw orthogonal-projected DINOv2 + Spatial-Softmax KP features
        H_vis = self.vis_out_norm(vis + 0.5 * vis_base)

        # Split static pose (slot 100) and velocity (slot 101)
        prop_static = proprio[:, : self.static_dim]
        prop_vel = proprio[:, self.static_dim :]
        H_pos = self.pos_enc(prop_static).unsqueeze(1)  # (N, 1, D)
        H_vel = self.vel_enc(prop_vel).unsqueeze(1)  # (N, 1, D)

        H = torch.cat([H_vis, H_pos, H_vel], dim=1) + self.slot_embed  # (N, 102, D)
        Z = self.final_norm(H + self.proj_mlp(self.proj_norm(H)))
        return H, Z


class MultiHorizonJEPAPredictor(nn.Module):
    """V-JEPA 2-AC + H-JEPA 6L AdaLN-Zero Block-Causal Transformer Predictor over all 102 tokens."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.num_tokens = cfg.num_latent_tokens  # 102

        self.slot_embed = nn.Parameter(torch.randn(1, 1, self.num_tokens, D) * 0.02)
        self.horizon_embed = nn.Parameter(torch.randn(2, D) * 0.02)
        self.fine_action_enc = nn.Sequential(
            nn.Linear(cfg.action_dim, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.macro_action_enc = nn.Sequential(
            nn.Linear(cfg.chunk_len * cfg.action_dim, D * 2),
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
        self._mask_rope_cache: Dict[tuple[int, torch.device], tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]] = {}

    def _block_causal_mask_and_rope(
        self, T: int, device: torch.device
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        key = (T, device)
        cached = self._mask_rope_cache.get(key)
        if cached is not None:
            return cached
        N_tok = self.num_tokens
        t_idx = torch.arange(T, device=device).repeat_interleave(N_tok)
        mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
        rope = build_1d_rope(t_idx, self.cfg.latent_dim // self.cfg.pred_heads)
        self._mask_rope_cache[key] = (mask, rope)
        return mask, rope

    def forward_fine(self, Z_in: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict next-step latents (dt=1) for sequence Z_in (B, T, 102, D), actions (B, T, 30)."""
        B, T, N_tok, D = Z_in.shape
        x = (Z_in + self.slot_embed).reshape(B, T * N_tok, D)
        cond_t = self.fine_action_enc(actions) + self.horizon_embed[0]
        cond = cond_t.unsqueeze(2).expand(B, T, N_tok, D).reshape(B, T * N_tok, D)
        mask, rope = self._block_causal_mask_and_rope(T, x.device)
        for blk in self.blocks:
            x = blk(x, cond, attn_mask=mask, rope=rope)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return Z_in + self.out_proj(x).reshape(B, T, N_tok, D)

    def forward_macro(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        """Predict macro chunk-jump latent (dT=16) from Z_ctx (B, T_ctx, 102, D), action_chunk (B, 16, 30)."""
        B, T_ctx, N_tok, D = Z_ctx.shape
        x = (Z_ctx + self.slot_embed).reshape(B, T_ctx * N_tok, D)
        macro_cond = self.macro_action_enc(action_chunk.reshape(B, -1)) + self.horizon_embed[1]
        if T_ctx > 1:
            hist_cond = (self.ctx_pad_cond + self.horizon_embed[1]).view(1, 1, D).expand(B, T_ctx - 1, D)
            cond_t = torch.cat([hist_cond, macro_cond.unsqueeze(1)], dim=1)
        else:
            cond_t = macro_cond.unsqueeze(1)
        cond = cond_t.unsqueeze(2).expand(B, T_ctx, N_tok, D).reshape(B, T_ctx * N_tok, D)
        mask, rope = self._block_causal_mask_and_rope(T_ctx, x.device)
        for blk in self.blocks:
            x = blk(x, cond, attn_mask=mask, rope=rope)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        last_tokens = x.reshape(B, T_ctx, N_tok, D)[:, -1]
        return Z_ctx[:, -1] + self.out_proj(last_tokens)


class FlowMatchingPolicyDiT(nn.Module):
    """Anti-Copycat Conditional Flow-Matching Action-Chunking DiT (`action_dim=30`, `chunk_len=16`):
    - Cross-Attn KV = 3*100 = 300 pure visual tokens (`Z_ctx[:, :, :100]`) + ONLY current-frame
      static pose `Z_ctx[:, -1, 100]` (with stochastic training noise & dropout).
    - STRICTLY blocks `[t-2, t-1]` proprio history (`Z_ctx[:, :-1, 100]`) and ALL velocity tokens
      (`Z_ctx[:, :, 101]`)!
    - Global AdaLN cond = `time_embed(tau) + global_cond_proj([z_kp_top, z_kp_wrist, z_pos_cur, grasped_prob])`.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.n_vis = cfg.num_vis_tokens  # 100
        self.action_in = nn.Linear(cfg.action_dim, D)
        self.chunk_pos_embed = nn.Parameter(torch.randn(1, cfg.chunk_len, D) * 0.02)
        self.ctx_time_embed = nn.Parameter(torch.randn(1, cfg.context_len, 1, D) * 0.02)
        self.ctx_vis_slot_embed = nn.Parameter(torch.randn(1, 1, self.n_vis, D) * 0.02)
        self.ctx_pos_slot_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        self.time_embed = SinusoidalTimestepEmbedder(D)
        # Condition on [Top KP token, Wrist KP token, Current Static Pose token, P(grasped)]
        self.global_cond_proj = nn.Sequential(nn.Linear(3 * D + 1, D), nn.SiLU(), nn.Linear(D, D))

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

    def _encode_context_and_cond(
        self,
        Z_ctx: torch.Tensor,
        grasped_prob: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T_ctx, _, D = Z_ctx.shape
        # Pure visual history tokens across [t-2, t-1, t]: (B, T_ctx * 100, D)
        Z_vis_ctx = (
            Z_ctx[:, :, : self.n_vis] + self.ctx_time_embed[:, -T_ctx:] + self.ctx_vis_slot_embed
        ).reshape(B, T_ctx * self.n_vis, D)

        # Strictly current-frame static-pose token ONLY (slot 100; ZERO history, ZERO velocity!)
        z_pos_cur = Z_ctx[:, -1, self.n_vis]  # (B, D)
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
        ctx = torch.cat([Z_vis_ctx, pos_tok], dim=1)  # (B, T_ctx*100 + 1, D)

        # Explicit 14x14 Spatial-Softmax KP tokens (slot 98 = Top KP, slot 99 = Wrist KP)
        z_kp_top = Z_ctx[:, -1, self.n_vis - 2]
        z_kp_wrist = Z_ctx[:, -1, self.n_vis - 1]
        if grasped_prob is None:
            gp = torch.full((B, 1), 0.5, device=Z_ctx.device, dtype=Z_ctx.dtype)
        else:
            gp = grasped_prob.view(B, 1).to(Z_ctx.dtype)
        global_cond = self.global_cond_proj(torch.cat([z_kp_top, z_kp_wrist, z_pos_cur, gp], dim=-1))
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
        grasped_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx, global_cond = self._encode_context_and_cond(Z_ctx, grasped_prob=grasped_prob)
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
        grasped_prob: Optional[torch.Tensor] = None,
        steps: int = 8,
        method: str = "midpoint",
    ) -> torch.Tensor:
        """Integrate flow ODE from tau=0 -> 1 to sample action chunk (B, 16, 30).
        Precomputes cross-attention KV projections and global context once across all ODE steps!
        Also supports shared context Z_ctx of shape (1, T_ctx, 102, D) with noise of shape (K, 16, 30).
        """
        B = noise.shape[0]
        ctx, global_cond = self._encode_context_and_cond(Z_ctx, grasped_prob=grasped_prob)
        cached_kvs = [blk.precompute_kv(ctx) for blk in self.blocks]
        if global_cond.shape[0] == 1 and B > 1:
            global_cond = global_cond.expand(B, -1)

        A = noise
        dt = 1.0 / steps
        for i in range(steps):
            t0 = torch.full((B,), i * dt, device=A.device, dtype=torch.float32)
            v0 = self._forward_with_cached(A, t0, global_cond, cached_kvs)
            if method == "midpoint":
                t_mid = torch.full((B,), (i + 0.5) * dt, device=A.device, dtype=torch.float32)
                A_mid = A + 0.5 * dt * v0
                v_mid = self._forward_with_cached(A_mid, t_mid, global_cond, cached_kvs)
                A = A + dt * v_mid
            else:
                A = A + dt * v0
        return A


class LatentCriticsAndAuxHeads(nn.Module):
    """Dual-Branch Critic & Visual-Spatial Grounding Heads for Adroit Shadow Hand Relocate:
    - Pure-Visual Branch (strictly `Z[:, :100]`, ZERO proprio!):
      * `grasped_logit`: Pure-visual Ball-In-Hand classifier
      * `vis_value`, `vis_fail_logit`: Anti-exploitation pure-visual Critic
      * `spatial_world_pred` (6D): Top-view global `[ball_pos(3), target_pos(3)]`
      * `spatial_rel_pred` (6D): Close-up/wrist-view `[ball_rel_palm(3), target_rel_palm(3)]`
    - Full Branch (`Z[:, :102]`):
      * `value`, `fail_logit`, `a_idm` (30D inverse dynamics action)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D = cfg.latent_dim
        self.n_per_view = cfg.num_vis_tokens_per_view  # 49
        self.n_vis = cfg.num_vis_tokens  # 100

        # Pure-visual attention pooler (strictly Z[:, :100])
        self.vis_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.vis_nq = nn.LayerNorm(D)
        self.vis_nkv = nn.LayerNorm(D)
        self.vis_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.vis_out_norm = nn.LayerNorm(D)

        self.grasp_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.vis_value_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.vis_fail_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))

        # Top-View-Only Spatial Grounding Head -> [ball_pos(3), target_pos(3)] (6D)
        self.top_loc_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.top_loc_nq = nn.LayerNorm(D)
        self.top_loc_nkv = nn.LayerNorm(D)
        self.top_loc_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.spatial_world_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 6))

        # Close-Up/Wrist-Only Spatial Grounding Head -> [ball_rel_palm(3), target_rel_palm(3)] (6D)
        self.wr_loc_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.wr_loc_nq = nn.LayerNorm(D)
        self.wr_loc_nkv = nn.LayerNorm(D)
        self.wr_loc_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.spatial_rel_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 6))

        # Full-token attention pooler (all 102 tokens)
        self.full_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.full_nq = nn.LayerNorm(D)
        self.full_nkv = nn.LayerNorm(D)
        self.full_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.full_out_norm = nn.LayerNorm(D)

        self.value_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.fail_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.idm_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, cfg.action_dim))

    def pool_vis(self, Z: torch.Tensor) -> torch.Tensor:
        Z_vis = Z[:, : self.n_vis]
        q = self.vis_q.expand(Z.shape[0], -1, -1)
        out = q + self.vis_attn(self.vis_nq(q), self.vis_nkv(Z_vis))
        return self.vis_out_norm(out.squeeze(1))

    def pool_full(self, Z: torch.Tensor) -> torch.Tensor:
        q = self.full_q.expand(Z.shape[0], -1, -1)
        out = q + self.full_attn(self.full_nq(q), self.full_nkv(Z))
        return self.full_out_norm(out.squeeze(1))

    def forward(
        self, Z_t: torch.Tensor, Z_t1: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        B = Z_t.shape[0]
        zv = self.pool_vis(Z_t)
        zf = self.pool_full(Z_t)

        # Pure Top-View global localization readout (grid 0..48 + Top Spatial-Softmax KP token 98)
        pv = self.n_per_view
        Z_top = torch.cat([Z_t[:, :pv], Z_t[:, self.n_vis - 2 : self.n_vis - 1]], dim=1)
        qt = self.top_loc_q.expand(B, -1, -1)
        zt_pool = (qt + self.top_loc_attn(self.top_loc_nq(qt), self.top_loc_nkv(Z_top))).squeeze(1)
        spatial_world_pred = self.spatial_world_head(torch.cat([zt_pool, Z_t[:, self.n_vis - 2]], dim=-1))

        # Pure Wrist/Close-Up relative localization readout (grid 49..97 + Wrist Spatial-Softmax KP token 99)
        Z_wr = torch.cat([Z_t[:, pv : 2 * pv], Z_t[:, self.n_vis - 1 : self.n_vis]], dim=1)
        qw = self.wr_loc_q.expand(B, -1, -1)
        zw_pool = (qw + self.wr_loc_attn(self.wr_loc_nq(qw), self.wr_loc_nkv(Z_wr))).squeeze(1)
        spatial_rel_pred = self.spatial_rel_head(torch.cat([zw_pool, Z_t[:, self.n_vis - 1]], dim=-1))

        res = {
            "vis_pooled": zv,
            "pooled": zf,
            "grasped_logit": self.grasp_head(zv).squeeze(-1),
            "vis_value": torch.sigmoid(self.vis_value_head(zv).squeeze(-1)),
            "vis_fail_logit": self.vis_fail_head(zv).squeeze(-1),
            "spatial_world_pred": spatial_world_pred,
            "spatial_rel_pred": spatial_rel_pred,
            "value": torch.sigmoid(self.value_head(zf).squeeze(-1)),
            "fail_logit": self.fail_head(zf).squeeze(-1),
        }
        if Z_t1 is not None:
            zf1 = self.pool_full(Z_t1)
            res["a_idm"] = self.idm_head(torch.cat([zf, zf1], dim=-1))
        return res


class AdroitDINOJEPA(nn.Module):
    """Unified Pure-Transformer DINOv2-JEPA World-Action Model for 30-DoF Shadow Hand Relocate."""

    def __init__(self, cfg: Optional[ModelConfig] = None, pretrained_dino: bool = True):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.vis_encoder = DINOv2DualViewEncoder(self.cfg, pretrained=pretrained_dino)
        self.spatial_proj = SpatialGridProjector(self.cfg)
        self.predictor = MultiHorizonJEPAPredictor(self.cfg)
        self.policy_dit = FlowMatchingPolicyDiT(self.cfg)
        self.heads = LatentCriticsAndAuxHeads(self.cfg)

        self.register_buffer(
            "goal_latent", torch.zeros(self.cfg.num_latent_tokens, self.cfg.latent_dim)
        )
        self.register_buffer("goal_latent_valid", torch.tensor(False, dtype=torch.bool))

    def encode_frame(
        self, top_img: torch.Tensor, wrist_img: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_grid, wrist_grid = self.vis_encoder(top_img, wrist_img)
        return self.spatial_proj(top_grid, wrist_grid, proprio)

    def encode_sequence(
        self, top_imgs: torch.Tensor, wrist_imgs: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = top_imgs.shape[:2]
        top_flat = top_imgs.reshape(B * T, *top_imgs.shape[2:])
        wrist_flat = wrist_imgs.reshape(B * T, *wrist_imgs.shape[2:])
        prop_flat = proprio.reshape(B * T, proprio.shape[-1])
        H_flat, Z_flat = self.encode_frame(top_flat, wrist_flat, prop_flat)
        N_tok, D = Z_flat.shape[1], Z_flat.shape[2]
        return H_flat.reshape(B, T, N_tok, D), Z_flat.reshape(B, T, N_tok, D)

    def predict_fine(self, Z_in: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.predictor.forward_fine(Z_in, actions)

    def predict_macro(self, Z_ctx: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        return self.predictor.forward_macro(Z_ctx, action_chunk)

    def eval_heads(
        self, Z_t: torch.Tensor, Z_t1: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        return self.heads(Z_t, Z_t1)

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
