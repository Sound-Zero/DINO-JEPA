"""PiPER-LeWAM v2 (~41.2M Pure-Transformer DINOv2-JEPA World-Action Model).

Upgrades over v1:
1. Pretrained DINOv2-S/14 Visual Backbone (22.1M Pure Vision Transformer; blocks 0..7 frozen for
   Sim2Real geometric invariance, top 4 blocks 8..11 + norm fine-tuned end-to-end with JEPA!).
2. 2D-Topography-Preserving Spatial Grid Bottleneck (14x14 -> 4x4 = 16 Overhead spatial tokens +
   16 Wrist spatial tokens + 1 Proprioception token = 33 structured tokens, zero proprio leakage
   into the 32 visual tokens `Z_vis`!).
3. Multi-Horizon AdaLN-Zero Block-Causal JEPA Predictor (V-JEPA 2-AC + H-JEPA, 6L, D=256, H=4)
   operating over all 33 tokens (fine dt=1 rollout + macro dT=16 chunk jump).
4. Flow-Matching Action-Chunking DiT Policy (4L Cross-Attn AdaLN-Zero DiT) with explicit
   visual-only coated-side-UP conditioning so flip vs. direct modes never confuse!
5. Visual-Only Grounded Critics (`vis_value`, `vis_fail`, `coated_up` strictly on `Z_vis`) +
   Full Critics (`value`, `fail`, `idm` on `Z_t`) — eliminating empty-gripper Critic exploitation!
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_blocks import (
    AdaLNZeroBlock,
    CrossAdaLNZeroDiTBlock,
    MultiHeadAttention,
    SinusoidalTimestepEmbedder,
    ViTBlock,
    build_1d_rope,
)


@dataclass
class ModelConfig:
    img_size: int = 192
    dino_img_size: int = 196  # 14 * 14 patches for DINOv2-S/14
    vit_dim: int = 384
    freeze_dino_blocks: int = 8  # Freeze blocks 0..7, finetune top 4 blocks 8..11
    # Spatial grid bottleneck & JEPA latent space
    spatial_grid: int = 7  # Lossless 2x2 Swin patch-merging: 14x14 -> 7x7 = 49 tokens/view + 2 Spatial-Softmax KP tokens = 100 vis + 2 proprio (pos, vel) = 102
    num_kp: int = 16  # 14x14 differentiable 2D Spatial-Softmax keypoints per view
    latent_dim: int = 256
    spatial_mixer_depth: int = 2
    spatial_heads: int = 4
    proprio_dim: int = 22
    # Anti-copycat causal-confusion guard for Flow-Matching Policy DiT
    policy_prop_noise_std: float = 0.25
    policy_prop_drop_prob: float = 0.20
    # Predictor (6L over 102 tokens)
    pred_depth: int = 6
    pred_heads: int = 4
    pred_dropout: float = 0.08
    # Action chunking & Flow-Matching DiT
    action_dim: int = 7
    chunk_len: int = 16
    context_len: int = 3
    policy_depth: int = 6
    policy_heads: int = 4
    policy_dropout: float = 0.03
    proj_hidden: int = 1024

    @property
    def num_vis_tokens_per_view(self) -> int:
        return self.spatial_grid * self.spatial_grid

    @property
    def num_vis_tokens(self) -> int:
        # 49 top grid + 49 wrist grid + 1 top Spatial-Softmax KP token + 1 wrist Spatial-Softmax KP token = 100
        return 2 * self.num_vis_tokens_per_view + 2

    @property
    def num_latent_tokens(self) -> int:
        # 100 visual + 1 static pose token (slot 100, NO vel!) + 1 velocity token (slot 101) = 102
        return self.num_vis_tokens + 2


def _load_dinov2_vits14() -> nn.Module:
    """Load DINOv2-S/14 preferring local torch.hub cache for zero-latency offline loading."""
    hub_dir = Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main"
    if hub_dir.exists():
        return torch.hub.load(str(hub_dir), "dinov2_vits14", source="local", verbose=False)
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)


class DINOv2DualViewEncoder(nn.Module):
    """Shared DINOv2-S/14 Pure-Transformer encoder for Overhead + Wrist RGB."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.dino = _load_dinov2_vits14()
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._configure_freezing(cfg.freeze_dino_blocks)

    def _configure_freezing(self, freeze_blocks: int):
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
        """Batch both views through shared DINOv2-S/14 -> (N, 14, 14, 384) each."""
        N = top_imgs.shape[0]
        both = torch.cat([top_imgs, wrist_imgs], dim=0)
        sz = self.cfg.dino_img_size
        if both.shape[-2] != sz or both.shape[-1] != sz:
            both = F.interpolate(both, size=(sz, sz), mode="bilinear", align_corners=False)
        x = (both - self.img_mean) / self.img_std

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
    """Full-Rank 2D-Topography-Preserving Bottleneck (v5: Swin 7x7 + 14x14 Spatial-Softmax + Split Pos/Vel):
    - Merges 14x14 DINOv2 grid -> 7x7 (49 spatial tokens/view) via lossless 2x2 quadrant concat + 2D coords.
    - Extracts 2 explicit 14x14 Spatial-Softmax Keypoint Tokens (slot 98 = Overhead KP, slot 99 = Wrist KP)
      providing sub-pixel (u, v) localization straight into Z_vis and PolicyDiT AdaLN!
    - Uses pure LayerNorm (ZERO BatchNorm1d -> zero train/eval stat drift in Stage-2 Online RL!).
    - Appends split Static-Pose token (slot 100: [q, grip, tcp_pos, tcp_rot6d], ZERO velocity!) and
      Velocity token (slot 101: [qd]) -> 102 tokens Z_t (100 pure visual + 2 proprio).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.grid = cfg.spatial_grid
        self.n_grid_vis = 2 * self.grid * self.grid  # 98
        self.n_vis = cfg.num_vis_tokens  # 100

        g14 = cfg.dino_img_size // 14
        self.use_swin_merge = g14 == (2 * self.grid)
        in_dim = (4 * cfg.vit_dim) if self.use_swin_merge else cfg.vit_dim
        # Append explicit 2D normalized coordinates (u, v) to every spatial cell before projection!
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

        # Split proprioception: Static Pose (16D: q[0:6], grip[12:13], tcp[13:16], rot6d[16:22]) vs Velocity (6D: qd[6:12])
        self.pos_enc = nn.Sequential(
            nn.Linear(16, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.vel_enc = nn.Sequential(
            nn.Linear(6, D),
            nn.LayerNorm(D),
            nn.GELU(approximate="tanh"),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.slot_embed = nn.Parameter(torch.randn(1, cfg.num_latent_tokens, D) * 0.02)

        # Residual LayerNorm MLP projector (preserves full rank without BatchNorm train/eval mismatch!)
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
            _, H, W, C = grid_feats.shape
            x00 = grid_feats[:, 0::2, 0::2, :]
            x01 = grid_feats[:, 0::2, 1::2, :]
            x10 = grid_feats[:, 1::2, 0::2, :]
            x11 = grid_feats[:, 1::2, 1::2, :]
            merged = torch.cat([x00, x01, x10, x11], dim=-1).reshape(N, self.grid * self.grid, 4 * C)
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
        kp_top = self.top_kp(top_grid).unsqueeze(1)        # (N, 1, D)
        kp_wrist = self.wrist_kp(wrist_grid).unsqueeze(1)  # (N, 1, D)
        vis_base = torch.cat([vis_grid_base, kp_top, kp_wrist], dim=1)  # (N, 100, D)

        vis = vis_base + self.vis_pos_embed
        for blk in self.vis_mixer:
            vis = blk(vis)
        # Residual anchor to raw orthogonal-projected DINOv2 + Spatial-Softmax KP features!
        H_vis = self.vis_out_norm(vis + 0.5 * vis_base)

        # Static pose (16D, NO velocity) & Velocity (6D)
        prop_static = torch.cat([proprio[:, :6], proprio[:, 12:]], dim=-1)
        prop_vel = proprio[:, 6:12]
        H_pos = self.pos_enc(prop_static).unsqueeze(1)
        H_vel = self.vel_enc(prop_vel).unsqueeze(1)

        H = torch.cat([H_vis, H_pos, H_vel], dim=1) + self.slot_embed  # (N, 102, D)
        Z = self.final_norm(H + self.proj_mlp(self.proj_norm(H)))
        return H, Z


class MultiHorizonJEPAPredictor(nn.Module):
    """V-JEPA 2-AC + H-JEPA AdaLN-Zero Block-Causal Transformer Predictor over 33 spatial+proprio tokens."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.latent_dim
        self.num_tokens = cfg.num_latent_tokens

        self.slot_embed = nn.Parameter(torch.randn(1, 1, self.num_tokens, D) * 0.02)
        self.horizon_embed = nn.Parameter(torch.randn(2, D) * 0.02)
        self.fine_action_enc = nn.Sequential(nn.Linear(cfg.action_dim, D), nn.SiLU(), nn.Linear(D, D))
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
                AdaLNZeroBlock(
                    D, cfg.pred_heads, cond_dim=D, mlp_ratio=4.0, dropout=cfg.pred_dropout
                )
                for _ in range(cfg.pred_depth)
            ]
        )
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(D, D)

    def _block_causal_mask_and_rope(
        self, T: int, device: torch.device
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        N_tok = self.num_tokens
        t_idx = torch.arange(T, device=device).repeat_interleave(N_tok)
        mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
        rope = build_1d_rope(t_idx, self.cfg.latent_dim // self.cfg.pred_heads)
        return mask, rope

    def forward_fine(self, Z_in: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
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
    """Anti-Copycat Conditional Flow-Matching Action-Chunking DiT:
    - Cross-attends to ALL 3x100=300 visual tokens (Overhead + Wrist 7x7 grids + 14x14 Spatial-Softmax KP tokens)
      PLUS strictly 1 current-frame static-pose token (slot 100) — ZERO [t-2, t-1] proprio history, ZERO velocity!
    - During training, applies stochastic noise & dropout to the static-pose token so velocity extrapolation
      is mathematically impossible and 100% of approach/pre-grasp frames train visual servoing!
    - Global AdaLN condition uses [Top Spatial-Softmax KP, Wrist Spatial-Softmax KP, Current Static Pose, P(coated_up)].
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
        # Condition on [Top KP token, Wrist KP token, Current Static Pose token, P(coated_up)]!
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

    def forward(
        self,
        A_tau: torch.Tensor,
        tau: torch.Tensor,
        Z_ctx: torch.Tensor,
        coated_up_prob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
                keep_mask = (torch.rand(B, 1, device=Z_ctx.device) >= self.cfg.policy_prop_drop_prob).to(z_pos_cur.dtype)
                z_pos_cur = z_pos_cur * keep_mask

        pos_tok = (z_pos_cur.unsqueeze(1) + self.ctx_pos_slot_embed)  # (B, 1, D)
        ctx = torch.cat([Z_vis_ctx, pos_tok], dim=1)  # (B, T_ctx*100 + 1, D)

        # Explicit 14x14 Spatial-Softmax KP tokens (slot 98 = Overhead KP, slot 99 = Wrist KP)
        z_kp_top = Z_ctx[:, -1, self.n_vis - 2]
        z_kp_wrist = Z_ctx[:, -1, self.n_vis - 1]
        if coated_up_prob is None:
            cup = torch.full((B, 1), 0.5, device=Z_ctx.device, dtype=Z_ctx.dtype)
        else:
            cup = coated_up_prob.view(B, 1).to(Z_ctx.dtype)
        cond = self.time_embed(tau) + self.global_cond_proj(
            torch.cat([z_kp_top, z_kp_wrist, z_pos_cur, cup], dim=-1)
        )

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
        coated_up_prob: Optional[torch.Tensor] = None,
        steps: int = 8,
        method: str = "midpoint",
    ) -> torch.Tensor:
        B = noise.shape[0]
        A = noise
        dt = 1.0 / steps
        for i in range(steps):
            t0 = torch.full((B,), i * dt, device=A.device, dtype=torch.float32)
            v0 = self.forward(A, t0, Z_ctx, coated_up_prob=coated_up_prob)
            if method == "midpoint":
                t_mid = torch.full((B,), (i + 0.5) * dt, device=A.device, dtype=torch.float32)
                A_mid = A + 0.5 * dt * v0
                v_mid = self.forward(A_mid, t_mid, Z_ctx, coated_up_prob=coated_up_prob)
                A = A + dt * v_mid
            else:
                A = A + dt * v0
        return A


class LatentCriticsAndAuxHeads(nn.Module):
    """Dual-Branch Critic & Visual-Spatial Grounding Heads (v5):
    - Visual-Only Branch (strictly on Z[:, :100], ZERO proprioception!):
      - coated_up_logit, vis_value, vis_fail_logit (anti-exploitation Critic)
      - grasp_world_pred (9D: Overhead-only B4-R 3D pos + 6D orientation!)
      - grasp_rel_wrist_pred (3D: Wrist-only relative visual-servoing vector to B4-R!)
    - Full Branch (on all 102 tokens):
      - value, fail_logit, and inverse dynamics a_idm.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D = cfg.latent_dim
        self.n_per_view = cfg.num_vis_tokens_per_view  # 49
        self.n_vis = cfg.num_vis_tokens  # 100

        # Visual-only attention pooler
        self.vis_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.vis_nq = nn.LayerNorm(D)
        self.vis_nkv = nn.LayerNorm(D)
        self.vis_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.vis_out_norm = nn.LayerNorm(D)

        self.orient_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.vis_value_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))
        self.vis_fail_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, 1))

        # Overhead-Only Spatial Grounding Head -> B4-R 3D world pose + 6D orientation (9D)
        self.top_loc_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.top_loc_nq = nn.LayerNorm(D)
        self.top_loc_nkv = nn.LayerNorm(D)
        self.top_loc_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.grasp_world_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 9))

        # Wrist-Only Visual Servoing Grounding Head -> B4-R 3D relative vector in wrist frame (3D)
        self.wr_loc_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.wr_loc_nq = nn.LayerNorm(D)
        self.wr_loc_nkv = nn.LayerNorm(D)
        self.wr_loc_attn = MultiHeadAttention(D, cfg.spatial_heads, qk_norm=True)
        self.grasp_rel_wrist_head = nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 3))

        # Full-token attention pooler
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

        # Pure Overhead localization readout (grid 0..48 + Spatial-Softmax KP token 98)
        pv = self.n_per_view
        Z_top = torch.cat([Z_t[:, :pv], Z_t[:, self.n_vis - 2 : self.n_vis - 1]], dim=1)
        qt = self.top_loc_q.expand(B, -1, -1)
        zt_pool = (qt + self.top_loc_attn(self.top_loc_nq(qt), self.top_loc_nkv(Z_top))).squeeze(1)
        grasp_world_pred = self.grasp_world_head(torch.cat([zt_pool, Z_t[:, self.n_vis - 2]], dim=-1))

        # Pure Wrist visual-servoing readout (grid 49..97 + Spatial-Softmax KP token 99)
        Z_wr = torch.cat([Z_t[:, pv : 2 * pv], Z_t[:, self.n_vis - 1 : self.n_vis]], dim=1)
        qw = self.wr_loc_q.expand(B, -1, -1)
        zw_pool = (qw + self.wr_loc_attn(self.wr_loc_nq(qw), self.wr_loc_nkv(Z_wr))).squeeze(1)
        grasp_rel_wrist_pred = self.grasp_rel_wrist_head(torch.cat([zw_pool, Z_t[:, self.n_vis - 1]], dim=-1))

        res = {
            "vis_pooled": zv,
            "pooled": zf,
            "coated_up_logit": self.orient_head(zv).squeeze(-1),
            "vis_value": torch.sigmoid(self.vis_value_head(zv).squeeze(-1)),
            "vis_fail_logit": self.vis_fail_head(zv).squeeze(-1),
            "grasp_world_pred": grasp_world_pred,
            "grasp_rel_wrist_pred": grasp_rel_wrist_pred,
            "value": torch.sigmoid(self.value_head(zf).squeeze(-1)),
            "fail_logit": self.fail_head(zf).squeeze(-1),
        }
        if Z_t1 is not None:
            zf1 = self.pool_full(Z_t1)
            res["a_idm"] = self.idm_head(torch.cat([zf, zf1], dim=-1))
        return res


class PiPERLeWAM(nn.Module):
    """Unified Pure-Transformer DINOv2-JEPA World-Action Model for PiPER Bracket Manipulation."""

    def __init__(self, cfg: Optional[ModelConfig] = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.vis_encoder = DINOv2DualViewEncoder(self.cfg)
        self.qformer_proj = SpatialGridProjector(self.cfg)
        self.predictor = MultiHorizonJEPAPredictor(self.cfg)
        self.policy_dit = FlowMatchingPolicyDiT(self.cfg)
        self.heads = LatentCriticsAndAuxHeads(self.cfg)

        self.register_buffer(
            "goal_latent_up", torch.zeros(self.cfg.num_latent_tokens, self.cfg.latent_dim)
        )
        self.register_buffer("goal_latent_valid", torch.tensor(False))

    def encode_frame(
        self, top_img: torch.Tensor, wrist_img: torch.Tensor, proprio: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_grid, wrist_grid = self.vis_encoder(top_img, wrist_img)
        return self.qformer_proj(top_grid, wrist_grid, proprio)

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
            "spatial_proj": sum(p.numel() for p in self.qformer_proj.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "policy_dit": sum(p.numel() for p in self.policy_dit.parameters()),
            "heads": sum(p.numel() for p in self.heads.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
            "trainable_total": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
