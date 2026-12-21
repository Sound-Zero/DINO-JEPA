"""Pure-Transformer building blocks for Adroit-Pen DINO-JEPA v5 (24-DoF Shadow Hand Pen Spinning).

Zero BatchNorm anywhere (strict LayerNorm + QK-Norm throughout):
- 1D Temporal RoPE & 2D Axial RoPE
- Multi-Head Attention with QK-Norm backed by PyTorch SDPA (FlashAttention) + KV caching
- Pre-LN ViT blocks (2L cross-view spatial mixer)
- AdaLN-Zero Block-Causal JEPA Predictor blocks (Multi-Horizon World Model)
- AdaLN-Zero Cross-Attention DiT blocks (Flow-Matching Action Chunking)
- Sinusoidal continuous embedder (flow time tau & horizon embeddings)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, L, head_dim)."""
    return (x * cos) + (_rotate_half(x) * sin)


def build_1d_rope(
    positions: torch.Tensor,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 1D RoPE cos/sin tensors of shape (1, 1, L, head_dim)."""
    assert head_dim % 2 == 0, f"1D-RoPE requires even head_dim, got {head_dim}"
    freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (L, head_dim // 2)
    cos = angles.cos().repeat_interleave(2, dim=-1)  # (L, head_dim)
    sin = angles.sin().repeat_interleave(2, dim=-1)  # (L, head_dim)
    return cos[None, None, :, :], sin[None, None, :, :]


def build_2d_rope(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    device: torch.device,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build axial 2D-RoPE for a (grid_h, grid_w) patch grid: (1, 1, H*W, head_dim)."""
    assert head_dim % 4 == 0, f"2D-RoPE requires head_dim % 4 == 0, got {head_dim}"
    half_dim = head_dim // 2
    ys = torch.arange(grid_h, device=device, dtype=torch.float32)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cos_y, sin_y = build_1d_rope(gy.reshape(-1), half_dim, theta=theta)
    cos_x, sin_x = build_1d_rope(gx.reshape(-1), half_dim, theta=theta)
    cos = torch.cat([cos_y, cos_x], dim=-1)
    sin = torch.cat([sin_y, sin_x], dim=-1)
    return cos, sin


class SinusoidalTimestepEmbedder(nn.Module):
    """Continuous scalar (e.g., flow time tau in [0, 1] or horizon k) -> sinusoidal + MLP embedding."""

    def __init__(self, hidden_size: int, freq_dim: int = 128, scale: float = 100.0):
        super().__init__()
        self.freq_dim = freq_dim
        self.scale = scale
        half = freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().unsqueeze(-1) * self.freqs.to(t.device).unsqueeze(0) * self.scale
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x


class MultiHeadAttention(nn.Module):
    """Self- or Cross-Attention with QK-Norm backed by PyTorch SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kv_dim: Optional[int] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        qk_norm: bool = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        kv_dim = dim if kv_dim is None else kv_dim

        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(kv_dim, dim, bias=True)
        self.v_proj = nn.Linear(kv_dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()

    def project_kv(self, kv_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-project and QK-norm key/value tensors for reuse across ODE steps."""
        B, Lk, _ = kv_in.shape
        k = self.k_proj(kv_in).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(k)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        q = self.q_proj(q_in).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if cached_kv is not None:
            k, v = cached_kv
            if k.shape[0] != B:
                k = k.expand(B, -1, -1, -1)
                v = v.expand(B, -1, -1, -1)
        else:
            kv = q_in if kv_in is None else kv_in
            Lk = kv.shape[1]
            k = self.k_proj(kv).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(kv).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_norm(k)

        if rope is not None:
            cos, sin = rope
            cos = cos.to(dtype=q.dtype)
            sin = sin.to(dtype=q.dtype)
            q = apply_rope(q, cos, sin)
            if kv_in is None and cached_kv is None:
                k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.dim)
        return self.proj_drop(self.out_proj(out))

    def forward_self_with_kv_out(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run self-attention and also return RoPE-applied `(k, v)` for prefix-KV caching."""
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            cos = cos.to(dtype=q.dtype)
            sin = sin.to(dtype=q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.proj_drop(self.out_proj(out)), (k, v)

    def forward_with_prefix_kv(
        self,
        x_cur: torch.Tensor,
        prefix_kv: tuple[torch.Tensor, torch.Tensor],
        rope_cur: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        repeat_factor: int = 1,
    ) -> torch.Tensor:
        """Attend `x_cur` over `[prefix_kv, self_kv]` using unmasked FlashAttention SDPA."""
        B, L, _ = x_cur.shape
        q = self.q_norm(self.q_proj(x_cur).view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        k_cur = self.k_norm(self.k_proj(x_cur).view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
        v_cur = self.v_proj(x_cur).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        if rope_cur is not None:
            cos, sin = rope_cur
            cos = cos.to(dtype=q.dtype)
            sin = sin.to(dtype=q.dtype)
            q = apply_rope(q, cos, sin)
            k_cur = apply_rope(k_cur, cos, sin)

        k_pre, v_pre = prefix_kv
        if k_pre.shape[0] != B:
            if k_pre.shape[0] == 1:
                k_pre = k_pre.expand(B, -1, -1, -1)
                v_pre = v_pre.expand(B, -1, -1, -1)
            else:
                k_pre = k_pre.repeat_interleave(repeat_factor, dim=0)
                v_pre = v_pre.repeat_interleave(repeat_factor, dim=0)

        k_all = torch.cat([k_pre, k_cur], dim=2)
        v_all = torch.cat([v_pre, v_cur], dim=2)
        out = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.proj_drop(self.out_proj(out))


class ViTBlock(nn.Module):
    """Pre-LN Transformer block with QK-Norm and optional RoPE."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor, rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope=rope)
        x = x + self.mlp(self.norm2(x))
        return x


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class AdaLNZeroBlock(nn.Module):
    """AdaLN-Zero Transformer block for the Multi-Horizon Block-Causal JEPA Predictor.
    Supports per-token conditioning cond of shape (B, L, cond_dim) or global (B, 1, cond_dim).
    Final modulation layer is strictly zero-initialized.
    """

    def __init__(self, dim: int, num_heads: int, cond_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.08):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(_modulate(self.norm1(x), shift_msa, scale_msa), attn_mask=attn_mask, rope=rope)
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

    def forward_prefix_with_kv(
        self,
        x_hist: torch.Tensor,
        cond_hist: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass on causal history prefix `[t-2, t-1]` returning updated `x_hist` & cached `(k, v)`."""
        if cond_hist.ndim == 2:
            cond_hist = cond_hist.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond_hist).chunk(
            6, dim=-1
        )
        attn_out, kv = self.attn.forward_self_with_kv_out(
            _modulate(self.norm1(x_hist), shift_msa, scale_msa), attn_mask=attn_mask, rope=rope
        )
        x_hist = x_hist + gate_msa * attn_out
        x_hist = x_hist + gate_mlp * self.mlp(_modulate(self.norm2(x_hist), shift_mlp, scale_mlp))
        return x_hist, kv

    def forward_with_prefix_kv(
        self,
        x_cur: torch.Tensor,
        cond_cur: torch.Tensor,
        prefix_kv: tuple[torch.Tensor, torch.Tensor],
        rope_cur: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        repeat_factor: int = 1,
    ) -> torch.Tensor:
        """Forward pass on final frame `t` attending over cached history `prefix_kv` + self `t`."""
        if cond_cur.ndim == 2:
            cond_cur = cond_cur.unsqueeze(1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond_cur).chunk(
            6, dim=-1
        )
        attn_out = self.attn.forward_with_prefix_kv(
            _modulate(self.norm1(x_cur), shift_msa, scale_msa),
            prefix_kv=prefix_kv,
            rope_cur=rope_cur,
            repeat_factor=repeat_factor,
        )
        x_cur = x_cur + gate_msa * attn_out
        x_cur = x_cur + gate_mlp * self.mlp(_modulate(self.norm2(x_cur), shift_mlp, scale_mlp))
        return x_cur


class CrossAdaLNZeroDiTBlock(nn.Module):
    """AdaLN-Zero Self-Attn + Cross-Attn (to JEPA latent context) + MLP block for Flow-Matching Action DiT."""

    def __init__(self, dim: int, num_heads: int, cond_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.03):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm_cross_q = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_cross_kv = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, dropout=dropout)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 9 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def precompute_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cross_attn.project_kv(self.norm_cross_kv(context))

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor],
        cond: torch.Tensor,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        (
            shift_sa,
            scale_sa,
            gate_sa,
            shift_ca,
            scale_ca,
            gate_ca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(cond).chunk(9, dim=-1)

        x = x + gate_sa * self.self_attn(_modulate(self.norm1(x), shift_sa, scale_sa))
        if cached_kv is not None:
            x = x + gate_ca * self.cross_attn(
                _modulate(self.norm_cross_q(x), shift_ca, scale_ca),
                cached_kv=cached_kv,
            )
        else:
            x = x + gate_ca * self.cross_attn(
                _modulate(self.norm_cross_q(x), shift_ca, scale_ca),
                self.norm_cross_kv(context),
            )
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
