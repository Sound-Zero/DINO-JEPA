"""Zero-BatchNorm, bf16-safe Transformer building blocks for DexJoCo DINO-JEPA v6.

Components:
- `RMSNorm`: strictly fp32 variance RMS normalization (zero BatchNorm, bf16-safe).
- `SwiGLU`: gated linear unit FFN (`F.silu(gate) * up`) with clean bf16 dynamics.
- `LoRALinear` & `inject_lora_dinov2`: rank-`r` LoRA adapter with strictly zero-init B
  (exact mathematical identity at initialization) for DINOv2 blocks `8..11` (`qkv`, `proj`).
- `SpatialSoftmax2D`: strictly fp32 differentiable 2D spatial softmax over `16x16` wrist
  patch grids producing `num_out_tokens` keypoint tokens from `num_kp=32` keypoints.
- `RoPE2D`: relative 2D axial rotary positional embeddings for `ego` `8x8` grid (zero
  absolute coordinate concatenation -> exact coordinate-origin shift invariance!).
- `Factorized2DRoPE`: Coordi-pi interleaved bimanual DiT RoPE splitting `head_dim=64` into
  `[32d sequence index, 32d control timestep]`.
- `MultiHeadAttention`: QK-RMSNorm SDPA attention with KV precomputation & prefix-KV caching.
- `ViTBlock`, `CrossViewFiLMBlock`, `AdaLNBlock`: zero-BN, bf16-safe AdaLN-Zero blocks
  supporting both Tokenized Action-Conditioned Multi-Horizon JEPA and Coordi-pi Flow DiT.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """bf16-safe Root Mean Square Layer Normalization (strictly fp32 variance, zero BatchNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(x.dtype)
        if self.weight is not None:
            out = out * self.weight.to(x.dtype)
        return out


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (`F.silu(gate) * up`), bf16-safe."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        if hidden_dim is None:
            raw_hidden = int(2.0 * dim * mlp_ratio / 3.0)
            hidden_dim = max(32, ((raw_hidden + 31) // 32) * 32)
        self.hidden_dim = hidden_dim
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        h = F.silu(gate) * val
        if self.training:
            h = self.drop1(h)
        out = self.w3(h)
        if self.training:
            out = self.drop2(out)
        return out


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around a frozen `nn.Linear` (`r=8, alpha=16`, zero-init B).

    Starts as an EXACT mathematical identity perturbation (`lora_B.weight == 0`).
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(self.r, 1))

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Linear(self.in_features, self.r, bias=False)
        self.lora_B = nn.Linear(self.r, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.bypass_lora: bool = False

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.bypass_lora:
            return base_out
        lora_in = self.drop(x) if self.training else x
        delta = self.lora_B(self.lora_A(lora_in)) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora_dinov2(
    dino: nn.Module,
    start_block: int = 8,
    r: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> int:
    """Freeze ALL base DINOv2 weights and inject LoRA onto `qkv` & `proj` of blocks `start_block..end`.

    Returns:
        Number of `LoRALinear` adapters injected.
    """
    for p in dino.parameters():
        p.requires_grad_(False)

    n_injected = 0
    blocks = getattr(dino, "blocks", [])
    for idx in range(max(0, int(start_block)), len(blocks)):
        blk = blocks[idx]
        attn = getattr(blk, "attn", None)
        if attn is None:
            continue
        for attr in ("qkv", "proj"):
            layer = getattr(attn, attr, None)
            if isinstance(layer, nn.Linear) and not isinstance(layer, LoRALinear):
                setattr(attn, attr, LoRALinear(layer, r=r, alpha=alpha, dropout=dropout))
                n_injected += 1
    return n_injected


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to `x` of shape `(B, H, L, head_dim)`."""
    return (x * cos) + (_rotate_half(x) * sin)


def build_1d_rope(
    positions: torch.Tensor,
    head_dim: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 1D RoPE `(cos, sin)` tensors of shape `(1, 1, L, head_dim)` in fp32."""
    assert head_dim % 2 == 0, f"1D-RoPE requires even head_dim, got {head_dim}"
    freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.float().unsqueeze(-1) * freqs.unsqueeze(0)
    cos = angles.cos().repeat_interleave(2, dim=-1)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    return cos[None, None, :, :], sin[None, None, :, :]


def build_2d_rope(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    device: torch.device,
    theta: float = 10000.0,
    offset_y: float = 0.0,
    offset_x: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build relative axial 2D-RoPE for a `(grid_h, grid_w)` grid: `(1, 1, H*W, head_dim)`."""
    assert head_dim % 4 == 0, f"2D-RoPE requires head_dim % 4 == 0, got {head_dim}"
    half_dim = head_dim // 2
    ys = torch.arange(grid_h, device=device, dtype=torch.float32) + float(offset_y)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32) + float(offset_x)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    cos_y, sin_y = build_1d_rope(gy.reshape(-1), half_dim, theta=theta)
    cos_x, sin_x = build_1d_rope(gx.reshape(-1), half_dim, theta=theta)
    return torch.cat([cos_y, cos_x], dim=-1), torch.cat([sin_y, sin_x], dim=-1)


class RoPE2D(nn.Module):
    """Relative 2D axial RoPE for `ego` `8x8` spatial grid (ZERO absolute coordinate bias!)."""

    def __init__(self, grid_h: int = 8, grid_w: int = 8, head_dim: int = 64, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 4 == 0, f"RoPE2D requires head_dim % 4 == 0, got {head_dim}"
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        cos, sin = build_2d_rope(self.grid_h, self.grid_w, self.head_dim, device=torch.device("cpu"), theta=self.theta)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def get_cos_sin(
        self,
        device: torch.device,
        dtype: torch.dtype,
        offset_y: float = 0.0,
        offset_x: float = 0.0,
        num_extra_tokens: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if offset_y == 0.0 and offset_x == 0.0:
            cos = self.cos_cached.to(device=device, dtype=dtype)
            sin = self.sin_cached.to(device=device, dtype=dtype)
        else:
            cos, sin = build_2d_rope(
                self.grid_h,
                self.grid_w,
                self.head_dim,
                device=device,
                theta=self.theta,
                offset_y=offset_y,
                offset_x=offset_x,
            )
            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)
        if num_extra_tokens > 0:
            pad_cos = torch.ones((1, 1, num_extra_tokens, self.head_dim), device=device, dtype=dtype)
            pad_sin = torch.zeros((1, 1, num_extra_tokens, self.head_dim), device=device, dtype=dtype)
            cos = torch.cat([cos, pad_cos], dim=2)
            sin = torch.cat([sin, pad_sin], dim=2)
        return cos, sin


class Factorized2DRoPE(nn.Module):
    """Factorized 2D RoPE for Coordi-pi Interleaved Bimanual Action-Chunking DiT.

    Splits `head_dim` (default 64) cleanly into two equal rotary subspaces:
    - First `head_dim // 2` (32d): token sequence index `s in {0, ..., L-1}`
    - Second `head_dim // 2` (32d): control timestep `t in {0, ..., H-1}`
      * Single-arm (`L=32`): `s = [0, 1, ..., 31]`, `t = [0, 1, ..., 31]`
      * Bimanual (`L=64`, `[R_0, L_0, ..., R_31, L_31]`):
        `s = [0, 1, 2, 3, ..., 63]`, `t = [0, 0, 1, 1, ..., 31, 31]`
    """

    def __init__(
        self,
        chunk_len: int = 32,
        bimanual: bool = False,
        head_dim: int = 64,
        theta_seq: float = 10000.0,
        theta_time: float = 10000.0,
    ):
        super().__init__()
        assert head_dim % 4 == 0, f"Factorized2DRoPE requires head_dim % 4 == 0, got {head_dim}"
        self.chunk_len = int(chunk_len)
        self.bimanual = bool(bimanual)
        self.num_arms = 2 if self.bimanual else 1
        self.seq_len = self.chunk_len * self.num_arms
        self.head_dim = int(head_dim)
        half = self.head_dim // 2

        seq_idx = torch.arange(self.seq_len, dtype=torch.float32)
        time_idx = torch.arange(self.chunk_len, dtype=torch.float32).repeat_interleave(self.num_arms)

        cos_s, sin_s = build_1d_rope(seq_idx, half, theta=theta_seq)
        cos_t, sin_t = build_1d_rope(time_idx, half, theta=theta_time)
        self.register_buffer("cos_cached", torch.cat([cos_s, cos_t], dim=-1), persistent=False)
        self.register_buffer("sin_cached", torch.cat([sin_s, sin_t], dim=-1), persistent=False)

    def get_cos_sin(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_cached.to(device=device, dtype=dtype),
            self.sin_cached.to(device=device, dtype=dtype),
        )


class SpatialSoftmax2D(nn.Module):
    """Strictly fp32 Differentiable 2D Spatial Softmax over full `16x16` wrist patch grid.

    Extracts `num_kp=32` 2D spatial keypoints and groups them into `num_out_tokens=4`
    compact keypoint tokens `(N, num_out_tokens, out_dim)`.
    """

    def __init__(
        self,
        in_dim: int,
        num_kp: int = 32,
        out_dim: int = 256,
        grid_hw: int = 16,
        num_out_tokens: int = 4,
    ):
        super().__init__()
        assert num_kp % num_out_tokens == 0, f"num_kp ({num_kp}) must be divisible by num_out_tokens ({num_out_tokens})"
        self.in_dim = int(in_dim)
        self.num_kp = int(num_kp)
        self.out_dim = int(out_dim)
        self.grid_hw = int(grid_hw)
        self.num_out_tokens = int(num_out_tokens)
        self.kp_per_token = self.num_kp // self.num_out_tokens

        self.logits = nn.Linear(in_dim, num_kp)
        self.log_temp = nn.Parameter(torch.zeros(1))

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_hw, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, grid_hw, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("grid_x", xs.reshape(1, 1, -1), persistent=False)
        self.register_buffer("grid_y", ys.reshape(1, 1, -1), persistent=False)

        tok_in = 2 * self.kp_per_token + in_dim
        self.out_proj = nn.Sequential(
            nn.Linear(tok_in, out_dim),
            RMSNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            RMSNorm(out_dim),
        )
        self.token_embed = nn.Parameter(torch.randn(1, num_out_tokens, out_dim) * 0.02)

    def forward(self, grid_feats: torch.Tensor) -> torch.Tensor:
        """Args: `grid_feats` `(N, H, W, C)` -> Returns: `(N, num_out_tokens, out_dim)`."""
        orig_dtype = grid_feats.dtype
        N, H, W, C = grid_feats.shape
        with torch.amp.autocast(device_type=grid_feats.device.type, enabled=False):
            flat = grid_feats.reshape(N, H * W, C).float()
            temp = self.log_temp.float().exp().clamp(0.1, 10.0)
            attn_logits = F.linear(flat, self.logits.weight.float(), self.logits.bias.float()).transpose(1, 2) / temp
            probs = F.softmax(attn_logits, dim=-1)  # (N, K, HW) fp32

            if H == self.grid_hw and W == self.grid_hw:
                gx = self.grid_x.to(device=flat.device, dtype=torch.float32)
                gy = self.grid_y.to(device=flat.device, dtype=torch.float32)
            else:
                ys, xs = torch.meshgrid(
                    torch.linspace(-1.0, 1.0, H, device=flat.device, dtype=torch.float32),
                    torch.linspace(-1.0, 1.0, W, device=flat.device, dtype=torch.float32),
                    indexing="ij",
                )
                gx = xs.reshape(1, 1, -1)
                gy = ys.reshape(1, 1, -1)

            ex = (probs * gx).sum(dim=-1)  # (N, K)
            ey = (probs * gy).sum(dim=-1)  # (N, K)
            kp_feats = probs @ flat         # (N, K, C)

            G = self.num_out_tokens
            Kg = self.kp_per_token
            ex_g = ex.view(N, G, Kg)
            ey_g = ey.view(N, G, Kg)
            feat_g = kp_feats.view(N, G, Kg, C).mean(dim=2)  # (N, G, C)
            tok_in = torch.cat([ex_g, ey_g, feat_g], dim=-1)  # (N, G, 2*Kg + C)

        out = self.out_proj(tok_in.to(orig_dtype))
        return out + self.token_embed.to(out.dtype)


class SinusoidalTimestepEmbedder(nn.Module):
    """Continuous scalar (flow time `tau` or horizon `k`) -> sinusoidal + SiLU MLP embedding."""

    def __init__(self, hidden_size: int, freq_dim: int = 128, scale: float = 100.0):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.scale = float(scale)
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().unsqueeze(-1) * self.freqs.to(t.device).unsqueeze(0) * self.scale
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class MultiHeadAttention(nn.Module):
    """Self- or Cross-Attention with QK-RMSNorm backed by PyTorch SDPA (FlashAttention)."""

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
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        kv_dim = self.dim if kv_dim is None else int(kv_dim)

        self.q_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.k_proj = nn.Linear(kv_dim, self.dim, bias=True)
        self.v_proj = nn.Linear(kv_dim, self.dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.attn_drop = float(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()

    def project_kv(self, kv_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        q = self.q_proj(q_in).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if cached_kv is not None:
            k, v = cached_kv
            if k.shape[0] != B:
                if k.shape[0] == 1:
                    k = k.expand(B, -1, -1, -1)
                    v = v.expand(B, -1, -1, -1)
                elif B % k.shape[0] == 0:
                    rep = B // k.shape[0]
                    k = k.unsqueeze(1).expand(k.shape[0], rep, -1, -1, -1).reshape(B, k.shape[1], k.shape[2], k.shape[3])
                    v = v.unsqueeze(1).expand(v.shape[0], rep, -1, -1, -1).reshape(B, v.shape[1], v.shape[2], v.shape[3])
                else:
                    raise ValueError(f"Incompatible cached_kv batch {k.shape[0]} for query batch {B}")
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
        out = self.out_proj(out)
        return self.proj_drop(out) if self.training else out

    def forward_self_with_kv_out(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run self-attention and return RoPE-applied `(k, v)` for prefix-KV caching."""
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
        out = self.out_proj(out)
        return (self.proj_drop(out) if self.training else out), (k, v)

    def forward_with_prefix_kv(
        self,
        x_cur: torch.Tensor,
        prefix_kv: Tuple[torch.Tensor, torch.Tensor],
        rope_cur: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        repeat_factor: int = 1,
    ) -> torch.Tensor:
        """Attend `x_cur` over `[prefix_kv, self_kv]` via unmasked FlashAttention SDPA."""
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
        out = self.out_proj(out)
        return self.proj_drop(out) if self.training else out


class ViTBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-RMSNorm, optional RoPE, and SwiGLU."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, rope=rope)
        x = x + self.mlp(self.norm2(x))
        return x


class CrossViewFiLMBlock(nn.Module):
    """Cross-View Policy Mixer block injecting lightweight FiLM (`gamma, beta`) onto wrist tokens ONLY."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        ego_tokens: int,
        wrist_gamma: Optional[torch.Tensor] = None,
        wrist_beta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply FiLM `(1 + gamma) * wrist + beta` selectively to `x[:, ego_tokens:]` before cross-view attention."""
        h = self.norm1(x)
        if wrist_gamma is not None and wrist_beta is not None:
            h_ego = h[:, :ego_tokens]
            h_wrist = h[:, ego_tokens:] * (1.0 + wrist_gamma) + wrist_beta
            h = torch.cat([h_ego, h_wrist], dim=1)
        x = x + self.attn(h)
        x = x + self.mlp(self.norm2(x))
        return x


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class AdaLNBlock(nn.Module):
    """Zero-BN, bf16-safe AdaLN-Zero Transformer block with optional Cross-Attention, RoPE, & Prefix-KV cache.

    Supports both:
    - Tokenized Action-Conditioned Multi-Horizon JEPA Predictor (`has_cross_attn=True`, prefix-KV caching)
    - Coordi-pi Interleaved Flow-Matching Action DiT (`has_cross_attn=True`, KV + AdaLN schedule precomputation,
      and `Factorized2DRoPE` inside self-attention!)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        cond_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        has_cross_attn: bool = False,
        kv_dim: Optional[int] = None,
        cross_gate_init: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.has_cross_attn = bool(has_cross_attn)
        kv_dim = self.dim if kv_dim is None else int(kv_dim)

        self.norm1 = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttention(dim, num_heads, attn_drop=dropout, proj_drop=dropout, qk_norm=True)

        if self.has_cross_attn:
            self.norm_cross_q = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
            self.norm_cross_kv = RMSNorm(kv_dim, elementwise_affine=True, eps=1e-6)
            self.cross_attn = MultiHeadAttention(
                dim, num_heads, kv_dim=kv_dim, attn_drop=dropout, proj_drop=dropout, qk_norm=True
            )
            n_mod = 9
        else:
            n_mod = 6

        self.norm2 = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, n_mod * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        if self.has_cross_attn and cross_gate_init != 0.0:
            # Chunk index 5 is g_ca in (s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m)
            with torch.no_grad():
                self.adaLN_modulation[-1].bias[5 * dim : 6 * dim].fill_(float(cross_gate_init))

    def precompute_kv(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.has_cross_attn, "precompute_kv requires has_cross_attn=True"
        return self.cross_attn.project_kv(self.norm_cross_kv(context))

    def precompute_adaln(self, cond: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Precompute AdaLN modulation tensors across ODE steps (scales pre-shifted by +1)."""
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        if self.has_cross_attn:
            s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m = self.adaLN_modulation(cond).chunk(9, dim=-1)
            return (s_sa, sc_sa + 1.0, g_sa, s_ca, sc_ca + 1.0, g_ca, s_m, sc_m + 1.0, g_m)
        s_sa, sc_sa, g_sa, s_m, sc_m, g_m = self.adaLN_modulation(cond).chunk(6, dim=-1)
        return (s_sa, sc_sa + 1.0, g_sa, s_m, sc_m + 1.0, g_m)

    def forward_precomputed(
        self,
        x: torch.Tensor,
        cached_kv: Tuple[torch.Tensor, torch.Tensor],
        adaln_params: Tuple[torch.Tensor, ...],
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Ultra-fast ODE step using precomputed Cross-Attn KV, pre-shifted AdaLN, fused addcmul, & RoPE."""
        s_sa, sc_sa_p1, g_sa, s_ca, sc_ca_p1, g_ca, s_m, sc_m_p1, g_m = adaln_params
        B = x.shape[0]
        if s_sa.shape[0] != 1 and s_sa.shape[0] != B:
            s_sa = _expand_batch_mod(s_sa, B)
            sc_sa_p1 = _expand_batch_mod(sc_sa_p1, B)
            g_sa = _expand_batch_mod(g_sa, B)
            s_ca = _expand_batch_mod(s_ca, B)
            sc_ca_p1 = _expand_batch_mod(sc_ca_p1, B)
            g_ca = _expand_batch_mod(g_ca, B)
            s_m = _expand_batch_mod(s_m, B)
            sc_m_p1 = _expand_batch_mod(sc_m_p1, B)
            g_m = _expand_batch_mod(g_m, B)
        x = torch.addcmul(x, g_sa, self.self_attn(torch.addcmul(s_sa, self.norm1(x), sc_sa_p1), rope=rope))
        x = torch.addcmul(
            x,
            g_ca,
            self.cross_attn(torch.addcmul(s_ca, self.norm_cross_q(x), sc_ca_p1), cached_kv=cached_kv),
        )
        x = torch.addcmul(x, g_m, self.mlp(torch.addcmul(s_m, self.norm2(x), sc_m_p1)))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        if self.has_cross_attn:
            s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m = self.adaLN_modulation(cond).chunk(9, dim=-1)
            x = x + g_sa * self.self_attn(_modulate(self.norm1(x), s_sa, sc_sa), attn_mask=attn_mask, rope=rope)
            if cached_kv is not None:
                x = x + g_ca * self.cross_attn(
                    _modulate(self.norm_cross_q(x), s_ca, sc_ca),
                    attn_mask=cross_attn_mask,
                    cached_kv=cached_kv,
                )
            elif context is not None:
                x = x + g_ca * self.cross_attn(
                    _modulate(self.norm_cross_q(x), s_ca, sc_ca),
                    self.norm_cross_kv(context),
                    attn_mask=cross_attn_mask,
                )
            x = x + g_m * self.mlp(_modulate(self.norm2(x), s_m, sc_m))
            return x

        s_sa, sc_sa, g_sa, s_m, sc_m, g_m = self.adaLN_modulation(cond).chunk(6, dim=-1)
        x = x + g_sa * self.self_attn(_modulate(self.norm1(x), s_sa, sc_sa), attn_mask=attn_mask, rope=rope)
        x = x + g_m * self.mlp(_modulate(self.norm2(x), s_m, sc_m))
        return x

    def forward_prefix_with_kv(
        self,
        x_hist: torch.Tensor,
        cond_hist: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass on causal history prefix frames `[t-18, t-9, t-3]` returning updated `x_hist` & cached KV."""
        if cond_hist.ndim == 2:
            cond_hist = cond_hist.unsqueeze(1)
        if self.has_cross_attn:
            s_sa, sc_sa, g_sa, _, _, _, s_m, sc_m, g_m = self.adaLN_modulation(cond_hist).chunk(9, dim=-1)
        else:
            s_sa, sc_sa, g_sa, s_m, sc_m, g_m = self.adaLN_modulation(cond_hist).chunk(6, dim=-1)

        attn_out, kv = self.self_attn.forward_self_with_kv_out(
            _modulate(self.norm1(x_hist), s_sa, sc_sa), attn_mask=attn_mask, rope=rope
        )
        x_hist = x_hist + g_sa * attn_out
        x_hist = x_hist + g_m * self.mlp(_modulate(self.norm2(x_hist), s_m, sc_m))
        return x_hist, kv

    def forward_with_prefix_kv(
        self,
        x_cur: torch.Tensor,
        cond_cur: torch.Tensor,
        prefix_kv: Tuple[torch.Tensor, torch.Tensor],
        context: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        rope_cur: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        repeat_factor: int = 1,
    ) -> torch.Tensor:
        """Forward pass on current frame `t` attending to cached prefix KV + causal action cross-attention."""
        if cond_cur.ndim == 2:
            cond_cur = cond_cur.unsqueeze(1)
        if self.has_cross_attn:
            s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m = self.adaLN_modulation(cond_cur).chunk(9, dim=-1)
        else:
            s_sa, sc_sa, g_sa, s_m, sc_m, g_m = self.adaLN_modulation(cond_cur).chunk(6, dim=-1)

        attn_out = self.self_attn.forward_with_prefix_kv(
            _modulate(self.norm1(x_cur), s_sa, sc_sa),
            prefix_kv=prefix_kv,
            rope_cur=rope_cur,
            repeat_factor=repeat_factor,
        )
        x_cur = x_cur + g_sa * attn_out

        if self.has_cross_attn and context is not None:
            x_cur = x_cur + g_ca * self.cross_attn(
                _modulate(self.norm_cross_q(x_cur), s_ca, sc_ca),
                self.norm_cross_kv(context),
                attn_mask=cross_attn_mask,
            )

        x_cur = x_cur + g_m * self.mlp(_modulate(self.norm2(x_cur), s_m, sc_m))
        return x_cur


class WristFineStem(nn.Module):
    """Zero-BatchNorm High-Res Local Wrist Stem (`224 -> 112 -> 56 -> 28x28`, ~161K params).

    Preserves sub-patch (2-4 px) fingertip & keypad edges aliased by DINOv2's 14x14 patchify:
    - Outputs `feat_28x28` `(M, 28, 28, 128)` (`8 px/cell`, 3.5x finer than 8x8 Swin!) for 28x28 SpatialSoftmax2D.
    - Outputs `feat_16x16` `(M, 16, 16, vit_dim)` for zero-init `beta_cnn` fusion into DINOv2 16x16 wrist patches.
    Strictly ZERO BatchNorm (uses channel-last `RMSNorm` + `SiLU`, bf16-safe).
    """

    def __init__(self, out_dim_28: int = 128, vit_dim: int = 384, use_grad_checkpoint: bool = True):
        super().__init__()
        self.out_dim_28 = int(out_dim_28)
        self.vit_dim = int(vit_dim)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = RMSNorm(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = RMSNorm(64)
        self.conv3 = nn.Conv2d(64, self.out_dim_28, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm3 = RMSNorm(self.out_dim_28)

        self.dw_conv = nn.Conv2d(
            self.out_dim_28, self.out_dim_28, kernel_size=3, stride=1, padding=1, groups=self.out_dim_28, bias=False
        )
        self.pw_conv = nn.Conv2d(self.out_dim_28, self.out_dim_28, kernel_size=1, bias=True)
        self.norm_28 = RMSNorm(self.out_dim_28)

        self.proj_16 = nn.Linear(self.out_dim_28, self.vit_dim)
        self.norm_16 = RMSNorm(self.vit_dim)

    @staticmethod
    def _norm_silu_nchw(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        # Native NCHW channel-wise RMSNorm (bit-equivalent to NHWC RMSNorm, eliminates 6 full-res transposes!)
        rms = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + norm.eps)
        w = norm.weight.to(x.dtype).view(1, -1, 1, 1)
        return F.silu((x.float() * rms).to(x.dtype) * w)

    def _forward_core(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._norm_silu_nchw(self.conv1(x), self.norm1)  # (M, 32, 112, 112)
        h = self._norm_silu_nchw(self.conv2(h), self.norm2)  # (M, 64, 56, 56)
        h = self._norm_silu_nchw(self.conv3(h), self.norm3)  # (M, 128, 28, 28)
        h = h + self.pw_conv(self.dw_conv(h))
        # Native NCHW RMSNorm before pooling (eliminates extra permute roundtrip)
        rms28 = torch.rsqrt(h.float().square().mean(dim=1, keepdim=True) + self.norm_28.eps)
        h28_nchw = (h.float() * rms28).to(h.dtype) * self.norm_28.weight.to(h.dtype).view(1, -1, 1, 1)
        feat_28 = h28_nchw.permute(0, 2, 3, 1).contiguous()  # (M, 28, 28, 128)
        h16 = F.adaptive_avg_pool2d(h28_nchw, (16, 16)).permute(0, 2, 3, 1)
        feat_16 = self.norm_16(self.proj_16(h16))            # (M, 16, 16, vit_dim)
        return feat_28, feat_16

    def forward(self, x: torch.Tensor, use_ckpt: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args: `x` `(M, 3, 224, 224)` -> Returns: `(feat_28x28, feat_16x16)`."""
        if use_ckpt is None:
            ckpt = bool(self.use_grad_checkpoint and self.training and torch.is_grad_enabled() and x.shape[0] > 64)
        else:
            ckpt = bool(use_ckpt)
        if ckpt:
            from torch.utils.checkpoint import checkpoint as _gc

            return _gc(self._forward_core, x, use_reentrant=False)
        return self._forward_core(x)


def _expand_batch_mod(t: torch.Tensor, B: int) -> torch.Tensor:
    """Broadcast `(1, ...)` or `(G, ...)` modulation tensors to `(B, ...)` (zero-copy for `G=1`, CFG-safe for `G=2`)."""
    G = t.shape[0]
    if G == B:
        return t
    if G == 1:
        return t.expand(B, *t.shape[1:])
    if B % G == 0:
        rep = B // G
        return t.unsqueeze(1).expand(G, rep, *t.shape[1:]).reshape(B, *t.shape[1:])
    raise ValueError(f"Cannot broadcast batch dim {G} to {B}")


class MMDiTLiteBlock(nn.Module):
    """Zero-BN, bf16-safe DECO-style Compact MMDiT-Lite Block for top Policy DiT layers (`blocks[3..5]`).

    Runs joint bidirectional self-attention over `[compact_wrist_t, action_tokens]` with separate
    modality QKV/FFN/AdaLN-Zero weights, applying `Factorized2DRoPE` strictly to action tokens,
    followed by action cross-attention to full precomputed KV context (`ego` + history + fine wrist + mem).
    Supports both training `forward(...)` and CUDA-Graph `forward_precomputed(...)` including Visual-CFG!
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        cond_dim: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        kv_dim: Optional[int] = None,
        cross_gate_init: float = 0.25,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.attn_drop = float(dropout)
        kv_dim = self.dim if kv_dim is None else int(kv_dim)

        # Action stream norms & QKV
        self.norm1_act = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv_act = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm_act = RMSNorm(self.head_dim)
        self.k_norm_act = RMSNorm(self.head_dim)
        self.out_act = nn.Linear(dim, dim, bias=True)
        self.drop_act = nn.Dropout(dropout)

        # Compact wrist visual stream norms & QKV
        self.norm1_vis = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv_vis = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm_vis = RMSNorm(self.head_dim)
        self.k_norm_vis = RMSNorm(self.head_dim)
        self.out_vis = nn.Linear(dim, dim, bias=True)
        self.drop_vis = nn.Dropout(dropout)

        # Action cross-attention to full context KV
        self.norm_cross_q = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm_cross_kv = RMSNorm(kv_dim, elementwise_affine=True, eps=1e-6)
        self.cross_attn = MultiHeadAttention(
            dim, num_heads, kv_dim=kv_dim, attn_drop=dropout, proj_drop=dropout, qk_norm=True
        )

        # Separate SwiGLU FFNs
        self.norm2_act = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        self.norm2_vis = RMSNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp_vis = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)

        # Separate AdaLN-Zero modulations from shared (tau + global_cond)
        self.adaLN_act = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 9 * dim, bias=True))
        nn.init.zeros_(self.adaLN_act[-1].weight)
        nn.init.zeros_(self.adaLN_act[-1].bias)
        if cross_gate_init != 0.0:
            with torch.no_grad():
                self.adaLN_act[-1].bias[5 * dim : 6 * dim].fill_(float(cross_gate_init))

        self.adaLN_vis = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim, bias=True))
        nn.init.zeros_(self.adaLN_vis[-1].weight)
        nn.init.zeros_(self.adaLN_vis[-1].bias)

    def precompute_kv(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cross_attn.project_kv(self.norm_cross_kv(context))

    def precompute_adaln(self, cond: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Precompute 15 modulation tensors `(9 act + 6 vis)` with scales pre-shifted by +1."""
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m = self.adaLN_act(cond).chunk(9, dim=-1)
        vs_sa, vsc_sa, vg_sa, vs_m, vsc_m, vg_m = self.adaLN_vis(cond).chunk(6, dim=-1)
        return (
            s_sa, sc_sa + 1.0, g_sa, s_ca, sc_ca + 1.0, g_ca, s_m, sc_m + 1.0, g_m,
            vs_sa, vsc_sa + 1.0, vg_sa, vs_m, vsc_m + 1.0, vg_m,
        )

    def _joint_self_attn(
        self,
        h_act: torch.Tensor,
        h_vis: torch.Tensor,
        rope_act: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, La, D = h_act.shape
        Lv = h_vis.shape[1]
        H, hd = self.num_heads, self.head_dim

        qkv_a = self.qkv_act(h_act).view(B, La, 3, H, hd).permute(2, 0, 3, 1, 4)
        qa, ka, va = self.q_norm_act(qkv_a[0]), self.k_norm_act(qkv_a[1]), qkv_a[2]
        if rope_act is not None:
            cos, sin = rope_act
            cos = cos.to(dtype=qa.dtype)
            sin = sin.to(dtype=qa.dtype)
            qa = apply_rope(qa, cos, sin)
            ka = apply_rope(ka, cos, sin)

        qkv_v = self.qkv_vis(h_vis).view(B, Lv, 3, H, hd).permute(2, 0, 3, 1, 4)
        qv, kv, vv = self.q_norm_vis(qkv_v[0]), self.k_norm_vis(qkv_v[1]), qkv_v[2]

        q_all = torch.cat([qv, qa], dim=2)
        k_all = torch.cat([kv, ka], dim=2)
        v_all = torch.cat([vv, va], dim=2)

        attn_out = F.scaled_dot_product_attention(
            q_all, k_all, v_all, attn_mask=None, dropout_p=self.attn_drop if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, Lv + La, D)
        ov, oa = attn_out[:, :Lv], attn_out[:, Lv:]
        ov = self.out_vis(ov)
        oa = self.out_act(oa)
        if self.training:
            ov = self.drop_vis(ov)
            oa = self.drop_act(oa)
        return oa, ov

    def forward_precomputed(
        self,
        x_act: torch.Tensor,
        x_vis: torch.Tensor,
        cached_kv: Tuple[torch.Tensor, torch.Tensor],
        adaln_params: Tuple[torch.Tensor, ...],
        rope_act: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_act.shape[0]
        if x_vis.shape[0] != B:
            x_vis = _expand_batch_mod(x_vis, B)
        (
            s_sa, sc_sa_p1, g_sa, s_ca, sc_ca_p1, g_ca, s_m, sc_m_p1, g_m,
            vs_sa, vsc_sa_p1, vg_sa, vs_m, vsc_m_p1, vg_m,
        ) = adaln_params
        if s_sa.shape[0] != 1 and s_sa.shape[0] != B:
            s_sa = _expand_batch_mod(s_sa, B)
            sc_sa_p1 = _expand_batch_mod(sc_sa_p1, B)
            g_sa = _expand_batch_mod(g_sa, B)
            s_ca = _expand_batch_mod(s_ca, B)
            sc_ca_p1 = _expand_batch_mod(sc_ca_p1, B)
            g_ca = _expand_batch_mod(g_ca, B)
            s_m = _expand_batch_mod(s_m, B)
            sc_m_p1 = _expand_batch_mod(sc_m_p1, B)
            g_m = _expand_batch_mod(g_m, B)
            vs_sa = _expand_batch_mod(vs_sa, B)
            vsc_sa_p1 = _expand_batch_mod(vsc_sa_p1, B)
            vg_sa = _expand_batch_mod(vg_sa, B)
            vs_m = _expand_batch_mod(vs_m, B)
            vsc_m_p1 = _expand_batch_mod(vsc_m_p1, B)
            vg_m = _expand_batch_mod(vg_m, B)

        h_act = torch.addcmul(s_sa, self.norm1_act(x_act), sc_sa_p1)
        h_vis = torch.addcmul(vs_sa, self.norm1_vis(x_vis), vsc_sa_p1)
        oa, ov = self._joint_self_attn(h_act, h_vis, rope_act=rope_act)
        x_act = torch.addcmul(x_act, g_sa, oa)
        x_vis = torch.addcmul(x_vis, vg_sa, ov)

        x_act = torch.addcmul(
            x_act,
            g_ca,
            self.cross_attn(torch.addcmul(s_ca, self.norm_cross_q(x_act), sc_ca_p1), cached_kv=cached_kv),
        )
        x_act = torch.addcmul(x_act, g_m, self.mlp_act(torch.addcmul(s_m, self.norm2_act(x_act), sc_m_p1)))
        x_vis = torch.addcmul(x_vis, vg_m, self.mlp_vis(torch.addcmul(vs_m, self.norm2_vis(x_vis), vsc_m_p1)))
        return x_act, x_vis

    def forward(
        self,
        x_act: torch.Tensor,
        x_vis: torch.Tensor,
        cond: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        rope_act: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_act.shape[0]
        if x_vis.shape[0] != B:
            x_vis = _expand_batch_mod(x_vis, B)
        if cond.ndim == 2:
            cond = cond.unsqueeze(1)
        s_sa, sc_sa, g_sa, s_ca, sc_ca, g_ca, s_m, sc_m, g_m = self.adaLN_act(cond).chunk(9, dim=-1)
        vs_sa, vsc_sa, vg_sa, vs_m, vsc_m, vg_m = self.adaLN_vis(cond).chunk(6, dim=-1)

        oa, ov = self._joint_self_attn(
            _modulate(self.norm1_act(x_act), s_sa, sc_sa),
            _modulate(self.norm1_vis(x_vis), vs_sa, vsc_sa),
            rope_act=rope_act,
        )
        x_act = x_act + g_sa * oa
        x_vis = x_vis + vg_sa * ov

        if cached_kv is not None:
            x_act = x_act + g_ca * self.cross_attn(_modulate(self.norm_cross_q(x_act), s_ca, sc_ca), cached_kv=cached_kv)
        elif context is not None:
            x_act = x_act + g_ca * self.cross_attn(
                _modulate(self.norm_cross_q(x_act), s_ca, sc_ca), self.norm_cross_kv(context)
            )

        x_act = x_act + g_m * self.mlp_act(_modulate(self.norm2_act(x_act), s_m, sc_m))
        x_vis = x_vis + vg_m * self.mlp_vis(_modulate(self.norm2_vis(x_vis), vs_m, vsc_m))
        return x_act, x_vis
