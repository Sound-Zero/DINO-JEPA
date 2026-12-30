"""DexJoCo DINO-JEPA v6.1 (`DexJoCoDINOJEPA`) — Strictly Compliant Pure-Transformer World-Action Architecture.

Key v6.1 Upgrades & Frozen Compliance Invariants:
1. ZERO BatchNorm anywhere (strict `RMSNorm` + QK-RMSNorm + `SwiGLU` throughout, bf16-safe).
2. Shared Frozen DINOv2-S/14 Prefix (`blocks 0..7`) + Free Multi-Scale `blk7 + blk11` Fusion:
   - `forward_frozen_prefix` runs `patch_embed + blocks[0..7]` ONCE under `no_grad`, reused cleanly by online
     `model`, EMA `target_model`, and `L_inv` (zero math drift!).
   - LoRA (`r=16, alpha=32` on `qkv` & `proj` of `blocks 8..11`) + zero-init per-view multi-scale gates
     `alpha_ego` / `alpha_wrist` fusing `blk7` edge features into `blk11` for zero extra DINOv2 FLOPs!
   - Token-aware high `grad_checkpoint` thresholds (`DINO M > 640`, `ego_rope` OFF, `pred B_eff*N_tok > 18000`).
3. Asymmetric `V`-View Encoder (`V=2` single-arm `(ego, wrist)`; `V=3` bimanual `(ego, wrist_left, wrist_right)`):
   - Index `0` is ALWAYS `ego`: `2x2` Swin merge (`8x8=64`) + relative `RoPE2D` ONLY (ZERO absolute `cell_xy`!)
     + `2` learned semantic tokens = `66` tokens, with progress-gated Stochastic Ego View-Dropout -> `[MASK_EGO]`.
   - Indices `1..V-1` are wrist views: `2x2` Swin merge (`8x8=64`) WITH flange `(u, v)` + `4` fp32 `SpatialSoftmax2D`
     (`num_kp=32`) keypoint tokens over full `16x16` grid = `68` tokens/wrist.
4. Strict Pure-Visual vs Policy-Mixed Split + DECO-Style Decoupled Proprioception:
   - `Z_vis` (`134` single-arm / `202` bimanual) is projected BEFORE any proprioception enters ->
     EXACT `0.00e+00` proprio leakage into `Z_vis`, `V_vis`, `dV_vis`, `Fail_vis`, `Z_goal_wrist`, `E_OOD`!
   - `Z_pol` injects zero-init wrist FiLM inside 2L cross-view mixer; when `decouple_policy_prop_kv=True`,
     `policy_dit` cross-attention KV sees ONLY visual tokens + pure-visual `z_mem` (ZERO proprio tokens in KV!).
   - STRICT VELOCITY ISOLATION (`VelSens == 0.000000`) everywhere!
5. Coordi-pi Interleaved Flow-Matching DiT (`6L, D=384, 6 heads, head_dim=64`):
   - Visual-grounded global AdaLN (`vis_global_cond_mlp(ego_sem_t, wrist_kp_t) + prop_cond_mlp(static_prop_t)`),
     `cross_gate_init=0.05`, `policy_prop_noise_std=0.08`, `policy_prop_drop_prob=0.15`, unified PRE-mixer `z_mem`.
   - Supports `shifted_euler` (`8` steps, `mu=0.65`), `midpoint` (`5` steps), and `euler` with precomputed KV + AdaLN!
6. Continuous-Horizon Tokenized Action-Conditioned JEPA Predictor (`6L, D=256`):
   - Continuous `SinusoidalTimestepEmbedder -> 2L SiLU MLP` (ZERO discrete `nn.Embedding` -> smooth `k in 1..32`!).
   - Dual step-level + block-level causal cross-attention (`4*j < k`) + shareable prefix-KV caching!
7. Dual-Branch Wrist-Primary `Fail_vis` (`0.75 * fail_wrist + 0.25 * fail_joint`), antisymmetric `dV_vis`, `V_vis`,
   `a_idm`, plus branch-free CUDA-Graph-safe `wrist_goal_bank` and `ood_stats` buffers.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, DexJoCoModelConfig
except ImportError:
    from ..configs.config import DEPLOY_VENDOR_DINO, DINOV2_HUB_CACHE, DexJoCoModelConfig

from .transformer_blocks import (
    AdaLNBlock,
    CrossViewFiLMBlock,
    Factorized2DRoPE,
    MMDiTLiteBlock,
    MultiHeadAttention,
    RMSNorm,
    RoPE2D,
    SinusoidalTimestepEmbedder,
    SpatialSoftmax2D,
    SwiGLU,
    ViTBlock,
    WristFineStem,
    _expand_batch_mod,
    build_1d_rope,
    inject_lora_dinov2,
)


def _find_local_dino_weights() -> Optional[Path]:
    here = Path(__file__).resolve()
    candidates = [
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth",
        DEPLOY_VENDOR_DINO / "dinov2_vits14_pretrain.pth",
        DINOV2_HUB_CACHE / "dinov2_vits14_pretrain.pth",
    ]
    for parent_idx in (2, 3, 4):
        if len(here.parents) > parent_idx:
            candidates.append(
                here.parents[parent_idx] / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local" / "dinov2_vits14_pretrain.pth"
            )
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_local_vendor_dino_dir() -> Optional[Path]:
    here = Path(__file__).resolve()
    candidates = [DEPLOY_VENDOR_DINO]
    for parent_idx in (2, 3, 4):
        if len(here.parents) > parent_idx:
            candidates.append(here.parents[parent_idx] / "DINO-JEPA" / "deploy" / "vendor" / "dinov2_local")
    for p in candidates:
        if p.exists():
            return p
    return None


def _load_dinov2_vits14(pretrained: bool = True) -> nn.Module:
    """Load DINOv2-S/14 offline from local hub cache or vendored dinov2_local (Windows-safe triton guard)."""
    if "triton" not in sys.modules:
        sys.modules["triton"] = None  # type: ignore[assignment]

    dino: Optional[nn.Module] = None
    vendor_dir = _find_local_vendor_dino_dir()

    if DINOV2_HUB_CACHE.exists():
        dino = torch.hub.load(
            str(DINOV2_HUB_CACHE),
            "dinov2_vits14",
            source="local",
            pretrained=False,
            verbose=False,
        )
    elif vendor_dir is not None:
        v_str = str(vendor_dir)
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


class DINOv2LoRAEncoder(nn.Module):
    """Frozen DINOv2-S/14 (`blocks 0..7`) + LoRA (`r=16, alpha=32` on `blocks 8..11`) + v6.2 High-Res Wrist Pyramid.

    - Split prefix API (`forward_frozen_prefix` / `forward_frozen_prefix_multiscale` + `forward_from_prefix`) executes
      frozen `blocks 0..7` ONCE across online `model`, EMA `target_model`, & `L_inv` for zero math drift.
    - Free `blk7 + blk11` fusion (`use_multiscale_dino`) + v6.2 free `blk3` wrist-ONLY fusion (`use_blk3_wrist`).
    - v6.2 Zero-BN `WristFineStem` (`224 -> 112 -> 56 -> 28x28`, `use_wrist_fine_stem`) providing `feat_28x28`
      (`8 px/cell` sub-2mm SpatialSoftmax2D!) and zero-init `beta_cnn_wrist` fusion into 16x16 wrist DINO patches.
    - Exact 2x2-quadrant frozen `blk7` causal wrist feature extractor (`extract_wrist_quadrants`).
    - 100% backward-compatible with v6.0/v6.1 checkpoints when v6.2 flags are `False`.
    """

    def __init__(self, cfg: DexJoCoModelConfig, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        self.dino = _load_dinov2_vits14(pretrained=pretrained)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        self.use_lora = bool(getattr(cfg, "use_lora", True))
        self.lora_start_block = int(getattr(cfg, "lora_start_block", 8))
        self.use_multiscale_dino = bool(getattr(cfg, "use_multiscale_dino", True))
        self.use_blk3_wrist = bool(getattr(cfg, "use_blk3_wrist", False))
        self.use_wrist_fine_stem = bool(getattr(cfg, "use_wrist_fine_stem", False))
        self.use_grad_checkpoint = bool(getattr(cfg, "use_grad_checkpoint", True))

        if self.use_lora:
            self.num_lora_layers = inject_lora_dinov2(
                self.dino,
                start_block=self.lora_start_block,
                r=int(getattr(cfg, "lora_rank", 16)),
                alpha=float(getattr(cfg, "lora_alpha", 32.0)),
            )
        else:
            self.num_lora_layers = 0
            for p in self.dino.parameters():
                p.requires_grad_(False)
            for idx in range(self.lora_start_block, len(self.dino.blocks)):
                for p in self.dino.blocks[idx].parameters():
                    p.requires_grad_(True)
            for p in self.dino.norm.parameters():
                p.requires_grad_(True)

        vit_dim = int(cfg.vit_dim)
        if self.use_multiscale_dino:
            self.blk7_norm = RMSNorm(vit_dim)
            # Zero-init per-view gates so step-0 starts as exact pretrained blk11 features!
            self.alpha_ego = nn.Parameter(torch.zeros(1, 1, 1, vit_dim))
            self.alpha_wrist = nn.Parameter(torch.zeros(1, 1, 1, vit_dim))

        if self.use_blk3_wrist:
            self.blk3_norm = RMSNorm(vit_dim)
            # Strictly wrist-ONLY (ego stays texture-invariant under rand_full!)
            self.alpha3_wrist = nn.Parameter(torch.zeros(1, 1, 1, vit_dim))

        if self.use_wrist_fine_stem:
            self.wrist_fine_stem = WristFineStem(
                out_dim_28=128, vit_dim=vit_dim, use_grad_checkpoint=self.use_grad_checkpoint
            )
            self.beta_cnn_wrist = nn.Parameter(torch.zeros(1, 1, 1, vit_dim))

    def _preprocess(self, x: torch.Tensor, apply_imagenet_norm: Optional[bool] = None) -> torch.Tensor:
        need_norm = False if apply_imagenet_norm is None else bool(apply_imagenet_norm)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
            need_norm = True
        sz = int(self.cfg.dino_img_size)
        if x.shape[-2] != sz or x.shape[-1] != sz:
            x = F.interpolate(x, size=(sz, sz), mode="bilinear", align_corners=False)
        if need_norm:
            x = (x - self.img_mean.to(device=x.device, dtype=x.dtype)) / self.img_std.to(device=x.device, dtype=x.dtype)
        return x

    def forward_frozen_prefix_multiscale(
        self,
        x: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        chunk_size: int = 384,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen `prepare_tokens_with_masks + blocks[0..lora_start_block-1]` ONCE -> `(tokens_blk7, tokens_blk3)`."""
        x = self._preprocess(x, apply_imagenet_norm=apply_imagenet_norm)
        M = x.shape[0]
        start_blk = self.lora_start_block
        tap_blk3 = min(3, max(0, start_blk - 1))
        if start_blk <= 0:
            t0 = self.dino.prepare_tokens_with_masks(x)
            return t0, t0

        with torch.no_grad():
            if M > chunk_size and self.training:
                chunks7: List[torch.Tensor] = []
                chunks3: List[torch.Tensor] = []
                for i in range(0, M, chunk_size):
                    xc = self.dino.prepare_tokens_with_masks(x[i : i + chunk_size])
                    xc3 = xc
                    for b_idx in range(start_blk):
                        xc = self.dino.blocks[b_idx](xc)
                        if b_idx == tap_blk3:
                            xc3 = xc
                    chunks7.append(xc)
                    chunks3.append(xc3)
                tok7 = torch.cat(chunks7, dim=0)
                tok3 = torch.cat(chunks3, dim=0)
            else:
                tok7 = self.dino.prepare_tokens_with_masks(x)
                tok3 = tok7
                for b_idx in range(start_blk):
                    tok7 = self.dino.blocks[b_idx](tok7)
                    if b_idx == tap_blk3:
                        tok3 = tok7
        return tok7.detach(), tok3.detach()

    def forward_frozen_prefix(
        self,
        x: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        chunk_size: int = 384,
    ) -> torch.Tensor:
        """Run frozen `prepare_tokens_with_masks + blocks[0..lora_start_block-1]` ONCE under `no_grad` -> `tokens_blk7`."""
        x = self._preprocess(x, apply_imagenet_norm=apply_imagenet_norm)
        M = x.shape[0]
        start_blk = self.lora_start_block
        if start_blk <= 0:
            return self.dino.prepare_tokens_with_masks(x)

        with torch.no_grad():
            if M > chunk_size and self.training:
                chunks = []
                for i in range(0, M, chunk_size):
                    xc = self.dino.prepare_tokens_with_masks(x[i : i + chunk_size])
                    for b_idx in range(start_blk):
                        xc = self.dino.blocks[b_idx](xc)
                    chunks.append(xc)
                tokens = torch.cat(chunks, dim=0)
            else:
                tokens = self.dino.prepare_tokens_with_masks(x)
                for b_idx in range(start_blk):
                    tokens = self.dino.blocks[b_idx](tokens)
        return tokens.detach()

    def extract_ego_quadrants(self, tokens_blk7_ego: torch.Tensor) -> torch.Tensor:
        """Compute canonical parameter-free 2x2-quadrant RMSNorm features from frozen `blk7` ego tokens -> `(..., 4, 384)`."""
        return self.extract_wrist_quadrants(tokens_blk7_ego)

    @torch.no_grad()
    def forward_frozen_ego_blk11_4x4(
        self,
        tokens_blk7_ego: torch.Tensor,
        target_grid: int = 4,
    ) -> torch.Tensor:
        """Run strictly frozen pretrained DINOv2 blocks `8..11 + norm` (ZERO LoRA deltas!) -> `(..., G*G, 384)` fp32."""
        from models.rolling_ego_planner import pool_ego_blk11_grid
        from models.transformer_blocks import LoRALinear

        lead = tokens_blk7_ego.shape[:-2]
        L_tok, C = tokens_blk7_ego.shape[-2], tokens_blk7_ego.shape[-1]
        x = tokens_blk7_ego.reshape(-1, L_tok, C)
        n_prefix = 1 + int(getattr(self.dino, "num_register_tokens", 0))
        start_blk = self.lora_start_block

        lora_mods = [m for m in self.dino.modules() if isinstance(m, LoRALinear)]
        prev_flags = [m.bypass_lora for m in lora_mods]
        for m in lora_mods:
            m.bypass_lora = True
        try:
            for b_idx in range(start_blk, len(self.dino.blocks)):
                x = self.dino.blocks[b_idx](x)
            x = self.dino.norm(x)
        finally:
            for m, flg in zip(lora_mods, prev_flags):
                m.bypass_lora = flg

        out = pool_ego_blk11_grid(x, n_prefix=n_prefix, target_grid=target_grid)
        return out.reshape(*lead, int(target_grid) * int(target_grid), C)

    def extract_wrist_quadrants(self, tokens_blk7_wrist: torch.Tensor) -> torch.Tensor:
        """Compute canonical parameter-free 2x2-quadrant RMSNorm features from frozen `blk7` wrist tokens.

        Args:
            tokens_blk7_wrist: `(..., L, 384)` wrist prefix tokens (`L = 1 + n_reg + 256`).
        Returns:
            `(..., 4, 384)` float32 per-quadrant RMS-normalized features (exact match for offline & online EMA!).
        """
        n_prefix = 1 + int(getattr(self.dino, "num_register_tokens", 0))
        sz = int(self.cfg.dino_img_size)
        g = sz // 14  # 16
        lead = tokens_blk7_wrist.shape[:-2]
        C = tokens_blk7_wrist.shape[-1]
        patches = tokens_blk7_wrist[..., n_prefix:, :].float().reshape(*lead, g, g, C)
        half = g // 2
        # Pool exact 2x2 quadrants -> (..., 2, 2, C) -> (..., 4, C)
        quads = patches.reshape(*lead, 2, half, 2, half, C).mean(dim=(-4, -2)).reshape(*lead, 4, C)
        rms = torch.rsqrt(quads.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return quads * rms

    def forward_wrist_stem(
        self,
        wrist_imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        use_ckpt: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run zero-BN `WristFineStem` on wrist images `(M, 3, 224, 224)` -> `(feat_28x28, feat_16x16)`."""
        assert self.use_wrist_fine_stem, "forward_wrist_stem requires use_wrist_fine_stem=True"
        x = self._preprocess(wrist_imgs, apply_imagenet_norm=apply_imagenet_norm)
        return self.wrist_fine_stem(x, use_ckpt=use_ckpt)

    def forward_from_prefix(
        self,
        tokens_blk7: torch.Tensor,
        *,
        tokens_blk3: Optional[torch.Tensor] = None,
        wrist_feat_16: Optional[torch.Tensor] = None,
        view_type: str = "wrist",
        num_views: Optional[int] = None,
        use_ckpt: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run trainable LoRA `blocks[lora_start_block..11] + norm` + multi-scale `blk7`/`blk3`/CNN wrist fusion.

        Args:
            tokens_blk7: `(M, L, 384)` or `(N, V, L, 384)`.
            tokens_blk3: optional `(M, L, 384)` or `(N, V, L, 384)` (fused strictly onto wrist views!).
            wrist_feat_16: optional `(N, V_w, 16, 16, 384)` or `(M_w, 16, 16, 384)` CNN stem features (wrist ONLY!).
        Returns:
            `(M, 16, 16, 384)` or `(N, V, 16, 16, 384)` if input was 4D.
        """
        was_4d = tokens_blk7.ndim == 4
        if was_4d:
            N_in, V_in, L_in, C_in = tokens_blk7.shape
            num_views = V_in
            tokens_in = tokens_blk7.reshape(N_in * V_in, L_in, C_in)
            tok3_in = tokens_blk3.reshape(N_in * V_in, L_in, C_in) if tokens_blk3 is not None else None
        else:
            tokens_in = tokens_blk7
            tok3_in = tokens_blk3

        M = tokens_in.shape[0]
        sz = int(self.cfg.dino_img_size)
        g = sz // 14
        vit_dim = int(self.cfg.vit_dim)
        n_prefix = 1 + int(getattr(self.dino, "num_register_tokens", 0))
        start_blk = self.lora_start_block

        # Token-aware threshold: OFF for online ctx M=256 (V=2 bs=32) & M=288 (V=3 bs=24); ON for M > 320!
        if use_ckpt is None:
            ckpt = bool(self.use_grad_checkpoint and self.training and torch.is_grad_enabled() and M > 320)
        else:
            ckpt = bool(use_ckpt)

        tokens = tokens_in
        for b_idx in range(start_blk, len(self.dino.blocks)):
            blk = self.dino.blocks[b_idx]
            if ckpt:
                tokens = grad_checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
        tokens = self.dino.norm(tokens)
        patches = tokens[:, n_prefix:, :].view(M, g, g, vit_dim)

        # Free multi-scale fusion: blk7 (ego + wrist), blk3 (wrist ONLY!), & WristFineStem 16x16 (wrist ONLY!)
        if num_views is not None and num_views > 1:
            N_v = M // num_views
            p_v = patches.view(N_v, num_views, g, g, vit_dim)
            ego_p = p_v[:, :1]
            wrist_p = p_v[:, 1:]

            if self.use_multiscale_dino:
                p7_v = self.blk7_norm(tokens_in[:, n_prefix:, :].to(patches.dtype)).view(N_v, num_views, g, g, vit_dim)
                ego_p = ego_p + self.alpha_ego.to(patches.dtype).unsqueeze(1) * p7_v[:, :1]
                wrist_p = wrist_p + self.alpha_wrist.to(patches.dtype).unsqueeze(1) * p7_v[:, 1:]

            if self.use_blk3_wrist and tok3_in is not None:
                p3_w_raw = tok3_in.view(N_v, num_views, -1, vit_dim)[:, 1:, n_prefix:, :]
                p3_w = self.blk3_norm(p3_w_raw.to(patches.dtype)).view(N_v, num_views - 1, g, g, vit_dim)
                wrist_p = wrist_p + self.alpha3_wrist.to(patches.dtype).unsqueeze(1) * p3_w

            if self.use_wrist_fine_stem and wrist_feat_16 is not None:
                wf16 = wrist_feat_16.to(patches.dtype).reshape(N_v, num_views - 1, g, g, vit_dim)
                wrist_p = wrist_p + self.beta_cnn_wrist.to(patches.dtype).unsqueeze(1) * wf16

            patches = torch.cat([ego_p, wrist_p], dim=1).reshape(M, g, g, vit_dim)
        else:
            if self.use_multiscale_dino:
                p7 = self.blk7_norm(tokens_in[:, n_prefix:, :].to(patches.dtype)).view(M, g, g, vit_dim)
                alpha = self.alpha_ego if view_type == "ego" else self.alpha_wrist
                patches = patches + alpha.to(patches.dtype) * p7
            if view_type != "ego":
                if self.use_blk3_wrist and tok3_in is not None:
                    p3 = self.blk3_norm(tok3_in[:, n_prefix:, :].to(patches.dtype)).view(M, g, g, vit_dim)
                    patches = patches + self.alpha3_wrist.to(patches.dtype) * p3
                if self.use_wrist_fine_stem and wrist_feat_16 is not None:
                    wf16 = wrist_feat_16.to(patches.dtype).reshape(M, g, g, vit_dim)
                    patches = patches + self.beta_cnn_wrist.to(patches.dtype) * wf16

        if was_4d:
            return patches.view(N_in, V_in, g, g, vit_dim)
        return patches

    def forward_single_view(
        self,
        imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        view_type: str = "ego",
    ) -> torch.Tensor:
        """Encode single camera view `(N, 3, H, W)` -> `(N, 16, 16, 384)`."""
        if view_type != "ego" and self.use_blk3_wrist:
            p7, p3 = self.forward_frozen_prefix_multiscale(imgs, apply_imagenet_norm=apply_imagenet_norm)
        else:
            p7, p3 = self.forward_frozen_prefix(imgs, apply_imagenet_norm=apply_imagenet_norm), None
        wf16 = None
        if view_type != "ego" and self.use_wrist_fine_stem:
            _, wf16 = self.forward_wrist_stem(imgs, apply_imagenet_norm=apply_imagenet_norm)
        return self.forward_from_prefix(p7, tokens_blk3=p3, wrist_feat_16=wf16, view_type=view_type)

    def forward(
        self,
        imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]]:
        """Encode multi-view images `(N, V, 3, H, W)` -> `(N, V, 16, 16, 384)` (plus optional aux dict)."""
        N, V, C, H, W = imgs.shape
        flat = imgs.reshape(N * V, C, H, W)
        if self.use_blk3_wrist:
            p7, p3 = self.forward_frozen_prefix_multiscale(flat, apply_imagenet_norm=apply_imagenet_norm)
        else:
            p7 = self.forward_frozen_prefix(flat, apply_imagenet_norm=apply_imagenet_norm)
            p3 = None

        wf28: Optional[torch.Tensor] = None
        wf16: Optional[torch.Tensor] = None
        if self.use_wrist_fine_stem and V > 1:
            V_w = V - 1
            w_flat = imgs[:, 1:].reshape(N * V_w, C, H, W)
            wf28_f, wf16_f = self.forward_wrist_stem(w_flat, apply_imagenet_norm=apply_imagenet_norm)
            wf28 = wf28_f.view(N, V_w, wf28_f.shape[1], wf28_f.shape[2], wf28_f.shape[3])
            wf16 = wf16_f.view(N, V_w, wf16_f.shape[1], wf16_f.shape[2], wf16_f.shape[3])

        grids = self.forward_from_prefix(p7, tokens_blk3=p3, wrist_feat_16=wf16, num_views=V)
        grids = grids.view(N, V, grids.shape[1], grids.shape[2], grids.shape[3])
        if return_aux:
            return grids, {
                "prefix_blk7": p7.view(N, V, p7.shape[1], p7.shape[2]),
                "wrist_feat_28": wf28,
            }
        return grids


class AsymmetricViewProjector(nn.Module):
    """Asymmetric `V`-View Bottleneck enforcing STRICT Pure-Visual vs Policy-Mixed Split.

    Pure-Visual `Z_vis` `(N, N_vis, 256)` (`134` single-arm, `202` bimanual) — ZERO proprioception:
    - Slots `0..65` (`ego`, `66` tokens): `8x8` Swin + 1L `RoPE2D` ONLY (ZERO `cell_xy`!) + `2` semantic tokens.
    - Slots `66..N_vis-1` (`wrist` / `wrist_left, wrist_right`, `68` tokens/wrist): `8x8` Swin + flange `(u, v)`
      + `4` fp32 `SpatialSoftmax2D(num_kp=32)` KP tokens.

    Policy-Mixed `Z_pol` `(N, N_vis + num_arms, 256)`:
    - Progress-gated Stochastic Ego View-Dropout replacing `ego` slots with learned `[MASK_EGO]`.
    - Lightweight zero-init wrist FiLM (`gamma, beta`) inside 2L cross-view mixer (with training prop jitter/drop!).
    - Trailing `num_arms` slots carry raw static proprio (for probe compatibility when `decouple_policy_prop_kv=True`)
      or `Z_prop` when `decouple_policy_prop_kv=False`.
    """

    def __init__(self, cfg: DexJoCoModelConfig):
        super().__init__()
        self.cfg = cfg
        D = int(cfg.latent_dim)
        vit_dim = int(cfg.vit_dim)
        self.grid = int(cfg.spatial_grid)                # 8
        self.g16 = int(cfg.dino_img_size) // 14          # 16
        self.num_views = int(cfg.num_views)              # 2 or 3
        self.num_wrist_views = int(cfg.num_wrist_views)  # 1 or 2
        self.num_arms = int(cfg.num_arms)                # 1 or 2
        self.arm_dim = int(cfg.arm_dim)                  # 25
        self.static_dim = int(cfg.static_dim)            # 25 or 50
        self.ego_grid_tokens = self.grid * self.grid     # 64
        self.ego_sem_tokens = int(cfg.ego_sem_tokens)    # 2
        self.ego_tokens = int(cfg.ego_tokens)            # 66
        self.wrist_kp_tokens = int(cfg.wrist_kp_tokens)  # 4
        self.wrist_tokens_per_view = int(cfg.wrist_tokens_per_view)  # 68
        self.n_vis = int(cfg.num_vis_tokens)             # 134 or 202
        self.ego_dropout_prob = float(cfg.ego_dropout_prob)
        self.prop_noise_std = float(getattr(cfg, "policy_prop_noise_std", 0.08))
        self.prop_drop_prob = float(getattr(cfg, "policy_prop_drop_prob", 0.15))
        self.decouple_policy_prop_kv = bool(getattr(cfg, "decouple_policy_prop_kv", True))
        self.use_grad_checkpoint = bool(getattr(cfg, "use_grad_checkpoint", True))

        self.use_swin_merge = self.g16 == (2 * self.grid)
        swin_dim = (4 * vit_dim) if self.use_swin_merge else vit_dim
        spatial_heads = int(cfg.spatial_heads)

        # ---- 1. EGO branch (relative 2D RoPE ONLY; ZERO cell_xy, ZERO per-cell absolute pos!) ----
        self.ego_in = nn.Linear(swin_dim, D)
        nn.init.orthogonal_(self.ego_in.weight)
        nn.init.zeros_(self.ego_in.bias)
        self.ego_in_norm = RMSNorm(D)
        self.ego_rope = RoPE2D(self.grid, self.grid, D // spatial_heads)
        self.ego_rope_block = ViTBlock(D, spatial_heads, mlp_ratio=4.0, dropout=0.0)
        self.ego_grid_norm = RMSNorm(D)

        self.ego_sem_q = nn.Parameter(torch.randn(1, self.ego_sem_tokens, D) * 0.02)
        self.ego_sem_nq = RMSNorm(D)
        self.ego_sem_nkv = RMSNorm(D)
        self.ego_sem_attn = MultiHeadAttention(D, spatial_heads, qk_norm=True)
        self.ego_sem_norm = RMSNorm(D)

        self.ego_grid_type_embed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.ego_sem_type_embed = nn.Parameter(torch.randn(1, self.ego_sem_tokens, D) * 0.02)

        # ---- 2. WRIST branch(es) (flange-relative (u, v) + fp32 16x16 SpatialSoftmax2D KP tokens) ----
        self.wrist_in = nn.Linear(swin_dim + 2, D)
        nn.init.orthogonal_(self.wrist_in.weight)
        nn.init.zeros_(self.wrist_in.bias)
        self.wrist_in_norm = RMSNorm(D)

        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.grid, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, self.grid, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer(
            "wrist_cell_xy", torch.stack([xs, ys], dim=-1).reshape(1, self.grid * self.grid, 2), persistent=False
        )

        self.use_wrist_fine_stem = bool(getattr(cfg, "use_wrist_fine_stem", False))
        if self.use_wrist_fine_stem:
            self.wrist_dino_kp_proj = nn.Linear(vit_dim, 128)
            self.wrist_kp_fuse_norm = RMSNorm(256)
            kp_in_dim = 256
            kp_grid_hw = 28
        else:
            kp_in_dim = vit_dim
            kp_grid_hw = self.g16

        self.wrist_spatial_kps = nn.ModuleList(
            [
                SpatialSoftmax2D(
                    in_dim=kp_in_dim,
                    num_kp=int(cfg.num_kp),
                    out_dim=D,
                    grid_hw=kp_grid_hw,
                    num_out_tokens=self.wrist_kp_tokens,
                )
                for _ in range(self.num_wrist_views)
            ]
        )
        self.wrist_slot_embed = nn.Parameter(torch.randn(self.num_wrist_views, 1, self.wrist_tokens_per_view, D) * 0.02)

        # ---- 3. Pure-Visual Per-Token Residual Projector -> Z_vis (ZERO proprio, ZERO cross-view mixing!) ----
        proj_hidden = int(cfg.proj_hidden)
        self.vis_pre_norm = RMSNorm(D)
        self.vis_proj_norm = RMSNorm(D)
        self.vis_proj_mlp = SwiGLU(D, hidden_dim=proj_hidden, dropout=0.0)
        nn.init.zeros_(self.vis_proj_mlp.w3.weight)
        self.vis_final_norm = RMSNorm(D)

        # ---- 4. Static Proprioception Encoder (for JEPA predictor context; strictly ZERO velocity!) ----
        self.arm_prop_enc = nn.Sequential(
            nn.Linear(self.arm_dim, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
            RMSNorm(D),
        )
        self.arm_prop_embed = nn.Parameter(torch.randn(1, self.num_arms, D) * 0.02)
        self.prop_proj_norm = RMSNorm(D)
        self.prop_proj_mlp = SwiGLU(D, hidden_dim=proj_hidden, dropout=0.0)
        nn.init.zeros_(self.prop_proj_mlp.w3.weight)
        self.prop_final_norm = RMSNorm(D)

        # ---- 5. Policy-Mixed 2L Cross-View Mixer with Ego Dropout + Regularized Wrist FiLM ----
        self.mask_ego_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        mixer_depth = int(cfg.spatial_mixer_depth)
        self.pol_mixer = nn.ModuleList(
            [CrossViewFiLMBlock(D, spatial_heads, mlp_ratio=4.0, dropout=0.0) for _ in range(mixer_depth)]
        )
        film_out = mixer_depth * self.num_wrist_views * 2 * D
        self.wrist_film_mlp = nn.Sequential(
            nn.Linear(self.static_dim, D),
            nn.SiLU(),
            nn.Linear(D, film_out),
        )
        nn.init.zeros_(self.wrist_film_mlp[-1].weight)
        nn.init.zeros_(self.wrist_film_mlp[-1].bias)
        self.pol_out_norm = RMSNorm(D)

    def _swin_merge(self, grid_feats: torch.Tensor) -> torch.Tensor:
        N = grid_feats.shape[0]
        if self.use_swin_merge:
            x00 = grid_feats[:, 0::2, 0::2, :]
            x01 = grid_feats[:, 0::2, 1::2, :]
            x10 = grid_feats[:, 1::2, 0::2, :]
            x11 = grid_feats[:, 1::2, 1::2, :]
            return torch.cat([x00, x01, x10, x11], dim=-1).reshape(N, self.grid * self.grid, -1)
        x = grid_feats.permute(0, 3, 1, 2)
        return F.adaptive_avg_pool2d(x, (self.grid, self.grid)).flatten(2).transpose(1, 2)

    def _project_vis_tokens(self, H_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H = self.vis_pre_norm(H_tokens)
        Z = self.vis_final_norm(H + self.vis_proj_mlp(self.vis_proj_norm(H)))
        return H, Z

    def forward_ego(
        self,
        ego_grid_16: torch.Tensor,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `ego` view strictly with relative `RoPE2D` ONLY (zero `cell_xy`, zero wrist, zero proprio)."""
        N = ego_grid_16.shape[0]
        merged = self._swin_merge(ego_grid_16)                     # (N, 64, 1536)
        ego_g = self.ego_in_norm(self.ego_in(merged))              # (N, 64, D)
        rope = self.ego_rope.get_cos_sin(
            ego_g.device, ego_g.dtype, offset_y=rope_offset[0], offset_x=rope_offset[1]
        )
        # ego_rope_block grad-checkpointing disabled in v6.1 (<0.2 GB, pure speed win!)
        ego_g = self.ego_grid_norm(self.ego_rope_block(ego_g, rope=rope))

        q_sem = self.ego_sem_q.to(ego_g.dtype).expand(N, -1, -1)
        ego_sem = self.ego_sem_norm(q_sem + self.ego_sem_attn(self.ego_sem_nq(q_sem), self.ego_sem_nkv(ego_g)))

        ego_tok = torch.cat(
            [
                ego_g + self.ego_grid_type_embed.to(ego_g.dtype),
                ego_sem + self.ego_sem_type_embed.to(ego_sem.dtype),
            ],
            dim=1,
        )  # (N, 66, D)
        return self._project_vis_tokens(ego_tok)

    def _forward_fine_wrist_kp(
        self,
        wrist_grid_16: torch.Tensor,
        wrist_feat_28: torch.Tensor,
        wrist_idx: int,
    ) -> torch.Tensor:
        dino_16_128 = self.wrist_dino_kp_proj(wrist_grid_16).permute(0, 3, 1, 2)  # (N, 128, 16, 16)
        dino_28_128 = F.interpolate(dino_16_128, size=(28, 28), mode="bilinear", align_corners=False).permute(
            0, 2, 3, 1
        )  # (N, 28, 28, 128)
        kp_in = self.wrist_kp_fuse_norm(torch.cat([dino_28_128, wrist_feat_28.to(dino_28_128.dtype)], dim=-1))
        return self.wrist_spatial_kps[wrist_idx](kp_in)

    def forward_wrist_view(
        self,
        wrist_grid_16: torch.Tensor,
        wrist_idx: int,
        wrist_feat_28: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode one wrist view -> `(N, 64 + wrist_kp_tokens, D)` pre-projection visual tokens."""
        N = wrist_grid_16.shape[0]
        merged = self._swin_merge(wrist_grid_16)  # (N, 64, 1536)
        xy = self.wrist_cell_xy.to(device=merged.device, dtype=merged.dtype).expand(N, -1, -1)
        w_grid = self.wrist_in_norm(self.wrist_in(torch.cat([merged, xy], dim=-1)))  # (N, 64, D)
        if self.use_wrist_fine_stem:
            if wrist_feat_28 is None:
                wrist_feat_28 = wrist_grid_16.new_zeros((N, 28, 28, 128))
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled() and N > 64:
                w_kps = grad_checkpoint(
                    self._forward_fine_wrist_kp, wrist_grid_16, wrist_feat_28, wrist_idx, use_reentrant=False
                )
            else:
                w_kps = self._forward_fine_wrist_kp(wrist_grid_16, wrist_feat_28, wrist_idx)
        else:
            w_kps = self.wrist_spatial_kps[wrist_idx](wrist_grid_16)                 # (N, wrist_kp_tokens, D)
        w_tok = torch.cat([w_grid, w_kps], dim=1)
        return w_tok + self.wrist_slot_embed[wrist_idx].to(w_tok.dtype)

    def forward_wrist_only(
        self,
        wrist_grids: torch.Tensor,
        wrist_feat_28: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-visual wrist-only encoding `(N, V_w, 16, 16, 384)` -> `(H_wrist, Z_wrist)`."""
        wrist_raw_list = [
            self.forward_wrist_view(
                wrist_grids[:, wi],
                wi,
                wrist_feat_28=wrist_feat_28[:, wi] if wrist_feat_28 is not None else None,
            )
            for wi in range(self.num_wrist_views)
        ]
        wrist_raw = torch.cat(wrist_raw_list, dim=1)
        return self._project_vis_tokens(wrist_raw)

    def forward_visual(
        self,
        view_grids: torch.Tensor,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
        wrist_feat_28: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-visual encoding -> `(H_vis, Z_vis)`, each `(N, N_vis, 256)`. ZERO proprioception!"""
        N, V = view_grids.shape[:2]
        assert V == self.num_views, f"Expected V={self.num_views} views, got {V}"

        H_ego, Z_ego = self.forward_ego(view_grids[:, 0], rope_offset=rope_offset)
        H_wrist, Z_wrist = self.forward_wrist_only(view_grids[:, 1:], wrist_feat_28=wrist_feat_28)

        H_vis = torch.cat([H_ego, H_wrist], dim=1)
        Z_vis = torch.cat([Z_ego, Z_wrist], dim=1)
        return H_vis, Z_vis

    def forward_static_prop(self, static_prop: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode strictly static proprioception `static_prop[..., :static_dim]` -> `(H_prop, Z_prop)` `(N, num_arms, D)`."""
        N = static_prop.shape[0]
        p = static_prop[..., : self.static_dim].reshape(N, self.num_arms, self.arm_dim)
        H_p = self.arm_prop_enc(p) + self.arm_prop_embed.to(p.dtype)
        Z_p = self.prop_final_norm(H_p + self.prop_proj_mlp(self.prop_proj_norm(H_p)))
        return H_p, Z_p

    def forward_policy_context(
        self,
        Z_vis: torch.Tensor,
        static_prop: torch.Tensor,
        Z_prop: Optional[torch.Tensor] = None,
        ego_drop_mask: Optional[torch.Tensor] = None,
        apply_ego_dropout: bool = False,
        prop_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build FiLM-modulated cross-view policy context `Z_pol` `(N, N_vis + num_arms, 256)`.

        NEVER mutates `Z_vis` (pure-visual `Z_vis` stays bit-exact untouched!).
        """
        N, _, D = Z_vis.shape
        p_clean = static_prop[..., : self.static_dim].to(Z_vis.dtype)

        # Apply anti-copycat proprio jitter & drop to wrist FiLM during training (raises Vis/Prop ratio!)
        p_film = p_clean
        if self.training:
            if self.prop_noise_std > 0.0:
                p_film = p_film + torch.randn_like(p_film) * self.prop_noise_std
            if prop_drop_mask is not None:
                p_film = p_film * (~prop_drop_mask.to(device=p_film.device, dtype=torch.bool)).view(N, 1).to(p_film.dtype)
            elif self.prop_drop_prob > 0.0:
                keep = (torch.rand(N, 1, device=p_film.device) >= self.prop_drop_prob).to(p_film.dtype)
                p_film = p_film * keep

        x_ego = Z_vis[:, : self.ego_tokens]
        x_wrist = Z_vis[:, self.ego_tokens :]

        if ego_drop_mask is None and apply_ego_dropout and self.training and self.ego_dropout_prob > 0.0:
            ego_drop_mask = torch.rand(N, device=Z_vis.device) < self.ego_dropout_prob
        if ego_drop_mask is not None:
            m = ego_drop_mask.to(device=Z_vis.device, dtype=torch.bool).view(N, 1, 1)
            mask_tok = self.mask_ego_token.to(Z_vis.dtype).expand_as(x_ego)
            x_ego = torch.where(m, mask_tok, x_ego)

        x_in = torch.cat([x_ego, x_wrist], dim=1)  # (N, N_vis, D)
        x = x_in

        L_m = len(self.pol_mixer)
        film_raw = self.wrist_film_mlp(p_film).view(N, L_m, self.num_wrist_views, 2, D)
        for li, blk in enumerate(self.pol_mixer):
            g_w = film_raw[:, li, :, 0, :].repeat_interleave(self.wrist_tokens_per_view, dim=1)
            b_w = film_raw[:, li, :, 1, :].repeat_interleave(self.wrist_tokens_per_view, dim=1)
            x = blk(x, ego_tokens=self.ego_tokens, wrist_gamma=g_w, wrist_beta=b_w)

        x_mixed = self.pol_out_norm(x + 0.5 * x_in)

        if self.decouple_policy_prop_kv:
            # DECO Table 7: proprio NEVER enters policy KV; trailing slots store exact raw static_prop
            # so `sensitivity_probe.py` (calling sample_action_chunk(Z_pol_ctx)) matches `prop_cond_mlp` bit-for-bit!
            prop_carrier = x_mixed.new_zeros(N, self.num_arms, D)
            prop_carrier[:, :, : self.arm_dim] = p_clean.view(N, self.num_arms, self.arm_dim)
            return torch.cat([x_mixed, prop_carrier], dim=1)

        if Z_prop is None:
            _, Z_prop = self.forward_static_prop(p_clean)
        return torch.cat([x_mixed, Z_prop.to(x_mixed.dtype)], dim=1)


class TokenizedActionJEPAPredictor(nn.Module):
    """6L AdaLN-Zero Multi-Horizon JEPA Predictor with Continuous Horizon MLP & Causal Action Cross-Attention.

    v6.1 Upgrades:
    - ZERO discrete `nn.Embedding`: continuous `SinusoidalTimestepEmbedder -> 2L SiLU MLP` smoothly interpolates
      ALL horizons `k in 1..32`!
    - Dual step-level (`step < k`) & block-level (`4*j < k`) causality over 8 strided 4-step action blocks
      (16 interleaved `[R_0, L_0, ..., R_7, L_7]` tokens for bimanual).
    - Token-aware checkpoint threshold `B_eff * N_tok > 18000` (OFF for single-arm `bs=32`, ON for bimanual `bs=24`).
    - Shareable `prefix_kv` cache so `Z_hat_vis` and counterfactual `Z_hat_neg` reuse the same 6L history prefix!
    """

    def __init__(self, cfg: DexJoCoModelConfig):
        super().__init__()
        self.cfg = cfg
        D = int(cfg.latent_dim)
        self.bimanual = bool(cfg.bimanual)
        self.num_arms = int(cfg.num_arms)
        self.arm_dim = int(cfg.arm_dim)
        self.action_dim = int(cfg.action_dim)
        self.chunk_len = int(cfg.chunk_len)              # 32
        self.action_blocks = int(cfg.action_blocks)      # 8
        assert self.chunk_len % self.action_blocks == 0
        self.block_size = self.chunk_len // self.action_blocks  # 4
        self.n_vis = int(cfg.num_vis_tokens)             # 134 or 202
        self.num_tokens = int(cfg.num_latent_tokens)     # 135 or 204
        self.pred_heads = int(cfg.pred_heads)            # 4
        self.max_horizon = max(self.chunk_len, max(cfg.jepa_horizons))
        self.use_grad_checkpoint = bool(getattr(cfg, "use_grad_checkpoint", True))

        self.ego_grid_tokens = int(cfg.spatial_grid * cfg.spatial_grid)
        self.ego_grid_slot_embed = nn.Parameter(torch.randn(1, 1, 1, D) * 0.02)
        self.other_slot_embed = nn.Parameter(torch.randn(1, 1, self.num_tokens - self.ego_grid_tokens, D) * 0.02)

        # Continuous horizon conditioning ONLY (no untrained discrete nn.Embedding slots!)
        self.horizon_sin = SinusoidalTimestepEmbedder(D, freq_dim=128, scale=10.0)
        self.horizon_mlp = nn.Sequential(
            nn.Linear(D, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.ctx_pad_cond = nn.Parameter(torch.zeros(D))

        blk_in_dim = self.block_size * (self.arm_dim + 1)  # 4 * (25 + 1) = 104
        self.action_block_enc = nn.Sequential(
            nn.Linear(blk_in_dim, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
            RMSNorm(D),
        )
        self.action_block_pos = nn.Parameter(torch.randn(1, self.action_blocks, 1, D) * 0.02)
        self.action_hand_embed = nn.Parameter(torch.randn(1, 1, self.num_arms, D) * 0.02)
        self.act_summary_proj = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))

        self.blocks = nn.ModuleList(
            [
                AdaLNBlock(
                    D,
                    self.pred_heads,
                    cond_dim=D,
                    mlp_ratio=4.0,
                    dropout=float(cfg.pred_dropout),
                    has_cross_attn=True,
                    kv_dim=D,
                    cross_gate_init=0.1,
                )
                for _ in range(int(cfg.pred_depth))
            ]
        )
        self.final_norm = RMSNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.out_proj = nn.Linear(D, D)

        self.register_buffer("step_indices", torch.arange(self.chunk_len, dtype=torch.long).unsqueeze(0), persistent=False)
        block_starts = torch.arange(self.action_blocks, dtype=torch.long) * self.block_size
        token_starts = block_starts.repeat_interleave(self.num_arms)
        self.register_buffer("action_token_starts", token_starts.unsqueeze(0), persistent=False)

        self._mask_rope_cache: Dict[
            Tuple[int, int, torch.device], Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self._horizon_vec_cache: Dict[Tuple[Tuple[int, ...], torch.device], torch.Tensor] = {}

    def _slot_embed(self, N_tok: int, dtype: torch.dtype) -> torch.Tensor:
        ego_e = self.ego_grid_slot_embed.to(dtype).expand(1, 1, self.ego_grid_tokens, -1)
        rest_n = N_tok - self.ego_grid_tokens
        rest_e = self.other_slot_embed[:, :, :rest_n, :].to(dtype)
        return torch.cat([ego_e, rest_e], dim=2)

    def _block_causal_mask_and_rope(
        self, T: int, N_tok: int, device: torch.device
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        key = (T, N_tok, device)
        cached = self._mask_rope_cache.get(key)
        if cached is not None:
            return cached
        t_idx = torch.arange(T, device=device).repeat_interleave(N_tok)
        mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
        rope = build_1d_rope(t_idx, int(self.cfg.latent_dim) // self.pred_heads)
        self._mask_rope_cache[key] = (mask, rope)
        return mask, rope

    def _get_horizon_vec(self, horizons: Sequence[int], device: torch.device) -> torch.Tensor:
        key = (tuple(int(h) for h in horizons), device)
        cached = self._horizon_vec_cache.get(key)
        if cached is None:
            cached = torch.tensor(list(key[0]), device=device, dtype=torch.long)
            self._horizon_vec_cache[key] = cached
        return cached

    def _tokenize_actions(
        self,
        action_chunk: torch.Tensor,
        h_clamped: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L_a, D_a = action_chunk.shape
        device = action_chunk.device
        dtype = action_chunk.dtype

        if L_a < self.chunk_len:
            a_chunk = torch.cat([action_chunk, action_chunk.new_zeros(B, self.chunk_len - L_a, D_a)], dim=1)
        elif L_a > self.chunk_len:
            a_chunk = action_chunk[:, : self.chunk_len]
        else:
            a_chunk = action_chunk

        step_active = (self.step_indices.to(device) < h_clamped.unsqueeze(1)).to(dtype)  # (B, 32)
        a_arms = a_chunk.view(B, self.chunk_len, self.num_arms, self.arm_dim)
        a_masked = a_arms * step_active[:, :, None, None]
        active_flag = step_active[:, :, None, None].expand(B, self.chunk_len, self.num_arms, 1)
        a_cat = torch.cat([a_masked, active_flag], dim=-1)  # (B, 32, num_arms, 26)

        a_blks = a_cat.view(B, self.action_blocks, self.block_size, self.num_arms, self.arm_dim + 1)
        a_blks = a_blks.permute(0, 1, 3, 2, 4).reshape(
            B, self.action_blocks, self.num_arms, self.block_size * (self.arm_dim + 1)
        )
        toks = self.action_block_enc(a_blks)  # (B, 8, num_arms, D)
        toks = toks + self.action_block_pos.to(dtype) + self.action_hand_embed.to(dtype)
        act_tokens = toks.reshape(B, self.action_blocks * self.num_arms, -1)

        h_min1 = h_clamped.clamp(min=1)
        cross_mask = (self.action_token_starts.to(device) < h_min1.unsqueeze(1))[:, None, None, :]

        vis_w = cross_mask.squeeze(1).squeeze(1).to(dtype)
        act_summary = (act_tokens * vis_w.unsqueeze(-1)).sum(dim=1) / vis_w.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_emb = self.horizon_mlp(self.horizon_sin(h_clamped.float() / float(self.max_horizon)))
        cond_cur = (h_emb.to(dtype) + self.act_summary_proj(act_summary)).unsqueeze(1)
        return act_tokens, cross_mask, cond_cur

    def _run_prefix_batched(
        self,
        Z_ctx: torch.Tensor,
        action_chunk_eff: torch.Tensor,
        h_eff: torch.Tensor,
        K: int,
        H: int,
        *,
        precomputed_prefix_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_prefix_kvs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]]:
        B_ctx, T_ctx, N_tok, D = Z_ctx.shape
        B_eff = K * H
        h_clamped = h_eff.clamp(1, self.max_horizon)
        act_tokens, cross_mask, cond_cur = self._tokenize_actions(action_chunk_eff, h_clamped)
        slot_emb = self._slot_embed(N_tok, Z_ctx.dtype)

        z_cur_raw = Z_ctx[:, -1]
        if B_ctx == 1 and B_eff > 1:
            z_cur_rep = z_cur_raw.expand(B_eff, N_tok, D)
            repeat_factor = B_eff
        elif B_ctx == K:
            z_cur_rep = z_cur_raw.unsqueeze(1).expand(K, H, N_tok, D).reshape(B_eff, N_tok, D)
            repeat_factor = H
        else:
            z_cur_rep = z_cur_raw
            repeat_factor = 1

        x_cur = z_cur_rep + slot_emb.squeeze(1)
        saved_prefix_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if return_prefix_kvs else None

        if T_ctx == 1:
            _, rope_1 = self._block_causal_mask_and_rope(1, N_tok, x_cur.device)
            for blk in self.blocks:
                x_cur = blk(x_cur, cond_cur, context=act_tokens, cross_attn_mask=cross_mask, rope=rope_1)
        else:
            _, full_rope = self._block_causal_mask_and_rope(T_ctx, N_tok, x_cur.device)
            L_hist = (T_ctx - 1) * N_tok
            rope_cur = (full_rope[0][:, :, L_hist:, :], full_rope[1][:, :, L_hist:, :])

            # Token-aware alternating checkpointing:
            # - V=2 bs=32 (B_eff*N_tok=17,664 <= 18,000): 0 layers checkpointed (fast, ~15 GiB resv!)
            # - V=3 bs=24 (B_eff*N_tok=20,160 > 18,000): alternating 3/6 layers checkpointed (~17 GiB resv!)
            # - Also ALWAYS populates `saved_prefix_kvs` even under checkpointing so L_act_sens skips x_hist!
            tok_load = int(B_eff * N_tok)
            ckpt_active = bool(self.use_grad_checkpoint and self.training and torch.is_grad_enabled())
            ckpt_stride = 2 if (ckpt_active and 18000 < tok_load <= 28000) else (1 if (ckpt_active and tok_load > 28000) else 0)

            if precomputed_prefix_kvs is not None:
                for bi, (blk, pkv) in enumerate(zip(self.blocks, precomputed_prefix_kvs)):
                    if ckpt_stride > 0 and (bi % ckpt_stride == 0):
                        x_cur = grad_checkpoint(
                            lambda xc, cc, at, cm, _b=blk, _pkv=pkv: _b.forward_with_prefix_kv(
                                xc,
                                cc,
                                prefix_kv=_pkv,
                                context=at,
                                cross_attn_mask=cm,
                                rope_cur=rope_cur,
                                repeat_factor=repeat_factor,
                            ),
                            x_cur,
                            cond_cur,
                            act_tokens,
                            cross_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_cur = blk.forward_with_prefix_kv(
                            x_cur,
                            cond_cur,
                            prefix_kv=pkv,
                            context=act_tokens,
                            cross_attn_mask=cross_mask,
                            rope_cur=rope_cur,
                            repeat_factor=repeat_factor,
                        )
            else:
                x_hist = (Z_ctx[:, :-1] + slot_emb).reshape(B_ctx, (T_ctx - 1) * N_tok, D)
                cond_hist = self.ctx_pad_cond.to(x_hist.dtype).view(1, 1, D).expand(B_ctx, 1, D)
                mask_hist, rope_hist = self._block_causal_mask_and_rope(T_ctx - 1, N_tok, x_hist.device)

                for bi, blk in enumerate(self.blocks):
                    if ckpt_stride > 0 and (bi % ckpt_stride == 0):
                        if saved_prefix_kvs is not None:
                            def _blk_step_kv(xh, xc, ch, cc, at, cm, _b=blk):
                                xh_o, pkv = _b.forward_prefix_with_kv(xh, ch, attn_mask=mask_hist, rope=rope_hist)
                                xc_o = _b.forward_with_prefix_kv(
                                    xc,
                                    cc,
                                    prefix_kv=pkv,
                                    context=at,
                                    cross_attn_mask=cm,
                                    rope_cur=rope_cur,
                                    repeat_factor=repeat_factor,
                                )
                                return xh_o, xc_o, pkv[0], pkv[1]

                            x_hist, x_cur, pk_out, pv_out = grad_checkpoint(
                                _blk_step_kv,
                                x_hist,
                                x_cur,
                                cond_hist,
                                cond_cur,
                                act_tokens,
                                cross_mask,
                                use_reentrant=False,
                            )
                            saved_prefix_kvs.append((pk_out.detach(), pv_out.detach()))
                        else:
                            def _blk_step(xh, xc, ch, cc, at, cm, _b=blk):
                                xh_o, pkv = _b.forward_prefix_with_kv(xh, ch, attn_mask=mask_hist, rope=rope_hist)
                                xc_o = _b.forward_with_prefix_kv(
                                    xc,
                                    cc,
                                    prefix_kv=pkv,
                                    context=at,
                                    cross_attn_mask=cm,
                                    rope_cur=rope_cur,
                                    repeat_factor=repeat_factor,
                                )
                                return xh_o, xc_o

                            x_hist, x_cur = grad_checkpoint(
                                _blk_step, x_hist, x_cur, cond_hist, cond_cur, act_tokens, cross_mask, use_reentrant=False
                            )
                    else:
                        x_hist, prefix_kv = blk.forward_prefix_with_kv(
                            x_hist, cond_hist, attn_mask=mask_hist, rope=rope_hist
                        )
                        if saved_prefix_kvs is not None:
                            saved_prefix_kvs.append((prefix_kv[0].detach(), prefix_kv[1].detach()))
                        x_cur = blk.forward_with_prefix_kv(
                            x_cur,
                            cond_cur,
                            prefix_kv=prefix_kv,
                            context=act_tokens,
                            cross_attn_mask=cross_mask,
                            rope_cur=rope_cur,
                            repeat_factor=repeat_factor,
                        )

        shift, scale = self.final_adaLN(cond_cur).chunk(2, dim=-1)
        x_cur = self.final_norm(x_cur) * (1.0 + scale) + shift
        z_vis_hat = (z_cur_rep[:, : self.n_vis] + self.out_proj(x_cur[:, : self.n_vis])).reshape(K, H, self.n_vis, D)
        if return_prefix_kvs:
            return z_vis_hat, (saved_prefix_kvs if saved_prefix_kvs else None)
        return z_vis_hat

    def forward(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizon: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        """Predict future pure-visual latent `Z_vis_{t+k}` of shape `(K, N_vis, 256)`."""
        if Z_ctx.ndim == 3:
            Z_ctx = Z_ctx.unsqueeze(1)
        K = action_chunk.shape[0]
        if isinstance(horizon, int):
            h_eff = torch.full((K,), horizon, device=action_chunk.device, dtype=torch.long)
        else:
            h_eff = horizon.to(device=action_chunk.device, dtype=torch.long).reshape(-1)
            if h_eff.numel() == 1 and K > 1:
                h_eff = h_eff.expand(K)
        out = self._run_prefix_batched(Z_ctx, action_chunk, h_eff, K=K, H=1)
        assert isinstance(out, torch.Tensor)
        return out[:, 0]

    def predict_multi_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizons: Sequence[int] = (2, 8, 16, 32),
        *,
        precomputed_prefix_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_prefix_kvs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]]:
        """Predict `Z_vis_{t+k}` for ALL requested horizons in ONE batched prefix-KV pass -> `(K, H, N_vis, 256)`."""
        if Z_ctx.ndim == 3:
            Z_ctx = Z_ctx.unsqueeze(1)
        K = action_chunk.shape[0]
        H = len(horizons)
        h_vec = self._get_horizon_vec(horizons, action_chunk.device)
        h_eff = h_vec.unsqueeze(0).expand(K, H).reshape(K * H)
        A_eff = action_chunk.unsqueeze(1).expand(K, H, -1, -1).reshape(K * H, *action_chunk.shape[1:])
        return self._run_prefix_batched(
            Z_ctx,
            A_eff,
            h_eff,
            K=K,
            H=H,
            precomputed_prefix_kvs=precomputed_prefix_kvs,
            return_prefix_kvs=return_prefix_kvs,
        )


class CoordiPiFlowPolicyDiT(nn.Module):
    """Coordi-pi Interleaved Flow-Matching Action-Chunking DiT (`6L, D=384, 6 heads, head_dim=64`) — v6.2.

    v6.2 Upgrades (100% backward-compatible with v6.0/v6.1 checkpoints when toggles are `False`):
    - High-Res Fine Wrist KV (`use_fine_wrist_kv`): current-frame `t` full `16x16` wrist DINO+stem tokens
      with `Linear(vit_dim+2 -> 384) + DWConv3x3 + RMSNorm` replacing redundant `8x8` coarse wrist grid in KV ONLY.
    - 3-Scale Causal Quadrant Wrist Memory (`use_quadrant_wrist_mem`): `3` KV tokens (`0.35s / 1.4s / 4.6s`)
      with training Gaussian noise (`0.05`) + dropout (`0.15` -> `[MASK_MEM]`).
    - Norm-Balanced AdaLN (`use_norm_balanced_adaln`): per-wrist `RMSNorm` on KP summaries,
      `RMSNorm(c_vis) + gamma_p * RMSNorm(c_prop)` (`gamma_p` init `0.5`), and `cross_gate_init = 0.25`.
    - Compact 3L `MMDiT-Lite` (`use_mmdit_lite`): top layers (`blocks[3..5]`) run DECO-style bidirectional
      joint self-attention over `[compact_wrist_t, action_tokens]` with separate modality QKV/FFN/AdaLN.
    - Tied `prop_drop_mask` (`0.20`) + mutually exclusive `vis_drop_mask` (`0.10` -> `[NULL_VIS]`) unlocking
      True Visual-CFG (`w(tau) = 1 + (w_0 - 1) * sin(pi * tau)`) AND zero-retrain `proprio_attenuate_alpha`!
    """

    def __init__(self, cfg: DexJoCoModelConfig):
        super().__init__()
        self.cfg = cfg
        self.bimanual = bool(cfg.bimanual)
        self.num_arms = int(cfg.num_arms)          # 1 or 2
        self.num_wrist_views = int(cfg.num_wrist_views)
        self.arm_dim = int(cfg.arm_dim)            # 25
        self.action_dim = int(cfg.action_dim)      # 25 or 50
        self.static_dim = int(cfg.static_dim)      # 25 or 50
        self.chunk_len = int(cfg.chunk_len)        # 32
        self.seq_len = self.chunk_len * self.num_arms  # 32 or 64
        self.n_vis = int(cfg.num_vis_tokens)       # 134/138 or 202/210
        self.ego_grid_tokens = int(cfg.spatial_grid * cfg.spatial_grid)  # 64
        self.ego_tokens = int(cfg.ego_tokens)      # 66
        self.wrist_tokens_per_view = int(cfg.wrist_tokens_per_view)      # 68 or 72
        self.wrist_kp_tokens = int(cfg.wrist_kp_tokens)                  # 4 or 8
        self.wrist_grid_tokens = self.wrist_tokens_per_view - self.wrist_kp_tokens  # 64
        self.context_len = int(cfg.context_len)    # 4
        self.use_episodic_mem = bool(cfg.use_episodic_mem)
        self.episodic_mem_decay = float(cfg.episodic_mem_decay)
        self.prop_noise_std = float(cfg.policy_prop_noise_std)
        self.prop_drop_prob = float(cfg.policy_prop_drop_prob)
        self.vis_drop_prob = float(getattr(cfg, "vis_drop_prob", 0.0))
        self.decouple_policy_prop_kv = bool(getattr(cfg, "decouple_policy_prop_kv", True))
        self.default_ode_method = str(getattr(cfg, "ode_method", "shifted_euler"))
        self.default_time_shift_mu = float(getattr(cfg, "time_shift_mu", 0.65))

        # v6.2 toggles (all default False if missing on older configs -> exact v6.1 compat!)
        self.use_fine_wrist_kv = bool(getattr(cfg, "use_fine_wrist_kv", False))
        self.use_quadrant_wrist_mem = bool(getattr(cfg, "use_quadrant_wrist_mem", False))
        self.quadrant_mem_noise_std = float(getattr(cfg, "quadrant_mem_noise_std", 0.05))
        self.quadrant_mem_drop_prob = float(getattr(cfg, "quadrant_mem_drop_prob", 0.15))
        self.use_mmdit_lite = bool(getattr(cfg, "use_mmdit_lite", False))
        self.mmdit_start_layer = int(getattr(cfg, "mmdit_start_layer", 3))
        self.use_norm_balanced_adaln = bool(getattr(cfg, "use_norm_balanced_adaln", False))
        # v6.3 Step 1 & Step 2 toggles (default False for 100% v6.2 backward-compatibility!)
        self.use_ego_mem = bool(getattr(cfg, "use_ego_mem", False))
        self.ego_mem_noise_std = float(getattr(cfg, "ego_mem_noise_std", 0.05))
        self.ego_mem_drop_prob = float(getattr(cfg, "ego_mem_drop_prob", 0.10))
        self.use_rolling_ego_planner = bool(getattr(cfg, "use_rolling_ego_planner", False))
        self.ego_plan_drop_prob = float(getattr(cfg, "ego_plan_drop_prob", 0.15))
        self.ego_plan_num_near = len(getattr(cfg, "ego_plan_near_horizons", (4, 8, 16, 32)))
        self.ego_plan_num_far = len(getattr(cfg, "ego_plan_far_horizons", (64, 128, 192)))
        self.ego_plan_grid = int(getattr(cfg, "ego_plan_grid", 4))
        self.ego_plan_spatial = self.ego_plan_grid * self.ego_plan_grid

        D_lat = int(cfg.latent_dim)      # 256
        D_pol = int(cfg.policy_dim)      # 384
        vit_dim = int(cfg.vit_dim)       # 384
        n_heads = int(cfg.policy_heads)  # 6
        head_dim = D_pol // n_heads      # 64

        self.arm_action_in = nn.Sequential(
            nn.Linear(self.arm_dim, D_pol),
            nn.SiLU(),
            nn.Linear(D_pol, D_pol),
        )
        self.hand_id_embed = nn.Parameter(torch.randn(1, self.num_arms, D_pol) * 0.02)
        self.action_rope = Factorized2DRoPE(
            chunk_len=self.chunk_len,
            bimanual=self.bimanual,
            head_dim=head_dim,
        )

        # Cross-attention visual context projection (broadcast ego grid -> ZERO abs ego coords!)
        self.ctx_proj = nn.Sequential(nn.Linear(D_lat, D_pol), RMSNorm(D_pol))
        self.ctx_time_embed = nn.Parameter(torch.randn(1, self.context_len, 1, D_pol) * 0.02)
        self.ctx_ego_grid_embed = nn.Parameter(torch.randn(1, 1, 1, D_pol) * 0.02)
        self.ctx_rest_vis_embed = nn.Parameter(torch.randn(1, 1, self.n_vis - self.ego_grid_tokens, D_pol) * 0.02)
        if not self.decouple_policy_prop_kv:
            self.ctx_prop_embed = nn.Parameter(torch.randn(1, self.num_arms, D_pol) * 0.02)

        # Online EMA pure-visual episodic memory token projector (PRE-mixer Z_vis space!)
        self.mem_proj = nn.Sequential(RMSNorm(D_lat), nn.Linear(D_lat, D_pol), RMSNorm(D_pol))
        self.mem_slot_embed = nn.Parameter(torch.randn(1, 1, D_pol) * 0.02)

        offsets = torch.tensor(list(cfg.context_offsets), dtype=torch.float32)
        w_mem = torch.pow(torch.tensor(self.episodic_mem_decay, dtype=torch.float32), offsets.abs())
        w_mem = w_mem / w_mem.sum().clamp(min=1e-6)
        self.register_buffer("default_mem_weights", w_mem.view(1, -1, 1), persistent=False)

        # v6.2: Current-frame t full 16x16 fine wrist side-stream in policy_dit KV ONLY!
        if self.use_fine_wrist_kv:
            g16 = int(cfg.dino_img_size) // 14
            ys16, xs16 = torch.meshgrid(
                torch.linspace(-1.0, 1.0, g16, dtype=torch.float32),
                torch.linspace(-1.0, 1.0, g16, dtype=torch.float32),
                indexing="ij",
            )
            self.register_buffer("fine_wrist_xy", torch.stack([xs16, ys16], dim=-1).unsqueeze(0), persistent=False)
            self.fine_wrist_in = nn.Linear(vit_dim + 2, D_pol)
            self.fine_wrist_dwconv = nn.Conv2d(D_pol, D_pol, kernel_size=3, padding=1, groups=D_pol, bias=True)
            self.fine_wrist_norm = RMSNorm(D_pol)
            self.fine_wrist_view_embed = nn.Parameter(torch.randn(1, self.num_wrist_views, 1, D_pol) * 0.02)
            cur_keep_idxs: List[int] = list(range(self.ego_tokens))
            for wi in range(self.num_wrist_views):
                kp_s = self.ego_tokens + wi * self.wrist_tokens_per_view + self.wrist_grid_tokens
                cur_keep_idxs.extend(range(kp_s, kp_s + self.wrist_kp_tokens))
            self.register_buffer("cur_keep_vis_indices", torch.tensor(cur_keep_idxs, dtype=torch.long), persistent=False)

        # v6.2: 3-scale causal quadrant wrist memory (3 KV tokens: fast/med/slow)
        if self.use_quadrant_wrist_mem:
            q_in_dim = self.num_wrist_views * 4 * vit_dim
            self.quad_mem_proj = nn.Sequential(
                nn.Linear(q_in_dim, D_pol),
                RMSNorm(D_pol),
                nn.SiLU(),
                nn.Linear(D_pol, D_pol),
                RMSNorm(D_pol),
            )
            self.quad_mem_scale_embed = nn.Parameter(torch.randn(1, 3, D_pol) * 0.02)
            self.mask_quad_mem_token = nn.Parameter(torch.randn(1, 3, D_pol) * 0.02)

        # v6.3 Step 1: 3-scale slow-decay causal ego quadrant memory KV tokens (1.5s / 5s / 15s)
        if self.use_ego_mem:
            self.ego_mem_proj = nn.Sequential(
                nn.Linear(4 * vit_dim, D_pol),
                RMSNorm(D_pol),
                nn.SiLU(),
                nn.Linear(D_pol, D_pol),
                RMSNorm(D_pol),
            )
            self.ego_mem_scale_embed = nn.Parameter(torch.randn(1, 3, D_pol) * 0.02)
            self.mask_ego_mem_token = nn.Parameter(torch.randn(1, 3, D_pol) * 0.02)

        # v6.3 Step 2: Plan-Conditioned Wrist Flow-IDM (4x16 near-plan spatial tokens + 3 far-goal tokens -> KV!)
        if self.use_rolling_ego_planner:
            self.ego_plan_near_proj = nn.Sequential(
                nn.Linear(vit_dim, D_pol),
                RMSNorm(D_pol),
                nn.SiLU(),
                nn.Linear(D_pol, D_pol),
                RMSNorm(D_pol),
            )
            self.ego_plan_near_slot_embed = nn.Parameter(torch.randn(1, self.ego_plan_num_near, 1, D_pol) * 0.02)
            self.ego_plan_near_spatial_embed = nn.Parameter(torch.randn(1, 1, self.ego_plan_spatial, D_pol) * 0.02)
            if self.ego_plan_num_far > 0:
                self.ego_plan_far_proj = nn.Sequential(
                    nn.Linear(vit_dim, D_pol),
                    RMSNorm(D_pol),
                    nn.SiLU(),
                    nn.Linear(D_pol, D_pol),
                    RMSNorm(D_pol),
                )
                self.ego_plan_far_slot_embed = nn.Parameter(torch.randn(1, self.ego_plan_num_far, D_pol) * 0.02)
            n_plan_kv = self.ego_plan_num_near * self.ego_plan_spatial + self.ego_plan_num_far
            self.mask_ego_plan_token = nn.Parameter(torch.randn(1, n_plan_kv, D_pol) * 0.02)

        # v6.2: Learned [NULL_VIS] token for True Visual-CFG (only created when v6.2 vis_drop/CFG enabled!)
        self.has_null_vis_token = bool(
            self.vis_drop_prob > 0.0 or self.use_norm_balanced_adaln or self.use_mmdit_lite or self.use_fine_wrist_kv
        )
        if self.has_null_vis_token:
            self.null_vis_kv_token = nn.Parameter(torch.randn(1, 1, D_pol) * 0.02)

        # v6.2: Compact current-frame wrist stream for top 3 MMDiT-Lite layers
        if self.use_mmdit_lite:
            n_compact_w = self.num_wrist_views * self.wrist_tokens_per_view
            self.mmdit_wrist_proj = nn.Sequential(nn.Linear(D_lat, D_pol), RMSNorm(D_pol))
            self.mmdit_wrist_pos = nn.Parameter(torch.randn(1, n_compact_w, D_pol) * 0.02)

        # Visual-grounded global AdaLN summary indices: ego_sem (2) + wrist_kp (4 or 8 per wrist)
        vis_sum_idxs: List[int] = list(range(self.ego_grid_tokens, self.ego_tokens))
        for wi in range(self.num_wrist_views):
            kp_start = self.ego_tokens + wi * self.wrist_tokens_per_view + self.wrist_grid_tokens
            vis_sum_idxs.extend(range(kp_start, kp_start + self.wrist_kp_tokens))
        self.register_buffer("vis_summary_indices", torch.tensor(vis_sum_idxs, dtype=torch.long), persistent=False)

        self.time_embed = SinusoidalTimestepEmbedder(D_pol)
        self.vis_global_cond_mlp = nn.Sequential(
            nn.Linear(len(vis_sum_idxs) * D_lat, D_pol),
            RMSNorm(D_pol),
            nn.SiLU(),
            nn.Linear(D_pol, D_pol),
        )
        self.prop_cond_mlp = nn.Sequential(
            nn.Linear(self.static_dim, D_pol),
            RMSNorm(D_pol),
            nn.SiLU(),
            nn.Linear(D_pol, D_pol),
        )

        # v6.2 Norm-Balanced AdaLN: per-wrist RMSNorm + RMSNorm(c_vis) + gamma_p * RMSNorm(c_prop)
        if self.use_norm_balanced_adaln:
            self.ego_sem_cond_norm = RMSNorm(D_lat)
            self.wrist_kp_cond_norms = nn.ModuleList([RMSNorm(D_lat) for _ in range(self.num_wrist_views)])
            self.vis_cond_norm = RMSNorm(D_pol)
            self.prop_cond_norm = RMSNorm(D_pol)
            self.gamma_prop = nn.Parameter(torch.full((D_pol,), 0.5))

        cross_gate_init = 0.25 if self.use_norm_balanced_adaln else 0.05
        blocks: List[nn.Module] = []
        for layer_i in range(int(cfg.policy_depth)):
            if self.use_mmdit_lite and layer_i >= self.mmdit_start_layer:
                blocks.append(
                    MMDiTLiteBlock(
                        D_pol,
                        n_heads,
                        cond_dim=D_pol,
                        mlp_ratio=4.0,
                        dropout=float(cfg.policy_dropout),
                        kv_dim=D_pol,
                        cross_gate_init=cross_gate_init,
                    )
                )
            else:
                blocks.append(
                    AdaLNBlock(
                        D_pol,
                        n_heads,
                        cond_dim=D_pol,
                        mlp_ratio=4.0,
                        dropout=float(cfg.policy_dropout),
                        has_cross_attn=True,
                        kv_dim=D_pol,
                        cross_gate_init=cross_gate_init,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

        self.final_norm = RMSNorm(D_pol, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(D_pol, 2 * D_pol, bias=True))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.arm_action_out = nn.Linear(D_pol, self.arm_dim)

        self._ode_sched_cache: Dict[
            Tuple[int, str, float, torch.device], Tuple[torch.Tensor, Tuple[float, ...], Tuple[float, ...]]
        ] = {}

    @staticmethod
    def _build_shifted_taus(steps: int, mu: float) -> Tuple[List[float], List[float]]:
        """Logit-shifted schedule `tau(t) = t / (t + exp(mu)*(1 - t))` (`tau_0=0, tau_N=1`, fine near tau=0)."""
        e_mu = math.exp(float(mu))
        grid = []
        for i in range(steps + 1):
            t = float(i) / float(steps)
            tau = t / (t + e_mu * (1.0 - t)) if (0.0 < t < 1.0) else t
            grid.append(tau)
        taus = grid[:-1]
        dts = [grid[i + 1] - grid[i] for i in range(steps)]
        return taus, dts

    def _get_ode_schedule(
        self, steps: int, method: str, mu: float, device: torch.device
    ) -> Tuple[torch.Tensor, Tuple[float, ...], Tuple[float, ...]]:
        key = (int(steps), str(method), round(float(mu), 6), device)
        cached = self._ode_sched_cache.get(key)
        if cached is not None:
            return cached
        if method == "shifted_euler":
            taus, dts = self._build_shifted_taus(steps, mu)
            t_seq = torch.tensor(taus, device=device, dtype=torch.float32).contiguous()
            dt_tup = tuple(dts)
            tau_tup = tuple(taus)
        elif method == "midpoint":
            dt = 1.0 / float(steps)
            taus_list: List[float] = []
            for i in range(steps):
                taus_list.append(i * dt)
                taus_list.append((i + 0.5) * dt)
            t_seq = torch.tensor(taus_list, device=device, dtype=torch.float32).contiguous()
            dt_tup = tuple([dt] * steps)
            tau_tup = tuple(taus_list)
        else:
            dt = 1.0 / float(steps)
            taus_list = [i * dt for i in range(steps)]
            t_seq = torch.tensor(taus_list, device=device, dtype=torch.float32).contiguous()
            dt_tup = tuple([dt] * steps)
            tau_tup = tuple(taus_list)
        cached = (t_seq, dt_tup, tau_tup)
        self._ode_sched_cache[key] = cached
        return cached

    def _embed_actions(self, A_tau: torch.Tensor) -> torch.Tensor:
        B, H, _ = A_tau.shape
        x = A_tau.view(B, H, self.num_arms, self.arm_dim)
        x = self.arm_action_in(x)
        x = x + self.hand_id_embed.to(x.dtype).unsqueeze(1)
        return x.reshape(B, H * self.num_arms, -1)

    def _unembed_actions(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return self.arm_action_out(x).view(B, self.chunk_len, self.action_dim)

    def _encode_fine_wrist_tokens(self, fine_wrist_grid_t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Project current-frame `(B, V_w, 16, 16, vit_dim)` -> `(B, V_w * 256, D_pol)` with DWConv3x3."""
        B, V_w, H16, W16, _ = fine_wrist_grid_t.shape
        x = fine_wrist_grid_t.to(dtype)
        xy = self.fine_wrist_xy.to(device=x.device, dtype=dtype).expand(B * V_w, -1, -1, -1)
        x_flat = x.reshape(B * V_w, H16, W16, -1)
        h = self.fine_wrist_in(torch.cat([x_flat, xy], dim=-1))  # (B*V_w, 16, 16, D_pol)
        h = h + self.fine_wrist_dwconv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h = self.fine_wrist_norm(h).reshape(B, V_w, H16 * W16, -1)
        h = h + self.fine_wrist_view_embed.to(dtype)
        return h.reshape(B, V_w * H16 * W16, -1)

    def _encode_context_and_cond(
        self,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        prop_drop_mask: Optional[torch.Tensor] = None,
        vis_drop_mask: Optional[torch.Tensor] = None,
        return_compact_wrist: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        if Z_pol_ctx.ndim == 3:
            Z_pol_ctx = Z_pol_ctx.unsqueeze(1)
        B, T_ctx, N_tok, _ = Z_pol_ctx.shape
        dtype = Z_pol_ctx.dtype
        device = Z_pol_ctx.device

        # Resolve mutually exclusive prop_drop & vis_drop during training if not passed externally
        eff_pdrop: Optional[torch.Tensor] = prop_drop_mask
        eff_vdrop: Optional[torch.Tensor] = vis_drop_mask
        if self.training and eff_pdrop is None and eff_vdrop is None:
            if self.prop_drop_prob > 0.0 or self.vis_drop_prob > 0.0:
                u = torch.rand(B, device=device)
                if self.prop_drop_prob > 0.0:
                    eff_pdrop = u < self.prop_drop_prob
                if self.vis_drop_prob > 0.0:
                    eff_vdrop = (u >= self.prop_drop_prob) & (u < (self.prop_drop_prob + self.vis_drop_prob))

        vdrop_b: Optional[torch.Tensor] = (
            eff_vdrop.to(device=device, dtype=torch.bool).reshape(B) if eff_vdrop is not None else None
        )

        # 1. Visual context tokens across T_ctx frames
        vis_raw = Z_pol_ctx[:, :, : self.n_vis]  # (B, T_ctx, N_vis, 256)
        vis_pol_all = self.ctx_proj(vis_raw)     # (B, T_ctx, N_vis, 384)
        vis_slot = torch.cat(
            [
                self.ctx_ego_grid_embed.to(dtype).expand(1, 1, self.ego_grid_tokens, -1),
                self.ctx_rest_vis_embed.to(dtype),
            ],
            dim=2,
        )
        vis_pol_all = vis_pol_all + self.ctx_time_embed[:, -T_ctx:].to(dtype) + vis_slot

        if self.use_fine_wrist_kv and fine_wrist_grid_t is not None:
            parts: List[torch.Tensor] = []
            if T_ctx > 1:
                parts.append(vis_pol_all[:, :-1].reshape(B, (T_ctx - 1) * self.n_vis, -1))
            cur_keep = vis_pol_all[:, -1].index_select(1, self.cur_keep_vis_indices.to(device))
            parts.append(cur_keep)
            fine_toks = self._encode_fine_wrist_tokens(fine_wrist_grid_t, dtype)
            parts.append(fine_toks)
            vis_kv = torch.cat(parts, dim=1)
        else:
            vis_kv = vis_pol_all.reshape(B, T_ctx * self.n_vis, -1)

        # 2. Online EMA pure-visual episodic memory token z_mem (PRE-mixer Z_vis space!)
        if self.use_episodic_mem:
            if z_mem is None:
                vis_means = vis_raw.mean(dim=2)
                w = self.default_mem_weights[:, -T_ctx:].to(device=device, dtype=vis_means.dtype)
                w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
                z_mem_in = (vis_means * w).sum(dim=1)
            else:
                z_mem_in = z_mem.to(dtype).reshape(B, -1)
            mem_tok = self.mem_proj(z_mem_in).unsqueeze(1) + self.mem_slot_embed.to(dtype)
            vis_kv = torch.cat([vis_kv, mem_tok], dim=1)

        # Mask ALL visual KV tokens with learned [NULL_VIS] when vis_drop_mask is active
        if vdrop_b is not None and self.has_null_vis_token:
            null_v = self.null_vis_kv_token.to(dtype).expand_as(vis_kv)
            vis_kv = torch.where(vdrop_b.view(B, 1, 1), null_v, vis_kv)

        kv_parts: List[torch.Tensor] = [vis_kv]

        # 3. Legacy v6.0 prop KV path (OFF when decouple_policy_prop_kv=True -> ZERO proprio in KV!)
        has_prop_slots = N_tok >= (self.n_vis + self.num_arms)
        if (not self.decouple_policy_prop_kv) and has_prop_slots:
            prop_cur_lat = Z_pol_ctx[:, -1, self.n_vis : self.n_vis + self.num_arms]
            prop_cur_tok = self.ctx_proj(prop_cur_lat) + self.ctx_prop_embed.to(dtype)
            kv_parts.append(prop_cur_tok)

        # 4. v6.2: 3-scale causal quadrant wrist memory KV tokens (mem_fast, mem_med, mem_slow)
        if self.use_quadrant_wrist_mem:
            mask_q = self.mask_quad_mem_token.to(dtype).expand(B, -1, -1)
            if wrist_mem_q is not None:
                qm = wrist_mem_q.to(device=device, dtype=dtype).reshape(B, 3, -1)
                if self.training and self.quadrant_mem_noise_std > 0.0:
                    qm = qm + torch.randn_like(qm) * self.quadrant_mem_noise_std
                q_toks = self.quad_mem_proj(qm) + self.quad_mem_scale_embed.to(dtype)
                q_drop = torch.zeros(B, device=device, dtype=torch.bool)
                if self.training and self.quadrant_mem_drop_prob > 0.0:
                    q_drop = torch.rand(B, device=device) < self.quadrant_mem_drop_prob
                if vdrop_b is not None:
                    q_drop = q_drop | vdrop_b
                q_toks = torch.where(q_drop.view(B, 1, 1), mask_q, q_toks)
            else:
                q_toks = mask_q
            kv_parts.append(q_toks)

        # 4b. v6.3 Step 1: 3-scale slow-decay causal ego memory KV tokens (1.5s / 5s / 15s)
        if self.use_ego_mem:
            mask_e = self.mask_ego_mem_token.to(dtype).expand(B, -1, -1)
            if ego_mem_q is not None:
                em = ego_mem_q.to(device=device, dtype=dtype).reshape(B, 3, -1)
                if self.training and self.ego_mem_noise_std > 0.0:
                    em = em + torch.randn_like(em) * self.ego_mem_noise_std
                e_toks = self.ego_mem_proj(em) + self.ego_mem_scale_embed.to(dtype)
                e_drop = torch.zeros(B, device=device, dtype=torch.bool)
                if self.training and self.ego_mem_drop_prob > 0.0:
                    e_drop = torch.rand(B, device=device) < self.ego_mem_drop_prob
                if vdrop_b is not None:
                    e_drop = e_drop | vdrop_b
                e_toks = torch.where(e_drop.view(B, 1, 1), mask_e, e_toks)
            else:
                e_toks = mask_e
            kv_parts.append(e_toks)

        # 4c. v6.3 Step 2: Rolling Ego Planner visual plan tokens (4x16 near + 3 far -> KV!)
        if self.use_rolling_ego_planner:
            mask_p = self.mask_ego_plan_token.to(dtype).expand(B, -1, -1)
            if ego_plan_tokens is not None:
                ep = ego_plan_tokens.to(device=device, dtype=dtype)  # (B, M, 16, 384)
                near_ep = ep[:, : self.ego_plan_num_near]
                near_toks = (
                    self.ego_plan_near_proj(near_ep)
                    + self.ego_plan_near_slot_embed.to(dtype)
                    + self.ego_plan_near_spatial_embed.to(dtype)
                ).reshape(B, self.ego_plan_num_near * self.ego_plan_spatial, -1)
                if self.ego_plan_num_far > 0 and ep.shape[1] > self.ego_plan_num_near:
                    far_mean = ep[:, self.ego_plan_num_near : self.ego_plan_num_near + self.ego_plan_num_far].mean(dim=2)
                    far_toks = self.ego_plan_far_proj(far_mean) + self.ego_plan_far_slot_embed.to(dtype)
                    p_toks = torch.cat([near_toks, far_toks], dim=1)
                else:
                    p_toks = near_toks
                p_drop = torch.zeros(B, device=device, dtype=torch.bool)
                if self.training and self.ego_plan_drop_prob > 0.0:
                    p_drop = torch.rand(B, device=device) < self.ego_plan_drop_prob
                if vdrop_b is not None:
                    p_drop = p_drop | vdrop_b
                p_toks = torch.where(p_drop.view(B, 1, 1), mask_p, p_toks)
            else:
                p_toks = mask_p
            kv_parts.append(p_toks)

        ctx = torch.cat(kv_parts, dim=1) if len(kv_parts) > 1 else kv_parts[0]

        # 5. Compact current-frame wrist tokens for top 3 MMDiT-Lite layers
        compact_wrist_t: Optional[torch.Tensor] = None
        if self.use_mmdit_lite:
            w_cur_lat = vis_raw[:, -1, self.ego_tokens : self.n_vis]  # (B, V_w * wrist_tok, 256)
            compact_wrist_t = self.mmdit_wrist_proj(w_cur_lat) + self.mmdit_wrist_pos.to(dtype)
            if vdrop_b is not None and self.has_null_vis_token:
                null_w = self.null_vis_kv_token.to(dtype).expand_as(compact_wrist_t)
                compact_wrist_t = torch.where(vdrop_b.view(B, 1, 1), null_w, compact_wrist_t)

        # 6. Visual-Grounded Global AdaLN (norm-balanced in v6.2!)
        if self.use_norm_balanced_adaln:
            cur_vis = vis_raw[:, -1]
            sum_parts = [self.ego_sem_cond_norm(cur_vis[:, self.ego_grid_tokens : self.ego_tokens])]
            for wi in range(self.num_wrist_views):
                kp_s = self.ego_tokens + wi * self.wrist_tokens_per_view + self.wrist_grid_tokens
                sum_parts.append(self.wrist_kp_cond_norms[wi](cur_vis[:, kp_s : kp_s + self.wrist_kp_tokens]))
            vis_sum_toks = torch.cat(sum_parts, dim=1)
        else:
            vis_sum_toks = vis_raw[:, -1].index_select(1, self.vis_summary_indices.to(device))

        c_vis = self.vis_global_cond_mlp(vis_sum_toks.reshape(B, -1))
        if vdrop_b is not None:
            c_vis = c_vis * (~vdrop_b).view(B, 1).to(c_vis.dtype)

        if static_prop_t is not None:
            p_t = static_prop_t[..., : self.static_dim].to(dtype)
            if p_t.ndim == 3:
                p_t = p_t[:, -1]
        elif self.decouple_policy_prop_kv and has_prop_slots:
            p_t = Z_pol_ctx[:, -1, self.n_vis : self.n_vis + self.num_arms, : self.arm_dim].reshape(B, self.static_dim).to(dtype)
        else:
            p_t = None

        if p_t is not None:
            if self.training and self.prop_noise_std > 0.0:
                p_t = p_t + torch.randn_like(p_t) * self.prop_noise_std
            if eff_pdrop is not None:
                keep = (~eff_pdrop.to(device=device, dtype=torch.bool)).view(B, 1).to(dtype)
                p_t = p_t * keep
            c_prop = self.prop_cond_mlp(p_t)
            if self.use_norm_balanced_adaln:
                global_cond = self.vis_cond_norm(c_vis) + self.gamma_prop.to(c_prop.dtype) * self.prop_cond_norm(c_prop)
            else:
                global_cond = c_vis + c_prop
        else:
            global_cond = self.vis_cond_norm(c_vis) if self.use_norm_balanced_adaln else c_vis

        if return_compact_wrist:
            return ctx, global_cond, compact_wrist_t
        return ctx, global_cond

    def precompute_context_kvs(
        self,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
        return_compact_wrist: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]],
        Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]],
    ]:
        """Precompute Cross-Attn KV, `global_cond`, and optional `compact_wrist_t` (supports Visual-CFG & Prop-Atten!)."""
        B = Z_pol_ctx.shape[0]
        device = Z_pol_ctx.device

        if float(visual_cfg_scale) > 1.0 and self.has_null_vis_token:
            z_pol_2 = torch.cat([Z_pol_ctx, Z_pol_ctx], dim=0)
            p_2 = torch.cat([static_prop_t, static_prop_t], dim=0) if static_prop_t is not None else None
            zm_2 = torch.cat([z_mem, z_mem], dim=0) if z_mem is not None else None
            fw_2 = torch.cat([fine_wrist_grid_t, fine_wrist_grid_t], dim=0) if fine_wrist_grid_t is not None else None
            qm_2 = torch.cat([wrist_mem_q, wrist_mem_q], dim=0) if wrist_mem_q is not None else None
            em_2 = torch.cat([ego_mem_q, ego_mem_q], dim=0) if ego_mem_q is not None else None
            ep_2 = torch.cat([ego_plan_tokens, ego_plan_tokens], dim=0) if ego_plan_tokens is not None else None
            vdrop = torch.cat(
                [torch.zeros(B, device=device, dtype=torch.bool), torch.ones(B, device=device, dtype=torch.bool)],
                dim=0,
            )
            ctx, global_cond, compact_w = self._encode_context_and_cond(
                z_pol_2,
                p_2,
                z_mem=zm_2,
                fine_wrist_grid_t=fw_2,
                wrist_mem_q=qm_2,
                ego_mem_q=em_2,
                ego_plan_tokens=ep_2,
                vis_drop_mask=vdrop,
                return_compact_wrist=True,
            )
        elif float(proprio_attenuate_alpha) > 0.0:
            ctx, global_cond_full, compact_w = self._encode_context_and_cond(
                Z_pol_ctx,
                static_prop_t,
                z_mem=z_mem,
                fine_wrist_grid_t=fine_wrist_grid_t,
                wrist_mem_q=wrist_mem_q,
                ego_mem_q=ego_mem_q,
                ego_plan_tokens=ego_plan_tokens,
                return_compact_wrist=True,
            )
            p_zero = torch.zeros(B, self.static_dim, device=device, dtype=Z_pol_ctx.dtype)
            _, global_cond_noprop, _ = self._encode_context_and_cond(
                Z_pol_ctx,
                p_zero,
                z_mem=z_mem,
                fine_wrist_grid_t=fine_wrist_grid_t,
                wrist_mem_q=wrist_mem_q,
                ego_mem_q=ego_mem_q,
                ego_plan_tokens=ego_plan_tokens,
                return_compact_wrist=True,
            )
            global_cond = torch.cat([global_cond_full, global_cond_noprop], dim=0)
        else:
            ctx, global_cond, compact_w = self._encode_context_and_cond(
                Z_pol_ctx,
                static_prop_t,
                z_mem=z_mem,
                fine_wrist_grid_t=fine_wrist_grid_t,
                wrist_mem_q=wrist_mem_q,
                ego_mem_q=ego_mem_q,
                ego_plan_tokens=ego_plan_tokens,
                return_compact_wrist=True,
            )

        cached_kvs = [blk.precompute_kv(ctx) for blk in self.blocks]
        if return_compact_wrist:
            return global_cond, cached_kvs, compact_w
        return global_cond, cached_kvs

    def precompute_ode_schedule(
        self,
        global_cond: torch.Tensor,
        steps: int = 8,
        method: str = "shifted_euler",
        time_shift_mu: Optional[float] = None,
        return_taus: bool = False,
    ) -> Union[
        Tuple[List[List[Tuple[torch.Tensor, ...]]], List[Tuple[torch.Tensor, torch.Tensor]], Tuple[float, ...]],
        Tuple[
            List[List[Tuple[torch.Tensor, ...]]],
            List[Tuple[torch.Tensor, torch.Tensor]],
            Tuple[float, ...],
            Tuple[float, ...],
        ],
    ]:
        mu = self.default_time_shift_mu if time_shift_mu is None else float(time_shift_mu)
        t_seq, dt_tup, tau_tup = self._get_ode_schedule(steps, method, mu, global_cond.device)
        G = global_cond.shape[0]
        n_evals = t_seq.shape[0]
        t_emb = self.time_embed(t_seq)  # (n_evals, 384)
        cond_all = (t_emb.unsqueeze(1) + global_cond.unsqueeze(0)).reshape(n_evals * G, -1)

        per_block_all = [blk.precompute_adaln(cond_all) for blk in self.blocks]
        f_shift_all, f_scale_all = self.final_adaLN(cond_all).unsqueeze(1).chunk(2, dim=-1)
        f_scale_p1_all = f_scale_all + 1.0

        step_block_mods: List[List[Tuple[torch.Tensor, ...]]] = []
        step_final_mods: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for s in range(n_evals):
            lo, hi = s * G, (s + 1) * G
            step_block_mods.append([tuple(m[lo:hi] for m in b_mods) for b_mods in per_block_all])
            step_final_mods.append((f_shift_all[lo:hi], f_scale_p1_all[lo:hi]))
        if return_taus:
            return step_block_mods, step_final_mods, dt_tup, tau_tup
        return step_block_mods, step_final_mods, dt_tup

    def _forward_step_precomputed(
        self,
        A_tau: torch.Tensor,
        cached_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        block_mods: List[Tuple[torch.Tensor, ...]],
        final_mod: Tuple[torch.Tensor, torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
        compact_wrist_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self._embed_actions(A_tau)
        x_vis = compact_wrist_t
        for blk, kv, mods in zip(self.blocks, cached_kvs, block_mods):
            if isinstance(blk, MMDiTLiteBlock):
                assert x_vis is not None, "MMDiTLiteBlock requires compact_wrist_t!"
                x, x_vis = blk.forward_precomputed(x, x_vis, kv, mods, rope_act=rope)
            else:
                x = blk.forward_precomputed(x, kv, mods, rope=rope)
        shift, scale_p1 = final_mod
        B = x.shape[0]
        if shift.shape[0] != 1 and shift.shape[0] != B:
            shift = _expand_batch_mod(shift, B)
            scale_p1 = _expand_batch_mod(scale_p1, B)
        x = torch.addcmul(shift, self.final_norm(x), scale_p1)
        return self._unembed_actions(x)

    def _forward_with_cached(
        self,
        A_tau: torch.Tensor,
        tau: torch.Tensor,
        global_cond: torch.Tensor,
        cached_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        rope: Tuple[torch.Tensor, torch.Tensor],
        compact_wrist_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cond = self.time_embed(tau) + global_cond
        x = self._embed_actions(A_tau)
        x_vis = compact_wrist_t
        for blk, kv in zip(self.blocks, cached_kvs):
            if isinstance(blk, MMDiTLiteBlock):
                assert x_vis is not None
                x, x_vis = blk(x, x_vis, cond, context=None, rope_act=rope, cached_kv=kv)
            else:
                x = blk(x, cond, context=None, rope=rope, cached_kv=kv)
        shift, scale = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self._unembed_actions(x)

    def _eval_guided_step_precomputed(
        self,
        A: torch.Tensor,
        cached_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        block_mods: List[Tuple[torch.Tensor, ...]],
        final_mod: Tuple[torch.Tensor, torch.Tensor],
        rope: Tuple[torch.Tensor, torch.Tensor],
        compact_wrist_t: Optional[torch.Tensor],
        tau_val: float,
        visual_cfg_scale: float,
        proprio_attenuate_alpha: float,
    ) -> torch.Tensor:
        if visual_cfg_scale > 1.0 and self.has_null_vis_token:
            B = A.shape[0]
            A_cat = torch.cat([A, A], dim=0)
            v_cat = self._forward_step_precomputed(A_cat, cached_kvs, block_mods, final_mod, rope, compact_wrist_t)
            v_c, v_u = v_cat[:B], v_cat[B:]
            w = 1.0 + (visual_cfg_scale - 1.0) * math.sin(math.pi * float(tau_val))
            return v_u + w * (v_c - v_u)
        if proprio_attenuate_alpha > 0.0:
            B = A.shape[0]
            A_cat = torch.cat([A, A], dim=0)
            v_cat = self._forward_step_precomputed(A_cat, cached_kvs, block_mods, final_mod, rope, compact_wrist_t)
            v_full, v_noprop = v_cat[:B], v_cat[B:]
            return (1.0 - proprio_attenuate_alpha) * v_full + proprio_attenuate_alpha * v_noprop
        return self._forward_step_precomputed(A, cached_kvs, block_mods, final_mod, rope, compact_wrist_t)

    def integrate_ode_precomputed(
        self,
        noise: torch.Tensor,
        cached_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        step_block_mods: List[List[Tuple[torch.Tensor, ...]]],
        step_final_mods: List[Tuple[torch.Tensor, torch.Tensor]],
        steps: int = 8,
        method: str = "shifted_euler",
        dt_schedule: Optional[Tuple[float, ...]] = None,
        *,
        compact_wrist_t: Optional[torch.Tensor] = None,
        tau_schedule: Optional[Tuple[float, ...]] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
    ) -> torch.Tensor:
        A = noise
        rope = self.action_rope.get_cos_sin(A.device, A.dtype)
        dts = dt_schedule if dt_schedule is not None else tuple([1.0 / float(steps)] * steps)
        w0 = float(visual_cfg_scale)
        p_att = float(proprio_attenuate_alpha)
        if tau_schedule is None:
            n_evals = (2 * steps) if method == "midpoint" else steps
            taus = tuple([i / float(max(n_evals, 1)) for i in range(n_evals)])
        else:
            taus = tau_schedule

        if method == "midpoint":
            for i in range(steps):
                dt = dts[i]
                s0 = 2 * i
                v0 = self._eval_guided_step_precomputed(
                    A, cached_kvs, step_block_mods[s0], step_final_mods[s0], rope, compact_wrist_t, taus[s0], w0, p_att
                )
                A_mid = A + (0.5 * dt) * v0
                v_mid = self._eval_guided_step_precomputed(
                    A_mid,
                    cached_kvs,
                    step_block_mods[s0 + 1],
                    step_final_mods[s0 + 1],
                    rope,
                    compact_wrist_t,
                    taus[s0 + 1],
                    w0,
                    p_att,
                )
                A = A + dt * v_mid
        else:
            for i in range(steps):
                v0 = self._eval_guided_step_precomputed(
                    A, cached_kvs, step_block_mods[i], step_final_mods[i], rope, compact_wrist_t, taus[i], w0, p_att
                )
                A = A + dts[i] * v0
        return A

    def integrate_ode_cached(
        self,
        noise: torch.Tensor,
        global_cond: torch.Tensor,
        cached_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        steps: int = 8,
        method: str = "shifted_euler",
        time_shift_mu: Optional[float] = None,
        *,
        compact_wrist_t: Optional[torch.Tensor] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
    ) -> torch.Tensor:
        w0 = float(visual_cfg_scale)
        p_att = float(proprio_attenuate_alpha)
        guided = (w0 > 1.0 and self.has_null_vis_token) or (p_att > 0.0)
        G_ctx = 2 if guided else 1
        if global_cond.shape[0] == G_ctx:
            step_block_mods, step_final_mods, dt_tup, tau_tup = self.precompute_ode_schedule(
                global_cond, steps=steps, method=method, time_shift_mu=time_shift_mu, return_taus=True
            )
            return self.integrate_ode_precomputed(
                noise,
                cached_kvs,
                step_block_mods,
                step_final_mods,
                steps=steps,
                method=method,
                dt_schedule=dt_tup,
                compact_wrist_t=compact_wrist_t,
                tau_schedule=tau_tup,
                visual_cfg_scale=w0,
                proprio_attenuate_alpha=p_att,
            )

        B = noise.shape[0]
        A = noise
        mu = self.default_time_shift_mu if time_shift_mu is None else float(time_shift_mu)
        t_seq, dt_tup, tau_tup = self._get_ode_schedule(steps, method, mu, A.device)
        rope = self.action_rope.get_cos_sin(A.device, A.dtype)

        def _eval_v(a_in: torch.Tensor, s_idx: int) -> torch.Tensor:
            if w0 > 1.0 and self.has_null_vis_token:
                t_b = t_seq[s_idx].expand(2 * B)
                v_cat = self._forward_with_cached(torch.cat([a_in, a_in], dim=0), t_b, global_cond, cached_kvs, rope, compact_wrist_t)
                w = 1.0 + (w0 - 1.0) * math.sin(math.pi * float(tau_tup[s_idx]))
                return v_cat[B:] + w * (v_cat[:B] - v_cat[B:])
            if p_att > 0.0:
                t_b = t_seq[s_idx].expand(2 * B)
                v_cat = self._forward_with_cached(torch.cat([a_in, a_in], dim=0), t_b, global_cond, cached_kvs, rope, compact_wrist_t)
                return (1.0 - p_att) * v_cat[:B] + p_att * v_cat[B:]
            return self._forward_with_cached(a_in, t_seq[s_idx].expand(B), global_cond, cached_kvs, rope, compact_wrist_t)

        if method == "midpoint":
            for i in range(steps):
                dt = dt_tup[i]
                v0 = _eval_v(A, 2 * i)
                A_mid = A + (0.5 * dt) * v0
                v_mid = _eval_v(A_mid, 2 * i + 1)
                A = A + dt * v_mid
        else:
            for i in range(steps):
                A = A + dt_tup[i] * _eval_v(A, i)
        return A

    def forward(
        self,
        A_tau: torch.Tensor,
        tau: torch.Tensor,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        prop_drop_mask: Optional[torch.Tensor] = None,
        vis_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx, global_cond, compact_w = self._encode_context_and_cond(
            Z_pol_ctx,
            static_prop_t,
            z_mem=z_mem,
            fine_wrist_grid_t=fine_wrist_grid_t,
            wrist_mem_q=wrist_mem_q,
            ego_mem_q=ego_mem_q,
            ego_plan_tokens=ego_plan_tokens,
            prop_drop_mask=prop_drop_mask,
            vis_drop_mask=vis_drop_mask,
            return_compact_wrist=True,
        )
        cond = self.time_embed(tau) + global_cond
        x = self._embed_actions(A_tau)
        x_vis = compact_w
        rope = self.action_rope.get_cos_sin(x.device, x.dtype)
        for blk in self.blocks:
            if isinstance(blk, MMDiTLiteBlock):
                assert x_vis is not None
                x, x_vis = blk(x, x_vis, cond, context=ctx, rope_act=rope)
            else:
                x = blk(x, cond, context=ctx, rope=rope)
        shift, scale = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return self._unembed_actions(x)

    def sample_ode(
        self,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        eps: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        method: Optional[str] = None,
        time_shift_mu: Optional[float] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Integrate flow from `tau=0 -> 1` returning action chunk `(B, 32, 25/50)`."""
        if eps is None and static_prop_t is not None and static_prop_t.ndim == 3 and static_prop_t.shape[1] == self.chunk_len:
            eps = static_prop_t
            static_prop_t = None
        if eps is None:
            B = Z_pol_ctx.shape[0]
            eps = torch.zeros(B, self.chunk_len, self.action_dim, device=Z_pol_ctx.device, dtype=Z_pol_ctx.dtype)
        n_steps = int(self.cfg.ode_steps if steps is None else steps)
        eff_method = self.default_ode_method if method is None else str(method)
        global_cond, cached_kvs, compact_w = self.precompute_context_kvs(
            Z_pol_ctx,
            static_prop_t,
            z_mem=z_mem,
            fine_wrist_grid_t=fine_wrist_grid_t,
            wrist_mem_q=wrist_mem_q,
            ego_mem_q=ego_mem_q,
            ego_plan_tokens=ego_plan_tokens,
            visual_cfg_scale=visual_cfg_scale,
            proprio_attenuate_alpha=proprio_attenuate_alpha,
            return_compact_wrist=True,
        )
        return self.integrate_ode_cached(
            eps,
            global_cond,
            cached_kvs,
            steps=n_steps,
            method=eff_method,
            time_shift_mu=time_shift_mu,
            compact_wrist_t=compact_w,
            visual_cfg_scale=visual_cfg_scale,
            proprio_attenuate_alpha=proprio_attenuate_alpha,
        )

    sample = sample_ode


class PureVisualCriticSuite(nn.Module):
    """Label-Free Pure-Visual Critic Suite strictly attached to `Z_vis` (`[:, :n_vis]`, ZERO proprio!).

    v6.1 Dual-Branch Wrist-Primary `Fail_vis`:
    - `fail_wrist_head(zw)` predicts off-manifold failure risk strictly from pure wrist tokens
      (100% immune to `rand_full` `ego` camera/lighting shifts!).
    - `fail_joint_head([zv, ze, zw, ze*zw, |ze-zw|])` captures global scene & ego-wrist consistency.
    - `Fail_vis_logit = 0.75 * Fail_wrist_logit + 0.25 * Fail_joint_logit`.
    """

    def __init__(self, cfg: DexJoCoModelConfig):
        super().__init__()
        D = int(cfg.latent_dim)
        heads = int(cfg.spatial_heads)
        self.ego_tokens = int(cfg.ego_tokens)  # 66
        self.n_vis = int(cfg.num_vis_tokens)   # 134 or 202
        self.action_dim = int(cfg.action_dim)

        self.vis_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.vis_nq = RMSNorm(D)
        self.vis_nkv = RMSNorm(D)
        self.vis_attn = MultiHeadAttention(D, heads, qk_norm=True)
        self.vis_out_norm = RMSNorm(D)

        self.ego_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.ego_nq = RMSNorm(D)
        self.ego_nkv = RMSNorm(D)
        self.ego_attn = MultiHeadAttention(D, heads, qk_norm=True)
        self.ego_out_norm = RMSNorm(D)

        self.wrist_q = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.wrist_nq = RMSNorm(D)
        self.wrist_nkv = RMSNorm(D)
        self.wrist_attn = MultiHeadAttention(D, heads, qk_norm=True)
        self.wrist_out_norm = RMSNorm(D)

        self.use_dual_v_vis = bool(getattr(cfg, "use_dual_v_vis", False))
        self.dual_v_softmin_beta = float(getattr(cfg, "dual_v_softmin_beta", 8.0))

        if self.use_dual_v_vis:
            self.v_wrist_head = nn.Sequential(
                nn.Linear(D, D),
                RMSNorm(D),
                nn.SiLU(),
                nn.Linear(D, 1),
            )
            self.v_joint_head = nn.Sequential(
                nn.Linear(2 * D, D),
                RMSNorm(D),
                nn.SiLU(),
                nn.Linear(D, 1),
            )
        else:
            self.v_vis_head = nn.Sequential(
                nn.Linear(2 * D, D),
                RMSNorm(D),
                nn.SiLU(),
                nn.Linear(D, 1),
            )

        self.dv_head = nn.Sequential(
            nn.Linear(4 * D, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )

        # Dual-branch Wrist-Primary Fail_vis (eliminates ego rand_full false alarms!)
        self.fail_wrist_head = nn.Sequential(
            nn.Linear(D, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, 1),
        )
        self.fail_joint_head = nn.Sequential(
            nn.Linear(5 * D, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, 1),
        )

        self.idm_head = nn.Sequential(
            nn.Linear(3 * D, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, self.action_dim),
        )

    def pool_vis(self, Z_or_Zvis: torch.Tensor) -> torch.Tensor:
        Z_vis = Z_or_Zvis[:, : self.n_vis]
        q = self.vis_q.to(Z_vis.dtype).expand(Z_vis.shape[0], -1, -1)
        return self.vis_out_norm((q + self.vis_attn(self.vis_nq(q), self.vis_nkv(Z_vis))).squeeze(1))

    def pool_ego(self, Z_or_Zego: torch.Tensor) -> torch.Tensor:
        Z_ego = Z_or_Zego[:, : self.ego_tokens]
        q = self.ego_q.to(Z_ego.dtype).expand(Z_ego.shape[0], -1, -1)
        return self.ego_out_norm((q + self.ego_attn(self.ego_nq(q), self.ego_nkv(Z_ego))).squeeze(1))

    def pool_wrist(self, Z_or_Zvis: torch.Tensor) -> torch.Tensor:
        Z_w = Z_or_Zvis[:, self.ego_tokens : self.n_vis] if Z_or_Zvis.shape[1] >= self.n_vis else Z_or_Zvis
        q = self.wrist_q.to(Z_w.dtype).expand(Z_w.shape[0], -1, -1)
        return self.wrist_out_norm((q + self.wrist_attn(self.wrist_nq(q), self.wrist_nkv(Z_w))).squeeze(1))

    def eval_delta_v_from_pooled(
        self,
        vis_a: torch.Tensor,
        wrist_a: torch.Tensor,
        vis_b: torch.Tensor,
        wrist_b: torch.Tensor,
    ) -> torch.Tensor:
        """Exact antisymmetric `dV_vis(a, b) in [-1, 1]` (`dV(a,a)==0`, `dV(b,a)==-dV(a,b)`)."""
        feat_ab = torch.cat([vis_b - vis_a, vis_a * vis_b, wrist_b - wrist_a, wrist_a * wrist_b], dim=-1)
        feat_ba = torch.cat([vis_a - vis_b, vis_b * vis_a, wrist_a - wrist_b, wrist_b * wrist_a], dim=-1)
        logit = 0.5 * (self.dv_head(feat_ab) - self.dv_head(feat_ba))
        return torch.tanh(logit)

    def eval_delta_v(self, Z_vis_a: torch.Tensor, Z_vis_b: torch.Tensor) -> torch.Tensor:
        va = self.pool_vis(Z_vis_a)
        wa = self.pool_wrist(Z_vis_a)
        vb = self.pool_vis(Z_vis_b)
        wb = self.pool_wrist(Z_vis_b)
        return self.eval_delta_v_from_pooled(va, wa, vb, wb)

    def _fuse_dual_v(self, v_wrist: torch.Tensor, v_joint: torch.Tensor) -> torch.Tensor:
        """Exact smooth softmin_beta(V_wrist, V_joint) in fp32 -> `[0, 1]`."""
        beta = max(float(self.dual_v_softmin_beta), 1e-3)
        stacked = torch.stack([-beta * v_wrist.float(), -beta * v_joint.float()], dim=-1)
        v_vis = (-(torch.logsumexp(stacked, dim=-1) - math.log(2.0)) / beta).clamp(0.0, 1.0)
        return v_vis.to(v_joint.dtype)

    def predict_value_components(self, Z_or_Zvis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(V_vis, V_wrist, V_joint)`, each `(N, 1)` strictly from pure-visual `Z_vis`."""
        Z_vis = Z_or_Zvis[:, : self.n_vis]
        zv = self.pool_vis(Z_vis)
        zw = self.pool_wrist(Z_vis)
        if self.use_dual_v_vis:
            vw = torch.sigmoid(self.v_wrist_head(zw))
            vj = torch.sigmoid(self.v_joint_head(torch.cat([zv, zw], dim=-1)))
            vv = self._fuse_dual_v(vw, vj)
            return vv, vw, vj
        vv = torch.sigmoid(self.v_vis_head(torch.cat([zv, zw], dim=-1)))
        return vv, vv, vv

    def eval_visual(
        self,
        Z_or_Zvis: torch.Tensor,
        Z_t2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate ALL pure-visual heads strictly from `Z_vis = Z[:, :n_vis]` (ZERO proprio!)."""
        Z_vis = Z_or_Zvis[:, : self.n_vis]
        zv = self.pool_vis(Z_vis)
        ze = self.pool_ego(Z_vis)
        zw = self.pool_wrist(Z_vis)

        if self.use_dual_v_vis:
            v_wrist_logit = self.v_wrist_head(zw)
            v_joint_logit = self.v_joint_head(torch.cat([zv, zw], dim=-1))
            v_wrist = torch.sigmoid(v_wrist_logit)
            v_joint = torch.sigmoid(v_joint_logit)
            v_vis = self._fuse_dual_v(v_wrist, v_joint)
            v_logit = torch.logit(v_vis.float().clamp(1e-5, 1.0 - 1e-5)).to(v_vis.dtype)
        else:
            v_logit = self.v_vis_head(torch.cat([zv, zw], dim=-1))
            v_vis = torch.sigmoid(v_logit)
            v_wrist_logit = v_logit
            v_joint_logit = v_logit
            v_wrist = v_vis
            v_joint = v_vis

        fail_wrist_logit = self.fail_wrist_head(zw)
        fail_joint_logit = self.fail_joint_head(torch.cat([zv, ze, zw, ze * zw, (ze - zw).abs()], dim=-1))
        fail_vis_logit = 0.75 * fail_wrist_logit + 0.25 * fail_joint_logit

        out: Dict[str, torch.Tensor] = {
            "vis_pooled": zv,
            "ego_pooled": ze,
            "wrist_pooled": zw,
            "V_vis_logit": v_logit,
            "V_vis": v_vis,
            "V_wrist_logit": v_wrist_logit,
            "V_joint_logit": v_joint_logit,
            "V_wrist": v_wrist,
            "V_joint": v_joint,
            "Fail_wrist_logit": fail_wrist_logit,
            "Fail_joint_logit": fail_joint_logit,
            "Fail_vis_logit": fail_vis_logit,
            "Fail_vis": torch.sigmoid(fail_vis_logit),
        }
        if Z_t2 is not None:
            zv2 = self.pool_vis(Z_t2)
            zw2 = self.pool_wrist(Z_t2)
            out["a_idm"] = self.idm_head(torch.cat([zv, zv2, zw2 - zw], dim=-1))
        return out


class DexJoCoDINOJEPA(nn.Module):
    """Next-Gen DexJoCo DINO-JEPA v6.1 World-Action Model (supports both single-arm V=2 & bimanual V=3)."""

    def __init__(
        self,
        cfg: Optional[DexJoCoModelConfig] = None,
        pretrained_dino: bool = True,
        ood_num_clusters: int = 16,
    ):
        super().__init__()
        self.cfg = cfg or DexJoCoModelConfig()
        self.bimanual = bool(self.cfg.bimanual)
        self.num_views = int(self.cfg.num_views)
        self.num_arms = int(self.cfg.num_arms)
        self.ego_tokens = int(self.cfg.ego_tokens)
        self.num_vis_tokens = int(self.cfg.num_vis_tokens)
        self.num_latent_tokens = int(self.cfg.num_latent_tokens)
        self.latent_dim = int(self.cfg.latent_dim)
        self.goal_bank_size = int(self.cfg.goal_bank_size)
        self.ood_num_clusters = int(ood_num_clusters)

        self.vis_encoder = DINOv2LoRAEncoder(self.cfg, pretrained=pretrained_dino)
        self.projector = AsymmetricViewProjector(self.cfg)
        self.predictor = TokenizedActionJEPAPredictor(self.cfg)
        self.policy_dit = CoordiPiFlowPolicyDiT(self.cfg)
        self.heads = PureVisualCriticSuite(self.cfg)
        if bool(getattr(self.cfg, "use_rolling_ego_planner", False)):
            from models.rolling_ego_planner import RollingEgoPlanner

            self.ego_planner: Optional[nn.Module] = RollingEgoPlanner(self.cfg)
        else:
            self.ego_planner = None

        self.register_buffer("wrist_goal_bank", torch.zeros(self.goal_bank_size, self.latent_dim, dtype=torch.float32))
        self.register_buffer("wrist_goal_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("wrist_goal_valid", torch.tensor(False, dtype=torch.bool))

        self.register_buffer("ood_centroids", torch.zeros(self.ood_num_clusters, self.latent_dim, dtype=torch.float32))
        self.register_buffer("ood_inv_var", torch.ones(self.ood_num_clusters, self.latent_dim, dtype=torch.float32))
        self.register_buffer("ood_cov_inv", torch.eye(self.latent_dim, dtype=torch.float32))
        self.register_buffer("ood_use_full_cov", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("ood_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("ood_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ood_valid", torch.tensor(False, dtype=torch.bool))

        # Non-persistent normalized physical zero-motion action buffer (preserves strict=True v6.1 compat!)
        self.register_buffer("a_zero_norm", torch.zeros(self.cfg.action_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("a_zero_norm_valid", torch.tensor(False, dtype=torch.bool), persistent=False)

    @torch.no_grad()
    def set_action_norm_stats(
        self,
        act_mean: Union[torch.Tensor, Sequence[float]],
        act_std: Union[torch.Tensor, Sequence[float]],
    ) -> None:
        """Register normalized exact physical zero-motion identity vector `a_zero_norm` for Stage 2 stall rollouts."""
        am = torch.as_tensor(act_mean, dtype=torch.float32, device=self.a_zero_norm.device).reshape(-1)[: self.cfg.action_dim]
        asd = (
            torch.as_tensor(act_std, dtype=torch.float32, device=self.a_zero_norm.device)
            .reshape(-1)[: self.cfg.action_dim]
            .clamp(min=1e-4)
        )
        a_id = torch.zeros(self.cfg.action_dim, dtype=torch.float32, device=self.a_zero_norm.device)
        for arm in range(self.num_arms):
            off = arm * int(self.cfg.arm_dim)
            a_id[off + 3] = 1.0  # dR_6d col 0 = [1, 0, 0]
            a_id[off + 7] = 1.0  # dR_6d col 1 = [0, 1, 0]
        self.a_zero_norm.copy_((a_id - am) / asd)
        self.a_zero_norm_valid.fill_(True)

    # ---- Canonical Episodic Memory & Goal Bank / OOD Methods (pure-visual, CUDA-Graph safe!) ----

    def summarize_episodic_mem(self, Z_vis: torch.Tensor) -> torch.Tensor:
        """Canonical PRE-mixer pure-visual episodic memory summary `(N, 256)` used identically in train & MPC."""
        return Z_vis[:, : self.num_vis_tokens].mean(dim=1)

    def pool_wrist_visual(self, Z_vis: torch.Tensor) -> torch.Tensor:
        return self.heads.pool_wrist(Z_vis)

    def extract_wrist_goal_feature(self, Z_vis: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.heads.pool_wrist(Z_vis).float(), p=2, dim=-1, eps=1e-6)

    def pool_ood_feature(self, Z_vis: torch.Tensor) -> torch.Tensor:
        return self.heads.pool_wrist(Z_vis).float()

    @torch.no_grad()
    def set_goal_bank(self, bank: torch.Tensor) -> None:
        b = bank.detach().float()
        if b.ndim == 1:
            b = b.unsqueeze(0)
        b = F.normalize(b, p=2, dim=-1, eps=1e-6)
        M_in = b.shape[0]
        M_buf = self.wrist_goal_bank.shape[0]
        self.wrist_goal_bank.zero_()
        if M_in >= M_buf:
            idx = torch.linspace(0, M_in - 1, M_buf, device=b.device).round().long()
            self.wrist_goal_bank.copy_(b[idx].to(device=self.wrist_goal_bank.device))
            self.wrist_goal_count.fill_(M_buf)
        else:
            self.wrist_goal_bank[:M_in].copy_(b.to(device=self.wrist_goal_bank.device))
            self.wrist_goal_count.fill_(M_in)
        self.wrist_goal_valid.fill_(M_in > 0)

    set_wrist_goal_bank = set_goal_bank

    @torch.no_grad()
    def set_ood_stats(
        self,
        centroids: Optional[Union[torch.Tensor, Dict[str, object]]] = None,
        inv_var: Optional[torch.Tensor] = None,
        scale: float = 1.0,
        *,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        cov_inv: Optional[torch.Tensor] = None,
        maha_mean: Optional[float] = None,
        maha_std: Optional[float] = None,
        maha_p95: Optional[float] = None,
        maha_p99: Optional[float] = None,
    ) -> None:
        del maha_std, maha_p99
        dev = self.ood_centroids.device
        if isinstance(centroids, dict):
            d = centroids
            mean = torch.as_tensor(d["mean"], dtype=torch.float32) if "mean" in d else None
            std = torch.as_tensor(d["std"], dtype=torch.float32) if "std" in d else None
            cov_inv = torch.as_tensor(d["cov_inv"], dtype=torch.float32) if "cov_inv" in d else None
            maha_mean = float(d["maha_mean"]) if "maha_mean" in d else maha_mean
            maha_p95 = float(d["maha_p95"]) if "maha_p95" in d else maha_p95
            centroids = None

        if mean is not None:
            mu = torch.as_tensor(mean, dtype=torch.float32).detach().reshape(1, -1)
            self.ood_centroids.zero_()
            self.ood_inv_var.fill_(1.0)
            self.ood_centroids[:1].copy_(mu.to(dev))
            if std is not None:
                sd = torch.as_tensor(std, dtype=torch.float32).detach().reshape(1, -1).clamp(min=1e-4)
                self.ood_inv_var[:1].copy_((1.0 / sd.square()).to(dev))
            if cov_inv is not None:
                ci = torch.as_tensor(cov_inv, dtype=torch.float32).detach()
                self.ood_cov_inv.copy_(ci.to(dev))
                self.ood_use_full_cov.fill_(True)
            else:
                self.ood_use_full_cov.fill_(False)
            eff_scale = float(maha_p95 if (maha_p95 is not None and maha_p95 > 0) else (maha_mean or scale or 1.0))
            self.ood_count.fill_(1)
            self.ood_scale.fill_(max(eff_scale, 1e-4))
            self.ood_valid.fill_(True)
            return

        if centroids is None or inv_var is None:
            return
        c = torch.as_tensor(centroids, dtype=torch.float32).detach()
        iv = torch.as_tensor(inv_var, dtype=torch.float32).detach().clamp(min=1e-4)
        if c.ndim == 1:
            c = c.unsqueeze(0)
        if iv.ndim == 1:
            iv = iv.unsqueeze(0)
        K_in = min(c.shape[0], self.ood_centroids.shape[0])
        self.ood_centroids.zero_()
        self.ood_inv_var.fill_(1.0)
        self.ood_centroids[:K_in].copy_(c[:K_in].to(dev))
        self.ood_inv_var[:K_in].copy_(iv[:K_in].to(dev))
        self.ood_use_full_cov.fill_(False)
        self.ood_count.fill_(K_in)
        self.ood_scale.fill_(max(float(scale), 1e-4))
        self.ood_valid.fill_(K_in > 0)

    def compute_goal_sim_from_wrist_pool(self, wrist_pool: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(wrist_pool.float(), p=2, dim=-1, eps=1e-6)
        bank = F.normalize(self.wrist_goal_bank.float(), p=2, dim=-1, eps=1e-6)
        sims = z_norm @ bank.T
        idx = torch.arange(bank.shape[0], device=sims.device)
        active = idx < self.wrist_goal_count.clamp(min=1)
        max_sim = sims.masked_fill(~active.unsqueeze(0), -1.0).max(dim=-1).values
        return max_sim * self.wrist_goal_valid.float()

    def compute_goal_sim(self, Z_vis: torch.Tensor) -> torch.Tensor:
        return self.compute_goal_sim_from_wrist_pool(self.heads.pool_wrist(Z_vis))

    def compute_ood_energy_from_wrist_pool(self, wrist_pool: torch.Tensor) -> torch.Tensor:
        z = wrist_pool.float()
        scale = self.ood_scale.float().clamp(min=1e-4)

        diff = z.unsqueeze(1) - self.ood_centroids.float().unsqueeze(0)
        d2 = (diff.square() * self.ood_inv_var.float().unsqueeze(0)).mean(dim=-1)
        idx = torch.arange(self.ood_centroids.shape[0], device=d2.device)
        active = idx < self.ood_count.clamp(min=1)
        energy_diag = torch.sqrt(d2.masked_fill(~active.unsqueeze(0), 1e9).min(dim=-1).values.clamp(min=0.0) + 1e-6) / scale

        zc = z - self.ood_centroids[:1].float()
        maha_sq = ((zc @ self.ood_cov_inv.float()) * zc).sum(dim=-1).clamp(min=0.0)
        energy_full = (torch.sqrt(maha_sq + 1e-6) / (float(self.latent_dim) ** 0.5)) / scale

        energy = torch.where(self.ood_use_full_cov, energy_full, energy_diag)
        return energy * self.ood_valid.float()

    def compute_ood_energy(self, Z_vis: torch.Tensor) -> torch.Tensor:
        return self.compute_ood_energy_from_wrist_pool(self.heads.pool_wrist(Z_vis))

    def freeze_for_stage2(self) -> None:
        """Freeze encoder, projector, predictor, policy, poolers, and IDM; keep ONLY pure-visual critics trainable."""
        for p in self.parameters():
            p.requires_grad_(False)
        v_mods = (
            (self.heads.v_wrist_head, self.heads.v_joint_head)
            if self.heads.use_dual_v_vis
            else (self.heads.v_vis_head,)
        )
        for mod in (
            *v_mods,
            self.heads.dv_head,
            self.heads.fail_wrist_head,
            self.heads.fail_joint_head,
        ):
            for p in mod.parameters():
                p.requires_grad_(True)

    # ---- Shared Frozen Prefix & Pure-Visual Encoding API ----

    def encode_dino_prefix_multiscale(
        self,
        imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen DINOv2 blocks `0..7` ONCE -> `(prefix_blk7, prefix_blk3)` (zero extra DINOv2 FLOPs!)."""
        if imgs.ndim == 5:
            N, V, C, H, W = imgs.shape
            t7, t3 = self.vis_encoder.forward_frozen_prefix_multiscale(
                imgs.reshape(N * V, C, H, W), apply_imagenet_norm=apply_imagenet_norm
            )
            return t7.view(N, V, t7.shape[1], t7.shape[2]), t3.view(N, V, t3.shape[1], t3.shape[2])
        return self.vis_encoder.forward_frozen_prefix_multiscale(imgs, apply_imagenet_norm=apply_imagenet_norm)

    def encode_dino_prefix(
        self,
        imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
    ) -> torch.Tensor:
        """Run frozen DINOv2 blocks `0..7` ONCE on `(N, V, 3, H, W)` or `(N, 3, H, W)` -> `(..., L, 384)`."""
        if imgs.ndim == 5:
            N, V, C, H, W = imgs.shape
            toks = self.vis_encoder.forward_frozen_prefix(
                imgs.reshape(N * V, C, H, W), apply_imagenet_norm=apply_imagenet_norm
            )
            return toks.view(N, V, toks.shape[1], toks.shape[2])
        return self.vis_encoder.forward_frozen_prefix(imgs, apply_imagenet_norm=apply_imagenet_norm)

    def extract_wrist_quadrants_from_prefix(self, prefix_views: torch.Tensor) -> torch.Tensor:
        """Extract canonical 2x2-quadrant RMSNorm features `(N, num_wrist_views, 4, 384)` from `prefix_views`."""
        return self.vis_encoder.extract_wrist_quadrants(prefix_views[:, 1:])

    def encode_visual_from_prefix(
        self,
        prefix_views: torch.Tensor,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
        use_ckpt: Optional[bool] = None,
        *,
        prefix_blk3: Optional[torch.Tensor] = None,
        wrist_feat_16: Optional[torch.Tensor] = None,
        wrist_feat_28: Optional[torch.Tensor] = None,
        return_grids: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run LoRA `blocks 8..11` + multi-scale fusion + pure-visual projector from precomputed prefix."""
        grids = self.vis_encoder.forward_from_prefix(
            prefix_views,
            tokens_blk3=prefix_blk3,
            wrist_feat_16=wrist_feat_16,
            use_ckpt=use_ckpt,
        )
        H_vis, Z_vis = self.projector.forward_visual(grids, rope_offset=rope_offset, wrist_feat_28=wrist_feat_28)
        if return_grids:
            return H_vis, Z_vis, grids
        return H_vis, Z_vis

    def encode_ego_from_prefix(
        self,
        prefix_ego: torch.Tensor,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
        use_ckpt: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LoRA `blocks 8..11` + `blk7` fusion + `ego` projector from precomputed `(N, L, 384)` prefix."""
        grid = self.vis_encoder.forward_from_prefix(prefix_ego, view_type="ego", use_ckpt=use_ckpt)
        return self.projector.forward_ego(grid, rope_offset=rope_offset)

    def encode_ego_visual(
        self,
        ego_imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grid = self.vis_encoder.forward_single_view(ego_imgs, apply_imagenet_norm=apply_imagenet_norm, view_type="ego")
        return self.projector.forward_ego(grid, rope_offset=rope_offset)

    def encode_visual(
        self,
        imgs: torch.Tensor,
        apply_imagenet_norm: Optional[bool] = None,
        drop_ego: bool = False,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
        return_aux: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Optional[torch.Tensor]]]]:
        del drop_ego
        grids, aux = self.vis_encoder(imgs, apply_imagenet_norm=apply_imagenet_norm, return_aux=True)
        H_vis, Z_vis = self.projector.forward_visual(
            grids, rope_offset=rope_offset, wrist_feat_28=aux.get("wrist_feat_28")
        )
        if return_aux:
            aux["view_grids"] = grids
            return H_vis, Z_vis, aux
        return H_vis, Z_vis

    def encode_frame(
        self,
        imgs: torch.Tensor,
        static_prop: torch.Tensor,
        vel_prop: Optional[torch.Tensor] = None,
        apply_imagenet_norm: Optional[bool] = None,
        ego_drop_mask: Optional[torch.Tensor] = None,
        apply_ego_dropout: bool = False,
        rope_offset: Tuple[float, float] = (0.0, 0.0),
        prop_drop_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Encode single frame `(N, V, 3, H, W)` + `static_prop (N, D_prop)` with strict velocity & visual isolation."""
        del vel_prop  # STRICT VELOCITY ISOLATION -> VelSens == 0.000000!
        prop_static = static_prop[..., : self.cfg.static_dim]
        H_vis, Z_vis, aux = self.encode_visual(
            imgs, apply_imagenet_norm=apply_imagenet_norm, rope_offset=rope_offset, return_aux=True
        )
        H_prop, Z_prop = self.projector.forward_static_prop(prop_static)
        Z_jepa = torch.cat([Z_vis, Z_prop.to(Z_vis.dtype)], dim=1)
        Z_pol = self.projector.forward_policy_context(
            Z_vis,
            prop_static,
            Z_prop=Z_prop,
            ego_drop_mask=ego_drop_mask,
            apply_ego_dropout=apply_ego_dropout,
            prop_drop_mask=prop_drop_mask,
        )
        out: Dict[str, torch.Tensor] = {
            "H_vis": H_vis,
            "Z_vis": Z_vis,
            "H_prop": H_prop,
            "Z_prop": Z_prop,
            "Z_jepa": Z_jepa,
            "Z_pol": Z_pol,
        }
        if return_aux:
            grids = aux["view_grids"]
            assert grids is not None
            out["fine_wrist_grid"] = grids[:, 1:]
            p7 = aux["prefix_blk7"]
            assert p7 is not None
            out["prefix_blk7"] = p7
            out["wrist_quadrants"] = self.extract_wrist_quadrants_from_prefix(p7)
            out["ego_quadrants"] = self.vis_encoder.extract_ego_quadrants(p7[:, 0])
            if self.ego_planner is not None:
                out["ego_blk11_4x4"] = self.vis_encoder.forward_frozen_ego_blk11_4x4(
                    p7[:, 0], target_grid=int(getattr(self.cfg, "ego_plan_grid", 4))
                )
        return out

    def encode_sequence(
        self,
        imgs: torch.Tensor,
        static_prop: torch.Tensor,
        vel_prop: Optional[torch.Tensor] = None,
        apply_imagenet_norm: Optional[bool] = None,
        drop_ego: Optional[bool] = None,
        apply_ego_dropout: bool = False,
        ego_drop_mask: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]:
        """Encode temporal sequence `(B, T, V, 3, H, W)` + `static_prop (B, T, D_prop)` (strictly ignores `vel_prop`!)."""
        del vel_prop  # STRICT VELOCITY ISOLATION -> VelSens == 0.000000!
        B, T, V, C, H, W = imgs.shape
        prop_static = static_prop[..., : self.cfg.static_dim]
        use_drop = bool(apply_ego_dropout) if drop_ego is None else bool(drop_ego)

        if ego_drop_mask is None and use_drop and self.training and self.cfg.ego_dropout_prob > 0.0:
            seq_drop = torch.rand(B, device=imgs.device) < self.cfg.ego_dropout_prob
            flat_drop: Optional[torch.Tensor] = seq_drop.unsqueeze(1).expand(B, T).reshape(B * T)
        elif ego_drop_mask is not None:
            if ego_drop_mask.ndim == 1 and ego_drop_mask.shape[0] == B:
                flat_drop = ego_drop_mask.unsqueeze(1).expand(B, T).reshape(B * T)
            else:
                flat_drop = ego_drop_mask.reshape(B * T)
        else:
            flat_drop = None

        need_aux = bool(
            getattr(self.cfg, "use_fine_wrist_kv", False)
            or getattr(self.cfg, "use_quadrant_wrist_mem", False)
            or getattr(self.cfg, "use_ego_mem", False)
            or getattr(self.cfg, "use_rolling_ego_planner", False)
        )
        out_flat = self.encode_frame(
            imgs.reshape(B * T, V, C, H, W),
            prop_static.reshape(B * T, self.cfg.static_dim),
            apply_imagenet_norm=apply_imagenet_norm,
            ego_drop_mask=flat_drop,
            apply_ego_dropout=False,
            return_aux=need_aux,
        )
        out_seq = {k: v.reshape(B, T, *v.shape[1:]) for k, v in out_flat.items()}

        if not self.training:
            z_pol = out_seq["Z_pol"]
            ctx_t = min(T, int(self.policy_dit.default_mem_weights.shape[1]))
            z_vis_m = out_seq["Z_vis"][:, :ctx_t].mean(dim=2)
            w = self.policy_dit.default_mem_weights[:, -ctx_t:].to(device=z_vis_m.device, dtype=z_vis_m.dtype)
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            # Bind PRE-mixer z_mem & fine_wrist_grid_t directly to this Z_pol instance (collision-free & GC-safe!)
            z_pol._dexjoco_z_mem = (z_vis_m * w).sum(dim=1).detach()
            z_pol._dexjoco_fine_wrist_t = (
                out_seq["fine_wrist_grid"][:, ctx_t - 1].detach() if "fine_wrist_grid" in out_seq else None
            )
            z_pol._dexjoco_ego_ctx_blk11 = (
                out_seq["ego_blk11_4x4"][:, :ctx_t].detach() if "ego_blk11_4x4" in out_seq else None
            )

        if return_dict:
            return out_seq
        H_seq = torch.cat([out_seq["H_vis"], out_seq["H_prop"].to(out_seq["H_vis"].dtype)], dim=2)
        return H_seq, out_seq["Z_pol"]

    # ---- World Model, Critics & Policy Convenience API ----

    def predict_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizon: Union[int, torch.Tensor],
    ) -> torch.Tensor:
        return self.predictor(Z_ctx, action_chunk, horizon)

    def predict_multi_horizon(
        self,
        Z_ctx: torch.Tensor,
        action_chunk: torch.Tensor,
        horizons: Optional[Sequence[int]] = None,
        *,
        precomputed_prefix_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_prefix_kvs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]]:
        hs = tuple(horizons) if horizons is not None else tuple(self.cfg.jepa_horizons)
        return self.predictor.predict_multi_horizon(
            Z_ctx,
            action_chunk,
            horizons=hs,
            precomputed_prefix_kvs=precomputed_prefix_kvs,
            return_prefix_kvs=return_prefix_kvs,
        )

    def predict_value_components(self, Z_or_Zvis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.heads.predict_value_components(Z_or_Zvis)

    def eval_visual_heads(
        self,
        Z_or_Zvis: torch.Tensor,
        Z_t2: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.heads.eval_visual(Z_or_Zvis, Z_t2=Z_t2)

    def eval_delta_v(self, Z_vis_a: torch.Tensor, Z_vis_b: torch.Tensor) -> torch.Tensor:
        return self.heads.eval_delta_v(Z_vis_a, Z_vis_b)

    def sample_action_chunk(
        self,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        eps0: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        method: Optional[str] = None,
        time_shift_mu: Optional[float] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Sample Flow-Matching action chunk `(B, 32, 25/50)` (matches `sensitivity_probe.py` & `mpc_v6.py`)."""
        eps = eps0 if eps0 is not None else noise
        B = Z_pol_ctx.shape[0] if eps is None else eps.shape[0]
        if eps is None:
            eps = torch.zeros(B, self.cfg.chunk_len, self.cfg.action_dim, device=Z_pol_ctx.device, dtype=Z_pol_ctx.dtype)
        n_steps = int(steps if steps is not None else self.cfg.ode_steps)
        eff_method = str(getattr(self.cfg, "ode_method", "shifted_euler")) if method is None else str(method)
        prop_in = static_prop_t[..., : self.cfg.static_dim] if static_prop_t is not None else None

        if not self.training:
            if z_mem is None:
                z_mem = getattr(Z_pol_ctx, "_dexjoco_z_mem", None)
            if fine_wrist_grid_t is None:
                fine_wrist_grid_t = getattr(Z_pol_ctx, "_dexjoco_fine_wrist_t", None)
            if ego_plan_tokens is None and self.ego_planner is not None:
                ego_ctx_b11 = getattr(Z_pol_ctx, "_dexjoco_ego_ctx_blk11", None)
                if ego_ctx_b11 is not None:
                    z0 = torch.zeros(
                        B,
                        self.ego_planner.num_slots,
                        self.ego_planner.num_spatial,
                        self.ego_planner.vit_dim,
                        device=Z_pol_ctx.device,
                        dtype=Z_pol_ctx.dtype,
                    )
                    ego_plan_tokens = self.ego_planner.cold_start_plan(
                        ego_ctx_b11.to(dtype=Z_pol_ctx.dtype),
                        ego_mem_q=ego_mem_q,
                        static_prop_t=prop_in,
                        n_steps=4,
                        noise=z0,
                    )

        return self.policy_dit.sample_ode(
            Z_pol_ctx,
            prop_in,
            eps,
            z_mem=z_mem,
            steps=n_steps,
            method=eff_method,
            time_shift_mu=time_shift_mu,
            fine_wrist_grid_t=fine_wrist_grid_t,
            wrist_mem_q=wrist_mem_q,
            ego_mem_q=ego_mem_q,
            ego_plan_tokens=ego_plan_tokens,
            visual_cfg_scale=visual_cfg_scale,
            proprio_attenuate_alpha=proprio_attenuate_alpha,
        )

    def sample_actions(
        self,
        Z_pol_ctx: torch.Tensor,
        static_prop_t: Optional[torch.Tensor] = None,
        eps: Optional[torch.Tensor] = None,
        z_mem: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        method: Optional[str] = None,
        time_shift_mu: Optional[float] = None,
        *,
        fine_wrist_grid_t: Optional[torch.Tensor] = None,
        wrist_mem_q: Optional[torch.Tensor] = None,
        ego_mem_q: Optional[torch.Tensor] = None,
        ego_plan_tokens: Optional[torch.Tensor] = None,
        visual_cfg_scale: float = 1.0,
        proprio_attenuate_alpha: float = 0.0,
    ) -> torch.Tensor:
        return self.sample_action_chunk(
            Z_pol_ctx,
            static_prop_t=static_prop_t,
            eps0=eps,
            z_mem=z_mem,
            steps=steps,
            method=method,
            time_shift_mu=time_shift_mu,
            fine_wrist_grid_t=fine_wrist_grid_t,
            wrist_mem_q=wrist_mem_q,
            ego_mem_q=ego_mem_q,
            ego_plan_tokens=ego_plan_tokens,
            visual_cfg_scale=visual_cfg_scale,
            proprio_attenuate_alpha=proprio_attenuate_alpha,
        )

    def parameter_breakdown(self) -> Dict[str, int]:
        vis_tot = sum(p.numel() for p in self.vis_encoder.parameters())
        vis_tr = sum(p.numel() for p in self.vis_encoder.parameters() if p.requires_grad)
        return {
            "vis_encoder_total": vis_tot,
            "vis_encoder_trainable": vis_tr,
            "projector": sum(p.numel() for p in self.projector.parameters()),
            "predictor": sum(p.numel() for p in self.predictor.parameters()),
            "policy_dit": sum(p.numel() for p in self.policy_dit.parameters()),
            "ego_planner": sum(p.numel() for p in self.ego_planner.parameters()) if self.ego_planner is not None else 0,
            "heads": sum(p.numel() for p in self.heads.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
            "trainable_total": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
