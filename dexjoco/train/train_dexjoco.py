"""Two-Stage Offline Training Harness for Strictly Compliant DexJoCo v1.1 DINO-JEPA v6.

Stage 1 (Joint World-Model + Flow-Matching Policy + Pure-Visual Critics):
- `bf16` mixed-precision forward with gradient accumulation (`--batch-size 24 --grad-accum 2` -> effective 48)
  and strictly `fp32` anti-collapse guards (`EppsPulleySIGReg`, `SADLLoss`, VICReg variance floor).
- Differential AdamW optimizer (`--lr 3e-4` main / `--lora-lr 1e-4` DINOv2 LoRA blocks 8..11),
  cosine decay + warmup (`400` steps), gradient clip `1.0`, EMA (`0.995` with warmup ramp).
- `AsymmetricGPUVisualAugmentor` + second independently augmented `ego'` stream for `L_inv` view-invariance.
- Strict held-out validation checkpoint selection (`stage1_best.pt`, NEVER peeks at test seeds!).

Stage 2 (Frozen Encoder & Policy Counterfactual Critic Calibration + Goal Bank & OOD Manifold):
- Freezes visual encoder, projector, world-model predictor, and Flow-Matching policy; optimizes ONLY
  pure-visual critic heads (`V_vis`, `dV_vis`, `Fail_vis`) on detached imagined + counterfactual rollouts.
- Extracts `wrist_goal_bank` `(100, 256)` from train expert terminal frames (`collect_terminal_goal_indices`)
  and latent manifold `ood_stats` (mean, std, regularized precision matrix, Mahalanobis calibration)
  strictly from train expert demonstrations.
- Saves `outputs/checkpoints/{regime}/{task}/{stage1_best,stage1_final,stage2_final}.pt`, `history.json`,
  and auto-plots 6-panel diagnostics to `outputs/eval/{regime}/{task}_training_curves.png`.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

sys.modules["triton"] = None
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CACHE_DIR,
    CHECKPOINT_DIR,
    EVAL_DIR,
    TASK_SPECS,
    DexJoCoModelConfig,
    DexJoCoTrainConfig,
    get_task_spec,
)
from eval.plot_curves import plot_training_curves

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_V61_MODEL_TOGGLES: Tuple[str, ...] = (
    "decouple_policy_prop_kv",
    "use_multiscale_dino",
)
_V62_MODEL_TOGGLES: Tuple[str, ...] = (
    "use_blk3_wrist",
    "use_wrist_fine_stem",
    "use_fine_wrist_kv",
    "use_quadrant_wrist_mem",
    "use_mmdit_lite",
    "use_norm_balanced_adaln",
    "use_dual_v_vis",
)
_V62_DIAG_KEYS: Tuple[str, ...] = (
    "V_wrist",
    "V_joint",
    "empty_hand_v",
    "alpha3_wrist",
    "beta_cnn",
    "gamma_p",
)


def _apply_model_tag_overrides(mcfg: DexJoCoModelConfig, model_tag_arg: str) -> str:
    """Apply explicit v6.0 / v6.1 / v6.2 architecture overrides cleanly while preserving v6.2 defaults."""
    raw = str(model_tag_arg or "").strip()
    low = raw.lower()

    if low in ("v6.1", "6.1", "v2"):
        for attr in _V62_MODEL_TOGGLES:
            if hasattr(mcfg, attr):
                setattr(mcfg, attr, False)
        for attr, val in (
            ("vis_drop_prob", 0.0),
            ("context_offsets", (-18, -9, -3, 0)),
            ("wrist_kp_tokens", 4),
            ("num_kp", 32),
            ("policy_prop_noise_std", 0.08),
            ("policy_prop_drop_prob", 0.15),
        ):
            if hasattr(mcfg, attr):
                setattr(mcfg, attr, val)
        return "v6.1"

    if low in ("v6.0", "6.0", "v1"):
        for attr in _V62_MODEL_TOGGLES + _V61_MODEL_TOGGLES:
            if hasattr(mcfg, attr):
                setattr(mcfg, attr, False)
        for attr, val in (
            ("vis_drop_prob", 0.0),
            ("context_offsets", (-18, -9, -3, 0)),
            ("wrist_kp_tokens", 4),
            ("num_kp", 32),
            ("lora_rank", 8),
            ("lora_alpha", 16.0),
            ("ode_steps", 5),
            ("ode_method", "midpoint"),
            ("policy_prop_drop_prob", 0.0),
        ):
            if hasattr(mcfg, attr):
                setattr(mcfg, attr, val)
        return "v6.0"

    if low in ("v6.3_step1", "v6.3a", "6.3_step1", "step1"):
        mcfg.use_ego_mem = True
        mcfg.use_rolling_ego_planner = False
        if bool(mcfg.bimanual):
            mcfg.ego_dropout_prob = 0.05
            mcfg.ego_dropout_early_prob = 0.05
        return "v6.3_step1"

    if low in ("v6.3", "6.3", "v6.3_step2", "v6.3b", "step2"):
        mcfg.use_ego_mem = True
        mcfg.use_rolling_ego_planner = True
        if bool(mcfg.bimanual):
            mcfg.ego_dropout_prob = 0.05
            mcfg.ego_dropout_early_prob = 0.05
        return "v6.3"

    if low in ("v6.2", "6.2", "v3"):
        mcfg.use_ego_mem = False
        mcfg.use_rolling_ego_planner = False
        return "v6.2"

    if raw:
        return raw

    if any(bool(getattr(mcfg, attr, False)) for attr in _V62_MODEL_TOGGLES):
        return "v6.2"
    if any(bool(getattr(mcfg, attr, False)) for attr in _V61_MODEL_TOGGLES):
        return "v6.1"
    return "v6.0"


def _build_dexjoco_dataset(
    ds_cls: Any,
    cache_dir: Path,
    task: str,
    regime: str,
    *,
    split: str,
    cfg: DexJoCoModelConfig,
    cache_in_ram: bool,
    augment_actions: bool,
) -> Any:
    """Instantiate `DexJoCoMultiHorizonDataset` / `DexJoCoDataset` forwarding v6.2 kwargs cleanly."""
    sig = inspect.signature(ds_cls.__init__)
    has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kw: Dict[str, Any] = {
        "split": split,
        "cfg": cfg,
        "cache_in_ram": bool(cache_in_ram),
        "augment_actions": bool(augment_actions),
    }
    if "use_quadrant_wrist_mem" in sig.parameters or has_vkw:
        kw["use_quadrant_wrist_mem"] = bool(getattr(cfg, "use_quadrant_wrist_mem", False))
    if "use_ego_mem" in sig.parameters or has_vkw:
        kw["use_ego_mem"] = bool(getattr(cfg, "use_ego_mem", False))
    if "use_rolling_ego_planner" in sig.parameters or has_vkw:
        kw["use_rolling_ego_planner"] = bool(getattr(cfg, "use_rolling_ego_planner", False))
    if "context_offsets" in sig.parameters or has_vkw:
        kw["context_offsets"] = tuple(int(o) for o in cfg.context_offsets)
    return ds_cls(cache_dir, task, regime, **kw)


@torch.no_grad()
def _maybe_precompute_quadrant_wrist_mem(
    ds_mod: Any,
    cache_dir: Path,
    task: str,
    regime: str,
    model: Any,
    mcfg: DexJoCoModelConfig,
    device: torch.device,
) -> None:
    """Precompute `wrist_blk7_mem.npy` ONCE at startup when `mcfg.use_quadrant_wrist_mem` is enabled."""
    if not bool(getattr(mcfg, "use_quadrant_wrist_mem", False)):
        return
    precompute_fn = getattr(ds_mod, "precompute_wrist_blk7_memory", None)
    if precompute_fn is None:
        print(
            "[train] Note: `use_quadrant_wrist_mem=True` but `data.dexjoco_dataset.precompute_wrist_blk7_memory` "
            "is unavailable; skipping precompute.",
            flush=True,
        )
        return

    encoder = getattr(model, "encoder", getattr(model, "vis_encoder", model))
    sig = inspect.signature(precompute_fn)
    params = sig.parameters
    has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if hasattr(ds_mod, "_resolve_task_cache_dir"):
        task_cache_dir = ds_mod._resolve_task_cache_dir(cache_dir, task, regime)
    else:
        nested = cache_dir / regime / task
        task_cache_dir = nested if (nested / "meta.json").exists() else cache_dir

    was_training = model.training
    model.eval()
    t0 = time.time()
    try:
        if "task" in params and "regime" in params:
            kw: Dict[str, Any] = {"task": task, "regime": regime}
            if "gammas" in params or has_vkw:
                kw["gammas"] = tuple(float(g) for g in getattr(mcfg, "quadrant_mem_gammas", (0.960, 0.990, 0.997)))
            if "device" in params or has_vkw:
                kw["device"] = device
            precompute_fn(cache_dir, encoder, **kw)
        else:
            kw = {}
            if "gammas" in params or has_vkw:
                kw["gammas"] = tuple(float(g) for g in getattr(mcfg, "quadrant_mem_gammas", (0.960, 0.990, 0.997)))
            if "device" in params or has_vkw:
                kw["device"] = device
            if "bimanual" in params:
                kw["bimanual"] = bool(mcfg.bimanual)
            precompute_fn(task_cache_dir, encoder, **kw)
        print(
            f"[train] Quadrant wrist blk7 memory ready ({task_cache_dir / 'wrist_blk7_mem.npy'}) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )
    finally:
        if was_training:
            model.train()


def _extract_v62_gate_scalars(model: Any) -> Dict[str, float]:
    """Read optional v6.2 learnable gate scalars (`alpha3_wrist`, `beta_cnn`, `gamma_p`) if present on model."""
    out: Dict[str, float] = {}
    candidates = {
        "alpha3_wrist": (
            (getattr(model, "vis_encoder", None), ("alpha3_wrist", "alpha_blk3_wrist", "blk3_alpha_wrist")),
            (getattr(model, "encoder", None), ("alpha3_wrist", "alpha_blk3_wrist")),
        ),
        "beta_cnn": (
            (getattr(model, "projector", None), ("beta_cnn", "wrist_cnn_beta", "fine_stem_beta")),
            (getattr(getattr(model, "projector", None), "wrist_fine_stem", None), ("beta_cnn", "beta")),
            (getattr(model, "vis_encoder", None), ("beta_cnn",)),
        ),
        "gamma_p": (
            (getattr(model, "policy_dit", None), ("gamma_p", "prop_gamma", "adaln_gamma_p")),
        ),
    }
    for key, locs in candidates.items():
        for obj, attrs in locs:
            if obj is None:
                continue
            found = False
            for attr in attrs:
                val = getattr(obj, attr, None)
                if isinstance(val, torch.Tensor):
                    v_f = float(val.detach().float().abs().mean().item()) if val.numel() > 1 else float(val.detach().float().item())
                    if np.isfinite(v_f):
                        out[key] = v_f
                        found = True
                        break
                elif isinstance(val, (int, float)) and np.isfinite(float(val)):
                    out[key] = float(val)
                    found = True
                    break
            if found:
                break
    return out


def _format_v62_diag(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format compact v6.2 diagnostic summary when any v6.2 metric is present."""
    alias_map = (
        ("V_wrist", ("V_wrist", "v_wrist", "v_wrist_mean")),
        ("V_joint", ("V_joint", "v_joint", "v_joint_mean")),
        ("empty_hand_v", ("empty_hand_v", "v_empty_hand", "empty_v")),
        ("alpha3_wrist", ("alpha3_wrist",)),
        ("beta_cnn", ("beta_cnn",)),
        ("gamma_p", ("gamma_p",)),
        ("ego_plan", ("ego_plan",)),
        ("planCosN", ("ego_plan_cos_near",)),
        ("planCosF", ("ego_plan_cos_far",)),
    )
    parts: List[str] = []
    for label, aliases in alias_map:
        for a in aliases:
            k = f"{prefix}{a}"
            if k in metrics and np.isfinite(float(metrics[k])):
                parts.append(f"{label}={float(metrics[k]):.3f}")
                break
    return (" | v6.2: " + " ".join(parts)) if parts else ""


class DeterministicShuffleSampler(Sampler[int]):
    """Deterministic seeded permutation sampler covering ALL validation episodes uniformly on every eval pass."""

    def __init__(self, data_len: int, seed: int = 999) -> None:
        self.data_len = int(data_len)
        self.seed = int(seed)

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        return iter(torch.randperm(self.data_len, generator=gen).tolist())

    def __len__(self) -> int:
        return self.data_len


def build_val_loader(
    val_ds: Any,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 999,
) -> DataLoader:
    """Build deterministic uniformly shuffled validation DataLoader (fixes sequential single-episode val bias!)."""
    sampler = DeterministicShuffleSampler(len(val_ds), seed=seed)
    return DataLoader(
        val_ds,
        batch_size=int(batch_size),
        sampler=sampler,
        shuffle=False,
        num_workers=min(2, int(num_workers)),
        pin_memory=pin_memory,
        drop_last=False,
    )


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def _is_no_decay(name: str, p: nn.Parameter) -> bool:
    lname = name.lower()
    return (
        p.ndim <= 1
        or name.endswith(".bias")
        or "norm" in lname
        or "bn" in lname
        or "embed" in lname
        or "adaln" in lname
        or "query" in lname
        or "queries" in lname
        or "gamma" in lname
        or "log_temp" in lname
        or "temperature" in lname
        or "_q" in lname
    )


def _is_lora_or_dino_param(name: str) -> bool:
    lname = name.lower()
    return (
        "lora" in lname
        or name.startswith("vis_encoder.dino")
        or name.startswith("vis_encoder.backbone")
        or name.startswith("encoder.dino")
        or name.startswith("dino.")
    )


def build_stage1_optimizer(
    model: nn.Module,
    lr: float,
    lora_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Differential AdamW: `lr` for main modules, `lora_lr` for DINOv2 LoRA parameters."""
    lora_mult = float(lora_lr) / max(float(lr), 1e-12)
    groups: Dict[str, List[nn.Parameter]] = {
        "lora_decay": [],
        "lora_no_decay": [],
        "main_decay": [],
        "main_no_decay": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        prefix = "lora_" if _is_lora_or_dino_param(name) else "main_"
        suffix = "no_decay" if _is_no_decay(name, p) else "decay"
        groups[prefix + suffix].append(p)

    n_lora = sum(p.numel() for p in groups["lora_decay"] + groups["lora_no_decay"])
    n_main = sum(p.numel() for p in groups["main_decay"] + groups["main_no_decay"])
    print(
        f"[stage1] Optimizer groups: main={n_main / 1e6:.2f}M (lr={lr:.1e}), "
        f"dino_lora={n_lora / 1e6:.3f}M (lr={lora_lr:.1e}, mult={lora_mult:.3f})",
        flush=True,
    )

    param_groups = [
        {"params": groups["lora_decay"], "lr": lora_lr, "lr_mult": lora_mult, "weight_decay": weight_decay},
        {"params": groups["lora_no_decay"], "lr": lora_lr, "lr_mult": lora_mult, "weight_decay": 0.0},
        {"params": groups["main_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
        {"params": groups["main_no_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0},
    ]
    param_groups = [pg for pg in param_groups if pg["params"]]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def _is_stage2_critic_param(name: str) -> bool:
    """Select ONLY pure-visual critic heads & poolers inside `model.heads` (exclude `idm_head`)."""
    lname = name.lower()
    if "idm" in lname:
        return False
    if lname.startswith("heads."):
        return True
    critic_tokens = (
        "v_vis_head",
        "dv_head",
        "fail_vis_head",
        "v_head",
        "fail_head",
        "value_head",
        "critic",
    )
    return any(tok in lname for tok in critic_tokens)


def freeze_for_stage2(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    """Freeze visual encoder, projector, predictor, policy_dit, and idm_head; train ONLY pure-visual critics."""
    if hasattr(model, "freeze_for_stage2"):
        model.freeze_for_stage2()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if trainable:
            return trainable

    trainable = []
    for name, p in model.named_parameters():
        if _is_stage2_critic_param(name):
            p.requires_grad_(True)
            trainable.append((name, p))
        else:
            p.requires_grad_(False)
    if not trainable:
        raise RuntimeError(
            "freeze_for_stage2 found zero critic parameters! "
            f"Sample parameter names: {[n for n, _ in list(model.named_parameters())[:25]]}"
        )
    return trainable


def build_stage2_optimizer(
    model: nn.Module,
    stage2_lr: float,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    trainable = freeze_for_stage2(model)
    decay_p = [p for n, p in trainable if not _is_no_decay(n, p)]
    nodecay_p = [p for n, p in trainable if _is_no_decay(n, p)]
    n_tot = sum(p.numel() for _, p in trainable)
    print(
        f"[stage2] Frozen encoder+predictor+policy; trainable pure-visual critic params={n_tot / 1e6:.3f}M "
        f"(lr={stage2_lr:.1e}, {len(trainable)} tensors)",
        flush=True,
    )
    pgs = []
    if decay_p:
        pgs.append({"params": decay_p, "lr": stage2_lr, "lr_mult": 1.0, "weight_decay": weight_decay})
    if nodecay_p:
        pgs.append({"params": nodecay_p, "lr": stage2_lr, "lr_mult": 1.0, "weight_decay": 0.0})
    return torch.optim.AdamW(pgs, lr=stage2_lr, betas=(0.9, 0.95))


def _to_unit_01_views(imgs: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    """Convert `(B, T, V, 3, H, W)` uint8 or float cleanly into `[0, 1]` float32."""
    if imgs.dtype == torch.uint8:
        return imgs.float() / 255.0
    x = imgs.float()
    if float(x.amin().item()) >= -1e-3 and float(x.amax().item()) <= 1.0 + 1e-3:
        return x.clamp(0.0, 1.0)
    if float(x.amax().item()) > 10.0:
        return (x / 255.0).clamp(0.0, 1.0)
    return (x * std_t + mean_t).clamp(0.0, 1.0)


def _apply_augmentor_and_ego_view2(
    imgs_01: torch.Tensor,
    augmentor: Optional[nn.Module],
    aug_strength: float,
    ctx_anchor: int,
    need_ego_view2: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply `AsymmetricGPUVisualAugmentor` to `(B, 8, V, 3, H, W)` + produce independent `ego'` at frame `t` `(B, 3, H, W)`."""
    if augmentor is None or aug_strength <= 0.0:
        ego_v2 = imgs_01[:, ctx_anchor, 0].clone() if need_ego_view2 else None
        return imgs_01, ego_v2

    imgs_aug = augmentor(imgs_01, strength=float(aug_strength))
    ego_v2: Optional[torch.Tensor] = None
    if need_ego_view2:
        ego_t = imgs_01[:, ctx_anchor : ctx_anchor + 1, 0]  # (B, 1, 3, H, W)
        if hasattr(augmentor, "_augment_ego"):
            ego_v2 = augmentor._augment_ego(ego_t, float(aug_strength)).squeeze(1)
        elif hasattr(augmentor, "augment_ego"):
            ego_v2 = augmentor.augment_ego(ego_t, strength=float(aug_strength)).squeeze(1)
        else:
            ego_v2 = augmentor(imgs_01[:, ctx_anchor : ctx_anchor + 1], strength=float(aug_strength))[:, 0, 0]
    return imgs_aug, ego_v2


def prepare_batch(
    raw_batch: Dict[str, Any],
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    augmentor: Optional[nn.Module] = None,
    aug_strength: float = 0.0,
    need_ego_view2: bool = True,
) -> Dict[str, torch.Tensor]:
    """Transfer batch to GPU, apply asymmetric GPU visual DR + ImageNet norm, and enforce ZERO velocity input."""
    b: Dict[str, torch.Tensor] = {
        k: v.to(device, non_blocking=True) for k, v in raw_batch.items() if isinstance(v, torch.Tensor)
    }
    ctx_len = int(mcfg.context_len)
    ctx_anchor = ctx_len - 1
    t_need = ctx_len + len(mcfg.jepa_horizons)
    static_dim = int(mcfg.static_dim)

    imgs_raw = b["imgs"][:, :t_need]  # (B, 8, V, 3, 224, 224)
    ego_mean = mean_t.view(1, 3, 1, 1)
    ego_std = std_t.view(1, 3, 1, 1)

    if augmentor is not None and aug_strength > 0.0:
        imgs_01 = _to_unit_01_views(imgs_raw, mean_t, std_t)
        imgs_aug, ego_v2_01 = _apply_augmentor_and_ego_view2(
            imgs_01, augmentor=augmentor, aug_strength=aug_strength, ctx_anchor=ctx_anchor, need_ego_view2=need_ego_view2
        )
        imgs_norm = (imgs_aug - mean_t) / std_t
        ego_v2_norm = ((ego_v2_01 - ego_mean) / ego_std) if ego_v2_01 is not None else None
    else:
        if imgs_raw.dtype == torch.uint8:
            imgs_norm = (imgs_raw.float() / 255.0 - mean_t) / std_t
        else:
            x = imgs_raw.float()
            in_unit = (x.amin() >= -1e-3) & (x.amax() <= 1.0 + 1e-3)
            imgs_norm = torch.where(in_unit, (x - mean_t) / std_t, x)
        ego_v2_norm = imgs_norm[:, ctx_anchor, 0] if need_ego_view2 else None

    # Strictly slice static_prop[:static_dim] (ZERO velocity ever enters the model!)
    prop_src = b["static_prop"] if "static_prop" in b else b["proprio"]
    static_prop = prop_src[:, :t_need, :static_dim].float()

    out: Dict[str, torch.Tensor] = {
        "imgs": imgs_norm,
        "static_prop": static_prop,
        "action_chunk": b["action_chunk"].float(),
    }
    if ego_v2_norm is not None:
        # Exact 4D (B, 3, 224, 224) frame-t ego' stream consumed by `models.losses_v6.compute_stage1_loss`!
        out["aug_ego_imgs"] = ego_v2_norm
    if "action_is_pad" in b:
        out["action_is_pad"] = b["action_is_pad"]
    # T0.3: Forward clean (unwarped / unjittered) action & static proprio targets for JEPA predictor if provided
    if "action_chunk_clean" in b:
        out["action_chunk_clean"] = b["action_chunk_clean"].float()
    if "static_prop_clean" in b:
        out["static_prop_clean"] = b["static_prop_clean"][:, :t_need, :static_dim].float()
    if "action_is_pad_clean" in b:
        out["action_is_pad_clean"] = b["action_is_pad_clean"]
    if "progress" in b:
        out["progress"] = b["progress"][:, :t_need].float()
    if "ep_idx" in b:
        out["ep_idx"] = b["ep_idx"]
    if "t_idx" in b:
        out["t_idx"] = b["t_idx"]
    # v6.2: Forward quadrant wrist memory & optional sample-weight tensors (NEVER forward raw velocity `proprio`!)
    for extra_k in (
        "wrist_mem_q",
        "wrist_blk7_mem",
        "quadrant_wrist_mem",
        "wrist_mem",
        "ego_mem_q",
        "ego_ctx_blk11",
        "ego_fut_blk11",
        "z_mem",
        "sample_weights",
        "is_expert",
        "phase_weight",
    ):
        if extra_k in b:
            out[extra_k] = b[extra_k].float() if b[extra_k].is_floating_point() else b[extra_k]
    return out


def _call_stage1_loss(
    loss_fn: Any,
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: nn.Module,
    sadl_fn: nn.Module,
    step: int,
    tcfg: DexJoCoTrainConfig,
    target_model: Optional[nn.Module],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Call `models.losses_v6.compute_stage1_loss` cleanly matching its exact signature."""
    del step
    return loss_fn(
        model=model,
        batch=batch,
        sigreg_fn=sigreg_fn,
        sadl_fn=sadl_fn,
        target_model=target_model,
        aug_ego_imgs=batch.get("aug_ego_imgs"),
        cfg=tcfg,
        weights=tcfg.loss_weights,
    )


def _call_stage2_loss(
    loss_fn: Any,
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    step: int,
    tcfg: DexJoCoTrainConfig,
    target_model: Optional[nn.Module],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Call `models.losses_v6.compute_stage2_critic_loss` using Stage-2 calibrated critic weights."""
    del step, target_model
    return loss_fn(model=model, batch=batch, cfg=tcfg, weights=None)


def _enrich_metrics(m: Dict[str, float], loss_weights: Dict[str, float]) -> Dict[str, float]:
    out = {k: float(v) for k, v in m.items()}
    if "loss" not in out and "total" in out:
        out["loss"] = out["total"]
    if "jepa" not in out:
        out["jepa"] = (
            float(loss_weights.get("jepa_fine", 1.0)) * out.get("jepa_fine", 0.0)
            + float(loss_weights.get("jepa_multi", 0.6)) * out.get("jepa_multi", 0.0)
            + float(loss_weights.get("macro", 0.5)) * out.get("jepa_macro", out.get("macro", 0.0))
        )
    if "cosM" not in out:
        for ck in ("cos_h32", "cos_macro", "cos_h16"):
            if ck in out:
                out["cosM"] = out[ck]
                break
    if "vicreg_var" not in out and "vicreg" in out:
        out["vicreg_var"] = out["vicreg"]
    if "eRankVis" not in out and "erank_vis" in out:
        out["eRankVis"] = out["erank_vis"]
    return out


def _encode_visual_batch(model: Any, imgs_b_v: torch.Tensor) -> torch.Tensor:
    """Encode `(B, V, 3, H, W)` normalized images -> `Z_vis (B, N_vis, D)`."""
    _, Z_vis = model.encode_visual(imgs_b_v, apply_imagenet_norm=False)
    return Z_vis


@torch.no_grad()
def _pool_wrist_feature(model: Any, Z_vis: torch.Tensor) -> torch.Tensor:
    """Extract pure-visual wrist embedding `(B, 256)` matching `model.compute_goal_sim` & `model.compute_ood_energy`!"""
    if hasattr(model, "pool_wrist_visual"):
        return model.pool_wrist_visual(Z_vis).float()
    return model.heads.pool_wrist(Z_vis).float()


def _decode_frame_indices(ds: Any, idxs: Sequence[int], device: torch.device, mean4: torch.Tensor, std4: torch.Tensor) -> List[torch.Tensor]:
    """Decode `(V, 3, H, W)` normalized image batches directly via `DexJoCoMultiHorizonDataset.decode_views_batch`."""
    batches: List[torch.Tensor] = []
    if hasattr(ds, "decode_views_batch"):
        bs = 32
        for i in range(0, len(idxs), bs):
            sl = idxs[i : i + bs]
            x = ds.decode_views_batch(sl).to(device)
            x = (x.float() / 255.0 - mean4) / std4 if x.dtype == torch.uint8 else x.float()
            batches.append(x)
        return batches
    if hasattr(ds, "decode_views"):
        bs = 32
        for i in range(0, len(idxs), bs):
            sl = idxs[i : i + bs]
            x = torch.stack([ds.decode_views(int(k)) for k in sl], dim=0).to(device)
            x = (x.float() / 255.0 - mean4) / std4 if x.dtype == torch.uint8 else x.float()
            batches.append(x)
        return batches
    return batches


@torch.no_grad()
def extract_wrist_goal_bank(
    model: Any,
    train_ds: Any,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    max_frames: int = 300,
) -> torch.Tensor:
    """Extract L2-normalized pure-visual `wrist_goal_bank` `(100, 256)` strictly from train expert terminal frames."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    mean4 = mean_t.squeeze(1)  # (1, 1, 3, 1, 1)
    std4 = std_t.squeeze(1)
    bank_size = int(model.cfg.goal_bank_size)
    dim = int(model.cfg.latent_dim)

    feats: List[torch.Tensor] = []
    if hasattr(train_ds, "collect_terminal_goal_indices"):
        term_idxs = train_ds.collect_terminal_goal_indices(max_frames=max_frames)
        if len(term_idxs) > 0:
            for xb in _decode_frame_indices(train_ds, term_idxs, device, mean4, std4):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    Z_vis = _encode_visual_batch(model, xb)
                    w_pool = _pool_wrist_feature(model, Z_vis)
                feats.append(w_pool.float().cpu())

    if not feats and len(train_ds) > 0:
        ctx_anchor = int(model.cfg.context_len) - 1
        stride = max(1, len(train_ds) // 1200)
        buf: List[torch.Tensor] = []
        for idx in range(0, len(train_ds), stride):
            it = train_ds[idx]
            prog = it.get("progress")
            p_val = float(prog[ctx_anchor].item()) if (isinstance(prog, torch.Tensor) and prog.ndim >= 1) else 0.0
            if p_val >= 0.90:
                buf.append(it["imgs"][ctx_anchor])
                if len(buf) >= max_frames:
                    break
        for i in range(0, len(buf), 32):
            xb = torch.stack(buf[i : i + 32], dim=0).to(device)
            xb = (xb.float() / 255.0 - mean4) / std4 if xb.dtype == torch.uint8 else xb.float()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                Z_vis = _encode_visual_batch(model, xb)
                w_pool = _pool_wrist_feature(model, Z_vis)
            feats.append(w_pool.float().cpu())

    if feats:
        all_f = F.normalize(torch.cat(feats, dim=0).float(), p=2, dim=-1, eps=1e-6)
        n = all_f.shape[0]
        if n >= bank_size:
            pick = np.linspace(0, n - 1, bank_size, dtype=int)
            bank = all_f[pick]
        else:
            reps = (bank_size + n - 1) // n
            bank = all_f.repeat(reps, 1)[:bank_size]
    else:
        bank = torch.zeros(bank_size, dim, dtype=torch.float32)

    bank = bank.to(device=device, dtype=torch.float32)
    model.set_goal_bank(bank)
    if was_training:
        model.train()
    return bank


def _fit_kmeans_diag_clusters(
    X: torch.Tensor,
    num_clusters: int = 16,
    iters: int = 25,
    var_floor: float = 1e-2,
    scale_percentile: float = 90.0,
) -> Tuple[torch.Tensor, torch.Tensor, float, Dict[str, float]]:
    """Pure-PyTorch K-means++ diagonal-Mahalanobis manifold fit matching `DexJoCoDINOJEPA.compute_ood_energy`."""
    X = X.float()
    N, D = X.shape
    # Require >= 8 samples per cluster so centroids never collapse to individual points on small N
    K = max(1, min(int(num_clusters), max(1, N // 8)))

    # Deterministic K-means++ initialization
    centroids = torch.empty((K, D), dtype=torch.float32)
    centroids[0] = X[0]
    min_d2 = (X - centroids[0].unsqueeze(0)).square().sum(dim=-1)
    for k in range(1, K):
        next_i = int(torch.argmax(min_d2).item())
        centroids[k] = X[next_i]
        d2_new = (X - centroids[k].unsqueeze(0)).square().sum(dim=-1)
        min_d2 = torch.minimum(min_d2, d2_new)

    assign = torch.zeros(N, dtype=torch.long)
    for _ in range(iters):
        dists = torch.cdist(X, centroids, p=2.0)  # (N, K)
        new_assign = dists.argmin(dim=-1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for k in range(K):
            mask = assign == k
            if mask.any():
                centroids[k] = X[mask].mean(dim=0)

    global_var = X.var(dim=0, unbiased=False).clamp(min=var_floor)
    inv_var = torch.empty((K, D), dtype=torch.float32)
    for k in range(K):
        mask = assign == k
        if int(mask.sum().item()) >= 4:
            v = (X[mask] - centroids[k].unsqueeze(0)).square().mean(dim=0)
            inv_var[k] = 1.0 / (0.85 * v + 0.15 * global_var + var_floor)
        else:
            inv_var[k] = 1.0 / (global_var + var_floor)

    # Calibrate `scale` so `scale_percentile` (e.g. p99 on predicted Z_hat_pos) maps to E_OOD ~= 1.0
    diff = X.unsqueeze(1) - centroids.unsqueeze(0)  # (N, K, D)
    d2 = (diff.square() * inv_var.unsqueeze(0)).mean(dim=-1)  # (N, K)
    min_dist = torch.sqrt(d2.min(dim=-1).values.clamp(min=0.0) + 1e-6).numpy()
    scale = float(max(np.percentile(min_dist, float(scale_percentile)), 0.25))
    energy = min_dist / scale
    diag = {
        "maha_mean": float(np.mean(energy)),
        "maha_std": float(np.std(energy)),
        "maha_p90": float(np.percentile(energy, 90.0)),
        "maha_p95": float(np.percentile(energy, 95.0)),
        "maha_p99": float(np.percentile(energy, 99.0)),
        "scale_percentile": float(scale_percentile),
    }
    return centroids, inv_var, scale, diag


@torch.no_grad()
def _predict_future_compat(
    model: Any,
    Z_jepa_ctx: torch.Tensor,
    action_chunk: torch.Tensor,
    horizons: Tuple[int, ...] = (8, 16, 32),
) -> torch.Tensor:
    """Predict future pure-visual latent tokens `Z_hat_pos (B, H, N_vis, D)` across v6.0/v6.1/v6.2 APIs."""
    pred_fn = getattr(model, "predict_future", None)
    if pred_fn is None:
        pred_fn = getattr(model, "predict_multi_horizon", None)
    if pred_fn is None:
        pred_fn = model.predictor.predict_multi_horizon
    sig = inspect.signature(pred_fn)
    if "horizons" in sig.parameters:
        res = pred_fn(Z_jepa_ctx, action_chunk, horizons=horizons)
    elif "horizon" in sig.parameters:
        res = torch.stack([pred_fn(Z_jepa_ctx, action_chunk, horizon=int(h)) for h in horizons], dim=1)
    else:
        res = pred_fn(Z_jepa_ctx, action_chunk)
    if isinstance(res, tuple):
        res = res[0]
    if isinstance(res, dict):
        res = res.get("Z_hat_vis", res.get("Z_hat_pos", res.get("Z_hat", next(iter(res.values())))))
    return res


@torch.no_grad()
def extract_predicted_ood_stats(
    model: Any,
    val_loader: DataLoader,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    horizons: Tuple[int, ...] = (8, 16, 32),
    max_batches: int = 12,
    max_samples: int = 1536,
    scale_percentile: float = 99.0,
) -> Dict[str, Any]:
    """v6.2 Stage-2 OOD calibration on *predicted* `Z_hat_pos` at `p99` over held-out val batches (<5s under no_grad)."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    ctx_len = int(mcfg.context_len)
    static_dim = int(mcfg.static_dim)
    k_ood = int(getattr(model, "ood_num_clusters", 16))
    t0 = time.time()

    embs: List[torch.Tensor] = []
    collected = 0
    for bi, raw_batch in enumerate(val_loader):
        if bi >= int(max_batches) or collected >= int(max_samples):
            break
        batch = prepare_batch(
            raw_batch, device, mean_t, std_t, mcfg, augmentor=None, aug_strength=0.0, need_ego_view2=False
        )
        imgs_ctx = batch["imgs"][:, :ctx_len]
        prop_src = batch.get("static_prop_clean", batch["static_prop"])
        prop_ctx = prop_src[:, :ctx_len, :static_dim]
        action_chunk = batch.get("action_chunk_clean", batch["action_chunk"])

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            enc = model.encode_sequence(
                imgs_ctx,
                prop_ctx,
                apply_imagenet_norm=False,
                apply_ego_dropout=False,
                return_dict=True,
            )
            if isinstance(enc, dict) and "Z_jepa" in enc:
                Z_jepa_ctx = enc["Z_jepa"]
            else:
                B_b, T_b = imgs_ctx.shape[:2]
                _, Z_vis_flat = model.encode_visual(
                    imgs_ctx.reshape(B_b * T_b, *imgs_ctx.shape[2:]), apply_imagenet_norm=False
                )
                Z_vis_ctx = Z_vis_flat.reshape(B_b, T_b, int(model.num_vis_tokens), -1)
                _, Z_prop_flat = model.projector.forward_static_prop(prop_ctx.reshape(B_b * T_b, static_dim))
                Z_prop_ctx = Z_prop_flat.reshape(B_b, T_b, int(model.num_arms), -1)
                Z_jepa_ctx = torch.cat([Z_vis_ctx, Z_prop_ctx.to(Z_vis_ctx.dtype)], dim=2)

            Z_hat_pos = _predict_future_compat(model, Z_jepa_ctx, action_chunk, horizons=horizons)
            Z_hat_flat = Z_hat_pos.reshape(-1, Z_hat_pos.shape[-2], Z_hat_pos.shape[-1])
            w_pool = _pool_wrist_feature(model, Z_hat_flat)

        embs.append(w_pool.float().cpu())
        collected += int(w_pool.shape[0])

    if not embs:
        D = int(mcfg.latent_dim)
        stats: Dict[str, Any] = {
            "centroids": torch.zeros(k_ood, D, dtype=torch.float32),
            "inv_var": torch.ones(k_ood, D, dtype=torch.float32),
            "scale": 1.0,
            "maha_mean": 0.0,
            "maha_std": 1.0,
            "maha_p90": 1.0,
            "maha_p95": 1.0,
            "maha_p99": 1.0,
            "scale_percentile": float(scale_percentile),
            "num_samples": 0,
            "calibration_source": f"val_predicted_z_hat_pos_p{int(round(scale_percentile))}",
            "calibration_horizons": [int(h) for h in horizons],
            "calibration_wall_s": round(time.time() - t0, 2),
        }
    else:
        X = torch.cat(embs, dim=0)[: int(max_samples)]
        centroids, inv_var, scale, diag = _fit_kmeans_diag_clusters(
            X, num_clusters=k_ood, scale_percentile=scale_percentile
        )
        stats = {
            "centroids": centroids,
            "inv_var": inv_var,
            "scale": float(scale),
            **diag,
            "num_samples": int(X.shape[0]),
            "calibration_source": f"val_predicted_z_hat_pos_p{int(round(scale_percentile))}",
            "calibration_horizons": [int(h) for h in horizons],
            "calibration_wall_s": round(time.time() - t0, 2),
        }

    model.set_ood_stats(stats["centroids"], stats["inv_var"], scale=float(stats["scale"]))
    if was_training:
        model.train()
    return stats


@torch.no_grad()
def extract_ood_stats(
    model: Any,
    train_loader: DataLoader,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    max_samples: int = 1024,
) -> Dict[str, Any]:
    """Fit pure-visual wrist latent manifold OOD clusters (`centroids`, `inv_var`, `scale`) strictly on train demos."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    ctx_anchor = int(mcfg.context_len) - 1
    k_ood = int(getattr(model, "ood_num_clusters", 16))

    embs: List[torch.Tensor] = []
    collected = 0
    for raw_batch in train_loader:
        batch = prepare_batch(
            raw_batch, device, mean_t, std_t, mcfg, augmentor=None, aug_strength=0.0, need_ego_view2=False
        )
        imgs_t = batch["imgs"][:, ctx_anchor]  # (B, V, 3, H, W)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            Z_vis = _encode_visual_batch(model, imgs_t)
            w_pool = _pool_wrist_feature(model, Z_vis)
        embs.append(w_pool.float().cpu())
        collected += imgs_t.shape[0]
        if collected >= max_samples:
            break

    if not embs:
        D = int(mcfg.latent_dim)
        centroids = torch.zeros(k_ood, D, dtype=torch.float32)
        inv_var = torch.ones(k_ood, D, dtype=torch.float32)
        scale = 1.0
        stats: Dict[str, Any] = {
            "centroids": centroids,
            "inv_var": inv_var,
            "scale": scale,
            "maha_mean": 0.0,
            "maha_std": 1.0,
            "maha_p95": 1.0,
            "maha_p99": 1.0,
            "num_samples": 0,
        }
    else:
        X = torch.cat(embs, dim=0)[:max_samples]
        centroids, inv_var, scale, diag = _fit_kmeans_diag_clusters(X, num_clusters=k_ood)
        stats = {
            "centroids": centroids,
            "inv_var": inv_var,
            "scale": float(scale),
            **diag,
            "num_samples": int(X.shape[0]),
        }

    model.set_ood_stats(stats["centroids"], stats["inv_var"], scale=float(stats["scale"]))
    if was_training:
        model.train()
    return stats


@torch.no_grad()
def compute_erank_diagnostics(
    model: Any,
    batch: Dict[str, torch.Tensor],
    effective_rank_fn: Any,
    device: torch.device,
) -> Dict[str, float]:
    """Measure eRank(H, Z, Vis) on current batch using `DexJoCoDINOJEPA.encode_sequence`."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    ctx_anchor = int(model.cfg.context_len) - 1

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        enc = model.encode_sequence(
            batch["imgs"], batch["static_prop"], apply_imagenet_norm=False, apply_ego_dropout=False, return_dict=True
        )

    if isinstance(enc, dict):
        H_vis = enc["H_vis"]  # (B, T, N_vis, D)
        Z_vis = enc["Z_vis"]  # (B, T, N_vis, D)
    else:
        nv = int(model.cfg.num_vis_tokens)
        H_vis = enc[0][:, :, :nv]
        Z_vis = enc[1][:, :, :nv]
    erank_h = float(effective_rank_fn(H_vis.mean(dim=2).reshape(-1, H_vis.shape[-1]).float()))
    erank_z = float(effective_rank_fn(Z_vis.mean(dim=2).reshape(-1, Z_vis.shape[-1]).float()))
    erank_vis = float(effective_rank_fn(Z_vis[:, ctx_anchor].reshape(-1, Z_vis.shape[-1]).float()))

    if was_training:
        model.train()
    return {"eRankH": erank_h, "eRankZ": erank_z, "eRankVis": erank_vis}


@torch.no_grad()
def evaluate_stage1_val(
    model: Any,
    val_loader: DataLoader,
    loss_fn: Any,
    sigreg_fn: nn.Module,
    sadl_fn: nn.Module,
    effective_rank_fn: Any,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    tcfg: DexJoCoTrainConfig,
    max_batches: int = 20,
) -> Dict[str, float]:
    """Run held-out Stage-1 validation (strictly val split, NEVER test seeds!)."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    ctx_anchor = int(mcfg.context_len) - 1

    agg: Dict[str, List[float]] = {}
    h_buf: List[torch.Tensor] = []
    z_buf: List[torch.Tensor] = []
    vis_buf: List[torch.Tensor] = []

    for bi, raw_batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        batch = prepare_batch(
            raw_batch, device, mean_t, std_t, mcfg, augmentor=None, aug_strength=0.0, need_ego_view2=True
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, metrics = _call_stage1_loss(
                loss_fn, model, batch, sigreg_fn, sadl_fn, step=10000, tcfg=tcfg, target_model=None
            )
            if bi < 4:
                enc = model.encode_sequence(
                    batch["imgs"],
                    batch["static_prop"],
                    apply_imagenet_norm=False,
                    apply_ego_dropout=False,
                    return_dict=True,
                )
                if isinstance(enc, dict):
                    H_vis, Z_vis = enc["H_vis"], enc["Z_vis"]
                else:
                    nv = int(mcfg.num_vis_tokens)
                    H_vis, Z_vis = enc[0][:, :, :nv], enc[1][:, :, :nv]
                h_buf.append(H_vis.mean(dim=2).reshape(-1, H_vis.shape[-1]).float().cpu())
                z_buf.append(Z_vis.mean(dim=2).reshape(-1, Z_vis.shape[-1]).float().cpu())
                if bi < 2:
                    vis_buf.append(Z_vis[:, ctx_anchor].reshape(-1, Z_vis.shape[-1]).float().cpu())

        enriched = _enrich_metrics(metrics, tcfg.loss_weights)
        for k, v in enriched.items():
            if np.isfinite(v):
                agg.setdefault(k, []).append(float(v))

    res = {f"val_{k}": float(np.mean(vs)) for k, vs in agg.items() if vs}
    if h_buf:
        res["val_eRankH"] = float(effective_rank_fn(torch.cat(h_buf, dim=0)))
        res["val_eRankZ"] = float(effective_rank_fn(torch.cat(z_buf, dim=0)))
    if vis_buf:
        res["val_eRankVis"] = float(effective_rank_fn(torch.cat(vis_buf, dim=0)))

    if was_training:
        model.train()
    return res


@torch.no_grad()
def evaluate_stage2_val(
    model: Any,
    val_loader: DataLoader,
    stage2_loss_fn: Any,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    tcfg: DexJoCoTrainConfig,
    max_batches: int = 20,
) -> Dict[str, float]:
    """Run held-out Stage-2 pure-visual critic validation."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    agg: Dict[str, List[float]] = {}

    for bi, raw_batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        batch = prepare_batch(
            raw_batch, device, mean_t, std_t, mcfg, augmentor=None, aug_strength=0.0, need_ego_view2=False
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = _call_stage2_loss(stage2_loss_fn, model, batch, step=10000, tcfg=tcfg, target_model=None)
        m = {k: float(v) for k, v in metrics.items()}
        m.setdefault("total", float(loss.item()))
        for k, v in m.items():
            if np.isfinite(v):
                agg.setdefault(k, []).append(float(v))

    if was_training:
        model.train()
    return {f"val_{k}": float(np.mean(vs)) for k, vs in agg.items() if vs}


def compute_val_composite(val_m: Dict[str, float]) -> float:
    """Held-out validation selection score (lower is better; strictly non-privileged shuffled val split!)."""
    val_fm = float(val_m.get("val_fm", val_m.get("val_total", 10.0)))
    val_jepa = float(val_m.get("val_jepa", 0.0))
    val_v = float(val_m.get("val_v_prog", 0.0)) + float(val_m.get("val_dv_delta", 0.0))
    val_inv = float(val_m.get("val_view_inv", 0.0)) + float(val_m.get("val_act_sens", 0.0))
    erank_vis = float(val_m.get("val_eRankVis", 25.0))
    erank_pen = max(0.0, (25.0 - erank_vis) / 25.0)
    return float(val_fm + 0.25 * val_jepa + 0.15 * val_v + 0.10 * val_inv + 0.25 * erank_pen)


def _extract_ds_norm_arrays(ds: Any, mcfg: DexJoCoModelConfig) -> Dict[str, Any]:
    dp = int(mcfg.static_dim)
    da = int(mcfg.action_dim)
    prop_mean = np.asarray(getattr(ds, "prop_mean", np.zeros(dp, dtype=np.float32)), dtype=np.float32).reshape(-1)[:dp]
    prop_std = np.maximum(np.asarray(getattr(ds, "prop_std", np.ones(dp, dtype=np.float32)), dtype=np.float32).reshape(-1)[:dp], 1e-4)
    act_mean = np.asarray(getattr(ds, "act_mean", np.zeros(da, dtype=np.float32)), dtype=np.float32).reshape(-1)[:da]
    act_std = np.maximum(np.asarray(getattr(ds, "act_std", np.ones(da, dtype=np.float32)), dtype=np.float32).reshape(-1)[:da], 1e-4)
    return {
        "prop_mean": prop_mean,
        "prop_std": prop_std,
        "act_mean": act_mean,
        "act_std": act_std,
        "proprio_stats": {"mean": prop_mean.tolist(), "std": prop_std.tolist()},
        "action_stats": {"mean": act_mean.tolist(), "std": act_std.tolist()},
    }


def save_checkpoint(
    path: Path,
    *,
    stage: int,
    step: int,
    task: str,
    regime: str,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    norm_stats: Dict[str, Any],
    mcfg: DexJoCoModelConfig,
    tcfg: DexJoCoTrainConfig,
    wrist_goal_bank: torch.Tensor,
    ood_stats: Dict[str, Any],
    best_composite: float,
    best_val_fm: float,
    val_metrics: Dict[str, float],
    model_tag: str = "",
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ood_cpu = {k: (v.detach().float().cpu() if isinstance(v, torch.Tensor) else v) for k, v in ood_stats.items()}
    torch.save(
        {
            "stage": int(stage),
            "step": int(step),
            "task": str(task),
            "regime": str(regime),
            "bimanual": bool(mcfg.bimanual),
            "model_tag": str(model_tag),
            "model_state": model.state_dict(),
            "ema_state": ema_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_cfg": asdict(mcfg),
            "train_cfg": asdict(tcfg),
            "prop_mean": norm_stats["prop_mean"],
            "prop_std": norm_stats["prop_std"],
            "act_mean": norm_stats["act_mean"],
            "act_std": norm_stats["act_std"],
            "proprio_stats": norm_stats["proprio_stats"],
            "action_stats": norm_stats["action_stats"],
            "wrist_goal_bank": wrist_goal_bank.detach().float().cpu(),
            "ood_stats": ood_cpu,
            "best_composite": float(best_composite),
            "best_val_fm": float(best_val_fm),
            "val_metrics": val_metrics,
        },
        path,
    )


def _refresh_ckpt_goal_and_ood(
    ckpt_path: Path,
    eval_model: Any,
    train_ds: Any,
    ood_loader: DataLoader,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    mcfg: DexJoCoModelConfig,
    use_predicted_ood: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Extract `wrist_goal_bank` & `ood_stats` strictly from `ckpt_path`'s OWN `ema_state` (no weight mismatch!)."""
    saved_state = copy.deepcopy(eval_model.state_dict())
    b_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ema_sd = b_ckpt.get("ema_state", b_ckpt.get("model_state"))
    eval_model.load_state_dict(ema_sd)
    eval_model.eval()

    bank = extract_wrist_goal_bank(eval_model, train_ds, device, mean_t, std_t, max_frames=300)
    if use_predicted_ood:
        ood = extract_predicted_ood_stats(
            eval_model, ood_loader, device, mean_t, std_t, mcfg, horizons=(8, 16, 32), scale_percentile=99.0
        )
    else:
        ood = extract_ood_stats(eval_model, ood_loader, device, mean_t, std_t, mcfg, max_samples=1024)
    # Persist updated buffers inside ema_state + top-level keys on disk
    b_ckpt["ema_state"] = {k: v.detach().cpu() for k, v in eval_model.state_dict().items()}
    b_ckpt["wrist_goal_bank"] = bank.detach().float().cpu()
    b_ckpt["ood_stats"] = {
        k: (v.detach().float().cpu() if isinstance(v, torch.Tensor) else v) for k, v in ood.items()
    }
    torch.save(b_ckpt, ckpt_path)
    eval_model.load_state_dict(saved_state)
    return bank, ood


def run_stage1(
    model: Any,
    ema_model: Any,
    train_ds: Any,
    val_ds: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    augmentor: Optional[nn.Module],
    mcfg: DexJoCoModelConfig,
    tcfg: DexJoCoTrainConfig,
    *,
    task: str,
    regime: str,
    out_dir: Path,
    eval_dir: Path,
    device: torch.device,
    norm_stats: Dict[str, Any],
    history: Dict[str, Any],
    resume_path: str = "",
    max_val_batches: int = 20,
    model_tag: str = "",
) -> Tuple[Path, torch.Tensor, Dict[str, Any]]:
    """Run Stage 1 joint training with bf16 + grad accumulation + differential AdamW + EMA."""
    from models.losses_v6 import (  # type: ignore[import-not-found]
        EppsPulleySIGReg,
        SADLLoss,
        compute_stage1_loss,
        effective_rank,
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)

    optimizer = build_stage1_optimizer(model, lr=tcfg.lr, lora_lr=tcfg.lora_lr, weight_decay=tcfg.weight_decay)
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)

    start_step = 0
    best_composite = float("inf")
    best_val_fm = float("inf")
    wrist_goal_bank = torch.zeros(mcfg.goal_bank_size, mcfg.latent_dim, device=device, dtype=torch.float32)
    ood_stats: Dict[str, Any] = {}

    history_json = out_dir / "history.json"
    log_jsonl = out_dir / "train_log.jsonl"
    curves_png = eval_dir / f"{task}_training_curves.png"

    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt["ema_state"])
        if int(ckpt.get("stage", 1)) == 1 and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = int(ckpt.get("step", 0))
        best_composite = float(ckpt.get("best_composite", float("inf")))
        best_val_fm = float(ckpt.get("best_val_fm", float("inf")))
        if ckpt.get("wrist_goal_bank") is not None:
            wrist_goal_bank = ckpt["wrist_goal_bank"].to(device=device, dtype=torch.float32)
        if isinstance(ckpt.get("ood_stats"), dict):
            ood_stats = ckpt["ood_stats"]
        if history_json.exists():
            try:
                old_h = json.loads(history_json.read_text(encoding="utf-8"))
                history["train"] = list(old_h.get("train", []))
                history["val"] = list(old_h.get("val", []))
            except Exception:
                pass
        print(
            f"[stage1] Resumed from {resume_path} at step {start_step} "
            f"(best_comp={best_composite:.4f}, best_val_fm={best_val_fm:.4f})",
            flush=True,
        )

    grad_accum = max(1, int(tcfg.grad_accum))
    warmup_steps = min(int(tcfg.warmup_steps), max(1, int(tcfg.stage1_steps) // 10))
    dr_ramp_steps = max(1, min(1500, int(0.25 * tcfg.stage1_steps)))

    print(
        f"[stage1] Starting {task} ({regime}): steps={tcfg.stage1_steps}, bs={tcfg.batch_size}x{grad_accum}="
        f"{tcfg.batch_size * grad_accum}, lr={tcfg.lr:.1e}, lora_lr={tcfg.lora_lr:.1e}, warmup={warmup_steps}, "
        f"ema={tcfg.ema_decay}, bf16={use_amp}",
        flush=True,
    )

    t_start = time.time()
    data_iter = iter(train_loader)
    running: Dict[str, List[float]] = {}
    val_m: Dict[str, float] = {}
    best_ckpt_path = out_dir / "stage1_best.pt"

    def _next_batch() -> Dict[str, Any]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    model.train()
    for step in range(start_step, int(tcfg.stage1_steps)):
        lr_now = cosine_lr(step, int(tcfg.stage1_steps), warmup_steps, tcfg.lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)

        aug_s = min(1.0, 0.25 + 0.75 * (step / float(dr_ramp_steps)))
        optimizer.zero_grad(set_to_none=True)

        step_metrics: Dict[str, List[float]] = {}
        last_batch: Optional[Dict[str, torch.Tensor]] = None

        for _ in range(grad_accum):
            raw_b = _next_batch()
            batch = prepare_batch(
                raw_b,
                device=device,
                mean_t=mean_t,
                std_t=std_t,
                mcfg=mcfg,
                augmentor=augmentor,
                aug_strength=aug_s,
                need_ego_view2=True,
            )
            last_batch = batch
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss, metrics = _call_stage1_loss(
                    compute_stage1_loss,
                    model=model,
                    batch=batch,
                    sigreg_fn=sigreg_fn,
                    sadl_fn=sadl_fn,
                    step=step,
                    tcfg=tcfg,
                    target_model=ema_model,
                )
            (loss / float(grad_accum)).backward()

            enriched = _enrich_metrics(metrics, tcfg.loss_weights)
            enriched.setdefault("loss", float(loss.detach().item()))
            for k, v in enriched.items():
                if np.isfinite(v):
                    step_metrics.setdefault(k, []).append(float(v))

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
        optimizer.step()

        ema_d = min(tcfg.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_d)

        for k, vs in step_metrics.items():
            running.setdefault(k, []).append(float(np.mean(vs)))
        running.setdefault("grad_norm", []).append(grad_norm)

        is_log = ((step + 1) % tcfg.log_every == 0) or (step == start_step) or ((step + 1) == tcfg.stage1_steps)
        if is_log and last_batch is not None:
            avg = {k: float(np.mean(vs)) for k, vs in running.items() if vs}
            running.clear()
            eranks = compute_erank_diagnostics(ema_model, last_batch, effective_rank, device)
            avg.update(eranks)
            for gk, gv in _extract_v62_gate_scalars(model).items():
                avg.setdefault(gk, gv)

            elapsed = time.time() - t_start
            sps = (step + 1 - start_step) / max(elapsed, 1e-3)
            eta_m = (tcfg.stage1_steps - step - 1) / max(sps, 1e-3) / 60.0
            v62_s = _format_v62_diag(avg)
            print(
                f"[S1 {step + 1:5d}/{tcfg.stage1_steps}] lr={lr_now:.2e} dr={aug_s:.2f} | "
                f"loss={avg.get('loss', 0.0):.3f} fm={avg.get('fm', 0.0):.3f} jepa={avg.get('jepa', 0.0):.3f} "
                f"cosM={avg.get('cosM', 0.0):.3f} | v={avg.get('v_prog', 0.0):.3f} dv={avg.get('dv_delta', 0.0):.3f} "
                f"fail={avg.get('fail_aux', 0.0):.3f} | actS={avg.get('act_sens', 0.0):.3f} inv={avg.get('view_inv', 0.0):.3f} | "
                f"eRankVis={avg.get('eRankVis', 0.0):5.1f}{v62_s} | {sps:.2f} it/s ETA {eta_m:.1f}m",
                flush=True,
            )
            row = {"stage": 1, "step": step + 1, "global_step": step + 1, "lr": lr_now, "aug_strength": aug_s, **avg}
            history["train"].append(row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        is_val = ((step + 1) % tcfg.eval_every == 0) or ((step + 1) == tcfg.stage1_steps)
        if is_val:
            val_m = evaluate_stage1_val(
                ema_model,
                val_loader,
                compute_stage1_loss,
                sigreg_fn,
                sadl_fn,
                effective_rank,
                device,
                mean_t=mean_t,
                std_t=std_t,
                mcfg=mcfg,
                tcfg=tcfg,
                max_batches=max_val_batches,
            )
            comp = compute_val_composite(val_m)
            val_m["val_composite"] = comp
            v62_val_s = _format_v62_diag(val_m, prefix="val_")
            print(
                f"  [S1 VAL @{step + 1}] comp={comp:.4f} fm={val_m.get('val_fm', -1):.4f} "
                f"jepa={val_m.get('val_jepa', -1):.4f} cosM={val_m.get('val_cosM', 0):.3f} "
                f"v={val_m.get('val_v_prog', 0):.3f} inv={val_m.get('val_view_inv', 0):.3f} "
                f"eRank(H={val_m.get('val_eRankH', 0):.1f}, Z={val_m.get('val_eRankZ', 0):.1f}, "
                f"Vis={val_m.get('val_eRankVis', 0):.1f}){v62_val_s}",
                flush=True,
            )
            val_row = {"stage": 1, "type": "val", "step": step + 1, "global_step": step + 1, **val_m}
            history["val"].append(val_row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(val_row) + "\n")

            cur_val_fm = float(val_m.get("val_fm", float("inf")))
            if cur_val_fm < best_val_fm:
                best_val_fm = cur_val_fm

            if comp < best_composite:
                best_composite = comp
                save_checkpoint(
                    best_ckpt_path,
                    stage=1,
                    step=step + 1,
                    task=task,
                    regime=regime,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    norm_stats=norm_stats,
                    mcfg=mcfg,
                    tcfg=tcfg,
                    wrist_goal_bank=wrist_goal_bank,
                    ood_stats=ood_stats,
                    best_composite=best_composite,
                    best_val_fm=best_val_fm,
                    val_metrics=val_m,
                    model_tag=model_tag,
                )

            save_checkpoint(
                out_dir / "stage1_latest.pt",
                stage=1,
                step=step + 1,
                task=task,
                regime=regime,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                norm_stats=norm_stats,
                mcfg=mcfg,
                tcfg=tcfg,
                wrist_goal_bank=wrist_goal_bank,
                ood_stats=ood_stats,
                best_composite=best_composite,
                best_val_fm=best_val_fm,
                val_metrics=val_m,
                model_tag=model_tag,
            )
            if tcfg.save_every > 0 and ((step + 1) % tcfg.save_every == 0):
                save_checkpoint(
                    out_dir / f"stage1_step{step + 1}.pt",
                    stage=1,
                    step=step + 1,
                    task=task,
                    regime=regime,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    norm_stats=norm_stats,
                    mcfg=mcfg,
                    tcfg=tcfg,
                    wrist_goal_bank=wrist_goal_bank,
                    ood_stats=ood_stats,
                    best_composite=best_composite,
                    best_val_fm=best_val_fm,
                    val_metrics=val_m,
                    model_tag=model_tag,
                )

            history["stage1_end_step"] = step + 1
            history["best_composite"] = best_composite
            history["best_val_fm"] = best_val_fm
            history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
            plot_training_curves(history_json, curves_png, task=task, regime=regime)

    # Extract wrist_goal_bank (100, 256) and OOD manifold stats from stage1_final ema_model
    wrist_goal_bank = extract_wrist_goal_bank(ema_model, train_ds, device, mean_t, std_t, max_frames=300)
    ood_stats = extract_ood_stats(ema_model, train_loader, device, mean_t, std_t, mcfg, max_samples=1024)
    model.set_goal_bank(wrist_goal_bank)
    model.set_ood_stats(ood_stats["centroids"], ood_stats["inv_var"], scale=float(ood_stats["scale"]))
    print(
        f"[stage1] Extracted final wrist_goal_bank={tuple(wrist_goal_bank.shape)} & "
        f"ood_stats(N={ood_stats.get('num_samples', 0)}, scale={ood_stats.get('scale', 1.0):.3f}, "
        f"maha_p95={ood_stats.get('maha_p95', 0.0):.3f})",
        flush=True,
    )

    final_ckpt_path = out_dir / "stage1_final.pt"
    save_checkpoint(
        final_ckpt_path,
        stage=1,
        step=int(tcfg.stage1_steps),
        task=task,
        regime=regime,
        model=model,
        ema_model=ema_model,
        optimizer=optimizer,
        norm_stats=norm_stats,
        mcfg=mcfg,
        tcfg=tcfg,
        wrist_goal_bank=wrist_goal_bank,
        ood_stats=ood_stats,
        best_composite=best_composite,
        best_val_fm=best_val_fm,
        val_metrics=val_m,
        model_tag=model_tag,
    )
    # Extract matched wrist_goal_bank & ood_stats strictly from stage1_best.pt's OWN ema_state (zero weight mismatch!)
    ret_bank, ret_ood = wrist_goal_bank, ood_stats
    if best_ckpt_path.exists():
        b_meta = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        if int(b_meta.get("step", -1)) == int(tcfg.stage1_steps):
            b_meta["ema_state"] = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            b_meta["wrist_goal_bank"] = wrist_goal_bank.detach().float().cpu()
            b_meta["ood_stats"] = {
                k: (v.detach().float().cpu() if isinstance(v, torch.Tensor) else v) for k, v in ood_stats.items()
            }
            torch.save(b_meta, best_ckpt_path)
        else:
            ret_bank, ret_ood = _refresh_ckpt_goal_and_ood(
                best_ckpt_path, ema_model, train_ds, train_loader, device, mean_t, std_t, mcfg
            )
            print(
                f"[stage1] Extracted matched goal_bank & ood_stats for stage1_best.pt (step={b_meta.get('step', '?')}, "
                f"scale={ret_ood.get('scale', 1.0):.3f})",
                flush=True,
            )

    history["stage1_end_step"] = int(tcfg.stage1_steps)
    history["best_composite"] = best_composite
    history["best_val_fm"] = best_val_fm
    history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_curves(history_json, curves_png, task=task, regime=regime)
    print(
        f"[stage1] Complete in {(time.time() - t_start) / 60.0:.2f} min! "
        f"best_comp={best_composite:.4f} best_val_fm={best_val_fm:.4f}",
        flush=True,
    )
    return (best_ckpt_path if best_ckpt_path.exists() else final_ckpt_path), ret_bank, ret_ood


def run_stage2(
    model: Any,
    ema_model: Any,
    train_ds: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    augmentor: Optional[nn.Module],
    mcfg: DexJoCoModelConfig,
    tcfg: DexJoCoTrainConfig,
    *,
    task: str,
    regime: str,
    out_dir: Path,
    eval_dir: Path,
    device: torch.device,
    norm_stats: Dict[str, Any],
    history: Dict[str, Any],
    base_ckpt_path: Optional[Path] = None,
    max_val_batches: int = 20,
    model_tag: str = "",
) -> Path:
    """Stage 2: Freeze encoder+policy, calibrate `V_vis`/`dV_vis`/`Fail_vis` on counterfactual imagined rollouts,
    then extract final `wrist_goal_bank (100, 256)` & `ood_stats` strictly from train expert demos."""
    from models.losses_v6 import compute_stage2_critic_loss  # type: ignore[import-not-found]

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)

    if base_ckpt_path is not None and base_ckpt_path.exists():
        ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=False)
        # Initialize Stage 2 from selected Stage-1 EMA weights (stage1_best.pt or --s2-from-final stage1_final.pt)
        best_state = ckpt.get("ema_state", ckpt.get("model_state"))
        model.load_state_dict(best_state)
        ema_model.load_state_dict(best_state)
        print(
            f"[stage2] Initialized from Stage-1 EMA weights: {base_ckpt_path} "
            f"(stage={ckpt.get('stage', '?')}, step={ckpt.get('step', '?')})",
            flush=True,
        )

    optimizer = build_stage2_optimizer(model, stage2_lr=tcfg.stage2_lr, weight_decay=1e-4)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.eval()

    # Keep frozen encoder/policy/predictor in eval mode (no dropout / BN drift), critic heads in train mode!
    model.eval()
    for name, mod in model.named_modules():
        if _is_stage2_critic_param(name):
            mod.train()

    stage1_end = int(history.get("stage1_end_step") or tcfg.stage1_steps)
    s2_steps = int(tcfg.stage2_steps)
    warmup = min(150, max(1, s2_steps // 10))
    eval_every = max(1, min(500, tcfg.eval_every, s2_steps))
    log_every = max(1, min(tcfg.log_every, s2_steps))

    history_json = out_dir / "history.json"
    log_jsonl = out_dir / "train_log.jsonl"
    curves_png = eval_dir / f"{task}_training_curves.png"

    t_start = time.time()
    data_iter = iter(train_loader)
    running: Dict[str, List[float]] = {}
    best_s2_val = float("inf")
    best_s2_step = -1
    val_m: Dict[str, float] = {}
    stage2_best_path = out_dir / "stage2_best.pt"
    init_bank = torch.zeros(mcfg.goal_bank_size, mcfg.latent_dim, device=device, dtype=torch.float32)
    init_ood: Dict[str, Any] = {}

    def _next_batch() -> Dict[str, Any]:
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    print(
        f"[stage2] Starting critic calibration on {task} ({regime}): steps={s2_steps}, lr={tcfg.stage2_lr:.1e}, "
        f"warmup={warmup}, bs={tcfg.batch_size}",
        flush=True,
    )

    for step in range(s2_steps):
        lr_now = cosine_lr(step, s2_steps, warmup, tcfg.stage2_lr, tcfg.min_lr * 0.5)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        raw_b = _next_batch()
        batch = prepare_batch(
            raw_b,
            device=device,
            mean_t=mean_t,
            std_t=std_t,
            mcfg=mcfg,
            augmentor=augmentor,
            aug_strength=0.75,
            need_ego_view2=False,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = _call_stage2_loss(
                compute_stage2_critic_loss,
                model=model,
                batch=batch,
                step=step,
                tcfg=tcfg,
                target_model=ema_model,
            )
        loss.backward()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, tcfg.grad_clip).item())
        optimizer.step()

        ema_d = min(0.99, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_d)

        m = {k: float(v) for k, v in metrics.items() if np.isfinite(float(v))}
        m.setdefault("loss", float(loss.detach().item()))
        m["grad_norm"] = grad_norm
        for k, v in m.items():
            running.setdefault(k, []).append(v)

        is_log = ((step + 1) % log_every == 0) or (step == 0) or ((step + 1) == s2_steps)
        if is_log:
            avg = {k: float(np.mean(vs)) for k, vs in running.items() if vs}
            running.clear()
            sps = (step + 1) / max(time.time() - t_start, 1e-3)
            v62_s2 = _format_v62_diag(avg)
            print(
                f"[S2 {step + 1:4d}/{s2_steps}] lr={lr_now:.2e} | loss={avg.get('loss', 0.0):.4f} "
                f"v={avg.get('v_prog', avg.get('loss_v', 0.0)):.4f} "
                f"dv={avg.get('dv_delta', avg.get('loss_dv', 0.0)):.4f} "
                f"fail={avg.get('fail_aux', avg.get('loss_fail', 0.0)):.4f}{v62_s2} | {sps:.2f} it/s",
                flush=True,
            )
            row = {
                "stage": 2,
                "step": step + 1,
                "global_step": stage1_end + step + 1,
                "lr": lr_now,
                **avg,
            }
            history.setdefault("stage2_train", []).append(row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        is_val = ((step + 1) % eval_every == 0) or ((step + 1) == s2_steps)
        if is_val:
            val_m = evaluate_stage2_val(
                ema_model,
                val_loader,
                compute_stage2_critic_loss,
                device,
                mean_t=mean_t,
                std_t=std_t,
                mcfg=mcfg,
                tcfg=tcfg,
                max_batches=max_val_batches,
            )
            cur_v = float(val_m.get("val_total", val_m.get("val_loss", float("inf"))))
            v62_s2_val = _format_v62_diag(val_m, prefix="val_")
            print(
                f"  [S2 VAL @{step + 1}] total={cur_v:.4f} "
                f"v={val_m.get('val_v_prog', val_m.get('val_loss_v', 0.0)):.4f} "
                f"dv={val_m.get('val_dv_delta', val_m.get('val_loss_dv', 0.0)):.4f} "
                f"fail={val_m.get('val_fail_aux', val_m.get('val_loss_fail', 0.0)):.4f}{v62_s2_val}",
                flush=True,
            )
            val_row = {
                "stage": 2,
                "type": "val",
                "step": step + 1,
                "global_step": stage1_end + step + 1,
                **val_m,
            }
            history.setdefault("stage2_val", []).append(val_row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(val_row) + "\n")

            if cur_v < best_s2_val:
                best_s2_val = cur_v
                best_s2_step = step + 1
                save_checkpoint(
                    stage2_best_path,
                    stage=2,
                    step=step + 1,
                    task=task,
                    regime=regime,
                    model=model,
                    ema_model=ema_model,
                    optimizer=optimizer,
                    norm_stats=norm_stats,
                    mcfg=mcfg,
                    tcfg=tcfg,
                    wrist_goal_bank=init_bank,
                    ood_stats=init_ood,
                    best_composite=float(history.get("best_composite", float("inf"))),
                    best_val_fm=float(history.get("best_val_fm", float("inf"))),
                    val_metrics=val_m,
                    model_tag=model_tag,
                )

    # Extract final wrist_goal_bank (100, 256) from train expert terminals & calibrate OOD on val *predicted* Z_hat_pos p99!
    wrist_goal_bank = extract_wrist_goal_bank(ema_model, train_ds, device, mean_t, std_t, max_frames=300)
    ood_stats = extract_predicted_ood_stats(
        ema_model,
        val_loader,
        device,
        mean_t,
        std_t,
        mcfg,
        horizons=(8, 16, 32),
        scale_percentile=99.0,
    )
    model.set_goal_bank(wrist_goal_bank)
    model.set_ood_stats(ood_stats["centroids"], ood_stats["inv_var"], scale=float(ood_stats["scale"]))
    print(
        f"[stage2] Finalized wrist_goal_bank={tuple(wrist_goal_bank.shape)} & "
        f"ood_stats({ood_stats.get('calibration_source', 'predicted_p99')}, "
        f"N={ood_stats.get('num_samples', 0)}, scale={ood_stats.get('scale', 1.0):.3f}, "
        f"maha_mean={ood_stats.get('maha_mean', 0.0):.3f}, "
        f"maha_p95={ood_stats.get('maha_p95', 0.0):.3f}, maha_p99={ood_stats.get('maha_p99', 0.0):.3f}, "
        f"{ood_stats.get('calibration_wall_s', 0.0):.2f}s)",
        flush=True,
    )

    stage2_final = out_dir / "stage2_final.pt"
    save_checkpoint(
        stage2_final,
        stage=2,
        step=s2_steps,
        task=task,
        regime=regime,
        model=model,
        ema_model=ema_model,
        optimizer=optimizer,
        norm_stats=norm_stats,
        mcfg=mcfg,
        tcfg=tcfg,
        wrist_goal_bank=wrist_goal_bank,
        ood_stats=ood_stats,
        best_composite=float(history.get("best_composite", float("inf"))),
        best_val_fm=float(history.get("best_val_fm", float("inf"))),
        val_metrics=val_m,
        model_tag=model_tag,
    )

    # Also attach matched finalized goal_bank & predicted-p99 ood_stats to stage2_best.pt!
    if stage2_best_path.exists():
        if best_s2_step == s2_steps:
            b_ckpt = torch.load(stage2_best_path, map_location="cpu", weights_only=False)
            b_ckpt["ema_state"] = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            b_ckpt["wrist_goal_bank"] = wrist_goal_bank.detach().float().cpu()
            b_ckpt["ood_stats"] = {
                k: (v.detach().float().cpu() if isinstance(v, torch.Tensor) else v) for k, v in ood_stats.items()
            }
            torch.save(b_ckpt, stage2_best_path)
        else:
            _refresh_ckpt_goal_and_ood(
                stage2_best_path,
                ema_model,
                train_ds,
                val_loader,
                device,
                mean_t,
                std_t,
                mcfg,
                use_predicted_ood=True,
            )
        print(f"[stage2] Finalized stage2_best.pt (step={best_s2_step}, val={best_s2_val:.4f})", flush=True)

    history["stage2_best_val"] = best_s2_val
    history["stage2_best_step"] = best_s2_step
    history["wrist_goal_bank_shape"] = list(wrist_goal_bank.shape)
    history["ood_summary"] = {
        k: v for k, v in ood_stats.items() if not isinstance(v, torch.Tensor)
    }
    history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_curves(history_json, curves_png, task=task, regime=regime)
    print(
        f"[stage2] Complete in {(time.time() - t_start) / 60.0:.2f} min! Saved {stage2_final} & {stage2_best_path}",
        flush=True,
    )
    return stage2_final


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-Stage Offline Training for DexJoCo v1.1 DINO-JEPA v6.")
    parser.add_argument("--task", type=str, default="water_plant", choices=list(TASK_SPECS.keys()))
    parser.add_argument("--regime", type=str, default="rand_full", choices=["rand_full", "rand_obj"])
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--stage1-steps", type=int, default=DexJoCoTrainConfig.stage1_steps)
    parser.add_argument("--stage2-steps", type=int, default=DexJoCoTrainConfig.stage2_steps)
    parser.add_argument("--batch-size", type=int, default=DexJoCoTrainConfig.batch_size)
    parser.add_argument("--grad-accum", type=int, default=DexJoCoTrainConfig.grad_accum)
    parser.add_argument("--lr", type=float, default=DexJoCoTrainConfig.lr)
    parser.add_argument("--lora-lr", type=float, default=DexJoCoTrainConfig.lora_lr)
    parser.add_argument("--stage2-lr", type=float, default=DexJoCoTrainConfig.stage2_lr)
    parser.add_argument("--min-lr", type=float, default=DexJoCoTrainConfig.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=DexJoCoTrainConfig.warmup_steps)
    parser.add_argument("--ema-decay", type=float, default=DexJoCoTrainConfig.ema_decay)
    parser.add_argument("--log-every", type=int, default=DexJoCoTrainConfig.log_every)
    parser.add_argument("--eval-every", type=int, default=DexJoCoTrainConfig.eval_every)
    parser.add_argument("--save-every", type=int, default=DexJoCoTrainConfig.save_every)
    parser.add_argument("--seed", type=int, default=DexJoCoTrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=DexJoCoTrainConfig.num_workers)
    parser.add_argument("--out-dir", type=str, default="", help="Defaults to outputs/checkpoints/{regime}/{task}")
    parser.add_argument("--eval-dir", type=str, default="", help="Defaults to outputs/eval/{regime}")
    parser.add_argument("--resume", type=str, default="", help="Resume Stage 1 checkpoint path")
    parser.add_argument("--skip-stage1", action="store_true", help="Skip Stage 1 and run Stage 2 only from --stage2-ckpt")
    parser.add_argument("--stage2-ckpt", type=str, default="", help="Stage 1 checkpoint to initialize Stage 2 when --skip-stage1")
    parser.add_argument(
        "--s2-from-final",
        action="store_true",
        help="Initialize Stage 2 directly from stage1_final.pt instead of stage1_best.pt",
    )
    parser.add_argument("--no-ram-cache", action="store_true", help="Disable RAM JPEG caching")
    parser.add_argument("--no-augment-actions", action="store_true", help="Disable speed-warp action augmentation")
    parser.add_argument("--no-pretrained-dino", action="store_true", help="Skip pretrained DINOv2 weights (smoke test)")
    parser.add_argument("--max-val-batches", type=int, default=20)
    parser.add_argument("--val-seed", type=int, default=999, help="Deterministic shuffle seed for val_loader across all val episodes")
    parser.add_argument("--model-tag", type=str, default="", help="Version preset/tag stored in checkpoints (v6.2, v6.1, v6.0)")
    parser.add_argument("--no-decouple-prop", action="store_true", help="Disable DECO decoupled proprio AdaLN if supported")
    parser.add_argument("--lora-rank", type=int, default=-1, help="Override DINOv2 LoRA rank (-1 keeps config default)")
    parser.add_argument("--lora-alpha", type=float, default=-1.0, help="Override DINOv2 LoRA alpha (<0 keeps config default)")
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    spec = get_task_spec(args.task)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mcfg = DexJoCoModelConfig(bimanual=spec.bimanual)
    model_tag = _apply_model_tag_overrides(mcfg, args.model_tag)
    if args.lora_rank > 0:
        mcfg.lora_rank = int(args.lora_rank)
        if args.lora_alpha <= 0.0:
            mcfg.lora_alpha = float(2 * args.lora_rank)
    if args.lora_alpha > 0.0:
        mcfg.lora_alpha = float(args.lora_alpha)
    if args.no_decouple_prop:
        for attr in (
            "decouple_policy_prop_kv",
            "decouple_prop_adaln",
            "decoupled_prop_adaln",
            "use_decoupled_prop",
            "decouple_prop",
        ):
            if hasattr(mcfg, attr):
                setattr(mcfg, attr, False)
    tcfg = DexJoCoTrainConfig(
        stage1_steps=int(args.stage1_steps),
        stage2_steps=int(args.stage2_steps),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        warmup_steps=int(args.warmup_steps),
        lr=float(args.lr),
        min_lr=float(args.min_lr),
        lora_lr=float(args.lora_lr),
        stage2_lr=float(args.stage2_lr),
        ema_decay=float(args.ema_decay),
        num_workers=int(args.num_workers),
        log_every=int(args.log_every),
        eval_every=int(args.eval_every),
        save_every=int(args.save_every),
        seed=int(args.seed),
    )

    out_dir = Path(args.out_dir) if args.out_dir else (CHECKPOINT_DIR / args.regime / args.task)
    eval_dir = Path(args.eval_dir) if args.eval_dir else (EVAL_DIR / args.regime)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    from data import dexjoco_dataset as ds_mod  # type: ignore[import-not-found]
    from models.jepa_v6 import DexJoCoDINOJEPA  # type: ignore[import-not-found]

    ds_cls = getattr(ds_mod, "DexJoCoMultiHorizonDataset", getattr(ds_mod, "DexJoCoDataset"))
    augmentor_cls = getattr(ds_mod, "AsymmetricGPUVisualAugmentor")

    # Instantiate model FIRST so frozen DINOv2 blk7 encoder can precompute quadrant wrist memory before datasets load!
    model = DexJoCoDINOJEPA(mcfg, pretrained_dino=(not args.no_pretrained_dino)).to(device)
    _maybe_precompute_quadrant_wrist_mem(
        ds_mod,
        cache_dir=Path(args.cache_dir),
        task=args.task,
        regime=args.regime,
        model=model,
        mcfg=mcfg,
        device=device,
    )
    if bool(getattr(mcfg, "use_ego_mem", False)) or bool(getattr(mcfg, "use_rolling_ego_planner", False)):
        ego_fn = getattr(ds_mod, "precompute_ego_v63_caches", None)
        if ego_fn is not None:
            t_ec0 = time.perf_counter()
            t_cdir = Path(args.cache_dir) / args.regime / args.task
            if not (t_cdir / "meta.json").exists():
                t_cdir = Path(args.cache_dir) / args.task
            ego_fn(
                t_cdir,
                model.vis_encoder,
                ego_gammas=tuple(float(g) for g in getattr(mcfg, "ego_mem_gammas", (0.9867, 0.9960, 0.9987))),
                precompute_blk11_4x4=bool(getattr(mcfg, "use_rolling_ego_planner", False)),
                target_grid=int(getattr(mcfg, "ego_plan_grid", 4)),
                device=device,
                batch_size=256,
                force=False,
            )
            print(
                f"[train] v6.3 ego caches ready (ego_mem={mcfg.use_ego_mem}, blk11_4x4={mcfg.use_rolling_ego_planner}) "
                f"in {time.perf_counter() - t_ec0:.1f}s",
                flush=True,
            )
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    cache_in_ram = not args.no_ram_cache
    train_ds = _build_dexjoco_dataset(
        ds_cls,
        Path(args.cache_dir),
        args.task,
        args.regime,
        split="train",
        cfg=mcfg,
        cache_in_ram=cache_in_ram,
        augment_actions=(not args.no_augment_actions),
    )
    val_ds = _build_dexjoco_dataset(
        ds_cls,
        Path(args.cache_dir),
        args.task,
        args.regime,
        split="val",
        cfg=mcfg,
        cache_in_ram=cache_in_ram,
        augment_actions=False,
    )
    norm_stats = _extract_ds_norm_arrays(train_ds, mcfg)
    print(
        f"[train] Task={args.task} ({spec.paper_name}, bimanual={spec.bimanual}, V={mcfg.num_views}) | "
        f"regime={args.regime} | tag={model_tag} | ctx={mcfg.context_offsets} | "
        f"quad_mem={bool(getattr(mcfg, 'use_quadrant_wrist_mem', False))} | "
        f"train_windows={len(train_ds):,} val_windows={len(val_ds):,} | device={device}",
        flush=True,
    )

    use_amp = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=tcfg.num_workers,
        pin_memory=use_amp,
        drop_last=(len(train_ds) >= tcfg.batch_size),
        persistent_workers=(tcfg.num_workers > 0),
    )
    val_loader = build_val_loader(
        val_ds,
        batch_size=tcfg.batch_size,
        num_workers=tcfg.num_workers,
        pin_memory=use_amp,
        seed=int(args.val_seed),
    )

    if hasattr(model, "parameter_breakdown"):
        bd = model.parameter_breakdown()
        print(f"[train] Model params (M): { {k: round(v / 1e6, 2) for k, v in bd.items()} }", flush=True)

    augmentor = augmentor_cls().to(device)

    history: Dict[str, Any] = {
        "task": args.task,
        "regime": args.regime,
        "bimanual": bool(spec.bimanual),
        "model_tag": model_tag,
        "model_cfg": asdict(mcfg),
        "train_cfg": asdict(tcfg),
        "train": [],
        "val": [],
        "stage2_train": [],
        "stage2_val": [],
    }
    history_json = out_dir / "history.json"
    if args.skip_stage1 and history_json.exists():
        try:
            history.update(json.loads(history_json.read_text(encoding="utf-8")))
        except Exception:
            pass

    best_s1_ckpt: Optional[Path] = None
    if not args.skip_stage1 and tcfg.stage1_steps > 0:
        best_s1_ckpt, _, _ = run_stage1(
            model=model,
            ema_model=ema_model,
            train_ds=train_ds,
            val_ds=val_ds,
            train_loader=train_loader,
            val_loader=val_loader,
            augmentor=augmentor,
            mcfg=mcfg,
            tcfg=tcfg,
            task=args.task,
            regime=args.regime,
            out_dir=out_dir,
            eval_dir=eval_dir,
            device=device,
            norm_stats=norm_stats,
            history=history,
            resume_path=args.resume,
            max_val_batches=args.max_val_batches,
            model_tag=model_tag,
        )
        if args.s2_from_final and (out_dir / "stage1_final.pt").exists():
            best_s1_ckpt = out_dir / "stage1_final.pt"
    elif args.stage2_ckpt:
        best_s1_ckpt = Path(args.stage2_ckpt)
    elif args.s2_from_final and (out_dir / "stage1_final.pt").exists():
        best_s1_ckpt = out_dir / "stage1_final.pt"
    elif (out_dir / "stage1_best.pt").exists():
        best_s1_ckpt = out_dir / "stage1_best.pt"
    elif (out_dir / "stage1_final.pt").exists():
        best_s1_ckpt = out_dir / "stage1_final.pt"

    if tcfg.stage2_steps > 0:
        run_stage2(
            model=model,
            ema_model=ema_model,
            train_ds=train_ds,
            train_loader=train_loader,
            val_loader=val_loader,
            augmentor=augmentor,
            mcfg=mcfg,
            tcfg=tcfg,
            task=args.task,
            regime=args.regime,
            out_dir=out_dir,
            eval_dir=eval_dir,
            device=device,
            norm_stats=norm_stats,
            history=history,
            base_ckpt_path=best_s1_ckpt,
            max_val_batches=args.max_val_batches,
            model_tag=model_tag,
        )


if __name__ == "__main__":
    main()
