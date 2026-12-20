"""Stage 1 Offline Training Script for Adroit-DINO-JEPA v5 (30-DoF Shadow Hand Relocate).

Features:
- End-to-end bf16 mixed-precision training with fp32 SIGReg & SADL anti-collapse guards
- AdamW optimizer with differential visual backbone LR (`vis_lr_mult = 0.25`) & cosine warmup
- Strict stop-grad EMA target encoder (`target_model = ema_model`, `ema_decay = 0.997`)
- Curriculum GPU online visual DR ramp (`0.25 -> 1.0`) with `max_shift_top = 0, max_shift_wrist = 2`
- Late-stage rollout critic sharpening (`step >= sharpen_start`)
- Continuous effective-rank monitoring (`eRankH`, `eRankZ`, `eRankVis`) on train & val splits
- Terminal relocated goal-latent template extraction & persistence for test-time JEPA-MPC
- Exports `train_history.json`, `stage1_best.pt`, `stage1_final.pt`, and `stage1_training_curves.png`.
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, DATASET_DIR, EVAL_DIR, ModelConfig, TrainConfig
from data.dataset import AdroitJEPADataset, GPUVisualAugmentor
from eval.plot_curves import plot_stage1
from models.jepa_adroit import AdroitDINOJEPA
from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss, effective_rank


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Dependency-free Mann-Whitney U ROC-AUC computation."""
    y_true = (np.asarray(y_true) > 0.5).astype(np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int(y_true.sum())
    neg = int(len(y_true) - pos)
    if pos == 0 or neg == 0:
        return -1.0
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_true = y_true[order]
    # Average ranks for ties
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(y_score)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    rank_sum_pos = float(ranks[sorted_true == 1].sum())
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    vis_lr_mult: float = 0.25,
) -> torch.optim.Optimizer:
    groups: Dict[str, List[nn.Parameter]] = {
        "vis_decay": [],
        "vis_no_decay": [],
        "main_decay": [],
        "main_no_decay": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_vis = name.startswith("vis_encoder.")
        lname = name.lower()
        no_decay = (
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
        )
        key = ("vis_" if is_vis else "main_") + ("no_decay" if no_decay else "decay")
        groups[key].append(p)

    return torch.optim.AdamW(
        [
            {"params": groups["vis_decay"], "lr": lr * vis_lr_mult, "lr_mult": vis_lr_mult, "weight_decay": weight_decay},
            {"params": groups["vis_no_decay"], "lr": lr * vis_lr_mult, "lr_mult": vis_lr_mult, "weight_decay": 0.0},
            {"params": groups["main_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
            {"params": groups["main_no_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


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


def set_model_goal_latent(model: nn.Module, goal: torch.Tensor) -> None:
    """Copy goal latent tensor into whichever goal buffer the model defines."""
    if hasattr(model, "set_goal_latent") and callable(getattr(model, "set_goal_latent")):
        model.set_goal_latent(goal)
        return
    for attr in ("goal_latent", "goal_latent_up", "goal_template"):
        if hasattr(model, attr):
            buf = getattr(model, attr)
            if isinstance(buf, torch.Tensor) and tuple(buf.shape) == tuple(goal.shape):
                buf.copy_(goal.to(device=buf.device, dtype=buf.dtype))
                break
    if hasattr(model, "goal_latent_valid"):
        valid_buf = getattr(model, "goal_latent_valid")
        if isinstance(valid_buf, torch.Tensor):
            valid_buf.fill_(True)


def extract_dataset_stats(ds: AdroitJEPADataset) -> Dict[str, Any]:
    """Build clean serializable action, proprio, and spatial statistics dicts from dataset."""
    meta = getattr(ds, "meta", {}) or {}
    action_stats = meta.get("action_stats") or {
        "scale": np.asarray(ds.act_scale, dtype=np.float32).tolist(),
        "offset": np.asarray(ds.act_offset, dtype=np.float32).tolist(),
    }
    proprio_stats = meta.get("proprio_stats") or {
        "mean": np.asarray(ds.prop_mean, dtype=np.float32).tolist(),
        "std": np.asarray(ds.prop_std, dtype=np.float32).tolist(),
    }
    raw_spatial = getattr(ds, "spatial_stats", None)
    if raw_spatial is None:
        raw_spatial = meta.get("spatial_stats", {})
    spatial_stats: Dict[str, Any] = {}
    if isinstance(raw_spatial, dict):
        for k, v in raw_spatial.items():
            spatial_stats[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return {
        "action_stats": action_stats,
        "proprio_stats": proprio_stats,
        "spatial_stats": spatial_stats,
    }


def _call_total_loss(
    model: AdroitDINOJEPA,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    step: int,
    sharpen_rollout: bool,
    weights: Optional[Dict[str, float]],
    target_model: Optional[AdroitDINOJEPA],
    spatial_stats: Optional[Dict[str, Any]] = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Signature-aware wrapper around `models.losses.compute_total_loss`."""
    sig_params = inspect.signature(compute_total_loss).parameters
    kwargs: Dict[str, Any] = {}
    if "step" in sig_params:
        kwargs["step"] = step
    if "sharpen_rollout" in sig_params:
        kwargs["sharpen_rollout"] = sharpen_rollout
    if "weights" in sig_params and weights is not None:
        kwargs["weights"] = weights
    if "target_model" in sig_params:
        kwargs["target_model"] = target_model
    if "spatial_stats" in sig_params and spatial_stats is not None:
        kwargs["spatial_stats"] = spatial_stats
    return compute_total_loss(model, batch, sigreg_fn, sadl_fn, **kwargs)


def sample_policy_ode_compat(
    model: AdroitDINOJEPA,
    Z_ctx: torch.Tensor,
    noise: torch.Tensor,
    heads_out: Optional[Dict[str, torch.Tensor]] = None,
    steps: int = 8,
    method: str = "midpoint",
) -> torch.Tensor:
    """Call `model.policy_dit.sample_ode` with automatic grasp-conditioning compatibility."""
    fn = model.policy_dit.sample_ode
    params = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {}
    if "steps" in params:
        kwargs["steps"] = steps
    if "method" in params:
        kwargs["method"] = method

    grasp_prob = None
    if heads_out is not None:
        for gk in ("grasped_logit", "grasp_logit", "is_grasped_logit"):
            if gk in heads_out:
                grasp_prob = torch.sigmoid(heads_out[gk])
                break
        if grasp_prob is None:
            for gk in ("grasped_prob", "grasp_prob"):
                if gk in heads_out:
                    grasp_prob = heads_out[gk]
                    break

    for pk in ("grasped_prob", "grasp_prob", "phase_prob", "cond_prob"):
        if pk in params:
            kwargs[pk] = grasp_prob
            break
    return fn(Z_ctx, noise, **kwargs)


@torch.no_grad()
def compute_goal_latent_template(
    model: AdroitDINOJEPA,
    dataset: AdroitJEPADataset,
    device: torch.device,
    max_frames: int = 256,
) -> torch.Tensor:
    """Compute mean JEPA latent over terminal relocated goal frames for test-time MPC."""
    was_training = model.training
    model.eval()
    idxs = dataset.collect_terminal_goal_indices(max_frames=max_frames)
    if len(idxs) == 0:
        goal = torch.zeros(model.cfg.num_latent_tokens, model.cfg.latent_dim, device=device, dtype=torch.float32)
        if was_training:
            model.train()
        return goal

    dataset._ensure_open()
    latents: List[torch.Tensor] = []
    bs = 32
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    prop_std = np.maximum(np.asarray(dataset.prop_std, dtype=np.float32), 1e-4)
    prop_mean = np.asarray(dataset.prop_mean, dtype=np.float32)

    for i in range(0, len(idxs), bs):
        sl = idxs[i : i + bs]
        top = np.stack([dataset.top_rgb[k] for k in sl], axis=0).transpose(0, 3, 1, 2)
        wrist = np.stack([dataset.wrist_rgb[k] for k in sl], axis=0).transpose(0, 3, 1, 2)
        prop = np.stack([dataset.proprio[k] for k in sl], axis=0).astype(np.float32)
        prop = np.clip((prop - prop_mean) / prop_std, -8.0, 8.0)

        top_t = torch.from_numpy(np.ascontiguousarray(top)).to(device, dtype=torch.float32) / 255.0
        wrist_t = torch.from_numpy(np.ascontiguousarray(wrist)).to(device, dtype=torch.float32) / 255.0
        prop_t = torch.from_numpy(np.ascontiguousarray(prop)).to(device, dtype=torch.float32)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, Z = model.encode_frame(top_t, wrist_t, prop_t)
        latents.append(Z.float())

    goal = torch.cat(latents, dim=0).mean(dim=0)  # (N_tok, D)
    set_model_goal_latent(model, goal)
    if was_training:
        model.train()
    return goal


@torch.no_grad()
def compute_batch_eranks(
    model: AdroitDINOJEPA,
    top_imgs: torch.Tensor,
    wrist_imgs: torch.Tensor,
    proprio: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Measure eRankH (pre-proj pooled), eRankZ (post-proj pooled), eRankVis (spatial patches)."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        H_seq, Z_seq = model.encode_sequence(top_imgs, wrist_imgs, proprio)
    nv = model.cfg.num_vis_tokens
    erank_h = effective_rank(H_seq[:, :, :nv].mean(dim=2).reshape(-1, H_seq.shape[-1]).float())
    erank_z = effective_rank(Z_seq[:, :, :nv].mean(dim=2).reshape(-1, Z_seq.shape[-1]).float())
    erank_vis = effective_rank(Z_seq[:, 2, :nv].reshape(-1, Z_seq.shape[-1]).float())
    if was_training:
        model.train()
    return {"erank_H": float(erank_h), "erank_Z": float(erank_z), "erank_vis": float(erank_vis)}


@torch.no_grad()
def evaluate_validation(
    model: AdroitDINOJEPA,
    val_loader: DataLoader,
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    device: torch.device,
    spatial_stats: Optional[Dict[str, Any]] = None,
    max_batches: int = 25,
) -> Dict[str, float]:
    """Run held-out validation diagnostics (JEPA loss, FM MSE, action MAE, Fail AUC, eRanks)."""
    was_training = model.training
    model.eval()
    agg: Dict[str, List[float]] = {}
    h_buf: List[torch.Tensor] = []
    z_buf: List[torch.Tensor] = []
    vis_patch_buf: List[torch.Tensor] = []
    fail_preds: List[np.ndarray] = []
    fail_trues: List[np.ndarray] = []
    grasp_accs: List[float] = []
    act_maes: List[float] = []
    wrist_l2s: List[float] = []
    finger_l2s: List[float] = []

    val_ds: AdroitJEPADataset = val_loader.dataset  # type: ignore[assignment]
    act_scale = torch.tensor(val_ds.act_scale, device=device, dtype=torch.float32)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    nv = model.cfg.num_vis_tokens

    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch["top_imgs"] = batch["top_imgs"].float() / 255.0
        batch["wrist_imgs"] = batch["wrist_imgs"].float() / 255.0

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, metrics = _call_total_loss(
                model=model,
                batch=batch,
                sigreg_fn=sigreg_fn,
                sadl_fn=sadl_fn,
                step=10000,
                sharpen_rollout=True,
                weights=None,
                target_model=None,
                spatial_stats=spatial_stats,
            )
            H_seq, Z_seq = model.encode_sequence(
                batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
            )
            Z_hat_macro = model.predict_macro(Z_seq[:, :3], batch["a_macro"])
            out_t = model.eval_heads(Z_seq[:, 2])
            out_imag = model.eval_heads(Z_hat_macro)

            f_full = torch.sigmoid(out_imag["fail_logit"])
            f_vis = torch.sigmoid(out_imag["vis_fail_logit"]) if "vis_fail_logit" in out_imag else f_full
            fail_preds.append(torch.maximum(f_full, f_vis).float().cpu().numpy())
            fail_trues.append(batch["y_fail"][:, 1].float().cpu().numpy())

            for gk in ("grasped_logit", "grasp_logit"):
                if gk in out_t and "y_grasped" in batch:
                    g_acc = ((out_t[gk] > 0).float() == (batch["y_grasped"][:, 0] > 0.5).float()).float().mean()
                    grasp_accs.append(float(g_acc.item()))
                    break

            exp_mask = batch["is_expert"] > 0.5
            if bi < 8 and exp_mask.any():
                out_exp = {k: v[exp_mask] for k, v in out_t.items() if isinstance(v, torch.Tensor)}
                eps0 = torch.zeros_like(batch["a_macro"][exp_mask])
                A_pred = sample_policy_ode_compat(
                    model, Z_seq[exp_mask, :3], eps0, heads_out=out_exp, steps=6, method="midpoint"
                )
                diff_phys = (A_pred.float() - batch["a_macro"][exp_mask].float()) * act_scale[None, None, :]
                act_maes.append(float(diff_phys.abs().mean().item()))
                wrist_l2s.append(float(diff_phys[:, :, :6].norm(dim=-1).mean().item()))
                finger_l2s.append(float(diff_phys[:, :, 6:].norm(dim=-1).mean().item()))

        for k, v in metrics.items():
            if k.endswith("_mm") and v < 0:
                continue
            agg.setdefault(k, []).append(float(v))

        if bi < 4:
            h_buf.append(H_seq[:, :, :nv].mean(dim=2).reshape(-1, H_seq.shape[-1]).float().cpu())
            z_buf.append(Z_seq[:, :, :nv].mean(dim=2).reshape(-1, Z_seq.shape[-1]).float().cpu())
            if bi < 2:
                vis_patch_buf.append(Z_seq[:, 2, :nv].reshape(-1, Z_seq.shape[-1]).float().cpu())

    res = {f"val_{k}": float(np.mean(vs)) for k, vs in agg.items() if vs}
    if "val_grasp_acc" not in res and "val_grasped_acc" not in res and grasp_accs:
        res["val_grasp_acc"] = float(np.mean(grasp_accs))
    res["val_act_mae"] = float(np.mean(act_maes)) if act_maes else -1.0
    res["val_wrist_l2"] = float(np.mean(wrist_l2s)) if wrist_l2s else -1.0
    res["val_finger_l2"] = float(np.mean(finger_l2s)) if finger_l2s else -1.0
    if h_buf:
        res["val_erank_H"] = float(effective_rank(torch.cat(h_buf, dim=0)))
        res["val_erank_Z"] = float(effective_rank(torch.cat(z_buf, dim=0)))
    if vis_patch_buf:
        res["val_erank_vis"] = float(effective_rank(torch.cat(vis_patch_buf, dim=0)))

    fp = np.concatenate(fail_preds) if fail_preds else np.array([])
    ft = np.concatenate(fail_trues) if fail_trues else np.array([])
    res["val_imag_fail_auc"] = compute_roc_auc(ft, fp) if len(ft) > 0 else -1.0

    if was_training:
        model.train()
    return res


def save_checkpoint(
    path: Path,
    model: AdroitDINOJEPA,
    ema_model: AdroitDINOJEPA,
    optimizer: torch.optim.Optimizer,
    step: int,
    stats: Dict[str, Any],
    model_cfg: ModelConfig,
    goal_latent: torch.Tensor,
    history: Dict[str, Any],
    best_val_fm: float,
    val_metrics: Dict[str, float],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": int(step),
            "model_state": model.state_dict(),
            "ema_state": ema_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_cfg": asdict(model_cfg),
            "action_stats": stats["action_stats"],
            "proprio_stats": stats["proprio_stats"],
            "spatial_stats": stats["spatial_stats"],
            "goal_latent": goal_latent.detach().float().cpu(),
            "history": history,
            "best_val_fm": float(best_val_fm),
            "val_metrics": val_metrics,
        },
        path,
    )


def _format_mm_summary(d: Dict[str, float], prefix: str = "") -> str:
    parts = []
    for cand, tag in [
        (f"{prefix}ball_world_mm", "ballW"),
        (f"{prefix}spatial_world_mm", "spW"),
        (f"{prefix}ball_rel_mm", "ballRel"),
        (f"{prefix}spatial_rel_mm", "spRel"),
    ]:
        if cand in d and d[cand] >= 0:
            parts.append(f"{tag}={d[cand]:.1f}mm")
    return " ".join(parts) if parts else f"sp={d.get(f'{prefix}spatial', 0.0):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Offline Training for Adroit-DINO-JEPA v5 (30-DoF).")
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=0, help="Override TrainConfig.log_every when > 0")
    parser.add_argument("--val-every", type=int, default=0, help="Override TrainConfig.val_every when > 0")
    parser.add_argument("--save-every", type=int, default=0, help="Override TrainConfig.save_every when > 0")
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tcfg = TrainConfig(
        batch_size=args.batch_size,
        total_steps=args.steps,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    if args.log_every > 0:
        tcfg.log_every = args.log_every
    if args.val_every > 0:
        tcfg.val_every = args.val_every
    if args.save_every > 0:
        tcfg.save_every = args.save_every

    train_ds = AdroitJEPADataset(data_dir, split="train", chunk_len=16)
    val_ds = AdroitJEPADataset(data_dir, split="val", chunk_len=16)
    stats = extract_dataset_stats(train_ds)
    img_size = int(train_ds.meta.get("img_size", 192))
    print(
        f"[stage1] Dataset loaded: train_windows={len(train_ds):,} "
        f"(eps={train_ds.meta.get('num_train_episodes', '?')}), "
        f"val_windows={len(val_ds):,} (eps={train_ds.meta.get('num_val_episodes', '?')}), "
        f"img={img_size}x{img_size}, device={device}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=tcfg.num_workers,
        pin_memory=use_amp,
        drop_last=(len(train_ds) >= tcfg.batch_size),
        persistent_workers=(tcfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.batch_size,
        shuffle=False,
        num_workers=min(2, tcfg.num_workers),
        pin_memory=use_amp,
        drop_last=False,
    )

    mcfg = ModelConfig(img_size=img_size)
    model = AdroitDINOJEPA(mcfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    if hasattr(model, "parameter_breakdown"):
        bd = model.parameter_breakdown()
        print(
            f"[stage1] Adroit-DINO-JEPA params (M): { {k: round(v / 1e6, 2) for k, v in bd.items()} }",
            flush=True,
        )

    optimizer = build_optimizer(
        model,
        lr=tcfg.lr,
        weight_decay=tcfg.weight_decay,
        vis_lr_mult=tcfg.vis_lr_mult,
    )
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2).to(device)

    start_step = 0
    best_val_fm = float("inf")
    best_composite = float("inf")
    history: Dict[str, Any] = {"train": [], "val": [], "config": asdict(tcfg)}
    goal_latent = torch.zeros(mcfg.num_latent_tokens, mcfg.latent_dim, device=device, dtype=torch.float32)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt["ema_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0))
        best_val_fm = float(ckpt.get("best_val_fm", float("inf")))
        if "history" in ckpt and isinstance(ckpt["history"], dict):
            history["train"] = list(ckpt["history"].get("train", []))
            history["val"] = list(ckpt["history"].get("val", []))
        if "goal_latent" in ckpt:
            goal_latent = ckpt["goal_latent"].to(device=device, dtype=torch.float32)
            set_model_goal_latent(ema_model, goal_latent)
        print(f"[stage1] Resumed from {args.resume} at step {start_step} (best_val_fm={best_val_fm:.4f})", flush=True)

    log_jsonl = out_dir / "train_stage1_log.jsonl"
    history_json = out_dir / "train_history.json"
    sharpen_start = int(round(tcfg.total_steps * (tcfg.sharpen_start_step / 3500.0)))
    dr_ramp_steps = max(1, min(1000, int(0.35 * tcfg.total_steps)))
    warmup_steps = min(tcfg.warmup_steps, max(1, tcfg.total_steps // 10))

    print(
        f"[stage1] Schedule: steps={tcfg.total_steps}, warmup={warmup_steps}, "
        f"dr_ramp=0.25->1.0 over {dr_ramp_steps} steps, sharpen_start={sharpen_start}, "
        f"vis_lr_mult={tcfg.vis_lr_mult}, ema_decay={tcfg.ema_decay}",
        flush=True,
    )

    t_start = time.time()
    data_iter = iter(train_loader)
    running: Dict[str, List[float]] = {}
    val_m: Dict[str, float] = {}

    model.train()
    for step in range(start_step, tcfg.total_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        lr_now = cosine_lr(step, tcfg.total_steps, warmup_steps, tcfg.lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        top = batch["top_imgs"].float() / 255.0
        wrist = batch["wrist_imgs"].float() / 255.0

        # Curriculum GPU visual DR ramp: 0.25 -> 1.0
        aug_s = min(1.0, 0.25 + 0.75 * (step / float(dr_ramp_steps)))
        batch["top_imgs"], batch["wrist_imgs"] = augmentor(top, wrist, strength=aug_s)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = _call_total_loss(
                model=model,
                batch=batch,
                sigreg_fn=sigreg_fn,
                sadl_fn=sadl_fn,
                step=step,
                sharpen_rollout=(step >= sharpen_start),
                weights=tcfg.loss_weights,
                target_model=ema_model,
                spatial_stats=stats["spatial_stats"],
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
        optimizer.step()

        # Smoothly ramp EMA decay during early warmup
        ema_d = min(tcfg.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_d)

        metrics["grad_norm"] = grad_norm
        for k, v in metrics.items():
            if k.endswith("_mm") and v < 0:
                continue
            running.setdefault(k, []).append(float(v))

        is_log = ((step + 1) % tcfg.log_every == 0) or (step == start_step) or ((step + 1) == tcfg.total_steps)
        if is_log:
            avg = {k: float(np.mean(vs)) for k, vs in running.items() if vs}
            running.clear()

            # Continuous eRankH, eRankZ, eRankVis monitoring
            if "erank_H" not in avg or "erank_Z" not in avg or "erank_vis" not in avg:
                er = compute_batch_eranks(ema_model, batch["top_imgs"], batch["wrist_imgs"], batch["proprio"], device)
                avg.setdefault("erank_H", er["erank_H"])
                avg.setdefault("erank_Z", er["erank_Z"])
                avg.setdefault("erank_vis", er["erank_vis"])

            elapsed = time.time() - t_start
            sps = (step + 1 - start_step) / max(elapsed, 1e-3)
            eta_min = (tcfg.total_steps - step - 1) / max(sps, 1e-3) / 60.0
            grasp_pct = avg.get("grasp_acc", avg.get("grasped_acc", 0.0)) * 100.0
            mm_str = _format_mm_summary(avg)

            print(
                f"step {step + 1:5d}/{tcfg.total_steps} | lr={lr_now:.2e} dr={aug_s:.2f} | "
                f"tot={avg.get('total', 0.0):.3f} jF={avg.get('jepa_fine', 0.0):.3f} "
                f"jM={avg.get('jepa_macro', 0.0):.3f} fm={avg.get('fm', 0.0):.3f} "
                f"{mm_str} grasp={grasp_pct:4.1f}% cosM={avg.get('cos_macro', 0.0):.3f} | "
                f"eRank(H={avg['erank_H']:.1f}, Z={avg['erank_Z']:.1f}, Vis={avg['erank_vis']:.1f}) | "
                f"{sps:.2f} it/s ETA {eta_min:.1f}m",
                flush=True,
            )
            row = {"step": step + 1, "lr": lr_now, "aug_strength": aug_s, **avg}
            history["train"].append(row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        is_val = ((step + 1) % tcfg.val_every == 0) or ((step + 1) == tcfg.total_steps)
        if is_val:
            goal_latent = compute_goal_latent_template(ema_model, train_ds, device, max_frames=256)
            val_m = evaluate_validation(
                ema_model,
                val_loader,
                sigreg_fn,
                sadl_fn,
                device,
                spatial_stats=stats["spatial_stats"],
            )
            val_grasp = val_m.get("val_grasp_acc", val_m.get("val_grasped_acc", 0.0)) * 100.0
            val_mm = _format_mm_summary(val_m, prefix="val_")
            print(
                f"  [VAL @{step + 1}] fm={val_m.get('val_fm', -1):.4f} "
                f"actMAE={val_m.get('val_act_mae', -1):.4f} "
                f"(wL2={val_m.get('val_wrist_l2', -1):.3f}, fL2={val_m.get('val_finger_l2', -1):.3f}) | "
                f"{val_mm} jM={val_m.get('val_jepa_macro', -1):.4f} cosM={val_m.get('val_cos_macro', 0):.3f} "
                f"grasp={val_grasp:4.1f}% failAUC={val_m.get('val_imag_fail_auc', -1):.3f} | "
                f"eRank(H={val_m.get('val_erank_H', 0):.1f}, Z={val_m.get('val_erank_Z', 0):.1f}, "
                f"Vis={val_m.get('val_erank_vis', 0):.1f})",
                flush=True,
            )
            val_row = {"step": step + 1, "type": "val", **val_m}
            history["val"].append(val_row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(val_row) + "\n")

            cur_val_fm = float(val_m.get("val_fm", float("inf")))
            if cur_val_fm < best_val_fm:
                best_val_fm = cur_val_fm

            comp = (
                cur_val_fm
                + 0.35 * float(val_m.get("val_jepa_macro", 0.0))
                + 0.25 * float(val_m.get("val_aux", 0.0))
            )
            if comp < best_composite:
                best_composite = comp
                save_checkpoint(
                    out_dir / "stage1_best.pt",
                    model,
                    ema_model,
                    optimizer,
                    step + 1,
                    stats,
                    mcfg,
                    goal_latent,
                    history,
                    best_val_fm,
                    val_m,
                )

            if ((step + 1) % tcfg.save_every == 0) or ((step + 1) == tcfg.total_steps):
                save_checkpoint(
                    out_dir / f"stage1_step{step + 1}.pt",
                    model,
                    ema_model,
                    optimizer,
                    step + 1,
                    stats,
                    mcfg,
                    goal_latent,
                    history,
                    best_val_fm,
                    val_m,
                )

            history["best_val_fm"] = best_val_fm
            history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Ensure final goal_latent & final checkpoint
    goal_latent = compute_goal_latent_template(ema_model, train_ds, device, max_frames=256)
    history["best_val_fm"] = best_val_fm
    history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_checkpoint(
        out_dir / "stage1_final.pt",
        model,
        ema_model,
        optimizer,
        tcfg.total_steps,
        stats,
        mcfg,
        goal_latent,
        history,
        best_val_fm,
        val_m,
    )

    # Export Stage-1 training curves automatically
    plot_stage1(history_json, EVAL_DIR / "stage1_training_curves.png")
    print(
        f"[stage1] Complete in {(time.time() - t_start) / 60.0:.2f} min! "
        f"best_val_fm={best_val_fm:.4f} | Checkpoints: {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
