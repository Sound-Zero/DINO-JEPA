"""Stage 1 Offline Training Script for AdroitPen-DINO-JEPA (24-DoF Shadow Hand In-Hand Pen Spinning).

Features:
- End-to-end `bf16` mixed-precision training with strictly `fp32` SIGReg, SADL & VICReg anti-collapse guards
- Differential AdamW optimizer (`lr=3e-4` main / `dino_lr=3e-5` DINOv2 blocks 8..11 + norm), cosine schedule + warmup, grad clip 1.0
- Strict stop-grad EMA target encoder & EMA policy weights (`ema_decay=0.997` with warmup ramp)
- Curriculum GPU online visual DR ramp (`0.25 -> 1.0`) followed by exact ImageNet normalization matching `PenJEPAMPC`
- Full multi-horizon `[t-2, t-1, t, t+1, t+2, t+4, t+8]` JEPA world-model + pen 3D/orientation/in-hand/dual-critic alignment
- Late-stage imagined rollout critic sharpening (`step >= sharpen_start`)
- Logs rich Pen-specific train & val metrics (`loss`, `fm`, `jepa`, `cosM`, `eRankVis`, `penPos_mm`,
  `penOrien_deg`, `tgtOrien_deg`, `inHand_acc`, `visV_mae`, `visFail_acc`) to `outputs/checkpoints/stage1_history.json`
- Saves `stage1_best.pt` (selected strictly by composite held-out validation physical + representation quality —
  NEVER by test seeds!), `stage1_latest.pt`, periodic step checkpoints, and auto-updates `outputs/eval/stage1_training_curves.png`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, DATASET_DIR, EVAL_DIR, ModelConfig, TrainConfig
from data.dataset import AdroitPenDataset, GPUVisualAugmentor
from eval.plot_curves import plot_stage1
from models.jepa_pen import AdroitPenDINOJEPA
from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss, effective_rank

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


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
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(y_score)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum_pos = float(ranks[sorted_true == 1].sum())
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def build_optimizer(
    model: nn.Module,
    lr: float,
    dino_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Differential AdamW: `lr` (3e-4) for main modules, `dino_lr` (3e-5) for DINOv2 blocks 8..11 + norm."""
    vis_lr_mult = float(dino_lr) / max(float(lr), 1e-12)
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
            or "_q" in lname
        )
        key = ("vis_" if is_vis else "main_") + ("no_decay" if no_decay else "decay")
        groups[key].append(p)

    param_groups = [
        {"params": groups["vis_decay"], "lr": dino_lr, "lr_mult": vis_lr_mult, "weight_decay": weight_decay},
        {"params": groups["vis_no_decay"], "lr": dino_lr, "lr_mult": vis_lr_mult, "weight_decay": 0.0},
        {"params": groups["main_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": weight_decay},
        {"params": groups["main_no_decay"], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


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


def extract_dataset_stats(ds: AdroitPenDataset) -> Dict[str, Any]:
    """Build clean serializable action, proprio (24D static + 48D full), and spatial stats dicts."""
    meta = getattr(ds, "meta", {}) or {}
    action_stats = meta.get("action_stats") or {
        "scale": np.asarray(ds.act_scale, dtype=np.float32).tolist(),
        "offset": np.asarray(ds.act_offset, dtype=np.float32).tolist(),
    }
    proprio_stats = meta.get("proprio_stats") or {
        "mean": np.asarray(ds.prop_mean, dtype=np.float32).tolist(),
        "std": np.asarray(ds.prop_std, dtype=np.float32).tolist(),
    }
    raw_spatial = getattr(ds, "spatial_stats", None) or meta.get("spatial_stats", {})
    spatial_stats: Dict[str, Any] = {}
    if isinstance(raw_spatial, dict):
        for k, v in raw_spatial.items():
            spatial_stats[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return {
        "action_stats": action_stats,
        "proprio_stats": proprio_stats,
        "spatial_stats": spatial_stats,
    }


def prepare_batch_for_pen_loss(
    raw_batch: Dict[str, torch.Tensor],
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    context_len: int = 3,
    num_horizons: int = 4,
    augmentor: Optional[GPUVisualAugmentor] = None,
    aug_strength: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Align `AdroitPenDataset` batch with `AdroitPenDINOJEPA` + `models.losses.compute_total_loss`.

    Key invariants enforced here:
    1. Slices temporal frames `0..(context_len + num_horizons)` (`T = 7`: `[t-2, t-1, t, t+1, t+2, t+4, t+8]`)
       matching `MultiHorizonJEPAPredictor`'s `(1, 2, 4, 8)` horizon contract.
    2. Applies optional GPU visual DR in `[0, 1]` space, then applies ImageNet normalization so
       `DINOv2DualViewEncoder` receives the exact same distribution as `PenJEPAMPC` at inference.
    3. Maps exact `[t, t+8]` pen critic/geometry targets (`y_value`, `y_fail`, `y_in_hand`, `y_orien_sim`,
       `y_pen_pos_rel`, `y_pen_orien`, `y_target_orien`, `y_has_pen`).
    """
    b = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items()}
    t_need = context_len + num_horizons

    top_01 = b["top_imgs"][:, :t_need].float() / 255.0
    wrist_01 = b["wrist_imgs"][:, :t_need].float() / 255.0
    if augmentor is not None and aug_strength > 0.0:
        top_01, wrist_01 = augmentor(top_01, wrist_01, strength=aug_strength)

    # Apply exact ImageNet normalization matching DINOv2DualViewEncoder(inputs_imagenet_normalized=True)
    top_norm = (top_01 - mean_t) / std_t
    wrist_norm = (wrist_01 - mean_t) / std_t

    # Strictly static_prop (24D) across the 7 frames (vel_prop NEVER enters model!)
    static_prop = b["static_prop"][:, :t_need]

    # Exact [t, t+8] dual-horizon targets matching Z_t (idx 2) and Z_last = Z_{t+8} (idx 6)
    y_val_t = b["mc_return"].float()
    y_val_h8 = b["future_mc_return"][:, -1].float()
    y_value = torch.stack([y_val_t, y_val_h8], dim=1)

    y_fail_t = b["y_fail"][:, 0].float()
    y_fail_h8 = b["future_fail"][:, -1].float()
    y_fail = torch.stack([y_fail_t, y_fail_h8], dim=1)

    y_ih_t = b["in_hand"].float()
    y_ih_h8 = b["future_in_hand"][:, -1].float()
    y_in_hand = torch.stack([y_ih_t, y_ih_h8], dim=1)

    y_sim_t = b["orien_sim"].float()
    y_sim_h8 = b["future_orien_sim"][:, -1].float()
    y_orien_sim = torch.stack([y_sim_t, y_sim_h8], dim=1)

    return {
        "top_imgs": top_norm,
        "wrist_imgs": wrist_norm,
        "static_prop": static_prop,
        "action_chunk": b["action_chunk"],
        "a_macro": b["action_chunk"],
        "y_value": y_value,
        "y_fail": y_fail,
        "y_in_hand": y_in_hand,
        "y_orien_sim": y_orien_sim,
        "y_pen_pos_rel": b["pen_pos_rel_norm"],
        "y_pen_orien": b["pen_orien"],
        "y_target_orien": b["target_orien"],
        # Supervise pen pos/orien on all frames where pen is genuinely visible in-hand (incl. wrong-angle decoys!)
        "y_has_pen": y_ih_t,
        "is_expert": b["is_expert"],
        "is_fail": b["is_fail"],
        "is_decoy": b["is_decoy"],
        "phase_weight": b["phase_weight"],
    }


@torch.no_grad()
def compute_goal_latent_template(
    model: AdroitPenDINOJEPA,
    dataset: AdroitPenDataset,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    max_frames: int = 256,
) -> torch.Tensor:
    """Compute pure-visual goal latent template `(102, D)` over genuinely aligned expert pen frames."""
    was_training = model.training
    model.eval()
    idxs = dataset.collect_terminal_goal_indices(max_frames=max_frames)
    if len(idxs) == 0:
        goal = torch.zeros(model.num_vis_tokens, model.cfg.latent_dim, device=device, dtype=torch.float32)
        if was_training:
            model.train()
        return goal

    dataset._ensure_open()
    assert dataset.top_rgb is not None and dataset.wrist_rgb is not None
    latents: List[torch.Tensor] = []
    bs = 32
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    m4 = mean_t.squeeze(1)  # (1, 3, 1, 1)
    s4 = std_t.squeeze(1)

    for i in range(0, len(idxs), bs):
        sl = idxs[i : i + bs]
        top_t = torch.stack([dataset.top_rgb.decode_chw(k) for k in sl], dim=0).to(device, dtype=torch.float32) / 255.0
        wr_t = torch.stack([dataset.wrist_rgb.decode_chw(k) for k in sl], dim=0).to(device, dtype=torch.float32) / 255.0
        top_t = (top_t - m4) / s4
        wr_t = (wr_t - m4) / s4
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, Z_vis = model.encode_visual(top_t, wr_t, apply_imagenet_norm=False)
        latents.append(Z_vis.float())

    goal = torch.cat(latents, dim=0).mean(dim=0)  # (102, 256)
    model.set_goal_latent(goal)
    if was_training:
        model.train()
    return goal


@torch.no_grad()
def compute_batch_diagnostics(
    model: AdroitPenDINOJEPA,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    """Measure eRank(H, Z, Vis) + pure-visual critic MAE (`visV_mae`) and accuracy (`visFail_acc`)."""
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    nv = int(model.num_vis_tokens)
    ctx_anchor = int(model.cfg.context_len) - 1

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        H_seq, Z_seq = model.encode_sequence(
            batch["top_imgs"], batch["wrist_imgs"], batch["static_prop"], apply_imagenet_norm=False
        )
        out_t = model.eval_visual_heads(Z_seq[:, ctx_anchor, :nv])

    erank_h = effective_rank(H_seq[:, :, :nv].mean(dim=2).reshape(-1, H_seq.shape[-1]).float())
    erank_z = effective_rank(Z_seq[:, :, :nv].mean(dim=2).reshape(-1, Z_seq.shape[-1]).float())
    erank_vis = effective_rank(Z_seq[:, ctx_anchor, :nv].reshape(-1, Z_seq.shape[-1]).float())

    yv = batch["y_value"][:, 0:1].float()
    yf = batch["y_fail"][:, 0:1].float()
    vis_v_mae = float((out_t["V_vis"].float() - yv).abs().mean().item())
    vis_fail_acc = float(((out_t["Fail_vis"].float() > 0.5).float() == (yf > 0.5).float()).float().mean().item())

    if was_training:
        model.train()
    return {
        "eRankH": float(erank_h),
        "eRankZ": float(erank_z),
        "eRankVis": float(erank_vis),
        "visV_mae": vis_v_mae,
        "visFail_acc": vis_fail_acc,
    }


def _enrich_metric_aliases(m: Dict[str, float], loss_weights: Dict[str, float]) -> Dict[str, float]:
    """Attach canonical Pen-specific metric keys expected by logging & `plot_curves.py`."""
    out = dict(m)
    w_jf = float(loss_weights.get("jepa_fine", 1.0))
    w_jm = float(loss_weights.get("jepa_multi", 0.6))
    w_ma = float(loss_weights.get("macro", 0.5))
    jepa_comb = (
        w_jf * out.get("jepa_fine", 0.0)
        + w_jm * out.get("jepa_multi", 0.0)
        + w_ma * out.get("jepa_macro", 0.0)
    )
    out["loss"] = out.get("total", 0.0)
    out["jepa"] = float(jepa_comb)
    out["cosM"] = out.get("cos_macro", 0.0)
    if "pen_pos_mm" in out:
        out["penPos_mm"] = out["pen_pos_mm"]
    if "pen_orien_deg" in out:
        out["penOrien_deg"] = out["pen_orien_deg"]
    if "target_orien_deg" in out:
        out["tgtOrien_deg"] = out["target_orien_deg"]
    if "in_hand_acc" in out:
        out["inHand_acc"] = out["in_hand_acc"]
    return out


@torch.no_grad()
def evaluate_validation(
    model: AdroitPenDINOJEPA,
    val_loader: DataLoader,
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    loss_weights: Dict[str, float],
    max_batches: int = 25,
) -> Dict[str, float]:
    """Run held-out validation diagnostics (strictly on val episodes, NEVER test seeds!)."""
    was_training = model.training
    model.eval()

    agg: Dict[str, List[float]] = {}
    h_buf: List[torch.Tensor] = []
    z_buf: List[torch.Tensor] = []
    vis_patch_buf: List[torch.Tensor] = []
    vis_v_maes: List[float] = []
    vis_fail_accs: List[float] = []
    imag_fail_preds: List[np.ndarray] = []
    imag_fail_trues: List[np.ndarray] = []
    act_maes: List[float] = []

    val_ds: AdroitPenDataset = val_loader.dataset  # type: ignore[assignment]
    act_scale = torch.tensor(val_ds.act_scale, device=device, dtype=torch.float32)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    nv = int(model.num_vis_tokens)
    ctx_len = int(model.cfg.context_len)
    horizons = tuple(model.cfg.jepa_horizons)
    n_h = len(horizons)

    for bi, raw_batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        batch = prepare_batch_for_pen_loss(
            raw_batch,
            device=device,
            mean_t=mean_t,
            std_t=std_t,
            context_len=ctx_len,
            num_horizons=n_h,
            augmentor=None,
            aug_strength=0.0,
        )

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, metrics = compute_total_loss(
                model=model,
                batch=batch,
                sigreg_fn=sigreg_fn,
                sadl_fn=sadl_fn,
                step=10000,
                sharpen_rollout=True,
                weights=loss_weights,
                target_model=None,
            )
            H_seq, Z_seq = model.encode_sequence(
                batch["top_imgs"], batch["wrist_imgs"], batch["static_prop"], apply_imagenet_norm=False
            )
            Z_ctx = Z_seq[:, :ctx_len]
            out_t = model.eval_visual_heads(Z_ctx[:, -1, :nv])
            Z_hat_h8 = model.predict_horizon(Z_ctx, batch["action_chunk"], horizon=int(horizons[-1]))
            out_imag = model.eval_visual_heads(Z_hat_h8)

            yv = batch["y_value"][:, 0:1].float()
            yf = batch["y_fail"][:, 0:1].float()
            vis_v_maes.append(float((out_t["V_vis"].float() - yv).abs().mean().item()))
            vis_fail_accs.append(
                float(((out_t["Fail_vis"].float() > 0.5).float() == (yf > 0.5).float()).float().mean().item())
            )
            imag_fail_preds.append(out_imag["Fail_vis"].float().reshape(-1).cpu().numpy())
            imag_fail_trues.append(batch["y_fail"][:, 1].float().reshape(-1).cpu().numpy())

            exp_mask = batch["is_expert"] > 0.5
            if bi < 8 and exp_mask.any():
                eps0 = torch.zeros_like(batch["action_chunk"][exp_mask])
                A_pred = model.policy_dit.sample_ode(
                    Z_ctx[exp_mask],
                    eps0,
                    in_hand_prob=out_t["pred_in_hand_prob"][exp_mask],
                    orien_sim=out_t["pred_orien_sim"][exp_mask],
                    steps=6,
                    method="midpoint",
                )
                diff_phys = (A_pred.float() - batch["action_chunk"][exp_mask].float()) * act_scale[None, None, :]
                act_maes.append(float(diff_phys.abs().mean().item()))

        enriched = _enrich_metric_aliases(metrics, loss_weights)
        for k, v in enriched.items():
            if (k.endswith("_mm") or k.endswith("_deg") or k.endswith("_acc")) and v < 0:
                continue
            agg.setdefault(k, []).append(float(v))

        if bi < 4:
            h_buf.append(H_seq[:, :, :nv].mean(dim=2).reshape(-1, H_seq.shape[-1]).float().cpu())
            z_buf.append(Z_seq[:, :, :nv].mean(dim=2).reshape(-1, Z_seq.shape[-1]).float().cpu())
            if bi < 2:
                vis_patch_buf.append(Z_ctx[:, -1, :nv].reshape(-1, Z_seq.shape[-1]).float().cpu())

    res = {f"val_{k}": float(np.mean(vs)) for k, vs in agg.items() if vs}
    res["val_visV_mae"] = float(np.mean(vis_v_maes)) if vis_v_maes else -1.0
    res["val_visFail_acc"] = float(np.mean(vis_fail_accs)) if vis_fail_accs else -1.0
    res["val_act_mae"] = float(np.mean(act_maes)) if act_maes else -1.0

    if h_buf:
        res["val_eRankH"] = float(effective_rank(torch.cat(h_buf, dim=0)))
        res["val_eRankZ"] = float(effective_rank(torch.cat(z_buf, dim=0)))
    if vis_patch_buf:
        res["val_eRankVis"] = float(effective_rank(torch.cat(vis_patch_buf, dim=0)))

    fp = np.concatenate(imag_fail_preds) if imag_fail_preds else np.array([])
    ft = np.concatenate(imag_fail_trues) if imag_fail_trues else np.array([])
    res["val_imag_fail_auc"] = compute_roc_auc(ft, fp) if len(ft) > 0 else -1.0

    if was_training:
        model.train()
    return res


def compute_val_composite_score(val_m: Dict[str, float]) -> float:
    """Composite validation selection metric combining policy, world-model, physical pen grounding & eRank.

    Strictly computed on held-out validation episodes (NEVER test seeds!). Lower is better.
    """
    val_fm = float(val_m.get("val_fm", 10.0))
    val_jm = float(val_m.get("val_jepa_macro", 0.0))
    val_aux = float(val_m.get("val_aux", 0.0))
    val_v_mae = max(0.0, float(val_m.get("val_visV_mae", 0.0)))
    erank_vis = float(val_m.get("val_eRankVis", 40.0))
    erank_pen = max(0.0, (40.0 - erank_vis) / 40.0)
    return float(val_fm + 0.30 * val_jm + 0.25 * val_aux + 0.25 * val_v_mae + 0.50 * erank_pen)


def save_checkpoint(
    path: Path,
    model: AdroitPenDINOJEPA,
    ema_model: AdroitPenDINOJEPA,
    optimizer: torch.optim.Optimizer,
    step: int,
    stats: Dict[str, Any],
    model_cfg: ModelConfig,
    goal_latent: torch.Tensor,
    best_composite: float,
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
            "best_composite": float(best_composite),
            "best_val_fm": float(best_val_fm),
            "val_metrics": val_metrics,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Offline Training for AdroitPen-DINO-JEPA (24-DoF Pen Spinning).")
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--max-steps", "--steps", dest="max_steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--eval-every", "--val-every", dest="eval_every", type=int, default=TrainConfig.eval_every)
    parser.add_argument("--log-every", type=int, default=TrainConfig.log_every)
    parser.add_argument("--save-every", type=int, default=TrainConfig.save_every)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--dino-lr", type=float, default=TrainConfig.dino_lr)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--no-ram-cache", action="store_true", help="Disable in-RAM JPEG caching (use mmap)")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tcfg = TrainConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        dino_lr=args.dino_lr,
        vis_lr_mult=float(args.dino_lr) / max(float(args.lr), 1e-12),
        num_workers=args.num_workers,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
    )

    mcfg = ModelConfig()
    cache_in_ram = not args.no_ram_cache
    train_ds = AdroitPenDataset(
        data_dir,
        split="train",
        chunk_len=mcfg.chunk_len,
        jepa_horizons=mcfg.jepa_horizons,
        context_len=mcfg.context_len,
        cache_in_ram=cache_in_ram,
        augment=False,
    )
    val_ds = AdroitPenDataset(
        data_dir,
        split="val",
        chunk_len=mcfg.chunk_len,
        jepa_horizons=mcfg.jepa_horizons,
        context_len=mcfg.context_len,
        cache_in_ram=cache_in_ram,
        augment=False,
    )
    stats = extract_dataset_stats(train_ds)
    mcfg.img_size = int(train_ds.meta.get("img_size", 192))

    print(
        f"[stage1-pen] Dataset loaded: train_windows={len(train_ds):,} "
        f"(eps={train_ds.meta.get('num_train_episodes', '?')}), "
        f"val_windows={len(val_ds):,} (eps={train_ds.meta.get('num_val_episodes', '?')}), "
        f"img={mcfg.img_size}x{mcfg.img_size}, ram_cache={cache_in_ram}, device={device}",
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

    model = AdroitPenDINOJEPA(mcfg, pretrained_dino=True).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    bd = model.parameter_breakdown()
    print(
        f"[stage1-pen] AdroitPenDINOJEPA params (M): { {k: round(v / 1e6, 2) for k, v in bd.items()} }",
        flush=True,
    )

    optimizer = build_optimizer(model, lr=tcfg.lr, dino_lr=tcfg.dino_lr, weight_decay=tcfg.weight_decay)
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=2, max_shift_wrist=2).to(device)

    start_step = 0
    best_val_fm = float("inf")
    best_composite = float("inf")
    history: Dict[str, Any] = {"train": [], "val": [], "config": asdict(tcfg)}
    goal_latent = torch.zeros(model.num_vis_tokens, mcfg.latent_dim, device=device, dtype=torch.float32)

    history_json = out_dir / "stage1_history.json"
    log_jsonl = out_dir / "stage1_log.jsonl"

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt["ema_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0))
        best_val_fm = float(ckpt.get("best_val_fm", float("inf")))
        best_composite = float(ckpt.get("best_composite", float("inf")))
        if "goal_latent" in ckpt and ckpt["goal_latent"] is not None:
            goal_latent = ckpt["goal_latent"].to(device=device, dtype=torch.float32)
            ema_model.set_goal_latent(goal_latent)
            model.set_goal_latent(goal_latent)
        if history_json.exists():
            try:
                old_h = json.loads(history_json.read_text(encoding="utf-8"))
                history["train"] = list(old_h.get("train", []))
                history["val"] = list(old_h.get("val", []))
            except Exception:
                pass
        print(
            f"[stage1-pen] Resumed from {args.resume} at step {start_step} "
            f"(best_comp={best_composite:.4f}, best_val_fm={best_val_fm:.4f})",
            flush=True,
        )

    sharpen_start = int(round(tcfg.max_steps * (tcfg.sharpen_start_step / 4000.0)))
    dr_ramp_steps = max(1, min(1200, int(0.35 * tcfg.max_steps)))
    warmup_steps = min(tcfg.warmup_steps, max(1, tcfg.max_steps // 10))
    ctx_len = int(mcfg.context_len)
    n_h = len(mcfg.jepa_horizons)

    print(
        f"[stage1-pen] Schedule: max_steps={tcfg.max_steps}, bs={tcfg.batch_size}, "
        f"lr={tcfg.lr:.1e} (dino={tcfg.dino_lr:.1e}), warmup={warmup_steps}, "
        f"dr_ramp=0.25->1.0/{dr_ramp_steps}, sharpen_start={sharpen_start}, ema={tcfg.ema_decay}",
        flush=True,
    )

    t_start = time.time()
    data_iter = iter(train_loader)
    running: Dict[str, List[float]] = {}
    val_m: Dict[str, float] = {}

    model.train()
    for step in range(start_step, tcfg.max_steps):
        try:
            raw_batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            raw_batch = next(data_iter)

        lr_now = cosine_lr(step, tcfg.max_steps, warmup_steps, tcfg.lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)

        aug_s = min(1.0, 0.25 + 0.75 * (step / float(dr_ramp_steps)))
        batch = prepare_batch_for_pen_loss(
            raw_batch,
            device=device,
            mean_t=mean_t,
            std_t=std_t,
            context_len=ctx_len,
            num_horizons=n_h,
            augmentor=augmentor,
            aug_strength=aug_s,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = compute_total_loss(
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

        enriched = _enrich_metric_aliases(metrics, tcfg.loss_weights)
        enriched["grad_norm"] = grad_norm
        for k, v in enriched.items():
            if (k.endswith("_mm") or k.endswith("_deg") or k.endswith("_acc")) and v < 0:
                continue
            running.setdefault(k, []).append(float(v))

        is_log = ((step + 1) % tcfg.log_every == 0) or (step == start_step) or ((step + 1) == tcfg.max_steps)
        if is_log:
            avg = {k: float(np.mean(vs)) for k, vs in running.items() if vs}
            running.clear()

            diag = compute_batch_diagnostics(ema_model, batch, device)
            avg.update(diag)

            elapsed = time.time() - t_start
            sps = (step + 1 - start_step) / max(elapsed, 1e-3)
            eta_min = (tcfg.max_steps - step - 1) / max(sps, 1e-3) / 60.0

            print(
                f"step {step + 1:5d}/{tcfg.max_steps} | lr={lr_now:.2e} dr={aug_s:.2f} | "
                f"loss={avg.get('loss', 0.0):.3f} fm={avg.get('fm', 0.0):.3f} jepa={avg.get('jepa', 0.0):.3f} "
                f"cosM={avg.get('cosM', 0.0):.3f} | "
                f"penPos={avg.get('penPos_mm', -1.0):4.1f}mm penO={avg.get('penOrien_deg', -1.0):4.1f}d "
                f"tgtO={avg.get('tgtOrien_deg', -1.0):4.1f}d | "
                f"inH={avg.get('inHand_acc', 0.0)*100:4.1f}% visV={avg.get('visV_mae', 0.0):.3f} "
                f"vFail={avg.get('visFail_acc', 0.0)*100:4.1f}% eRankVis={avg.get('eRankVis', 0.0):5.1f} | "
                f"{sps:.2f} it/s ETA {eta_min:.1f}m",
                flush=True,
            )
            row = {"step": step + 1, "lr": lr_now, "aug_strength": aug_s, **avg}
            history["train"].append(row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        is_val = ((step + 1) % tcfg.eval_every == 0) or ((step + 1) == tcfg.max_steps)
        if is_val:
            goal_latent = compute_goal_latent_template(ema_model, train_ds, device, mean_t, std_t, max_frames=256)
            model.set_goal_latent(goal_latent)

            val_m = evaluate_validation(
                ema_model,
                val_loader,
                sigreg_fn,
                sadl_fn,
                device,
                mean_t=mean_t,
                std_t=std_t,
                loss_weights=tcfg.loss_weights,
            )
            comp = compute_val_composite_score(val_m)
            val_m["val_composite"] = comp

            print(
                f"  [VAL @{step + 1}] comp={comp:.4f} fm={val_m.get('val_fm', -1):.4f} "
                f"actMAE={val_m.get('val_act_mae', -1):.4f} jepa={val_m.get('val_jepa', -1):.4f} "
                f"cosM={val_m.get('val_cosM', 0):.3f} | "
                f"penPos={val_m.get('val_penPos_mm', -1):.1f}mm penO={val_m.get('val_penOrien_deg', -1):.1f}d "
                f"tgtO={val_m.get('val_tgtOrien_deg', -1):.1f}d | "
                f"inH={val_m.get('val_inHand_acc', 0)*100:4.1f}% visV={val_m.get('val_visV_mae', -1):.3f} "
                f"vFail={val_m.get('val_visFail_acc', 0)*100:4.1f}% AUC={val_m.get('val_imag_fail_auc', -1):.3f} | "
                f"eRank(H={val_m.get('val_eRankH', 0):.1f}, Z={val_m.get('val_eRankZ', 0):.1f}, "
                f"Vis={val_m.get('val_eRankVis', 0):.1f})",
                flush=True,
            )
            val_row = {"step": step + 1, "type": "val", **val_m}
            history["val"].append(val_row)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(val_row) + "\n")

            cur_val_fm = float(val_m.get("val_fm", float("inf")))
            if cur_val_fm < best_val_fm:
                best_val_fm = cur_val_fm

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
                    best_composite,
                    best_val_fm,
                    val_m,
                )

            save_checkpoint(
                out_dir / "stage1_latest.pt",
                model,
                ema_model,
                optimizer,
                step + 1,
                stats,
                mcfg,
                goal_latent,
                best_composite,
                best_val_fm,
                val_m,
            )

            if tcfg.save_every > 0 and ((step + 1) % tcfg.save_every == 0):
                save_checkpoint(
                    out_dir / f"stage1_step{step + 1}.pt",
                    model,
                    ema_model,
                    optimizer,
                    step + 1,
                    stats,
                    mcfg,
                    goal_latent,
                    best_composite,
                    best_val_fm,
                    val_m,
                )

            history["best_val_fm"] = best_val_fm
            history["best_composite"] = best_composite
            history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
            plot_stage1(history_json, EVAL_DIR / "stage1_training_curves.png")

    # Ensure final history & curves are written cleanly
    history["best_val_fm"] = best_val_fm
    history["best_composite"] = best_composite
    history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_stage1(history_json, EVAL_DIR / "stage1_training_curves.png")
    print(
        f"[stage1-pen] Complete in {(time.time() - t_start) / 60.0:.2f} min! "
        f"best_composite={best_composite:.4f} best_val_fm={best_val_fm:.4f} | Checkpoints: {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
