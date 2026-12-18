"""Stage 1 Formal Training Script for PiPER-LeWAM (~38.4M Pure-Transformer JEPA World-Action Model).

Highlights:
- End-to-end training in bf16 with fp32 SIGReg & SADL anti-collapse guards
- Curriculum online visual DR ramp (0.3x -> 1.0x)
- Late-stage rollout & critic sharpening phase (trains Critic on imagined JEPA macro rollouts too!)
- Continuous effective-rank (eRank) collapse monitoring on BOTH H (pre-BN) and Z (post-BN)
- EMA shadow weights (`decay=0.997`) + terminal goal-latent template extraction for test-time MPC
- Validation suite: held-out JEPA dynamics cosine similarity, coated-side-UP accuracy, failure AUC, FM MSE
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, DATASET_DIR, TrainConfig
from data.dataset import GPUVisualAugmentor, PiperJEPADataset
from models.jepa_lewam import ModelConfig, PiPERLeWAM
from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss, effective_rank


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, vis_lr_mult: float = 0.25) -> torch.optim.Optimizer:
    groups = {
        "vis_decay": [],
        "vis_no_decay": [],
        "main_decay": [],
        "main_no_decay": [],
    }
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_vis = name.startswith("vis_encoder.")
        no_decay = (
            p.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "bn" in name.lower()
            or "embed" in name.lower()
            or "adaLN" in name
            or "query" in name.lower()
            or "queries" in name.lower()
            or "gamma" in name.lower()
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
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def compute_goal_latent_template(
    model: PiPERLeWAM,
    dataset: PiperJEPADataset,
    device: torch.device,
    max_frames: int = 256,
) -> torch.Tensor:
    """Compute average JEPA latent of terminal settled coated-side-UP states for MPC goal pull."""
    was_training = model.training
    model.eval()
    idxs = dataset.collect_terminal_goal_indices(max_frames=max_frames)
    if len(idxs) == 0:
        return torch.zeros(model.cfg.num_latent_tokens, model.cfg.latent_dim, device=device)

    dataset._ensure_open()
    latents = []
    bs = 32
    for i in range(0, len(idxs), bs):
        sl = idxs[i : i + bs]
        top = np.stack([dataset.top_rgb[k] for k in sl], axis=0).transpose(0, 3, 1, 2)
        wrist = np.stack([dataset.wrist_rgb[k] for k in sl], axis=0).transpose(0, 3, 1, 2)
        prop = np.stack([dataset.proprio[k] for k in sl], axis=0).astype(np.float32)
        prop = np.clip((prop - dataset.prop_mean) / dataset.prop_std, -8.0, 8.0)

        top_t = torch.from_numpy(np.ascontiguousarray(top)).to(device, dtype=torch.float32) / 255.0
        wrist_t = torch.from_numpy(np.ascontiguousarray(wrist)).to(device, dtype=torch.float32) / 255.0
        prop_t = torch.from_numpy(prop).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, Z = model.encode_frame(top_t, wrist_t, prop_t)
        latents.append(Z.float())
    goal = torch.cat(latents, dim=0).mean(dim=0)
    model.goal_latent_up.copy_(goal.to(model.goal_latent_up.dtype))
    model.goal_latent_valid.fill_(True)
    return goal


@torch.no_grad()
def evaluate_validation(
    model: PiPERLeWAM,
    val_loader: DataLoader,
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    device: torch.device,
    max_batches: int = 25,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    agg: Dict[str, list[float]] = {}
    h_buf, z_buf = [], []
    fail_preds, fail_trues = [], []
    joint_maes = []
    act_scale = torch.tensor(val_loader.dataset.act_scale, device=device, dtype=torch.float32)

    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch["top_imgs"] = batch["top_imgs"].float() / 255.0
        batch["wrist_imgs"] = batch["wrist_imgs"].float() / 255.0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, metrics = compute_total_loss(
                model, batch, sigreg_fn, sadl_fn, step=10000, sharpen_rollout=True
            )
            H_seq, Z_seq = model.encode_sequence(
                batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
            )
            Z_hat_macro = model.predict_macro(Z_seq[:, :3], batch["a_macro"])
            out_imag = model.eval_heads(Z_hat_macro)
            f_full = torch.sigmoid(out_imag["fail_logit"])
            f_vis = torch.sigmoid(out_imag["vis_fail_logit"]) if "vis_fail_logit" in out_imag else f_full
            fail_preds.append(torch.maximum(f_full, f_vis).float().cpu().numpy())
            fail_trues.append(batch["y_fail"][:, 1].float().cpu().numpy())

            # Measure real open-loop action chunk[0:4] joint MAE (degrees) on expert val windows!
            exp_mask = batch["is_expert"] > 0.5
            if bi < 8 and exp_mask.any():
                out_t = model.eval_heads(Z_seq[exp_mask, 2])
                cup = torch.sigmoid(out_t["coated_up_logit"])
                eps0 = torch.zeros_like(batch["a_macro"][exp_mask])
                A_pred = model.policy_dit.sample_ode(Z_seq[exp_mask, :3], eps0, coated_up_prob=cup, steps=6, method="midpoint")
                diff_rad = (A_pred[:, :4, :6].float() - batch["a_macro"][exp_mask, :4, :6].float()).abs() * act_scale[:6]
                joint_maes.append(float(torch.rad2deg(diff_rad).mean().item()))

        for k, v in metrics.items():
            if k in ("b4_world_mm", "b4_wrist_mm") and v < 0:
                continue
            agg.setdefault(k, []).append(v)
        if bi < 4:
            # Measure eRank strictly on visual-pooled tokens AND all visual spatial patches!
            nv = model.cfg.num_vis_tokens
            h_buf.append(H_seq[:, :, :nv].mean(dim=2).reshape(-1, H_seq.shape[-1]).float().cpu())
            z_buf.append(Z_seq[:, :, :nv].mean(dim=2).reshape(-1, Z_seq.shape[-1]).float().cpu())
            if bi == 0:
                res_patch_erank = effective_rank(Z_seq[:, 2, :nv].reshape(-1, Z_seq.shape[-1]).float().cpu())

    res = {f"val_{k}": float(np.mean(vs)) for k, vs in agg.items()}
    res["val_joint_mae_deg"] = float(np.mean(joint_maes)) if joint_maes else -1.0
    if h_buf:
        res["val_erank_H"] = effective_rank(torch.cat(h_buf, dim=0))
        res["val_erank_Z"] = effective_rank(torch.cat(z_buf, dim=0))
        res["val_erank_patch"] = float(res_patch_erank)

    # Compute ROC-AUC of imagined-latent failure detector if both classes present
    fp = np.concatenate(fail_preds) if fail_preds else np.array([])
    ft = np.concatenate(fail_trues) if fail_trues else np.array([])
    if len(np.unique(ft > 0.5)) == 2:
        from sklearn.metrics import roc_auc_score

        res["val_imag_fail_auc"] = float(roc_auc_score((ft > 0.5).astype(int), fp))
    else:
        res["val_imag_fail_auc"] = -1.0
    if was_training:
        model.train()
    return res


def save_checkpoint(
    path: Path,
    model: PiPERLeWAM,
    ema_model: PiPERLeWAM,
    optimizer: torch.optim.Optimizer,
    step: int,
    meta: dict,
    model_cfg: ModelConfig,
    val_metrics: Dict[str, float],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state": model.state_dict(),
            "ema_state": ema_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_cfg": model_cfg.__dict__,
            "action_stats": meta["action_stats"],
            "proprio_stats": meta["proprio_stats"],
            "val_metrics": val_metrics,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PiperJEPADataset(data_dir, split="train", chunk_len=16)
    val_ds = PiperJEPADataset(data_dir, split="val", chunk_len=16)
    img_size = int(train_ds.meta["img_size"])
    print(
        f"[train] Loaded dataset: train_windows={len(train_ds):,} ({train_ds.meta['num_train_episodes']} eps), "
        f"val_windows={len(val_ds):,} ({train_ds.meta['num_val_episodes']} eps), img={img_size}x{img_size}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.num_workers),
        pin_memory=True,
        drop_last=False,
    )

    tcfg = TrainConfig(total_steps=args.steps, batch_size=args.batch_size, lr=args.lr)
    mcfg = ModelConfig(img_size=img_size)
    model = PiPERLeWAM(mcfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    bd = model.parameter_breakdown()
    print(f"[train] PiPER-LeWAM params (M): { {k: round(v / 1e6, 2) for k, v in bd.items()} }")

    optimizer = build_optimizer(model, lr=tcfg.lr, weight_decay=tcfg.weight_decay, vis_lr_mult=0.35)
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2).to(device)

    start_step = 0
    best_val_score = float("inf")
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        print(f"[train] Resumed from {args.resume} at step {start_step}")

    log_path = out_dir / "train_stage1_log.jsonl"
    sharpen_start = int(tcfg.total_steps * 0.78)
    t_start = time.time()
    data_iter = iter(train_loader)
    running: Dict[str, list[float]] = {}

    model.train()
    for step in range(start_step, tcfg.total_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        lr_now = cosine_lr(step, tcfg.total_steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        top = batch["top_imgs"].float() / 255.0
        wrist = batch["wrist_imgs"].float() / 255.0

        # Curriculum visual DR ramp: 0.3x -> 1.0x over first 1200 steps
        aug_s = min(1.0, 0.30 + 0.70 * (step / 1200.0))
        batch["top_imgs"], batch["wrist_imgs"] = augmentor(top, wrist, strength=aug_s)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = compute_total_loss(
                model,
                batch,
                sigreg_fn,
                sadl_fn,
                step=step,
                warmup_macro_detach_steps=tcfg.warmup_macro_detach_steps,
                sharpen_rollout=(step >= sharpen_start),
                weights=tcfg.loss_weights,
                target_model=ema_model,
            )

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
        optimizer.step()

        # Ramp EMA decay cleanly during warmup
        ema_d = min(tcfg.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_d)

        metrics["grad_norm"] = grad_norm
        for k, v in metrics.items():
            if k in ("b4_world_mm", "b4_wrist_mm") and v < 0:
                continue
            running.setdefault(k, []).append(v)

        if (step + 1) % tcfg.log_every == 0 or step == start_step:
            avg = {k: float(np.mean(vs)) for k, vs in running.items()}
            running.clear()
            elapsed = time.time() - t_start
            sps = (step + 1 - start_step) / max(elapsed, 1e-3)
            eta_min = (tcfg.total_steps - step - 1) / max(sps, 1e-3) / 60.0
            print(
                f"step {step+1:5d}/{tcfg.total_steps} | lr={lr_now:.2e} | "
                f"tot={avg['total']:.3f} jepa_f={avg['jepa_fine']:.3f} jepa_m={avg['jepa_macro']:.3f} "
                f"fm={avg['fm']:.3f} b4W={avg.get('b4_world_mm',-1):.1f}mm b4Wr={avg.get('b4_wrist_mm',-1):.1f}mm "
                f"ori={avg['ori_acc']*100:.1f}% cosM={avg['cos_macro']:.3f} | "
                f"{sps:.2f} it/s | ETA {eta_min:.1f}m",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step + 1, "lr": lr_now, **avg}) + "\n")

        if (step + 1) % tcfg.val_every == 0 or (step + 1) == tcfg.total_steps:
            compute_goal_latent_template(ema_model, train_ds, device)
            val_m = evaluate_validation(ema_model, val_loader, sigreg_fn, sadl_fn, device)
            print(
                f"  [VAL @{step+1}] fm={val_m['val_fm']:.4f} jMAE={val_m['val_joint_mae_deg']:.2f}deg "
                f"b4W={val_m.get('val_b4_world_mm',-1):.1f}mm b4Wr={val_m.get('val_b4_wrist_mm',-1):.1f}mm "
                f"jepa_m={val_m['val_jepa_macro']:.4f} cosM={val_m['val_cos_macro']:.3f} "
                f"ori={val_m['val_ori_acc']*100:.1f}% failAUC={val_m['val_imag_fail_auc']:.3f} "
                f"eRankVis(H={val_m.get('val_erank_H', 0):.1f}, Z={val_m.get('val_erank_Z', 0):.1f}, patch={val_m.get('val_erank_patch', 0):.1f})",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step + 1, "type": "val", **val_m}) + "\n")

            # Composite validation score (lower is better): policy accuracy + world-model prediction
            score = val_m["val_fm"] + 0.4 * val_m["val_jepa_macro"] + 0.3 * val_m["val_aux"]
            if score < best_val_score:
                best_val_score = score
                save_checkpoint(
                    out_dir / "stage1_best.pt", model, ema_model, optimizer, step + 1, train_ds.meta, mcfg, val_m
                )
            if (step + 1) % tcfg.save_every == 0 or (step + 1) == tcfg.total_steps:
                save_checkpoint(
                    out_dir / f"stage1_step{step+1}.pt",
                    model,
                    ema_model,
                    optimizer,
                    step + 1,
                    train_ds.meta,
                    mcfg,
                    val_m,
                )

    save_checkpoint(
        out_dir / "stage1_final.pt", model, ema_model, optimizer, tcfg.total_steps, train_ds.meta, mcfg, val_m
    )
    print(f"[train] Stage 1 formal training complete in {(time.time()-t_start)/60.0:.2f} min! Saved to {out_dir}")


if __name__ == "__main__":
    main()
