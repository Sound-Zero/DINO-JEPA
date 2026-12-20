"""Loss functions & representation health diagnostics for Adroit-DINO-JEPA v5 (30-DoF Shadow Hand).

Features:
- Strict EMA stop-grad target (`target_model`) + `0.15 * Z + 0.85 * Z.detach()` predictor input anchor.
- Strictly fp32 Epps-Pulley SIGReg + SADL + VICReg variance/covariance floor preserving full visual rank.
- Pure-visual + full dual-branch Critic & Ball-In-Hand (`grasped_logit`) supervision (zero proprio shortcut).
- Visual-only 3D spatial grounding (`spatial_world` global ball/target + `spatial_rel` palm-relative
  ball/target) with real millimeter error diagnostics (`ball_world_mm`, `ball_rel_mm`).
- Conditional Flow-Matching Action-Chunking loss weighting first 4 steps 1.75x and 6D wrist 1.3x vs
  24D fingers 1.0x.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def effective_rank(X: torch.Tensor) -> float:
    """Compute exponential spectral entropy (effective rank) of latent matrix X in fp32."""
    X32 = X.detach().reshape(-1, X.shape[-1]).float()
    X32 = X32 - X32.mean(dim=0, keepdim=True)
    try:
        s = torch.linalg.svdvals(X32)
        p = s.square()
        total = p.sum()
        if total <= 1e-12:
            return 0.0
        p = (p / total).clamp(min=1e-12)
        ent = -(p * p.log()).sum()
        return float(ent.exp().item())
    except RuntimeError:
        return 0.0


class EppsPulleySIGReg(nn.Module):
    """Epps-Pulley sliced isotropic Gaussian regularizer (strictly fp32)."""

    def __init__(self, num_proj: int = 1024, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, t_max, n_points, dtype=torch.float32)
        dt = t_max / (n_points - 1)
        w = torch.full((n_points,), 2.0 * dt, dtype=torch.float32)
        w[0] = dt
        w[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", w * phi)
        self.register_buffer("d0_unit", ((1.0 - phi).square() @ (w * phi)))

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Z32 = Z.reshape(-1, Z.shape[-1]).float()
        N, D = Z32.shape
        A = torch.randn(D, self.num_proj, device=Z32.device, dtype=torch.float32)
        A = F.normalize(A, p=2, dim=0)
        proj = Z32 @ A
        xt = proj.unsqueeze(-1) * self.t.to(Z32.device)
        re_cf = xt.cos().mean(dim=0)
        im_cf = xt.sin().mean(dim=0)
        err = (re_cf - self.phi.to(Z32.device)).square() + im_cf.square()
        stat = (err @ self.weights.to(Z32.device)).mean() * N
        d0 = self.d0_unit.to(Z32.device) * N
        return stat, d0


class SADLLoss(nn.Module):
    """Self-Aligned Dimensionality Loss matching pre-projector H and post-projector Z spectra (fp32)."""

    def __init__(self, eps_cov: float = 0.5, gamma: float = 1e-2, tau0: float = 1e-2, eps: float = 1e-4):
        super().__init__()
        self.eps_cov = eps_cov
        self.gamma = gamma
        self.tau0 = tau0
        self.eps = eps

    def _f_exc(self, S: torch.Tensor) -> torch.Tensor:
        d = S.shape[0]
        tr_mean = S.diagonal().sum().clamp(min=0.0) / d
        S_norm = S / tr_mean.clamp(min=self.tau0)
        eye = torch.eye(d, device=S.device, dtype=S.dtype)
        mat = 0.5 * (eye + (1.0 / (self.eps_cov ** 2)) * S_norm)
        mat = mat + mat.T + 1e-5 * eye
        L = torch.linalg.cholesky(mat)
        rate = L.diagonal().log().sum()
        r_max = 0.5 * d * math.log(1.0 + 1.0 / (self.eps_cov ** 2))
        energy_gate = tr_mean / (tr_mean + self.tau0)
        return (rate / r_max).clamp(0.0, 1.0) * energy_gate

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        H: torch.Tensor,
        Z: torch.Tensor,
        sigreg_val: torch.Tensor,
        d0: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        H32 = H.reshape(-1, H.shape[-1]).float()
        Z32 = Z.detach().reshape(-1, Z.shape[-1]).float()
        N, dH = H32.shape
        dZ = Z32.shape[1]
        Hc = H32 - H32.mean(dim=0, keepdim=True)
        Zc = Z32 - Z32.mean(dim=0, keepdim=True)
        denom = max(N - 1, 1)
        S_HH = (Hc.T @ Hc) / denom
        S_ZZ = (Zc.T @ Zc) / denom
        S_HZ = (Hc.T @ Zc) / denom

        k_exc = self._f_exc(S_HH)
        q_exc = self._f_exc(S_ZZ).detach()

        eyeH = torch.eye(dH, device=H32.device, dtype=torch.float32)
        eyeZ = torch.eye(dZ, device=Z32.device, dtype=torch.float32)
        A_H = torch.linalg.solve(0.5 * (S_HH + S_HH.T) + self.gamma * eyeH, S_HZ)
        A_Z = torch.linalg.solve(0.5 * (S_ZZ + S_ZZ.T) + self.gamma * eyeZ, S_HZ.T)
        k_tr = ((A_H * A_Z.T).sum() / min(dH, dZ)).clamp(0.0, 1.0)

        q_reg = (1.0 - sigreg_val.detach().float() / (d0.detach().float() + 1e-8)).clamp(0.0, 1.0)
        q = q_reg * q_exc
        k = torch.minimum(k_exc, k_tr)
        loss = F.relu(torch.log((q + self.eps) / (k + self.eps))).square()
        return loss, float(q.item()), float(k.item())


def compute_flow_matching_loss(
    policy_dit: nn.Module,
    Z_ctx: torch.Tensor,
    A_gt: torch.Tensor,
    sample_weights: torch.Tensor,
    grasped_prob: Optional[torch.Tensor] = None,
    wrist_dims: int = 6,
    wrist_weight: float = 1.3,
) -> torch.Tensor:
    """Conditional Rectified Flow-Matching loss for 30-DoF action chunks (B, 16, 30):
    - First 4 chunk steps weighted 1.75x for crisp immediate control
    - 6D wrist dims [0:6] weighted 1.3x, 24D finger dims [6:30] weighted 1.0x
    """
    B, H_a, D_a = A_gt.shape
    tau = torch.sigmoid(torch.randn(B, device=A_gt.device, dtype=torch.float32))
    A0 = torch.randn_like(A_gt)
    t_view = tau[:, None, None].to(A_gt.dtype)
    A_tau = (1.0 - t_view) * A0 + t_view * A_gt
    v_target = A_gt - A0
    v_pred = policy_dit(A_tau, tau, Z_ctx, grasped_prob=grasped_prob)

    step_w = torch.ones(H_a, device=A_gt.device, dtype=torch.float32)
    step_w[: min(4, H_a)] = 1.75
    dim_w = torch.ones(D_a, device=A_gt.device, dtype=torch.float32)
    dim_w[: min(wrist_dims, D_a)] = wrist_weight

    diff_sq = (v_pred.float() - v_target.float()).square()
    per_sample = (diff_sq * step_w[None, :, None] * dim_w[None, None, :]).mean(dim=(1, 2))
    w = sample_weights.float()
    denom = w.sum().clamp(min=1e-6)
    return (per_sample * w).sum() / denom


def _resolve_scale_mm(
    spatial_stats: Optional[Dict[str, Any]],
    device: torch.device,
    kind: str,
    default_mm: float = 250.0,
) -> torch.Tensor:
    """Resolve millimeter conversion scale (3,) for world or rel ball position diagnostics."""
    if not spatial_stats:
        return torch.full((3,), default_mm, device=device, dtype=torch.float32)

    if kind == "world":
        for key in ("world_std_mm", "spatial_world_std_mm"):
            if key in spatial_stats and spatial_stats[key] is not None:
                arr = torch.as_tensor(spatial_stats[key], device=device, dtype=torch.float32).reshape(-1)
                return arr[:3] if arr.numel() >= 3 else arr.expand(3)
        for key in ("world_std", "spatial_world_std", "spatial_std", "std"):
            if key in spatial_stats and spatial_stats[key] is not None:
                arr = torch.as_tensor(spatial_stats[key], device=device, dtype=torch.float32).reshape(-1)
                vec = arr[:3] if arr.numel() >= 3 else arr.expand(3)
                # Convert meters -> millimeters when values are in meters (<= 5.0)
                return vec * 1000.0 if float(vec.max().item()) <= 5.0 else vec
    else:
        for key in ("rel_scale_mm", "rel_std_mm"):
            if key in spatial_stats and spatial_stats[key] is not None:
                arr = torch.as_tensor(spatial_stats[key], device=device, dtype=torch.float32).reshape(-1)
                return arr[:3] if arr.numel() >= 3 else arr.expand(3)
        for key in ("rel_spatial_scale", "rel_scale", "rel_std", "spatial_rel_std"):
            if key in spatial_stats and spatial_stats[key] is not None:
                arr = torch.as_tensor(spatial_stats[key], device=device, dtype=torch.float32).reshape(-1)
                vec = arr[:3] if arr.numel() >= 3 else arr.expand(3)
                return vec * 1000.0 if float(vec.max().item()) <= 5.0 else vec

    return torch.full((3,), default_mm, device=device, dtype=torch.float32)


def compute_total_loss(
    model,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    step: int,
    sharpen_rollout: bool = False,
    weights: Optional[Dict[str, float]] = None,
    target_model=None,
    spatial_stats: Optional[Dict[str, Any]] = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Compute joint JEPA + Anti-Collapse + Dual-Critic + Spatial Grounding + Flow-Matching loss."""
    del step  # Available for future curriculum hooks; API kept identical across trainers
    w = {
        "macro": 0.50,
        "sigreg": 0.008,
        "sadl": 0.08,
        "vicreg_var": 0.20,
        "fm": 2.50,
        "aux": 0.50,
    }
    if weights:
        w.update(weights)

    H_seq, Z_seq = model.encode_sequence(
        batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
    )  # (B, 6, 102, 256)

    # Strict EMA stop-grad target encoder (V-JEPA 2-AC / DINO-WM anti-collapse)
    if target_model is not None:
        with torch.no_grad():
            _, Z_tgt_all = target_model.encode_sequence(
                batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
            )
    else:
        Z_tgt_all = Z_seq.detach()

    # 1. Fine JEPA dynamics (teacher-forcing + 2-step rollout against EMA stop-grad target)
    Z_in_tf = 0.15 * Z_seq[:, :4] + 0.85 * Z_seq[:, :4].detach()
    Z_tgt_tf = Z_tgt_all[:, 1:5]
    a_fine = batch["a_fine"]  # (B, 4, 30)
    Z_pred_tf = model.predict_fine(Z_in_tf, a_fine)
    loss_tf = F.smooth_l1_loss(Z_pred_tf.float(), Z_tgt_tf.float(), beta=0.5)

    Z_hat_t1 = Z_pred_tf[:, 2:3]
    Z_roll_in = torch.cat([Z_in_tf[:, :3], Z_hat_t1], dim=1)
    Z_hat_t2 = model.predict_fine(Z_roll_in, a_fine)[:, 3]
    loss_rollout = F.smooth_l1_loss(Z_hat_t2.float(), Z_tgt_all[:, 4].float(), beta=0.5)
    loss_jepa_fine = loss_tf + (1.25 if sharpen_rollout else 1.0) * loss_rollout

    # 2. Macro Chunk-Jump JEPA dynamics ([t-2, t-1, t] + a_macro(16,30) -> t+16 at idx 5)
    Z_hat_macro = model.predict_macro(Z_in_tf[:, :3], batch["a_macro"])
    loss_jepa_macro = F.smooth_l1_loss(Z_hat_macro.float(), Z_tgt_all[:, 5].float(), beta=0.5)

    # 3. SIGReg + SADL + VICReg Variance Floor (strictly fp32 -> preserves full visual eRank!)
    n_vis = model.cfg.num_vis_tokens  # 100
    Z_vis_mean = Z_seq[:, :, :n_vis].mean(dim=2)  # (B, 6, D)
    H_vis_mean = H_seq[:, :, :n_vis].mean(dim=2)
    Z_prop = Z_seq[:, :, n_vis:].mean(dim=2)  # (B, 6, D)
    H_prop = H_seq[:, :, n_vis:].mean(dim=2)

    sig_v, d0_v = sigreg_fn(Z_vis_mean)
    sig_p, d0_p = sigreg_fn(Z_prop)
    slot_ids = torch.randperm(n_vis, device=Z_seq.device)[:4]
    sig_slots = [sigreg_fn(Z_seq[:, :, int(si), :])[0] for si in slot_ids]
    loss_sigreg = sig_v + 0.5 * sig_p + 0.5 * torch.stack(sig_slots).mean()

    sadl_v, q_v, k_v = sadl_fn(H_vis_mean, Z_vis_mean, sig_v, d0_v)
    sadl_p, _, _ = sadl_fn(H_prop, Z_prop, sig_p, d0_p)
    loss_sadl = sadl_v + 0.3 * sadl_p

    with torch.amp.autocast(device_type=Z_seq.device.type, enabled=False):
        zv_flat = Z_vis_mean.reshape(-1, Z_vis_mean.shape[-1]).float()
        zv_std = torch.sqrt(zv_flat.var(dim=0, unbiased=False) + 1e-4)
        loss_var = F.relu(0.75 - zv_std).mean()
        zv_c = zv_flat - zv_flat.mean(dim=0, keepdim=True)
        cov = (zv_c.T @ zv_c) / max(zv_c.shape[0] - 1, 1)
        off_diag = cov - torch.diag(cov.diagonal())
        loss_cov = off_diag.square().mean()
        loss_vicreg = loss_var + 0.25 * loss_cov

    # 4. Dual-Branch Critics, Pure-Visual Grasped Head, IDM & 3D Spatial Grounding
    Z_t = Z_seq[:, 2]
    Z_t1 = Z_seq[:, 3]
    Z_macro_real = Z_seq[:, 5]
    out_t = model.eval_heads(Z_t, Z_t1)
    out_m = model.eval_heads(Z_macro_real)

    y_prog = batch["y_progress"].float()
    y_grasp = batch["y_grasped"].float()
    y_fail = batch["y_fail"].float()

    loss_val = 0.25 * (
        F.smooth_l1_loss(out_t["value"].float(), y_prog[:, 0], beta=0.1)
        + F.smooth_l1_loss(out_m["value"].float(), y_prog[:, 1], beta=0.1)
        + F.smooth_l1_loss(out_t["vis_value"].float(), y_prog[:, 0], beta=0.1)
        + F.smooth_l1_loss(out_m["vis_value"].float(), y_prog[:, 1], beta=0.1)
    )
    loss_grasp = 0.5 * (
        F.binary_cross_entropy_with_logits(out_t["grasped_logit"].float(), y_grasp[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["grasped_logit"].float(), y_grasp[:, 1])
    )
    loss_fail = 0.25 * (
        F.binary_cross_entropy_with_logits(out_t["fail_logit"].float(), y_fail[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["fail_logit"].float(), y_fail[:, 1])
        + F.binary_cross_entropy_with_logits(out_t["vis_fail_logit"].float(), y_fail[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["vis_fail_logit"].float(), y_fail[:, 1])
    )
    loss_idm = F.smooth_l1_loss(out_t["a_idm"].float(), a_fine[:, 2].float(), beta=0.2)

    # Pure-Visual 3D Spatial Grounding: top-view global [ball, target] + wrist-view palm-relative [ball, target]
    loss_spatial = Z_t.new_zeros((), dtype=torch.float32)
    ball_world_mm = -1.0
    ball_rel_mm = -1.0

    if "y_spatial_world" in batch:
        sw_pred = out_t["spatial_world_pred"].float()
        sw_gt = batch["y_spatial_world"].float()
        loss_sw = 1.5 * F.smooth_l1_loss(sw_pred[:, :3], sw_gt[:, :3], beta=0.15) + F.smooth_l1_loss(
            sw_pred[:, 3:], sw_gt[:, 3:], beta=0.15
        )
        loss_spatial = loss_spatial + loss_sw
        with torch.no_grad():
            world_scale_mm = _resolve_scale_mm(spatial_stats, sw_pred.device, kind="world", default_mm=250.0)
            ball_world_mm = float(
                ((sw_pred[:, :3] - sw_gt[:, :3]) * world_scale_mm).norm(dim=-1).mean().item()
            )

    if "y_spatial_rel" in batch:
        sr_pred = out_t["spatial_rel_pred"].float()
        sr_gt = batch["y_spatial_rel"].float()
        loss_sr = 1.5 * F.smooth_l1_loss(sr_pred[:, :3], sr_gt[:, :3], beta=0.15) + F.smooth_l1_loss(
            sr_pred[:, 3:], sr_gt[:, 3:], beta=0.15
        )
        loss_spatial = loss_spatial + 1.2 * loss_sr
        with torch.no_grad():
            rel_scale_mm = _resolve_scale_mm(spatial_stats, sr_pred.device, kind="rel", default_mm=250.0)
            ball_rel_mm = float(
                ((sr_pred[:, :3] - sr_gt[:, :3]) * rel_scale_mm).norm(dim=-1).mean().item()
            )

    if sharpen_rollout:
        out_imag = model.eval_heads(Z_hat_macro.detach())
        loss_val = loss_val + 0.35 * (
            F.smooth_l1_loss(out_imag["value"].float(), y_prog[:, 1], beta=0.1)
            + F.smooth_l1_loss(out_imag["vis_value"].float(), y_prog[:, 1], beta=0.1)
        )
        loss_grasp = loss_grasp + 0.5 * F.binary_cross_entropy_with_logits(
            out_imag["grasped_logit"].float(), y_grasp[:, 1]
        )
        loss_fail = loss_fail + 0.35 * (
            F.binary_cross_entropy_with_logits(out_imag["fail_logit"].float(), y_fail[:, 1])
            + F.binary_cross_entropy_with_logits(out_imag["vis_fail_logit"].float(), y_fail[:, 1])
        )

    loss_aux = loss_val + 0.8 * loss_grasp + loss_fail + 0.5 * loss_idm + 1.2 * loss_spatial

    # 5. Conditional Flow-Matching Policy Head (full unthrottled 1.0x grad + phase-balanced expert weight)
    Z_ctx = Z_seq[:, :3]
    grasp_prob = torch.sigmoid(out_t["grasped_logit"]).detach()
    is_expert = batch["is_expert"].float()
    phase_weight = batch.get("phase_weight", torch.ones_like(is_expert)).float()
    fm_weights = is_expert * phase_weight
    loss_fm = compute_flow_matching_loss(
        model.policy_dit,
        Z_ctx,
        batch["a_macro"],
        fm_weights,
        grasped_prob=grasp_prob,
    )

    total = (
        loss_jepa_fine
        + w["macro"] * loss_jepa_macro
        + w["sigreg"] * loss_sigreg
        + w["sadl"] * loss_sadl
        + w.get("vicreg_var", 0.20) * loss_vicreg
        + w["fm"] * loss_fm
        + w["aux"] * loss_aux
    )

    with torch.no_grad():
        cos_macro = F.cosine_similarity(
            Z_hat_macro.detach().float().flatten(1),
            Z_tgt_all[:, 5].detach().float().flatten(1),
            dim=-1,
        ).mean()
        grasp_acc = ((out_t["grasped_logit"].detach() > 0).float() == y_grasp[:, 0]).float().mean()

    metrics = {
        "total": float(total.item()),
        "jepa_fine": float(loss_jepa_fine.item()),
        "jepa_macro": float(loss_jepa_macro.item()),
        "sigreg": float(loss_sigreg.item()),
        "sadl": float(loss_sadl.item()),
        "vicreg": float(loss_vicreg.item()),
        "fm": float(loss_fm.item()),
        "aux": float(loss_aux.item()),
        "val": float(loss_val.item()),
        "grasp_acc": float(grasp_acc.item()),
        "cos_macro": float(cos_macro.item()),
        "sadl_q": float(q_v),
        "sadl_k": float(k_v),
        "spatial": float(loss_spatial.item()),
        "ball_world_mm": ball_world_mm,
        "ball_rel_mm": ball_rel_mm,
    }
    return total, metrics
