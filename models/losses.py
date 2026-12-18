"""Loss functions & representation health diagnostics for PiPER-LeWAM v2 (DINOv2-JEPA).

Key v2 fixes verified from Stage-1 diagnostics:
- Balanced SIGReg weight (0.012 instead of 0.09) so anti-collapse regularization never drowns out
  millimeter spatial localization or Flow-Matching precision.
- Full UNTHROTTLED (1.0x) Flow-Matching policy gradient into spatial projector + top DINOv2 blocks.
- Explicit Visual-Only Critic & Orientation supervision on `Z_vis = Z[:, :32]` (zero proprio shortcut!),
  preventing empty-gripper MPC Critic exploitation.
- Explicit coated_up belief passed into Policy DiT for crisp flip vs. direct mode separation.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def effective_rank(X: torch.Tensor) -> float:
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
        xt = proj.unsqueeze(-1) * self.t
        re_cf = xt.cos().mean(dim=0)
        im_cf = xt.sin().mean(dim=0)
        err = (re_cf - self.phi).square() + im_cf.square()
        stat = (err @ self.weights).mean() * N
        d0 = self.d0_unit * N
        return stat, d0


class SADLLoss(nn.Module):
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
    coated_up_prob: Optional[torch.Tensor] = None,
    grip_dim: int = 6,
) -> torch.Tensor:
    B, H_a, D_a = A_gt.shape
    tau = torch.sigmoid(torch.randn(B, device=A_gt.device, dtype=torch.float32))
    A0 = torch.randn_like(A_gt)
    t_view = tau[:, None, None].to(A_gt.dtype)
    A_tau = (1.0 - t_view) * A0 + t_view * A_gt
    v_target = A_gt - A0
    v_pred = policy_dit(A_tau, tau, Z_ctx, coated_up_prob=coated_up_prob)

    step_w = torch.ones(H_a, device=A_gt.device, dtype=A_gt.dtype)
    step_w[: min(4, H_a)] = 1.75
    dim_w = torch.ones(D_a, device=A_gt.device, dtype=A_gt.dtype)
    dim_w[grip_dim] = 2.0

    per_sample = ((v_pred - v_target).square() * step_w[None, :, None] * dim_w[None, None, :]).mean(dim=(1, 2))
    w = sample_weights.to(per_sample.dtype)
    denom = w.sum().clamp(min=1e-6)
    return (per_sample * w).sum() / denom


def compute_total_loss(
    model,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    step: int,
    warmup_macro_detach_steps: int = 400,
    sharpen_rollout: bool = False,
    weights: Optional[Dict[str, float]] = None,
    target_model=None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    w = {
        "macro": 0.50,
        "sigreg": 0.008,  # Gentle isotropic regularizer (EMA stop-grad target prevents JEPA collapse!)
        "sadl": 0.08,
        "vicreg_var": 0.20,  # Explicit variance floor preserving full DINOv2 rank (eRank > 25!)
        "fm": 2.50,
        "aux": 0.45,
    }
    if weights:
        w.update(weights)

    H_seq, Z_seq = model.encode_sequence(
        batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
    )  # (B, 6, 99, 256)

    # TRUE V-JEPA 2-AC / DINO-WM Stop-Grad EMA Target Encoder!
    # Prevents the JEPA predictor from cheating by squashing high-rank visual geometry into 4 dims!
    if target_model is not None:
        with torch.no_grad():
            _, Z_tgt_all = target_model.encode_sequence(
                batch["top_imgs"], batch["wrist_imgs"], batch["proprio"]
            )
    else:
        Z_tgt_all = Z_seq.detach()

    # 1. Fine JEPA dynamics (teacher-forcing + 2-step autoregressive rollout against EMA stop-grad target)
    # Detach predictor input on JEPA branch OR pass small 0.15x grad so dynamics enrich without collapsing Z_vis
    Z_in_tf = 0.15 * Z_seq[:, :4] + 0.85 * Z_seq[:, :4].detach()
    Z_tgt_tf = Z_tgt_all[:, 1:5]
    a_fine = batch["a_fine"]
    Z_pred_tf = model.predict_fine(Z_in_tf, a_fine)
    loss_tf = F.smooth_l1_loss(Z_pred_tf, Z_tgt_tf, beta=0.5)

    Z_hat_t1 = Z_pred_tf[:, 2:3]
    Z_roll_in = torch.cat([Z_in_tf[:, :3], Z_hat_t1], dim=1)
    Z_hat_t2 = model.predict_fine(Z_roll_in, a_fine)[:, 3]
    loss_rollout = F.smooth_l1_loss(Z_hat_t2, Z_tgt_all[:, 4], beta=0.5)
    loss_jepa_fine = loss_tf + (1.25 if sharpen_rollout else 1.0) * loss_rollout

    # 2. Macro Chunk-Jump JEPA dynamics (t -> t + 16 against EMA stop-grad target)
    Z_hat_macro = model.predict_macro(Z_in_tf[:, :3], batch["a_macro"])
    loss_jepa_macro = F.smooth_l1_loss(Z_hat_macro, Z_tgt_all[:, 5], beta=0.5)

    # 3. SIGReg + SADL + VICReg Variance Floor (strictly fp32 -> preserves high eRank!)
    n_vis = model.cfg.num_vis_tokens
    Z_vis_mean = Z_seq[:, :, :n_vis].mean(dim=2)  # (B, 6, D)
    H_vis_mean = H_seq[:, :, :n_vis].mean(dim=2)
    Z_prop = Z_seq[:, :, n_vis:].mean(dim=2)      # (B, 6, D)
    H_prop = H_seq[:, :, n_vis:].mean(dim=2)

    sig_v, d0_v = sigreg_fn(Z_vis_mean)
    sig_p, d0_p = sigreg_fn(Z_prop)
    slot_ids = torch.randperm(n_vis, device=Z_seq.device)[:4]
    sig_slots = [sigreg_fn(Z_seq[:, :, int(si), :])[0] for si in slot_ids]
    loss_sigreg = sig_v + 0.5 * sig_p + 0.5 * torch.stack(sig_slots).mean()

    sadl_v, q_v, k_v = sadl_fn(H_vis_mean, Z_vis_mean, sig_v, d0_v)
    sadl_p, _, _ = sadl_fn(H_prop, Z_prop, sig_p, d0_p)
    loss_sadl = sadl_v + 0.3 * sadl_p

    # Explicit variance & decorrelation floor on visual tokens to preserve rich spatial rank
    zv_flat = Z_vis_mean.reshape(-1, Z_vis_mean.shape[-1]).float()
    zv_std = torch.sqrt(zv_flat.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(0.75 - zv_std).mean()
    zv_c = zv_flat - zv_flat.mean(dim=0, keepdim=True)
    cov = (zv_c.T @ zv_c) / max(zv_c.shape[0] - 1, 1)
    off_diag = cov - torch.diag(cov.diagonal())
    loss_cov = off_diag.square().mean()
    loss_vicreg = loss_var + 0.25 * loss_cov

    # 4. Dual-Branch Critics & Visual-Only Orientation Head
    Z_t = Z_seq[:, 2]
    Z_t1 = Z_seq[:, 3]
    Z_macro_real = Z_seq[:, 5]
    out_t = model.eval_heads(Z_t, Z_t1)
    out_m = model.eval_heads(Z_macro_real)

    y_prog = batch["y_progress"]
    y_up = batch["y_coated_up"]
    y_fail = batch["y_fail"]

    # Visual-only grounded supervision (ZERO proprio leakage!) + Full supervision
    loss_val = 0.25 * (
        F.smooth_l1_loss(out_t["value"], y_prog[:, 0], beta=0.1)
        + F.smooth_l1_loss(out_m["value"], y_prog[:, 1], beta=0.1)
        + F.smooth_l1_loss(out_t["vis_value"], y_prog[:, 0], beta=0.1)
        + F.smooth_l1_loss(out_m["vis_value"], y_prog[:, 1], beta=0.1)
    )
    loss_ori = 0.5 * (
        F.binary_cross_entropy_with_logits(out_t["coated_up_logit"], y_up[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["coated_up_logit"], y_up[:, 1])
    )
    loss_fail = 0.25 * (
        F.binary_cross_entropy_with_logits(out_t["fail_logit"], y_fail[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["fail_logit"], y_fail[:, 1])
        + F.binary_cross_entropy_with_logits(out_t["vis_fail_logit"], y_fail[:, 0])
        + F.binary_cross_entropy_with_logits(out_m["vis_fail_logit"], y_fail[:, 1])
    )
    loss_idm = F.smooth_l1_loss(out_t["a_idm"], a_fine[:, 2], beta=0.2)

    # Visual-Only Spatial Grounding Losses (forces Overhead + Wrist Spatial-Softmax to lock onto B4-R!)
    loss_spatial = Z_t.new_zeros(())
    b4_world_mm = -1.0
    b4_wrist_mm = -1.0
    if "grasp_world_pred" in out_t and "y_grasp_world" in batch:
        m_pre = batch["is_pregrasp"] > 0.5
        if m_pre.any():
            gw_pred = out_t["grasp_world_pred"][m_pre]
            gw_gt = batch["y_grasp_world"][m_pre].to(gw_pred.dtype)
            # Weight 3D position (dims 0:3) 2x vs 6D rot (dims 3:9)
            loss_gw = 2.0 * F.smooth_l1_loss(gw_pred[:, :3], gw_gt[:, :3], beta=0.2) + F.smooth_l1_loss(
                gw_pred[:, 3:], gw_gt[:, 3:], beta=0.2
            )
            loss_spatial = loss_spatial + loss_gw
            with torch.no_grad():
                pos_std = torch.tensor([60.0, 75.0, 10.0], device=gw_pred.device, dtype=torch.float32)
                b4_world_mm = float(((gw_pred[:, :3].float() - gw_gt[:, :3].float()) * pos_std).norm(dim=-1).mean().item())

        m_wr = batch["is_wrist_vis"] > 0.5
        if m_wr.any():
            wr_pred = out_t["grasp_rel_wrist_pred"][m_wr]
            wr_gt = batch["y_grasp_rel_wrist"][m_wr].to(wr_pred.dtype)
            loss_wr = F.smooth_l1_loss(wr_pred, wr_gt, beta=0.15)
            loss_spatial = loss_spatial + 1.5 * loss_wr
            with torch.no_grad():
                b4_wrist_mm = float(((wr_pred.float() - wr_gt.float()) * 100.0).norm(dim=-1).mean().item())

    if sharpen_rollout:
        out_imag = model.eval_heads(Z_hat_macro.detach())
        loss_val = loss_val + 0.35 * (
            F.smooth_l1_loss(out_imag["value"], y_prog[:, 1], beta=0.1)
            + F.smooth_l1_loss(out_imag["vis_value"], y_prog[:, 1], beta=0.1)
        )
        loss_ori = loss_ori + 0.5 * F.binary_cross_entropy_with_logits(out_imag["coated_up_logit"], y_up[:, 1])
        loss_fail = loss_fail + 0.35 * (
            F.binary_cross_entropy_with_logits(out_imag["fail_logit"], y_fail[:, 1])
            + F.binary_cross_entropy_with_logits(out_imag["vis_fail_logit"], y_fail[:, 1])
        )

    loss_aux = loss_val + 0.8 * loss_ori + loss_fail + 0.5 * loss_idm + 1.2 * loss_spatial

    # 5. Conditional Flow-Matching Policy Head (FULL 1.0x unthrottled gradient + phase-balanced approach emphasis!)
    Z_ctx = Z_seq[:, :3]
    cup_prob = torch.sigmoid(out_t["coated_up_logit"]).detach()
    fm_weights = batch["is_expert"] * batch.get("phase_weight", torch.ones_like(batch["is_expert"]))
    loss_fm = compute_flow_matching_loss(
        model.policy_dit,
        Z_ctx,
        batch["a_macro"],
        fm_weights,
        coated_up_prob=cup_prob,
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
        ori_acc = ((out_t["coated_up_logit"] > 0).float() == y_up[:, 0]).float().mean()

    metrics = {
        "total": float(total.item()),
        "jepa_fine": float(loss_jepa_fine.item()),
        "jepa_macro": float(loss_jepa_macro.item()),
        "sigreg": float(loss_sigreg.item()),
        "sadl": float(loss_sadl.item()),
        "fm": float(loss_fm.item()),
        "aux": float(loss_aux.item()),
        "val": float(loss_val.item()),
        "ori_acc": float(ori_acc.item()),
        "cos_macro": float(cos_macro.item()),
        "sadl_q": q_v,
        "sadl_k": k_v,
        "spatial": float(loss_spatial.item()),
        "b4_world_mm": b4_world_mm,
        "b4_wrist_mm": b4_wrist_mm,
    }
    return total, metrics
