"""Loss functions & representation health diagnostics for Adroit-Pen DINO-JEPA v5 (24-DoF Pen Spinning).

Features:
- Multi-horizon JEPA latent world-model loss over `k in (1, 2, 4, 8)` (plus optional macro `k=12` when
  8-frame `AdroitPenDataset` windows `[t-2,t-1,t, t+1,t+2,t+4,t+8, t+12]` are provided) in ONE batched pass:
  * Strict EMA stop-grad target encoder (`target_model`)
  * `0.15 * Z_ctx + 0.85 * Z_ctx.detach()` predictor input anchor
  * Smooth L1 + Cosine latent matching loss on pure-visual future tokens `Z_vis_{t+k}`
- Strictly `fp32` Anti-Collapse Regularizers:
  * Epps-Pulley SIGReg + SADL spectral alignment + VICReg variance floor & covariance decorrelation
- Pen-Specific Pure-Visual Auxiliary Supervision (strictly from `Z_vis`, ZERO proprio!):
  * `pred_pen_pos_rel`:    Smooth L1 (scaled by `1/0.15` -> reports real `pen_pos_mm` error)
  * `pred_pen_orien`:      Cosine + L2 loss on 3D unit pen axis (-> reports `pen_orien_deg`)
  * `pred_target_orien`:   Cosine + L2 loss on 3D unit target axis (-> reports `target_orien_deg`)
  * `pred_orien_sim`:      Smooth L1 + geometric dot-product consistency
  * `pred_in_hand_logit`:  BCE-with-logits (`pen_z >= 0.075`, -> reports `in_hand_acc`)
- Anti-Reward-Hacking Decoupled Dual Critic:
  * `V_vis` & `Fail_vis` from `Z_vis` ONLY (supports dropped-pen failures & empty-hand/wrong-angle decoys!)
  * `V_full` & `Fail_full` diagnostic heads from `(Z_vis, static_prop)`
  * Late-stage imagined rollout sharpening (`sharpen_rollout=True`) calibrating visual critics on `Z_vis_hat`
- Anti-Copycat Flow-Matching Action-Chunking Loss (`chunk_len=12, action_dim=24`):
  * **1.5x temporal loss weight on immediate steps `k=0..3`** (critical for fast finger gaiting!)
  * Respects optional `action_is_pad` mask & masked strictly to expert samples (`is_expert * phase_weight`)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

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


def compute_vicreg_loss(Z_vis: torch.Tensor, std_floor: float = 0.75, cov_weight: float = 0.25) -> torch.Tensor:
    """Strictly fp32 VICReg variance floor + off-diagonal covariance decorrelation."""
    with torch.amp.autocast(device_type=Z_vis.device.type, enabled=False):
        zv_flat = Z_vis.reshape(-1, Z_vis.shape[-1]).float()
        zv_std = torch.sqrt(zv_flat.var(dim=0, unbiased=False) + 1e-4)
        loss_var = F.relu(std_floor - zv_std).mean()
        zv_c = zv_flat - zv_flat.mean(dim=0, keepdim=True)
        cov = (zv_c.T @ zv_c) / max(zv_c.shape[0] - 1, 1)
        off_diag = cov - torch.diag(cov.diagonal())
        loss_cov = off_diag.square().mean()
        return loss_var + cov_weight * loss_cov


def compute_flow_matching_loss(
    policy_dit: nn.Module,
    Z_ctx: torch.Tensor,
    A_gt: torch.Tensor,
    sample_weights: torch.Tensor,
    in_hand_prob: Optional[torch.Tensor] = None,
    orien_sim: Optional[torch.Tensor] = None,
    immediate_steps: int = 4,
    immediate_weight: float = 1.5,
    action_is_pad: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Conditional Rectified Flow-Matching loss for 24-DoF pen-spinning action chunks `(B, 12, 24)`.

    - **1.5x temporal loss weight on immediate steps `k = 0..3`** (critical for fast finger gaiting!)
    - Masked cleanly by `sample_weights` (`is_expert * phase_weight`) and optional `action_is_pad`
    """
    B, H_a, _ = A_gt.shape
    tau = torch.sigmoid(torch.randn(B, device=A_gt.device, dtype=torch.float32))
    A0 = torch.randn_like(A_gt)
    t_view = tau[:, None, None].to(A_gt.dtype)
    A_tau = (1.0 - t_view) * A0 + t_view * A_gt
    v_target = A_gt - A0
    v_pred = policy_dit(A_tau, tau, Z_ctx, in_hand_prob=in_hand_prob, orien_sim=orien_sim)

    step_w = torch.ones(H_a, device=A_gt.device, dtype=torch.float32)
    step_w[: min(immediate_steps, H_a)] = float(immediate_weight)

    diff_sq = (v_pred.float() - v_target.float()).square().mean(dim=-1)  # (B, H_a)
    if action_is_pad is not None:
        valid_step = (~action_is_pad.bool()).float() * step_w[None, :]
        per_sample = (diff_sq * valid_step).sum(dim=1) / valid_step.sum(dim=1).clamp(min=1e-6)
    else:
        per_sample = (diff_sq * step_w[None, :]).mean(dim=1)

    w = sample_weights.float().reshape(B)
    denom = w.sum().clamp(min=1e-6)
    return (per_sample * w).sum() / denom


def _unit_vec_loss(pred: torch.Tensor, gt: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, float]:
    """Cosine + L2 loss between 3D unit vectors + angular error in degrees."""
    p = F.normalize(pred.float(), p=2, dim=-1, eps=1e-6)
    g = F.normalize(gt.float(), p=2, dim=-1, eps=1e-6)
    cos = (p * g).sum(dim=-1).clamp(-1.0, 1.0)
    per_sample = (1.0 - cos) + (p - g).square().mean(dim=-1)
    if mask is not None:
        m = mask.float().reshape(-1)
        denom = m.sum().clamp(min=1e-6)
        loss = (per_sample * m).sum() / denom
        with torch.no_grad():
            deg = torch.rad2deg(torch.acos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)))
            mean_deg = float(((deg * m).sum() / denom).item())
    else:
        loss = per_sample.mean()
        with torch.no_grad():
            deg = torch.rad2deg(torch.acos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)))
            mean_deg = float(deg.mean().item())
    return loss, mean_deg


def _slice_label(t: torch.Tensor, idx: int, is_vec3: bool = False) -> torch.Tensor:
    """Safely extract timestep `idx` from temporal labels or return single-frame labels unchanged."""
    if is_vec3:
        if t.ndim == 3 and t.shape[1] >= 1:
            return t[:, idx]
        return t
    if t.ndim >= 2 and t.shape[1] > 1:
        return t[:, idx]
    return t


def _ensure_imagenet_norm_gpu(imgs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Zero-sync normalization handling uint8, [0, 1] float32 (GPUVisualAugmentor), and ImageNet-normalized float32."""
    if imgs.dtype == torch.uint8:
        x = imgs.float() / 255.0
        return (x - mean.to(device=x.device, dtype=x.dtype)) / std.to(device=x.device, dtype=x.dtype)
    # Zero-sync tensor check: if all pixels lie strictly within [0, 1], apply ImageNet normalization;
    # otherwise assume already ImageNet-normalized float32 (frozen contract)!
    x = imgs.float()
    in_unit = (x.amin() >= -1e-3) & (x.amax() <= 1.0 + 1e-3)
    normed = (x - mean.to(device=x.device, dtype=x.dtype)) / std.to(device=x.device, dtype=x.dtype)
    return torch.where(in_unit, normed, x).to(imgs.dtype)


def _unpack_temporal_frames(
    batch: Dict[str, torch.Tensor],
    context_len: int,
    horizons: Sequence[int],
    chunk_len: int = 12,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Tuple[int, ...],
    int,
]:
    """Flexible batch unpacker supporting ALL dataset layouts:
    1. `AdroitPenDataset` 8-frame layout `[t-2, t-1, t, t+1, t+2, t+4, t+8, t+12]` (`T == ctx + H + 1`)
    2. Compact 7-frame layout `[t-2, t-1, t, t+1, t+2, t+4, t+8]` (`T == ctx + H`)
    3. Contiguous window `[t-2, t-1, t, t+1, ..., t+max_h]` (`T >= ctx + max_h`)
    4. Explicit split keys (`top_ctx`, `top_future`, ...)

    Returns:
        `(top_ctx, wrist_ctx, prop_ctx, top_fut, wrist_fut, prop_fut, eff_horizons, t1_fut_idx)`
    """
    base_h = tuple(int(h) for h in horizons)

    if "top_ctx" in batch and "top_future" in batch:
        top_ctx = batch["top_ctx"]
        wrist_ctx = batch["wrist_ctx"]
        prop_ctx = batch.get("static_prop_ctx", batch.get("proprio_ctx", batch.get("static_prop")))
        top_fut = batch["top_future"]
        wrist_fut = batch["wrist_future"]
        prop_fut = batch.get("static_prop_future", batch.get("proprio_future"))
        if prop_fut is None:
            prop_fut = prop_ctx[:, -1:].expand(-1, top_fut.shape[1], -1)
        t1_idx = base_h.index(1) if 1 in base_h else 0
        return top_ctx, wrist_ctx, prop_ctx, top_fut, wrist_fut, prop_fut, base_h, t1_idx

    top_imgs = batch.get("top_imgs", batch.get("top_rgb"))
    wrist_imgs = batch.get("wrist_imgs", batch.get("wrist_rgb", batch.get("side_imgs")))
    prop_all = batch.get("static_prop", batch.get("proprio"))
    assert top_imgs is not None and wrist_imgs is not None and prop_all is not None, (
        "Batch must contain (top_imgs, wrist_imgs, static_prop/proprio) or (top_ctx, top_future, ...)"
    )

    T = top_imgs.shape[1]
    H = len(base_h)
    max_h = max(base_h)

    if T == context_len + H + 1:
        # AdroitPenDataset 8-frame layout: [t-2, t-1, t, t+1, t+2, t+4, t+8, t+12]
        top_ctx = top_imgs[:, :context_len]
        wrist_ctx = wrist_imgs[:, :context_len]
        prop_ctx = prop_all[:, :context_len]
        top_fut = top_imgs[:, context_len : context_len + H + 1]
        wrist_fut = wrist_imgs[:, context_len : context_len + H + 1]
        prop_fut = prop_all[:, context_len : context_len + H + 1]
        eff_horizons = base_h + (int(chunk_len),)
    elif T == context_len + H:
        # Compact 7-frame layout: [t-2, t-1, t, t+1, t+2, t+4, t+8]
        top_ctx = top_imgs[:, :context_len]
        wrist_ctx = wrist_imgs[:, :context_len]
        prop_ctx = prop_all[:, :context_len]
        top_fut = top_imgs[:, context_len : context_len + H]
        wrist_fut = wrist_imgs[:, context_len : context_len + H]
        prop_fut = prop_all[:, context_len : context_len + H]
        eff_horizons = base_h
    elif T >= context_len + max_h:
        # Contiguous frame window: [t-2, t-1, t, t+1, t+2, ..., t+max_h]
        top_ctx = top_imgs[:, :context_len]
        wrist_ctx = wrist_imgs[:, :context_len]
        prop_ctx = prop_all[:, :context_len]
        fut_idxs = [context_len - 1 + h for h in base_h]
        top_fut = top_imgs[:, fut_idxs]
        wrist_fut = wrist_imgs[:, fut_idxs]
        prop_fut = prop_all[:, fut_idxs]
        eff_horizons = base_h
    else:
        raise ValueError(
            f"Unsupported temporal length T={T} for context_len={context_len} and horizons={base_h}."
        )

    t1_idx = eff_horizons.index(1) if 1 in eff_horizons else 0
    return top_ctx, wrist_ctx, prop_ctx, top_fut, wrist_fut, prop_fut, eff_horizons, t1_idx


def _compute_single_step_aux_loss(
    heads_out: Dict[str, torch.Tensor],
    y_val: Optional[torch.Tensor],
    y_fail: Optional[torch.Tensor],
    y_in_hand: Optional[torch.Tensor],
    y_pen_pos_rel: Optional[torch.Tensor],
    y_pen_orien: Optional[torch.Tensor],
    y_target_orien: Optional[torch.Tensor],
    y_orien_sim: Optional[torch.Tensor],
    has_pen_mask: Optional[torch.Tensor] = None,
    include_full_critic: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute pen-specific pure-visual auxiliary + decoupled dual-critic losses for one latent state."""
    ref = heads_out["V_vis"]
    zero = ref.new_zeros((), dtype=torch.float32)
    loss_val = zero
    loss_fail = zero
    loss_in_hand = zero
    loss_pos = zero
    loss_pen_o = zero
    loss_tgt_o = zero
    loss_sim = zero

    pen_pos_mm = -1.0
    pen_orien_deg = -1.0
    tgt_orien_deg = -1.0
    in_hand_acc = -1.0

    if y_val is not None:
        yv = y_val.float().reshape(-1, 1)
        loss_val = F.smooth_l1_loss(heads_out["V_vis"].float(), yv, beta=0.1)
        if include_full_critic and "V_full" in heads_out:
            loss_val = 0.5 * (loss_val + F.smooth_l1_loss(heads_out["V_full"].float(), yv, beta=0.1))

    if y_fail is not None:
        yf = y_fail.float().reshape(-1, 1)
        loss_fail = F.binary_cross_entropy_with_logits(heads_out["Fail_vis_logit"].float(), yf)
        if include_full_critic and "Fail_full_logit" in heads_out:
            loss_fail = 0.5 * (
                loss_fail + F.binary_cross_entropy_with_logits(heads_out["Fail_full_logit"].float(), yf)
            )

    if y_in_hand is not None:
        yih = y_in_hand.float().reshape(-1, 1)
        loss_in_hand = F.binary_cross_entropy_with_logits(heads_out["pred_in_hand_logit"].float(), yih)
        with torch.no_grad():
            in_hand_acc = float(((heads_out["pred_in_hand_logit"].detach() > 0).float() == yih).float().mean().item())

    if y_pen_pos_rel is not None:
        p_pred = heads_out["pred_pen_pos_rel"].float()
        p_gt = y_pen_pos_rel.float().reshape(-1, 3)
        if has_pen_mask is not None:
            m = has_pen_mask.float().reshape(-1, 1)
            denom = m.sum().clamp(min=1e-6)
            per_s = F.smooth_l1_loss(p_pred, p_gt, beta=0.15, reduction="none").mean(dim=-1, keepdim=True)
            loss_pos = (per_s * m).sum() / denom
            with torch.no_grad():
                err_mm = (p_pred - p_gt).norm(dim=-1, keepdim=True) * 150.0
                pen_pos_mm = float(((err_mm * m).sum() / denom).item())
        else:
            loss_pos = F.smooth_l1_loss(p_pred, p_gt, beta=0.15)
            with torch.no_grad():
                pen_pos_mm = float(((p_pred - p_gt).norm(dim=-1) * 150.0).mean().item())

    if y_pen_orien is not None:
        loss_pen_o, pen_orien_deg = _unit_vec_loss(
            heads_out["pred_pen_orien"], y_pen_orien.reshape(-1, 3), mask=has_pen_mask
        )

    if y_target_orien is not None:
        loss_tgt_o, tgt_orien_deg = _unit_vec_loss(
            heads_out["pred_target_orien"], y_target_orien.reshape(-1, 3), mask=None
        )

    if y_orien_sim is None and y_pen_orien is not None and y_target_orien is not None:
        po_n = F.normalize(y_pen_orien.float().reshape(-1, 3), p=2, dim=-1, eps=1e-6)
        to_n = F.normalize(y_target_orien.float().reshape(-1, 3), p=2, dim=-1, eps=1e-6)
        y_orien_sim = (po_n * to_n).sum(dim=-1, keepdim=True)

    if y_orien_sim is not None:
        ys = y_orien_sim.float().reshape(-1, 1).clamp(-1.0, 1.0)
        sim_l1 = F.smooth_l1_loss(heads_out["pred_orien_sim"].float(), ys, beta=0.1)
        geo_l1 = F.smooth_l1_loss(heads_out["geo_orien_sim"].float(), ys, beta=0.1)
        loss_sim = sim_l1 + 0.5 * geo_l1

    total_aux = (
        loss_val
        + loss_fail
        + 0.85 * loss_in_hand
        + 1.20 * loss_pos
        + 1.35 * loss_pen_o
        + 1.00 * loss_tgt_o
        + 0.85 * loss_sim
    )
    info = {
        "val": float(loss_val.item()),
        "fail": float(loss_fail.item()),
        "in_hand": float(loss_in_hand.item()),
        "in_hand_acc": in_hand_acc,
        "pen_pos": float(loss_pos.item()),
        "pen_pos_mm": pen_pos_mm,
        "pen_orien": float(loss_pen_o.item()),
        "pen_orien_deg": pen_orien_deg,
        "target_orien": float(loss_tgt_o.item()),
        "target_orien_deg": tgt_orien_deg,
        "orien_sim": float(loss_sim.item()),
    }
    return total_aux, info


def compute_total_loss(
    model,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    step: int = 0,
    sharpen_rollout: bool = False,
    weights: Optional[Dict[str, float]] = None,
    target_model=None,
    spatial_stats: Optional[Dict[str, Any]] = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Compute joint Multi-Horizon JEPA + Anti-Collapse + Pen Aux/Dual-Critic + Flow-Matching loss."""
    del step, spatial_stats
    w = {
        "jepa_fine": 1.00,
        "jepa_multi": 0.60,
        "macro": 0.50,
        "sigreg": 0.008,
        "sadl": 0.08,
        "vicreg_var": 0.20,
        "fm": 2.50,
        "aux": 0.60,
        "idm": 0.35,
    }
    if weights:
        w.update(weights)

    base_horizons = tuple(getattr(model.cfg, "jepa_horizons", (1, 2, 4, 8)))
    ctx_len = int(getattr(model.cfg, "context_len", 3))
    chunk_len = int(getattr(model.cfg, "chunk_len", 12))
    n_vis = int(model.num_vis_tokens)  # 102

    top_ctx, wrist_ctx, prop_ctx, top_fut, wrist_fut, prop_fut, eff_horizons, t1_idx = _unpack_temporal_frames(
        batch, context_len=ctx_len, horizons=base_horizons, chunk_len=chunk_len
    )
    B = top_ctx.shape[0]
    H_h = len(eff_horizons)

    # Zero-sync ImageNet normalization handling for uint8, [0, 1] GPUVisualAugmentor, and ImageNet-normalized float32
    img_mean = model.vis_encoder.img_mean.view(1, 1, 3, 1, 1)
    img_std = model.vis_encoder.img_std.view(1, 1, 3, 1, 1)
    top_all = _ensure_imagenet_norm_gpu(torch.cat([top_ctx, top_fut], dim=1), img_mean, img_std)
    wrist_all = _ensure_imagenet_norm_gpu(torch.cat([wrist_ctx, wrist_fut], dim=1), img_mean, img_std)
    prop_all = torch.cat([prop_ctx, prop_fut], dim=1)

    # Encode all frames (strictly static_prop[0:24] ONLY; vel_prop is excluded -> VelSens == 0.00000!)
    H_all, Z_all = model.encode_sequence(top_all, wrist_all, prop_all, apply_imagenet_norm=False)
    Z_ctx = Z_all[:, :ctx_len]           # (B, 3, 103, 256)
    Z_fut_online = Z_all[:, ctx_len:]    # (B, H_h, 103, 256)

    # Strict EMA stop-grad target encoder for future visual latents Z_vis_{t+k}
    if target_model is not None:
        with torch.no_grad():
            top_f_flat = top_all[:, ctx_len:].reshape(B * H_h, *top_all.shape[2:])
            wrist_f_flat = wrist_all[:, ctx_len:].reshape(B * H_h, *wrist_all.shape[2:])
            _, Z_tgt_vis_flat = target_model.encode_visual(top_f_flat, wrist_f_flat, apply_imagenet_norm=False)
            Z_tgt_vis = Z_tgt_vis_flat.reshape(B, H_h, n_vis, -1)
    else:
        Z_tgt_vis = Z_fut_online[:, :, :n_vis].detach()

    # 1. Multi-Horizon JEPA World Model (k in (1, 2, 4, 8[, 12])) in ONE batched pass!
    Z_ctx_in = 0.15 * Z_ctx + 0.85 * Z_ctx.detach()
    action_chunk = batch.get("action_chunk", batch.get("a_chunk", batch.get("a_macro", batch.get("actions"))))
    assert action_chunk is not None, "Batch must contain `action_chunk` (or `a_chunk`/`a_macro`) of shape (B, 12, 24)"

    Z_hat_vis = model.predict_multi_horizon(Z_ctx_in, action_chunk, horizons=eff_horizons)  # (B, H_h, 102, D)

    jepa_losses = []
    cos_per_h: Dict[str, float] = {}
    for hi, k in enumerate(eff_horizons):
        z_pred_k = Z_hat_vis[:, hi].float()
        z_tgt_k = Z_tgt_vis[:, hi].float()
        l1_k = F.smooth_l1_loss(z_pred_k, z_tgt_k, beta=0.5)
        cos_sim_k = F.cosine_similarity(z_pred_k, z_tgt_k, dim=-1).mean()
        loss_k = l1_k + 0.5 * (1.0 - cos_sim_k)
        jepa_losses.append(loss_k)
        cos_per_h[f"cos_h{k}"] = float(cos_sim_k.detach().item())

    loss_jepa_fine = jepa_losses[t1_idx]
    mid_indices = [i for i in range(len(base_horizons)) if i != t1_idx]
    loss_jepa_multi = torch.stack([jepa_losses[i] for i in mid_indices]).mean() if mid_indices else loss_jepa_fine
    loss_jepa_macro = jepa_losses[-1]

    # 2. Strictly fp32 Anti-Collapse Regularizers (SIGReg + SADL + VICReg)
    Z_vis_mean = Z_all[:, :, :n_vis].mean(dim=2)   # (B, T_all, D)
    H_vis_mean = H_all[:, :, :n_vis].mean(dim=2)
    Z_prop_tok = Z_all[:, :, n_vis]                # (B, T_all, D)
    H_prop_tok = H_all[:, :, n_vis]

    sig_v, d0_v = sigreg_fn(Z_vis_mean)
    sig_p, d0_p = sigreg_fn(Z_prop_tok)
    slot_ids = torch.randperm(n_vis, device=Z_all.device)[:4]
    sig_slots = [sigreg_fn(Z_all[:, :, int(si), :])[0] for si in slot_ids]
    loss_sigreg = sig_v + 0.4 * sig_p + 0.5 * torch.stack(sig_slots).mean()

    sadl_v, q_v, k_v = sadl_fn(H_vis_mean, Z_vis_mean, sig_v, d0_v)
    sadl_p, _, _ = sadl_fn(H_prop_tok, Z_prop_tok, sig_p, d0_p)
    loss_sadl = sadl_v + 0.3 * sadl_p
    loss_vicreg = compute_vicreg_loss(Z_vis_mean, std_floor=0.75, cov_weight=0.25)

    # 3. Pen-Specific Pure-Visual Aux Heads & Decoupled Dual Critics
    Z_t = Z_ctx[:, -1]                  # current frame t: (B, 103, D)
    Z_t1 = Z_fut_online[:, t1_idx]      # next frame t+1: (B, 103, D)
    Z_last = Z_fut_online[:, -1]        # end frame (t+12 in 8-frame dataset, t+8 in 7-frame): (B, 103, D)

    out_t = model.eval_heads(Z_t, Z_t1=Z_t1)
    out_last = model.eval_heads(Z_last)

    # Extract supervision tensors gracefully across BOTH AdroitPenDataset & standalone key conventions
    y_val_raw = batch.get("y_value", batch.get("y_mc_return", batch.get("y_return", batch.get("y_progress"))))
    y_fail_raw = batch.get("y_fail")
    y_in_hand_raw = batch.get("y_in_hand", batch.get("y_grasped", batch.get("in_hand")))
    y_pen_pos_raw = batch.get("y_pen_pos_rel", batch.get("pen_pos_rel_norm"))
    if y_pen_pos_raw is None and "pen_pos_rel" in batch:
        y_pen_pos_raw = (batch["pen_pos_rel"].float() / 0.15).clamp(-4.0, 4.0)
    y_pen_orien_raw = batch.get("y_pen_orien", batch.get("pen_orien"))
    y_tgt_orien_raw = batch.get("y_target_orien", batch.get("target_orien"))
    y_orien_sim_raw = batch.get("y_orien_sim", batch.get("orien_sim"))

    has_pen_mask = batch.get("y_has_pen", batch.get("has_pen_mask"))
    if has_pen_mask is None and "is_decoy" in batch:
        # Mask pen_pos_rel / pen_orien only on empty-hand decoys (where in_hand == 0); keep wrong-angle decoys supervised!
        if y_in_hand_raw is not None:
            ih0 = _slice_label(y_in_hand_raw, 0, is_vec3=False).float().reshape(-1)
            is_empty_decoy = (batch["is_decoy"].float().reshape(-1) > 0.5) & (ih0 < 0.5)
            has_pen_mask = (~is_empty_decoy).float()
        else:
            has_pen_mask = 1.0 - batch["is_decoy"].float().reshape(-1)

    y_val_t = _slice_label(y_val_raw, 0, is_vec3=False) if y_val_raw is not None else None
    y_fail_t = _slice_label(y_fail_raw, 0, is_vec3=False) if y_fail_raw is not None else None
    y_ih_t = _slice_label(y_in_hand_raw, 0, is_vec3=False) if y_in_hand_raw is not None else None
    y_pos_t = _slice_label(y_pen_pos_raw, 0, is_vec3=True) if y_pen_pos_raw is not None else None
    y_po_t = _slice_label(y_pen_orien_raw, 0, is_vec3=True) if y_pen_orien_raw is not None else None
    y_to_t = _slice_label(y_tgt_orien_raw, 0, is_vec3=True) if y_tgt_orien_raw is not None else None
    y_sim_t = _slice_label(y_orien_sim_raw, 0, is_vec3=False) if y_orien_sim_raw is not None else None

    loss_aux_t, aux_info = _compute_single_step_aux_loss(
        out_t,
        y_val=y_val_t,
        y_fail=y_fail_t,
        y_in_hand=y_ih_t,
        y_pen_pos_rel=y_pos_t,
        y_pen_orien=y_po_t,
        y_target_orien=y_to_t,
        y_orien_sim=y_sim_t,
        has_pen_mask=has_pen_mask,
        include_full_critic=True,
    )

    loss_aux = loss_aux_t
    y_val_last = _slice_label(y_val_raw, -1, is_vec3=False) if (y_val_raw is not None and y_val_raw.ndim >= 2 and y_val_raw.shape[1] >= 2) else None
    y_fail_last = _slice_label(y_fail_raw, -1, is_vec3=False) if (y_fail_raw is not None and y_fail_raw.ndim >= 2 and y_fail_raw.shape[1] >= 2) else None
    y_ih_last = _slice_label(y_in_hand_raw, -1, is_vec3=False) if (y_in_hand_raw is not None and y_in_hand_raw.ndim >= 2 and y_in_hand_raw.shape[1] >= 2) else None
    y_sim_last = _slice_label(y_orien_sim_raw, -1, is_vec3=False) if (y_orien_sim_raw is not None and y_orien_sim_raw.ndim >= 2 and y_orien_sim_raw.shape[1] >= 2) else None

    if any(x is not None for x in (y_val_last, y_fail_last, y_ih_last, y_sim_last)):
        loss_aux_last, _ = _compute_single_step_aux_loss(
            out_last,
            y_val=y_val_last,
            y_fail=y_fail_last,
            y_in_hand=y_ih_last,
            y_pen_pos_rel=None,
            y_pen_orien=None,
            y_target_orien=None,
            y_orien_sim=y_sim_last,
            has_pen_mask=has_pen_mask,
            include_full_critic=True,
        )
        loss_aux = 0.65 * loss_aux_t + 0.35 * loss_aux_last

    # Optional IDM supervision (keeps full_pooled & idm_head grounded in 24-DoF finger control)
    loss_idm = Z_t.new_zeros((), dtype=torch.float32)
    if "a_idm" in out_t:
        a_step0 = action_chunk[:, 0].float()
        loss_idm = F.smooth_l1_loss(out_t["a_idm"].float(), a_step0, beta=0.2)
        loss_aux = loss_aux + w.get("idm", 0.35) * loss_idm

    # Late-stage imagined rollout critic sharpening on detached Z_vis_hat (calibrates MPC visual critics!)
    if sharpen_rollout:
        # Calibrate visual critics on predicted macro horizon (and h=8 future targets when available!)
        if any(x is not None for x in (y_val_last, y_fail_last, y_ih_last, y_sim_last)):
            out_imag = model.eval_visual_heads(Z_hat_vis[:, -1].detach())
            loss_imag, _ = _compute_single_step_aux_loss(
                out_imag,
                y_val=y_val_last,
                y_fail=y_fail_last,
                y_in_hand=y_ih_last,
                y_pen_pos_rel=None,
                y_pen_orien=None,
                y_target_orien=None,
                y_orien_sim=y_sim_last,
                has_pen_mask=has_pen_mask,
                include_full_critic=False,
            )
            loss_aux = loss_aux + 0.35 * loss_imag

        if "future_mc_return" in batch and H_h >= len(base_horizons):
            h_idx = len(base_horizons) - 1  # horizon k=8
            out_imag_h8 = model.eval_visual_heads(Z_hat_vis[:, h_idx].detach())
            loss_imag_h8, _ = _compute_single_step_aux_loss(
                out_imag_h8,
                y_val=batch["future_mc_return"][:, -1],
                y_fail=batch.get("future_fail")[:, -1] if "future_fail" in batch else None,
                y_in_hand=batch.get("future_in_hand")[:, -1] if "future_in_hand" in batch else None,
                y_pen_pos_rel=None,
                y_pen_orien=None,
                y_target_orien=None,
                y_orien_sim=batch.get("future_orien_sim")[:, -1] if "future_orien_sim" in batch else None,
                has_pen_mask=has_pen_mask,
                include_full_critic=False,
            )
            loss_aux = loss_aux + 0.25 * loss_imag_h8

    # 4. Anti-Copycat Flow-Matching Policy Loss (1.5x immediate steps k=0..3, expert-only)
    in_hand_prob_cond = out_t["pred_in_hand_prob"].detach()
    orien_sim_cond = out_t["pred_orien_sim"].detach()
    is_expert = batch.get("is_expert", torch.ones(B, device=Z_t.device, dtype=torch.float32)).float()
    phase_weight = batch.get("phase_weight", torch.ones_like(is_expert)).float()
    fm_weights = is_expert * phase_weight

    loss_fm = compute_flow_matching_loss(
        model.policy_dit,
        Z_ctx,
        action_chunk,
        fm_weights,
        in_hand_prob=in_hand_prob_cond,
        orien_sim=orien_sim_cond,
        immediate_steps=4,
        immediate_weight=1.5,
        action_is_pad=batch.get("action_is_pad"),
    )

    total = (
        w.get("jepa_fine", 1.00) * loss_jepa_fine
        + w.get("jepa_multi", 0.60) * loss_jepa_multi
        + w.get("macro", 0.50) * loss_jepa_macro
        + w.get("sigreg", 0.008) * loss_sigreg
        + w.get("sadl", 0.08) * loss_sadl
        + w.get("vicreg_var", 0.20) * loss_vicreg
        + w.get("fm", 2.50) * loss_fm
        + w.get("aux", 0.60) * loss_aux
    )

    metrics: Dict[str, float] = {
        "total": float(total.item()),
        "jepa_fine": float(loss_jepa_fine.item()),
        "jepa_multi": float(loss_jepa_multi.item()),
        "jepa_macro": float(loss_jepa_macro.item()),
        "sigreg": float(loss_sigreg.item()),
        "sadl": float(loss_sadl.item()),
        "vicreg": float(loss_vicreg.item()),
        "fm": float(loss_fm.item()),
        "aux": float(loss_aux.item()),
        "idm": float(loss_idm.item()),
        "sadl_q": float(q_v),
        "sadl_k": float(k_v),
        "cos_macro": cos_per_h.get(f"cos_h{eff_horizons[-1]}", 0.0),
    }
    metrics.update(cos_per_h)
    metrics.update(aux_info)
    return total, metrics
