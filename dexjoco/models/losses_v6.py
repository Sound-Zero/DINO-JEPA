"""Loss functions & representation health diagnostics for DexJoCo DINO-JEPA v6.1.

v6.1 Upgrades:
1. 2.5x Training Throughput (Zero Math Drift):
   - Runs frozen DINOv2 `blocks 0..7` ONCE (`forward_frozen_prefix`) across `imgs_all` + `aug_ego_t`,
     sharing `tokens_blk7` across online `model`, EMA `target_model`, and `L_inv`!
   - Shares detached predictor `prefix_kv` between `Z_hat_vis` and `Z_hat_neg` when uncheckpointed.
   - Batched 4-slot `EppsPulleySIGReg` (1 projection instead of 4), `compute_erank=False` by default
     (removes 2x per-microbatch SVDs), and ONE batched `.cpu().tolist()` sync instead of 27 `.item()` stalls!
2. T0.3 Clean vs Augmented Split:
   - Feeds `action_chunk_clean` & `static_prop_clean` (when present) strictly to JEPA predictor, `L_act_sens`,
     and `a_idm`; feeds augmented `action_chunk` & `static_prop` strictly to `policy_dit` FM loss!
3. Progress-Gated Ego Dropout (`0.05` early reach `prog < 0.25`, `0.25` manipulation) + Unified PRE-mixer
   pure-visual EMA `z_mem` simulation (`d_sim ~ U(0.90, 0.99)` + `0.03` tail noise).
4. pi0.5 Noise-Skewed `Beta(1.0, 1.5)` Flow Timesteps + Immediate-Step 1st-Diff Smoothness (`0.20`)
   + Bimanual Cross-Arm `(R - L)` Coordination Loss (`0.25`).
5. Zero-Conflict `V_vis` (`SmoothL1(V, p) + SmoothL1(dV, dp) + 2*ReLU(0.70*dp - dV)`), Progress-Calibrated
   `dV_vis` (`tanh(25 * dp)` -> exact `0.0` at terminal holds!), Dual-Branch Wrist-Primary `Fail_vis`
   (`fail_wrist_logit` NEVER sees ego-swap desync; `fail_joint_logit` masks cross-episode `ep_idx != ep_idx_rolled`!),
   and Stage 2 Multi-Scale Near-Policy Hard Counterfactuals + Stall/Corrupted `dV_vis` Calibration!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from configs.config import DexJoCoTrainConfig
except ImportError:
    from ..configs.config import DexJoCoTrainConfig


@torch.no_grad()
def effective_rank(X: torch.Tensor) -> float:
    """Compute exponential spectral entropy (effective rank) of latent matrix `X` in fp32."""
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
    """Epps-Pulley sliced isotropic Gaussian regularizer (strictly fp32, supports batched slot groups)."""

    def __init__(self, num_proj: int = 1024, t_max: float = 3.0, n_points: int = 17):
        super().__init__()
        self.num_proj = int(num_proj)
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
    def forward(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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

    @torch.amp.autocast("cuda", enabled=False)
    def forward_batched(self, Z_groups: torch.Tensor) -> torch.Tensor:
        """Compute mean SIGReg across `G` independent groups `(G, N, D)` in ONE batched projection."""
        Z32 = Z_groups.float()
        G, N, D = Z32.shape
        A = torch.randn(D, self.num_proj, device=Z32.device, dtype=torch.float32)
        A = F.normalize(A, p=2, dim=0)
        proj = torch.matmul(Z32, A)  # (G, N, P)
        xt = proj.unsqueeze(-1) * self.t.to(Z32.device)  # (G, N, P, n_points)
        re_cf = xt.cos().mean(dim=1)
        im_cf = xt.sin().mean(dim=1)
        err = (re_cf - self.phi.to(Z32.device)).square() + im_cf.square()
        return (err @ self.weights.to(Z32.device)).mean() * N


class SADLLoss(nn.Module):
    """Self-Aligned Dimensionality Loss matching pre-projector H and post-projector Z spectra (strictly fp32)."""

    def __init__(self, eps_cov: float = 0.5, gamma: float = 1e-2, tau0: float = 1e-2, eps: float = 1e-4):
        super().__init__()
        self.eps_cov = float(eps_cov)
        self.gamma = float(gamma)
        self.tau0 = float(tau0)
        self.eps = float(eps)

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return loss, q.detach(), k.detach()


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


def _get_first(batch: Dict[str, torch.Tensor], keys: Sequence[str]) -> Optional[torch.Tensor]:
    for k in keys:
        if k in batch and batch[k] is not None:
            return batch[k]
    return None


def _ensure_imagenet_norm_gpu(imgs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    shape = [1] * (imgs.ndim - 3) + [3, 1, 1]
    m = mean.view(*shape).to(device=imgs.device, dtype=torch.float32)
    s = std.view(*shape).to(device=imgs.device, dtype=torch.float32)
    if imgs.dtype == torch.uint8:
        return (imgs.float() / 255.0 - m) / s
    # Fast zero-copy check on first frame (~150 KB) avoids scanning & duplicating 300+ MB already-normalized batches!
    probe = imgs.reshape(-1, 3, imgs.shape[-2], imgs.shape[-1])[0].float()
    if bool((probe.amin() >= -1e-3) and (probe.amax() <= 1.0 + 1e-3)):
        return ((imgs.float() - m) / s).to(imgs.dtype)
    return imgs


def _build_action_dim_weights(
    bimanual: bool,
    w_pos: float,
    w_rot6d: float,
    w_finger: float,
    device: torch.device,
) -> torch.Tensor:
    arm_w = torch.cat(
        [
            torch.full((3,), float(w_pos), device=device, dtype=torch.float32),
            torch.full((6,), float(w_rot6d), device=device, dtype=torch.float32),
            torch.full((16,), float(w_finger), device=device, dtype=torch.float32),
        ],
        dim=0,
    )
    w = torch.cat([arm_w, arm_w], dim=0) if bimanual else arm_w
    return w / w.mean().clamp(min=1e-6)


def _batch_sync_scalars(tensors: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Single GPU->CPU transfer for all scalar diagnostics (eliminates 27+ per-step `.item()` stalls!)."""
    if not tensors:
        return {}
    keys = list(tensors.keys())
    stacked = torch.stack([tensors[k].detach().float().reshape(()) for k in keys]).cpu().tolist()
    return {k: float(v) for k, v in zip(keys, stacked)}


def _unpack_dexjoco_batch(
    batch: Dict[str, torch.Tensor],
    context_len: int,
    horizons: Sequence[int],
    bimanual: bool,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Tuple[int, ...],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Unpack batch cleanly supporting T0.3 clean vs augmented split (`action_chunk_clean`, `static_prop_clean`).

    Returns:
        `(imgs_ctx, imgs_fut, prop_ctx_pol, prop_ctx_jepa, action_pol, action_jepa, eff_horizons, prog_t, prog_fut)`
    """
    base_h = tuple(int(h) for h in horizons)
    H = len(base_h)

    if "imgs_ctx" in batch and "imgs_fut" in batch:
        imgs_ctx = batch["imgs_ctx"]
        imgs_fut = batch["imgs_fut"]
    else:
        imgs = _get_first(batch, ("imgs", "images", "rgb"))
        if imgs is None:
            ego = _get_first(batch, ("ego_imgs", "ego_rgb", "ego"))
            assert ego is not None, "Batch must contain `imgs` or (`imgs_ctx`, `imgs_fut`) or `ego_imgs`."
            if bimanual:
                wl = _get_first(batch, ("wrist_left_imgs", "wrist_left_rgb", "wrist_left"))
                wr = _get_first(batch, ("wrist_right_imgs", "wrist_right_rgb", "wrist_right"))
                assert wl is not None and wr is not None
                imgs = torch.stack([ego, wl, wr], dim=2)
            else:
                w = _get_first(batch, ("wrist_imgs", "wrist_rgb", "wrist"))
                assert w is not None
                imgs = torch.stack([ego, w], dim=2)
        T = imgs.shape[1]
        if T == context_len + H:
            imgs_ctx = imgs[:, :context_len]
            imgs_fut = imgs[:, context_len : context_len + H]
        elif T >= context_len + max(base_h):
            imgs_ctx = imgs[:, :context_len]
            imgs_fut = imgs[:, [context_len - 1 + h for h in base_h]]
        else:
            raise ValueError(f"Unsupported temporal length T={T} for context_len={context_len} and horizons={base_h}.")

    prop_ctx_pol = _get_first(batch, ("static_prop_ctx", "proprio_ctx"))
    if prop_ctx_pol is None:
        prop_all = _get_first(batch, ("static_prop", "proprio", "agent_pos", "state"))
        assert prop_all is not None, "Batch must contain `static_prop` / `proprio`."
        prop_ctx_pol = prop_all[:, :context_len] if prop_all.ndim == 3 else prop_all.unsqueeze(1).expand(-1, context_len, -1)

    # T0.3: Clean static proprio for JEPA predictor (fallback to augmented if not provided)
    prop_clean_all = _get_first(batch, ("static_prop_clean_ctx", "static_prop_clean"))
    if prop_clean_all is not None:
        prop_ctx_jepa = prop_clean_all[:, :context_len] if prop_clean_all.ndim == 3 else prop_clean_all.unsqueeze(1).expand(-1, context_len, -1)
    else:
        prop_ctx_jepa = prop_ctx_pol

    action_pol = _get_first(batch, ("action_chunk", "actions", "a_chunk"))
    assert action_pol is not None, "Batch must contain `action_chunk` of shape (B, 32, D_act)."
    action_jepa = _get_first(batch, ("action_chunk_clean",))
    if action_jepa is None:
        action_jepa = action_pol

    prog_t: Optional[torch.Tensor] = None
    prog_fut: Optional[torch.Tensor] = None
    if "progress_ctx" in batch or "progress_fut" in batch:
        if "progress_ctx" in batch and batch["progress_ctx"] is not None:
            pc = batch["progress_ctx"]
            prog_t = pc[:, -1] if pc.ndim >= 2 else pc
        if "progress_fut" in batch and batch["progress_fut"] is not None:
            prog_fut = batch["progress_fut"]
    else:
        prog = _get_first(batch, ("progress", "y_progress"))
        if prog is not None:
            if prog.ndim == 1:
                prog_t = prog
            elif prog.ndim == 2:
                L_p = prog.shape[1]
                if L_p == 1:
                    prog_t = prog[:, 0]
                elif L_p == 1 + H:
                    prog_t = prog[:, 0]
                    prog_fut = prog[:, 1:]
                elif L_p == context_len + H:
                    prog_t = prog[:, context_len - 1]
                    prog_fut = prog[:, context_len : context_len + H]
                elif L_p == H:
                    prog_fut = prog
                else:
                    prog_t = prog[:, min(context_len - 1, L_p - 1)]

    return imgs_ctx, imgs_fut, prop_ctx_pol, prop_ctx_jepa, action_pol, action_jepa, base_h, prog_t, prog_fut


def _temporal_smooth_noise(x: torch.Tensor) -> torch.Tensor:
    """3-tap `[0.25, 0.50, 0.25]` temporal smoothing so counterfactual action noise looks policy-realistic."""
    if x.shape[1] < 3:
        return x
    return torch.cat([x[:, :1], 0.25 * x[:, :-2] + 0.50 * x[:, 1:-1] + 0.25 * x[:, 2:], x[:, -1:]], dim=1)


def _make_counterfactual_actions(
    action_chunk: torch.Tensor,
    sigma_noise: float = 0.65,
    mode: str = "mixed",
    bimanual: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic counterfactual action chunks & normalized RMS delta `||Delta a||`.

    Modes:
    - `"mixed"`: 50% cross-sample action derangement + 50% temporally-smoothed sign-flipped/perturbed chunk.
    - `"smooth"`: temporally-smoothed near-policy Gaussian perturbation of amplitude `sigma_noise`.
    - `"tcp_miss"`: bell-shaped local-TCP `dp(3) + dR_6d(6)` miss-offset (mimics 1-2 cm grasp offset / flip).
    - `"finger_drop"`: negative ramp bias on Allegro finger joints `df(16)` (mimics premature grasp release).
    """
    B, L, D = action_chunk.shape
    device = action_chunk.device
    dtype = action_chunk.dtype
    raw_n = _temporal_smooth_noise(torch.randn_like(action_chunk))

    if mode == "smooth":
        action_neg = action_chunk + float(sigma_noise) * raw_n
    elif mode == "tcp_miss":
        t_lin = torch.linspace(0.0, 1.0, L, device=device, dtype=dtype)
        bell = torch.sin(math.pi * t_lin).clamp(min=0.15).view(1, L, 1)
        mask = torch.zeros(D, device=device, dtype=dtype)
        for arm in range(2 if bimanual else 1):
            mask[arm * 25 : arm * 25 + 9] = 1.0
        direction = torch.randn(B, 1, D, device=device, dtype=dtype)
        action_neg = action_chunk + (float(sigma_noise) * bell * direction * mask.view(1, 1, D))
    elif mode == "finger_drop":
        t_lin = torch.linspace(0.0, 1.0, L, device=device, dtype=dtype)
        ramp = (0.25 + 0.75 * t_lin).view(1, L, 1)
        mask = torch.zeros(D, device=device, dtype=dtype)
        for arm in range(2 if bimanual else 1):
            mask[arm * 25 + 9 : arm * 25 + 25] = 1.0
        bias = (-abs(float(sigma_noise)) + 0.15 * torch.randn(B, 1, D, device=device, dtype=dtype))
        action_neg = action_chunk + ramp * bias * mask.view(1, 1, D)
    else:
        noise = raw_n * float(sigma_noise)
        if B >= 2:
            rolled = action_chunk.roll(shifts=1, dims=0)
            use_roll = (torch.arange(B, device=device) % 2 == 0).view(B, 1, 1)
            flipped = -action_chunk + noise
            action_neg = torch.where(use_roll, rolled + 0.25 * noise, flipped)
        else:
            action_neg = -action_chunk + noise

    delta_a = ((action_neg.float() - action_chunk.float()).square().mean(dim=(-2, -1)) + 1e-8).sqrt()
    return action_neg, delta_a


def _simulate_episodic_mem(
    Z_vis_ctx: torch.Tensor,
    context_offsets: Sequence[int],
    decay: float,
    training: bool,
) -> torch.Tensor:
    """Simulate online PRE-mixer pure-visual EMA `z_mem` `(B, 256)` matching `mpc_v6.py` space identically."""
    B = Z_vis_ctx.shape[0]
    device = Z_vis_ctx.device
    vis_means = Z_vis_ctx.mean(dim=2).float()  # (B, T_ctx, 256) strictly PRE-mixer Z_vis!
    offs = torch.tensor(list(context_offsets), device=device, dtype=torch.float32).abs().view(1, -1, 1)
    if training:
        d_sim = torch.empty((B, 1, 1), device=device, dtype=torch.float32).uniform_(0.90, 0.99)
    else:
        d_sim = torch.full((B, 1, 1), float(decay), device=device, dtype=torch.float32)
    w_ema = d_sim.pow(offs[:, -vis_means.shape[1] :, :])
    w_ema = w_ema / w_ema.sum(dim=1, keepdim=True).clamp(min=1e-6)
    z_mem = (vis_means * w_ema).sum(dim=1)
    if training:
        z_mem = z_mem + 0.03 * torch.randn_like(z_mem)
    return z_mem.to(Z_vis_ctx.dtype)


def compute_flow_matching_loss_v6(
    policy_dit: nn.Module,
    Z_pol_ctx: torch.Tensor,
    static_prop_t: torch.Tensor,
    A_gt: torch.Tensor,
    dim_weights: torch.Tensor,
    z_mem: Optional[torch.Tensor] = None,
    action_is_pad: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    bimanual: bool = False,
    *,
    fine_wrist_grid_t: Optional[torch.Tensor] = None,
    wrist_mem_q: Optional[torch.Tensor] = None,
    ego_mem_q: Optional[torch.Tensor] = None,
    ego_plan_tokens: Optional[torch.Tensor] = None,
    prop_drop_mask: Optional[torch.Tensor] = None,
    vis_drop_mask: Optional[torch.Tensor] = None,
    fm_step_base: float = 0.35,
    fm_step_amp: float = 3.15,
    fm_step_tau: float = 5.0,
    fm_vel_weight: float = 1.50,
    fm_init_weight: float = 0.50,
) -> torch.Tensor:
    """v6.2 Flow-Matching loss: pi0.5 `Beta(1.0, 1.5)` timesteps + front-loaded temporal MSE
    + stationary 1st-diff step-velocity (`1.50` over `k=0..11`) + initial-step continuity (`0.50`)
    + bimanual `(R - L)` coordination (`0.25`)!
    """
    B, H_a, D_a = A_gt.shape
    device = A_gt.device

    # pi0.5-aligned noise-skewed timestep distribution: u ~ Beta(1.5, 1.0), tau = 0.999 * (1 - u)
    beta_dist = torch.distributions.Beta(
        torch.tensor(1.5, device=device, dtype=torch.float32),
        torch.tensor(1.0, device=device, dtype=torch.float32),
    )
    tau = (1.0 - beta_dist.sample((B,))) * 0.999

    A0 = torch.randn_like(A_gt)
    t_view = tau[:, None, None].to(A_gt.dtype)
    A_tau = (1.0 - t_view) * A0 + t_view * A_gt
    v_target = A_gt - A0
    v_pred = policy_dit(
        A_tau,
        tau,
        Z_pol_ctx,
        static_prop_t,
        z_mem=z_mem,
        fine_wrist_grid_t=fine_wrist_grid_t,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=ego_mem_q,
        ego_plan_tokens=ego_plan_tokens,
        prop_drop_mask=prop_drop_mask,
        vis_drop_mask=vis_drop_mask,
    )

    vp32 = v_pred.float()
    vt32 = v_target.float()

    # 1. Group-balanced front-loaded temporal MSE: w_step(k) = fm_step_base + fm_step_amp * exp(-k / fm_step_tau)
    dim_mse = ((vp32 - vt32).square() * dim_weights[None, None, :]).mean(dim=-1)  # (B, H_a)
    k_idx = torch.arange(H_a, device=device, dtype=torch.float32)
    step_w = float(fm_step_base) + float(fm_step_amp) * torch.exp(-k_idx / max(float(fm_step_tau), 1e-3))

    if action_is_pad is not None:
        valid_mask = (~action_is_pad.bool()).float()
        valid_w = valid_mask * step_w[None, :]
        per_sample = (dim_mse * valid_w).sum(dim=1) / valid_w.sum(dim=1).clamp(min=1e-6)
    else:
        valid_mask = None
        per_sample = (dim_mse * step_w[None, :]).sum(dim=1) / step_w.sum().clamp(min=1e-6)

    # 2. Initial-step k=0 precision continuity loss (cures O(k^2) cumulative-variance starvation!)
    if float(fm_init_weight) > 0.0:
        per_sample = per_sample + float(fm_init_weight) * dim_mse[:, 0]

    # 3. Stationary-variance 1st-diff velocity loss over k=0..11 (11 diffs)
    s_end = min(12, H_a)
    if s_end >= 2 and float(fm_vel_weight) > 0.0:
        dv_p = vp32[:, 1:s_end] - vp32[:, : s_end - 1]
        dv_t = vt32[:, 1:s_end] - vt32[:, : s_end - 1]
        sm_mse = ((dv_p - dv_t).square() * dim_weights[None, None, :]).mean(dim=-1)  # (B, s_end-1)
        if valid_mask is not None:
            sm_valid = valid_mask[:, 1:s_end] * valid_mask[:, : s_end - 1]
            sm_per_s = (sm_mse * sm_valid).sum(dim=1) / sm_valid.sum(dim=1).clamp(min=1e-6)
        else:
            sm_per_s = sm_mse.mean(dim=1)
        per_sample = per_sample + float(fm_vel_weight) * sm_per_s

    # 4. Bimanual cross-arm (R - L) relative coordination consistency (zero inference cost!)
    if bimanual and D_a == 50:
        arm_w = dim_weights[:25]
        rel_p = vp32[:, :, :25] - vp32[:, :, 25:50]
        rel_t = vt32[:, :, :25] - vt32[:, :, 25:50]
        coord_mse = ((rel_p - rel_t).square() * arm_w[None, None, :]).mean(dim=-1)  # (B, H_a)
        if valid_mask is not None:
            coord_per_s = (coord_mse * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1e-6)
        else:
            coord_per_s = coord_mse.mean(dim=1)
        per_sample = per_sample + 0.25 * coord_per_s

    if sample_weights is not None:
        sw = sample_weights.float().reshape(B)
        return (per_sample * sw).sum() / sw.sum().clamp(min=1e-6)
    return per_sample.mean()


def _v_monotonic_loss(
    v_t: torch.Tensor,
    v_fut: torch.Tensor,
    prog_t: Optional[torch.Tensor],
    prog_fut: Optional[torch.Tensor],
    dp: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-conflict progress regression + slope + margin hinge -> `(loss_total, loss_rank)`."""
    B, H_h = v_fut.shape
    loss_reg = v_t.new_zeros((), dtype=torch.float32)
    if prog_t is not None:
        loss_reg = F.smooth_l1_loss(v_t, prog_t.float().reshape(B, 1), beta=0.1)
    if prog_fut is not None:
        loss_fut = F.smooth_l1_loss(v_fut, prog_fut.float().reshape(B, H_h), beta=0.1)
        loss_reg = 0.5 * (loss_reg + loss_fut) if prog_t is not None else loss_fut

    dv_pred = v_fut - v_t
    if dp is not None:
        loss_slope = F.smooth_l1_loss(dv_pred, dp, beta=0.05)
        valid_pos = (dp > 1e-4).float()
        loss_rank = (F.relu(0.70 * dp - dv_pred) * valid_pos).sum() / valid_pos.sum().clamp(min=1e-6)
    else:
        loss_slope = v_t.new_zeros((), dtype=torch.float32)
        loss_rank = F.relu(0.02 - dv_pred).mean()
    return loss_reg + 1.0 * loss_slope + 2.0 * loss_rank, loss_rank


def _encode_early_wrist_empty_neg(
    model,
    early_wrist_imgs: torch.Tensor,
    Z_vis_t: torch.Tensor,
    img_mean: torch.Tensor,
    img_std: torch.Tensor,
    *,
    prog_t: Optional[torch.Tensor] = None,
    early_prog: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Under `no_grad`, encode ONLY active late-stage same-episode `early_wrist_imgs` & splice onto `Z_ego_t`.

    Returns `(Z_empty_sel, early_prog_sel)` with `N_sel <= B` rows (or `(None, None)` if no sample is active).
    """
    B = Z_vis_t.shape[0]
    V_w = int(model.cfg.num_wrist_views)
    ego_tokens = int(model.ego_tokens)
    w_imgs = early_wrist_imgs
    if w_imgs.ndim == 4:
        w_imgs = w_imgs.unsqueeze(1)  # (B, 1, 3, H, W)
    assert w_imgs.shape[1] == V_w, f"Expected early_wrist_imgs with V_w={V_w}, got {w_imgs.shape}"

    if prog_t is not None and early_prog is not None:
        pt = prog_t.float().reshape(B)
        ep = early_prog.float().reshape(B)
        idx = torch.nonzero((pt > 0.45) & ((pt - ep) > 0.25), as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return None, None
        w_sel = w_imgs.index_select(0, idx)
        z_ego_sel = Z_vis_t.index_select(0, idx)[:, :ego_tokens].detach()
        ep_sel: Optional[torch.Tensor] = ep.index_select(0, idx).unsqueeze(1)
    else:
        w_sel = w_imgs
        z_ego_sel = Z_vis_t[:, :ego_tokens].detach()
        ep_sel = early_prog.float().reshape(B, 1) if early_prog is not None else None

    N_sel = w_sel.shape[0]
    w_norm = _ensure_imagenet_norm_gpu(w_sel, img_mean, img_std)
    w_flat = w_norm.reshape(N_sel * V_w, *w_norm.shape[2:])

    with torch.no_grad():
        if model.vis_encoder.use_blk3_wrist:
            p7, p3 = model.vis_encoder.forward_frozen_prefix_multiscale(w_flat, apply_imagenet_norm=False)
        else:
            p7 = model.vis_encoder.forward_frozen_prefix(w_flat, apply_imagenet_norm=False)
            p3 = None
        wf28: Optional[torch.Tensor] = None
        wf16: Optional[torch.Tensor] = None
        if model.vis_encoder.use_wrist_fine_stem:
            wf28_f, wf16_f = model.vis_encoder.forward_wrist_stem(w_flat, apply_imagenet_norm=False, use_ckpt=False)
            wf28 = wf28_f.view(N_sel, V_w, wf28_f.shape[1], wf28_f.shape[2], wf28_f.shape[3])
            wf16 = wf16_f.view(N_sel, V_w, wf16_f.shape[1], wf16_f.shape[2], wf16_f.shape[3])
        w_grids = model.vis_encoder.forward_from_prefix(
            p7,
            tokens_blk3=p3,
            wrist_feat_16=wf16.reshape(N_sel * V_w, *wf16.shape[2:]) if wf16 is not None else None,
            view_type="wrist",
            use_ckpt=False,
        )
        w_grids = w_grids.view(N_sel, V_w, w_grids.shape[1], w_grids.shape[2], w_grids.shape[3])
        _, Z_wrist_early = model.projector.forward_wrist_only(w_grids, wrist_feat_28=wf28)

    return torch.cat([z_ego_sel, Z_wrist_early.detach().to(Z_vis_t.dtype)], dim=1), ep_sel


def _compute_visual_critic_losses(
    model,
    Z_vis_t: torch.Tensor,
    Z_vis_fut: torch.Tensor,
    Z_hat_neg: torch.Tensor,
    delta_a_neg: torch.Tensor,
    prog_t: Optional[torch.Tensor],
    prog_fut: Optional[torch.Tensor],
    eff_horizons: Sequence[int],
    ep_idx: Optional[torch.Tensor] = None,
    Z_hat_pos: Optional[torch.Tensor] = None,
    Z_hat_stall: Optional[torch.Tensor] = None,
    Z_empty_late: Optional[torch.Tensor] = None,
    early_prog: Optional[torch.Tensor] = None,
    tau_cf: float = 0.50,
    label_smooth: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
    """Compute v6.2 empty-hand-proof dual `V_vis`, calibrated `dV_vis`, & dual-branch wrist-primary `Fail_vis`."""
    B, H_h, N_vis, D = Z_vis_fut.shape
    ego_tokens = int(model.ego_tokens)
    device = Z_vis_t.device
    use_dual_v = bool(getattr(model.heads, "use_dual_v_vis", False))

    out_t = model.eval_visual_heads(Z_vis_t, Z_t2=Z_vis_fut[:, 0])
    out_fut = model.eval_visual_heads(Z_vis_fut.reshape(B * H_h, N_vis, D))
    V_t = out_t["V_vis"].float()                      # (B, 1)
    V_fut = out_fut["V_vis"].float().reshape(B, H_h)  # (B, H_h)

    if prog_t is not None and prog_fut is not None:
        dp: Optional[torch.Tensor] = (prog_fut.float().reshape(B, H_h) - prog_t.float().reshape(B, 1)).clamp(min=0.0)
    else:
        dp = None

    # 1. Zero-Conflict V_vis (dual V_wrist + V_joint + fused softmin in v6.2!)
    if use_dual_v:
        Vw_t = out_t["V_wrist"].float()
        Vw_fut = out_fut["V_wrist"].float().reshape(B, H_h)
        Vj_t = out_t["V_joint"].float()
        Vj_fut = out_fut["V_joint"].float().reshape(B, H_h)
        lv_w, rank_w = _v_monotonic_loss(Vw_t, Vw_fut, prog_t, prog_fut, dp)
        lv_j, rank_j = _v_monotonic_loss(Vj_t, Vj_fut, prog_t, prog_fut, dp)
        lv_f, _ = _v_monotonic_loss(V_t, V_fut, prog_t, prog_fut, dp)
        loss_v_prog = 0.45 * lv_w + 0.45 * lv_j + 0.10 * lv_f
        loss_v_rank = 0.5 * (rank_w + rank_j)
    else:
        loss_v_prog, loss_v_rank = _v_monotonic_loss(V_t, V_fut, prog_t, prog_fut, dp)

    # Stage 2 sharpening on detached true-action imagined rollouts Z_hat_pos
    if Z_hat_pos is not None:
        out_pos = model.eval_visual_heads(Z_hat_pos.reshape(B * H_h, N_vis, D))
        if use_dual_v:
            Vw_pos = out_pos["V_wrist"].float().reshape(B, H_h)
            Vj_pos = out_pos["V_joint"].float().reshape(B, H_h)
            V_pos = out_pos["V_vis"].float().reshape(B, H_h)
            if prog_fut is not None:
                pf = prog_fut.float().reshape(B, H_h)
                loss_v_prog = loss_v_prog + 0.25 * F.smooth_l1_loss(Vw_pos, pf, beta=0.1) + 0.25 * F.smooth_l1_loss(
                    Vj_pos, pf, beta=0.1
                )
            if dp is not None:
                valid_pos = (dp > 1e-4).float()
                denom_vp = valid_pos.sum().clamp(min=1e-6)
                for vp_cur, vt_cur in ((Vw_pos, Vw_t.detach()), (Vj_pos, Vj_t.detach()), (V_pos, V_t.detach())):
                    dv_p = vp_cur - vt_cur
                    loss_v_prog = loss_v_prog + (1.0 / 3.0) * (
                        0.5 * F.smooth_l1_loss(dv_p, dp, beta=0.05) + (F.relu(0.70 * dp - dv_p) * valid_pos).sum() / denom_vp
                    )
        else:
            V_pos = out_pos["V_vis"].float().reshape(B, H_h)
            if prog_fut is not None:
                loss_v_prog = loss_v_prog + 0.5 * F.smooth_l1_loss(V_pos, prog_fut.float().reshape(B, H_h), beta=0.1)
            if dp is not None:
                dv_pos_p = V_pos - V_t.detach()
                loss_v_prog = loss_v_prog + 0.5 * F.smooth_l1_loss(dv_pos_p, dp, beta=0.05) + (
                    F.relu(0.70 * dp - dv_pos_p) * (dp > 1e-4).float()
                ).sum() / (dp > 1e-4).float().sum().clamp(min=1e-6)
    else:
        out_pos = None

    # 2. Progress-Calibrated dV_vis: y_dv = tanh(25 * dp) (0.0 at terminal holds, reversed -y_dv!)
    vt_exp = out_t["vis_pooled"].unsqueeze(1).expand(B, H_h, D).reshape(B * H_h, D)
    wt_exp = out_t["wrist_pooled"].unsqueeze(1).expand(B, H_h, D).reshape(B * H_h, D)
    vf_flat = out_fut["vis_pooled"]
    wf_flat = out_fut["wrist_pooled"]

    dv_fwd = model.heads.eval_delta_v_from_pooled(vt_exp, wt_exp, vf_flat, wf_flat).float()
    dv_rev = model.heads.eval_delta_v_from_pooled(vf_flat, wf_flat, vt_exp, wt_exp).float()
    dv_stall = model.heads.eval_delta_v_from_pooled(
        out_t["vis_pooled"], out_t["wrist_pooled"], out_t["vis_pooled"], out_t["wrist_pooled"]
    ).float()

    if dp is not None:
        y_dv = torch.tanh(25.0 * dp).reshape(B * H_h, 1)
    else:
        h_t = torch.tensor(list(eff_horizons), device=device, dtype=torch.float32)
        y_dv = torch.tanh(1.5 * h_t / 16.0).unsqueeze(0).expand(B, H_h).reshape(B * H_h, 1)

    loss_dv_fwd = F.smooth_l1_loss(dv_fwd, y_dv, beta=0.2)
    loss_dv_rev = F.smooth_l1_loss(dv_rev, -y_dv, beta=0.2)
    loss_dv_stall = dv_stall.square().mean()
    loss_dv = 0.5 * (loss_dv_fwd + loss_dv_rev) + 0.25 * loss_dv_stall

    if out_pos is not None:
        dv_pos_fwd = model.heads.eval_delta_v_from_pooled(
            vt_exp.detach(), wt_exp.detach(), out_pos["vis_pooled"], out_pos["wrist_pooled"]
        ).float()
        dv_pos_rev = model.heads.eval_delta_v_from_pooled(
            out_pos["vis_pooled"], out_pos["wrist_pooled"], vt_exp.detach(), wt_exp.detach()
        ).float()
        loss_dv = loss_dv + 0.35 * 0.5 * (
            F.smooth_l1_loss(dv_pos_fwd, y_dv, beta=0.2) + F.smooth_l1_loss(dv_pos_rev, -y_dv, beta=0.2)
        )

    # Optional Stage 2 physical zero-motion stall rollout calibration: dV_vis(Z_t, Z_hat_stall) -> 0.0!
    if Z_hat_stall is not None:
        H_st = Z_hat_stall.shape[1]
        out_st = model.eval_visual_heads(Z_hat_stall.detach().reshape(B * H_st, N_vis, D))
        vt_st = out_t["vis_pooled"].detach().unsqueeze(1).expand(B, H_st, D).reshape(B * H_st, D)
        wt_st = out_t["wrist_pooled"].detach().unsqueeze(1).expand(B, H_st, D).reshape(B * H_st, D)
        dv_imag_stall = model.heads.eval_delta_v_from_pooled(
            vt_st, wt_st, out_st["vis_pooled"], out_st["wrist_pooled"]
        ).float()
        loss_dv = loss_dv + 0.25 * F.smooth_l1_loss(dv_imag_stall, torch.zeros_like(dv_imag_stall), beta=0.15)

    # 3. Dual-Branch Wrist-Primary Fail_vis (0.02 label smoothing; wrist head NEVER sees ego-swap desync!)
    y_safe_val = float(label_smooth)
    y_neg_max = 1.0 - float(label_smooth)

    fw_exp = torch.cat([out_t["Fail_wrist_logit"].float(), out_fut["Fail_wrist_logit"].float()], dim=0)
    fj_exp = torch.cat([out_t["Fail_joint_logit"].float(), out_fut["Fail_joint_logit"].float()], dim=0)
    loss_fw_exp = F.binary_cross_entropy_with_logits(fw_exp, torch.full_like(fw_exp, y_safe_val))
    loss_fj_exp = F.binary_cross_entropy_with_logits(fj_exp, torch.full_like(fj_exp, y_safe_val))

    if out_pos is not None:
        fw_pos = out_pos["Fail_wrist_logit"].float()
        fj_pos = out_pos["Fail_joint_logit"].float()
        loss_fw_exp = 0.65 * loss_fw_exp + 0.35 * F.binary_cross_entropy_with_logits(
            fw_pos, torch.full_like(fw_pos, y_safe_val)
        )
        loss_fj_exp = 0.65 * loss_fj_exp + 0.35 * F.binary_cross_entropy_with_logits(
            fj_pos, torch.full_like(fj_pos, y_safe_val)
        )

    # Counterfactual action rollouts supervise BOTH wrist_head & joint_head!
    H_neg = Z_hat_neg.shape[1]
    out_cf = model.eval_visual_heads(Z_hat_neg.detach().reshape(B * H_neg, N_vis, D))
    y_cf = (delta_a_neg.float() / float(tau_cf)).clamp(0.30, y_neg_max).unsqueeze(1).expand(B, H_neg).reshape(B * H_neg, 1)
    loss_fw_cf = F.binary_cross_entropy_with_logits(out_cf["Fail_wrist_logit"].float(), y_cf)
    loss_fj_cf = F.binary_cross_entropy_with_logits(out_cf["Fail_joint_logit"].float(), y_cf)

    # Cross-episode desync supervises `fail_joint_logit` ONLY (masked strictly to `ep_idx != ep_idx_rolled`!)
    Z_t_det = Z_vis_t.detach()
    if B >= 2:
        wrist_other = Z_t_det[:, ego_tokens:].roll(shifts=1, dims=0)
        if ep_idx is not None:
            ep_flat = ep_idx.reshape(B)
            valid_desync = (ep_flat != ep_flat.roll(shifts=1, dims=0)).float().unsqueeze(1)
        else:
            valid_desync = torch.ones((B, 1), device=device, dtype=torch.float32)
    else:
        wrist_other = -Z_t_det[:, ego_tokens:] + 0.5 * torch.randn_like(Z_t_det[:, ego_tokens:])
        valid_desync = torch.ones((B, 1), device=device, dtype=torch.float32)

    Z_desync = torch.cat([Z_t_det[:, :ego_tokens], wrist_other], dim=1)
    out_desync = model.eval_visual_heads(Z_desync)
    bce_desync = F.binary_cross_entropy_with_logits(
        out_desync["Fail_joint_logit"].float(),
        torch.full_like(out_desync["Fail_joint_logit"].float(), y_neg_max),
        reduction="none",
    )
    loss_fj_desync = (bce_desync * valid_desync).sum() / valid_desync.sum().clamp(min=1.0)

    # v6.2: Cross-episode desync V_joint cap <= min(prog_t, prog_other) + 0.05 (reuses out_desync, zero extra fwd!)
    if use_dual_v and prog_t is not None and B >= 2:
        pt_col = prog_t.float().reshape(B, 1)
        p_min = torch.minimum(pt_col, pt_col.roll(shifts=1, dims=0))
        v_desync_cap = F.relu(out_desync["V_joint"].float() - (p_min + 0.05)).square()
        loss_v_desync = (v_desync_cap * valid_desync).sum() / valid_desync.sum().clamp(min=1.0)
        loss_v_prog = loss_v_prog + 0.50 * loss_v_desync

    # v6.2: Same-episode (ego_late, wrist_early) empty-hand negative (or in-batch low-prog wrist fallback!)
    loss_v_empty = Z_vis_t.new_zeros((), dtype=torch.float32)
    loss_fj_empty = Z_vis_t.new_zeros((), dtype=torch.float32)
    if use_dual_v and prog_t is not None:
        pt_col = prog_t.float().reshape(B, 1)
        if Z_empty_late is not None and early_prog is not None:
            N_emp = Z_empty_late.shape[0]
            ep_col = early_prog.float().reshape(N_emp, 1)
            out_empty = model.eval_visual_heads(Z_empty_late)
            if N_emp == B:
                late_mask = ((pt_col > 0.45) & ((pt_col - ep_col) > 0.25)).float()
                denom_e = late_mask.sum().clamp(min=1.0)
                loss_v_empty = (F.relu(out_empty["V_joint"].float() - (ep_col + 0.05)).square() * late_mask).sum() / denom_e
                bce_empty = F.binary_cross_entropy_with_logits(
                    out_empty["Fail_joint_logit"].float(),
                    torch.full_like(out_empty["Fail_joint_logit"].float(), 0.95),
                    reduction="none",
                )
                loss_fj_empty = (bce_empty * late_mask).sum() / denom_e
            else:
                loss_v_empty = F.relu(out_empty["V_joint"].float() - (ep_col + 0.05)).square().mean()
                loss_fj_empty = F.binary_cross_entropy_with_logits(
                    out_empty["Fail_joint_logit"].float(),
                    torch.full_like(out_empty["Fail_joint_logit"].float(), 0.95),
                )
        elif B >= 4:
            # In-batch fallback: pair each sample's ego with sorted lowest-progress wrist in batch when delta_prog > 0.35
            low_idx = torch.argsort(pt_col.squeeze(1))
            ep_col = pt_col[low_idx]
            late_mask = ((pt_col > 0.45) & ((pt_col - ep_col) > 0.35)).float()
            z_emp = torch.cat([Z_t_det[:, :ego_tokens], Z_t_det[low_idx, ego_tokens:]], dim=1)
            out_empty = model.eval_visual_heads(z_emp)
            loss_v_empty = (F.relu(out_empty["V_joint"].float() - (ep_col + 0.05)).square() * late_mask).sum() / late_mask.sum().clamp(min=1.0)
            bce_empty = F.binary_cross_entropy_with_logits(
                out_empty["Fail_joint_logit"].float(),
                torch.full_like(out_empty["Fail_joint_logit"].float(), 0.95),
                reduction="none",
            )
            loss_fj_empty = (bce_empty * late_mask).sum() / late_mask.sum().clamp(min=1.0)
        loss_v_prog = loss_v_prog + 0.80 * loss_v_empty

    loss_fail_wrist = loss_fw_exp + 0.85 * loss_fw_cf
    loss_fail_joint = loss_fj_exp + 0.65 * loss_fj_cf + 0.50 * loss_fj_desync + 0.35 * loss_fj_empty
    loss_fail = 0.70 * loss_fail_wrist + 0.30 * loss_fail_joint

    diag_t: Dict[str, torch.Tensor] = {
        "v_prog": loss_v_prog.detach(),
        "v_rank": loss_v_rank.detach(),
        "v_empty": loss_v_empty.detach(),
        "dv_delta": loss_dv.detach(),
        "dv_fwd_mean": dv_fwd.detach().mean(),
        "dv_rev_mean": dv_rev.detach().mean(),
        "dv_stall_abs": dv_stall.detach().abs().mean(),
        "fail_aux": loss_fail.detach(),
        "fail_exp_prob": torch.sigmoid(0.75 * fw_exp.detach() + 0.25 * fj_exp.detach()).mean(),
        "fail_cf_prob": out_cf["Fail_vis"].detach().mean(),
        "fail_desync_prob": out_desync["Fail_vis"].detach().mean(),
    }
    return loss_v_prog, loss_dv, loss_fail, out_t, diag_t, out_pos


def compute_stage1_loss(
    model,
    batch: Dict[str, torch.Tensor],
    sigreg_fn: EppsPulleySIGReg,
    sadl_fn: SADLLoss,
    target_model=None,
    aug_ego_imgs: Optional[torch.Tensor] = None,
    cfg: Optional[DexJoCoTrainConfig] = None,
    tcfg: Optional[DexJoCoTrainConfig] = None,
    weights: Optional[Dict[str, float]] = None,
    step: int = 0,
    compute_erank: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Stage 1 DexJoCo DINO-JEPA v6.1 loss with shared frozen DINOv2 prefix & zero math drift."""
    del step
    train_cfg = cfg or tcfg or DexJoCoTrainConfig()
    w = dict(train_cfg.loss_weights)
    if weights:
        w.update(weights)

    ctx_len = int(model.cfg.context_len)
    horizons = tuple(model.cfg.jepa_horizons)
    bimanual = bool(model.cfg.bimanual)
    n_vis = int(model.num_vis_tokens)
    ego_tokens = int(model.ego_tokens)

    (
        imgs_ctx,
        imgs_fut,
        prop_ctx_pol,
        prop_ctx_jepa,
        action_pol,
        action_jepa,
        eff_horizons,
        prog_t,
        prog_fut,
    ) = _unpack_dexjoco_batch(batch, context_len=ctx_len, horizons=horizons, bimanual=bimanual)
    B = imgs_ctx.shape[0]
    H_h = len(eff_horizons)
    device = imgs_ctx.device

    img_mean = model.vis_encoder.img_mean
    img_std = model.vis_encoder.img_std
    # Zero-copy fast path when batch["imgs"] is already contiguous (B, ctx_len + H_h, V, 3, H, W)
    raw_imgs_full = batch.get("imgs")
    if (
        raw_imgs_full is not None
        and "imgs_ctx" not in batch
        and raw_imgs_full.ndim == 6
        and raw_imgs_full.shape[1] == (ctx_len + H_h)
    ):
        imgs_all = _ensure_imagenet_norm_gpu(raw_imgs_full, img_mean, img_std)
    else:
        imgs_all = _ensure_imagenet_norm_gpu(torch.cat([imgs_ctx, imgs_fut], dim=1), img_mean, img_std)
    T_all = imgs_all.shape[1]
    V = imgs_all.shape[2]

    # Resolve aug_ego_t for L_inv BEFORE running shared frozen DINOv2 prefix!
    aug_ego = aug_ego_imgs if aug_ego_imgs is not None else _get_first(
        batch, ("aug_ego_imgs", "ego_imgs_aug2", "ego_view2", "ego_aug")
    )
    if aug_ego is not None:
        if aug_ego.ndim == 5:
            t_idx_ego = (ctx_len - 1) if aug_ego.shape[1] >= ctx_len else -1
            aug_ego = aug_ego[:, t_idx_ego]
        aug_ego_norm: Optional[torch.Tensor] = _ensure_imagenet_norm_gpu(aug_ego, img_mean, img_std)
    else:
        aug_ego_norm = None

    # 1. SHARED FROZEN DINOv2 PREFIX (blocks 0..7 + free blk3 tap!) — ONE batched pass for online, EMA, & L_inv!
    n_main = B * T_all * V
    imgs_flat = imgs_all.reshape(n_main, *imgs_all.shape[3:])
    prefix_in = torch.cat([imgs_flat, aug_ego_norm], dim=0) if aug_ego_norm is not None else imgs_flat
    if model.vis_encoder.use_blk3_wrist:
        prefix_cat, prefix_blk3_cat = model.vis_encoder.forward_frozen_prefix_multiscale(
            prefix_in, apply_imagenet_norm=False
        )
        prefix_raw = prefix_cat[:n_main]
        prefix_blk3_all: Optional[torch.Tensor] = prefix_blk3_cat[:n_main].view(
            B, T_all, V, prefix_blk3_cat.shape[1], prefix_blk3_cat.shape[2]
        )
        prefix_aug_ego: Optional[torch.Tensor] = prefix_cat[n_main:] if aug_ego_norm is not None else None
        del prefix_cat, prefix_blk3_cat
    else:
        prefix_cat = model.vis_encoder.forward_frozen_prefix(prefix_in, apply_imagenet_norm=False)
        prefix_raw = prefix_cat[:n_main]
        prefix_blk3_all = None
        prefix_aug_ego = prefix_cat[n_main:] if aug_ego_norm is not None else None
        del prefix_cat
    prefix_all = prefix_raw.view(B, T_all, V, prefix_raw.shape[1], prefix_raw.shape[2])
    del prefix_in, imgs_flat, prefix_raw

    # v6.2: When EMA `target_model` is provided, online `model` encodes `ctx_len` (4) frames with grad,
    # while `target_model` encodes `H_h` (4) future frames under `no_grad` (2x faster online visual bwd & -3.5 GiB!).
    V_w = V - 1
    T_online = ctx_len if target_model is not None else T_all
    wf28_on: Optional[torch.Tensor] = None
    wf16_on: Optional[torch.Tensor] = None
    if model.vis_encoder.use_wrist_fine_stem and V_w > 0:
        w_in_flat = imgs_all[:, :T_online, 1:].reshape(B * T_online * V_w, *imgs_all.shape[3:])
        wf28_f, wf16_f = model.vis_encoder.forward_wrist_stem(w_in_flat, apply_imagenet_norm=False)
        wf28_on = wf28_f.view(B * T_online, V_w, wf28_f.shape[1], wf28_f.shape[2], wf28_f.shape[3])
        wf16_on = wf16_f.view(B * T_online, V_w, wf16_f.shape[1], wf16_f.shape[2], wf16_f.shape[3])

    H_vis_flat, Z_vis_flat, grids_flat = model.encode_visual_from_prefix(
        prefix_all[:, :T_online].reshape(B * T_online, V, prefix_all.shape[3], prefix_all.shape[4]),
        prefix_blk3=(
            prefix_blk3_all[:, :T_online].reshape(B * T_online, V, prefix_blk3_all.shape[3], prefix_blk3_all.shape[4])
            if prefix_blk3_all is not None
            else None
        ),
        wrist_feat_16=wf16_on,
        wrist_feat_28=wf28_on,
        return_grids=True,
    )
    H_vis_on = H_vis_flat.reshape(B, T_online, n_vis, -1)
    Z_vis_on = Z_vis_flat.reshape(B, T_online, n_vis, -1)
    Z_vis_ctx = Z_vis_on[:, :ctx_len]
    Z_vis_t = Z_vis_ctx[:, -1]

    fine_wrist_grid_t: Optional[torch.Tensor] = None
    if bool(getattr(model.cfg, "use_fine_wrist_kv", False)) and V_w > 0:
        grids_on = grids_flat.reshape(B, T_online, V, *grids_flat.shape[2:])
        fine_wrist_grid_t = grids_on[:, ctx_len - 1, 1:]  # (B, V_w, 16, 16, 384)
    del grids_flat, wf28_on, wf16_on

    # T0.3: Clean static proprio for JEPA predictor vs augmented static proprio for Policy DiT (ZERO velocity!)
    prop_jepa_static = prop_ctx_jepa[..., : model.cfg.static_dim]
    prop_pol_static = prop_ctx_pol[..., : model.cfg.static_dim]
    H_prop_flat, Z_prop_flat = model.projector.forward_static_prop(
        prop_jepa_static.reshape(B * ctx_len, model.cfg.static_dim)
    )
    H_prop_ctx = H_prop_flat.reshape(B, ctx_len, model.num_arms, -1)
    Z_prop_ctx = Z_prop_flat.reshape(B, ctx_len, model.num_arms, -1)
    Z_jepa_ctx = torch.cat([Z_vis_ctx, Z_prop_ctx.to(Z_vis_ctx.dtype)], dim=2)

    # Progress-gated Stochastic Ego View-Dropout (early reach prog < 0.25 -> 0.05; manipulation -> 0.25!)
    if model.training and (model.cfg.ego_dropout_prob > 0.0 or getattr(model.cfg, "ego_dropout_early_prob", 0.0) > 0.0):
        p_late = float(model.cfg.ego_dropout_prob)
        p_early = float(getattr(model.cfg, "ego_dropout_early_prob", p_late))
        if prog_t is not None:
            p_drop = torch.where(prog_t.float().reshape(B) < 0.25, p_early, p_late)
        else:
            p_drop = torch.full((B,), p_late, device=device, dtype=torch.float32)
        seq_drop = torch.rand(B, device=device) < p_drop
        flat_drop: Optional[torch.Tensor] = seq_drop.unsqueeze(1).expand(B, ctx_len).reshape(B * ctx_len)
    else:
        flat_drop = None

    # v6.2: ONE TIED prop_drop_mask (shared across wrist_film_mlp & policy_dit!) + mutually exclusive vis_drop_mask!
    if model.training:
        p_prop = float(getattr(model.cfg, "policy_prop_drop_prob", 0.0))
        p_vis = float(getattr(model.cfg, "vis_drop_prob", 0.0))
        u_drop = torch.rand(B, device=device)
        seq_pdrop: Optional[torch.Tensor] = (u_drop < p_prop) if p_prop > 0.0 else None
        seq_vdrop: Optional[torch.Tensor] = (
            ((u_drop >= p_prop) & (u_drop < (p_prop + p_vis))) if p_vis > 0.0 else None
        )
        flat_pdrop: Optional[torch.Tensor] = (
            seq_pdrop.unsqueeze(1).expand(B, ctx_len).reshape(B * ctx_len) if seq_pdrop is not None else None
        )
    else:
        seq_pdrop = None
        seq_vdrop = None
        flat_pdrop = None

    Z_pol_flat = model.projector.forward_policy_context(
        Z_vis_ctx.reshape(B * ctx_len, n_vis, -1),
        prop_pol_static.reshape(B * ctx_len, model.cfg.static_dim),
        Z_prop=Z_prop_flat,
        ego_drop_mask=flat_drop,
        apply_ego_dropout=False,
        prop_drop_mask=flat_pdrop,
    )
    Z_pol_ctx = Z_pol_flat.reshape(B, ctx_len, model.num_latent_tokens, -1)

    # 2. Strict EMA stop-grad target encoder reusing ALREADY-COMPUTED frozen prefixes!
    if target_model is not None:
        with torch.no_grad():
            pref_fut = prefix_all[:, ctx_len:].reshape(B * H_h, V, prefix_all.shape[3], prefix_all.shape[4])
            pref_fut_3 = (
                prefix_blk3_all[:, ctx_len:].reshape(B * H_h, V, prefix_blk3_all.shape[3], prefix_blk3_all.shape[4])
                if prefix_blk3_all is not None
                else None
            )
            ema_w28: Optional[torch.Tensor] = None
            ema_w16: Optional[torch.Tensor] = None
            if target_model.vis_encoder.use_wrist_fine_stem and V_w > 0:
                wf_fut_in = imgs_all[:, ctx_len:, 1:].reshape(B * H_h * V_w, *imgs_all.shape[3:])
                ew28, ew16 = target_model.vis_encoder.forward_wrist_stem(
                    wf_fut_in, apply_imagenet_norm=False, use_ckpt=False
                )
                ema_w28 = ew28.view(B * H_h, V_w, ew28.shape[1], ew28.shape[2], ew28.shape[3])
                ema_w16 = ew16.view(B * H_h, V_w, ew16.shape[1], ew16.shape[2], ew16.shape[3])
            _, Z_tgt_flat = target_model.encode_visual_from_prefix(
                pref_fut,
                prefix_blk3=pref_fut_3,
                wrist_feat_16=ema_w16,
                wrist_feat_28=ema_w28,
                use_ckpt=False,
            )
            Z_tgt_vis = Z_tgt_flat.reshape(B, H_h, n_vis, -1)
            Z_vis_fut = Z_tgt_vis
    else:
        Z_vis_fut = Z_vis_on[:, ctx_len:]
        Z_tgt_vis = Z_vis_fut.detach()

    # 3. Wrist-Prioritized Multi-Horizon JEPA Loss (2.0x wrist, 0.5x ego) strictly on CLEAN actions!
    Z_ctx_in = 0.15 * Z_jepa_ctx + 0.85 * Z_jepa_ctx.detach()
    Z_hat_vis, pred_prefix_kvs = model.predict_multi_horizon(
        Z_ctx_in, action_jepa, horizons=eff_horizons, return_prefix_kvs=True
    )

    tok_w = torch.full((n_vis,), 2.0, device=device, dtype=torch.float32)
    tok_w[:ego_tokens] = 0.5
    tok_w = tok_w / tok_w.mean().clamp(min=1e-6)

    jepa_losses: List[torch.Tensor] = []
    cos_tensors: Dict[str, torch.Tensor] = {}
    for hi, k in enumerate(eff_horizons):
        zp = Z_hat_vis[:, hi].float()
        zt = Z_tgt_vis[:, hi].float()
        l1_tok = F.smooth_l1_loss(zp, zt, beta=0.5, reduction="none").mean(dim=-1)
        cos_tok = F.cosine_similarity(zp, zt, dim=-1)
        jepa_losses.append(((l1_tok + 0.5 * (1.0 - cos_tok)) * tok_w[None, :]).mean())
        cos_tensors[f"cos_h{k}"] = cos_tok.detach().mean()

    loss_jepa_fine = jepa_losses[0]
    mid_idxs = list(range(1, max(1, H_h - 1)))
    loss_jepa_multi = torch.stack([jepa_losses[i] for i in mid_idxs]).mean() if mid_idxs else loss_jepa_fine
    loss_jepa_macro = jepa_losses[-1]

    # 4. Action-Sensitivity Counterfactual Hinge Loss L_act_sens (reuses detached `pred_prefix_kvs`!)
    action_neg, delta_a_neg = _make_counterfactual_actions(action_jepa, sigma_noise=0.65, mode="mixed", bimanual=bimanual)
    sens_h_idxs = (min(1, H_h - 1), H_h - 1) if H_h >= 2 else (0,)
    sens_horizons = tuple(eff_horizons[i] for i in sens_h_idxs)
    Z_hat_neg = model.predict_multi_horizon(
        Z_jepa_ctx.detach(),
        action_neg,
        horizons=sens_horizons,
        precomputed_prefix_kvs=pred_prefix_kvs,
    )
    Z_hat_true_sel = Z_hat_vis[:, list(sens_h_idxs)].detach()

    d_sens_tok = (Z_hat_true_sel.float() - Z_hat_neg.float()).square().mean(dim=-1)
    d_sens = ((d_sens_tok * tok_w[None, None, :]).mean(dim=-1) + 1e-8).sqrt()
    sens_margin = (0.35 * delta_a_neg).clamp(0.10, 0.60).unsqueeze(1)
    loss_act_sens = F.relu(sens_margin - d_sens).mean()

    # 5. Self-Supervised View-Invariance Loss L_inv (reuses ALREADY-COMPUTED frozen prefixes!)
    if prefix_aug_ego is not None:
        _, Z_ego_aug = model.encode_ego_from_prefix(prefix_aug_ego)
        z_ego_aug_pool = model.heads.pool_ego(Z_ego_aug).float()

        if target_model is not None:
            with torch.no_grad():
                _, Z_ego_ema = target_model.encode_ego_from_prefix(prefix_all[:, ctx_len - 1, 0], use_ckpt=False)
                z_ego_tgt_pool = target_model.heads.pool_ego(Z_ego_ema).float()
        else:
            z_ego_tgt_pool = model.heads.pool_ego(Z_vis_t[:, :ego_tokens]).detach().float()

        loss_view_inv = (
            1.0 - F.cosine_similarity(z_ego_aug_pool, z_ego_tgt_pool, dim=-1).mean()
            + 0.5 * F.smooth_l1_loss(z_ego_aug_pool, z_ego_tgt_pool, beta=0.5)
        )
    else:
        loss_view_inv = Z_vis_t.new_zeros((), dtype=torch.float32)

    # 6. Strictly fp32 Anti-Collapse Regularizers (batched 4-slot SIGReg + SADL + VICReg)
    Z_vis_mean = Z_vis_on.mean(dim=2)
    H_vis_mean = H_vis_on.mean(dim=2)
    Z_wrist_mean = Z_vis_on[:, :, ego_tokens:].mean(dim=2)
    Z_prop_mean = Z_prop_ctx.mean(dim=2)
    H_prop_mean = H_prop_ctx.mean(dim=2)

    sig_v, d0_v = sigreg_fn(Z_vis_mean)
    sig_w, _ = sigreg_fn(Z_wrist_mean)
    sig_p, d0_p = sigreg_fn(Z_prop_mean)
    slot_ids = torch.randperm(n_vis, device=device)[:4]
    Z_slots_batched = Z_vis_on.index_select(2, slot_ids).permute(2, 0, 1, 3).reshape(4, B * T_online, -1)
    sig_slots = sigreg_fn.forward_batched(Z_slots_batched)
    loss_sigreg = sig_v + 0.5 * sig_w + 0.3 * sig_p + 0.5 * sig_slots

    sadl_v, q_v, k_v = sadl_fn(H_vis_mean, Z_vis_mean, sig_v, d0_v)
    sadl_p, _, _ = sadl_fn(H_prop_mean, Z_prop_mean, sig_p, d0_p)
    loss_sadl = sadl_v + 0.3 * sadl_p
    loss_vicreg = 0.6 * compute_vicreg_loss(Z_vis_mean) + 0.4 * compute_vicreg_loss(Z_wrist_mean)

    # 7. Label-Free Pure-Visual Critics (v6.2 Empty-Hand-Proof Dual V_vis, Calibrated dV_vis, Dual Fail_vis) + IDM
    Z_empty_late: Optional[torch.Tensor] = None
    early_prog_eff: Optional[torch.Tensor] = batch.get("early_progress")
    early_wrist_imgs = batch.get("early_wrist_imgs")
    if early_wrist_imgs is not None and early_prog_eff is not None and bool(getattr(model.heads, "use_dual_v_vis", False)):
        Z_empty_late, early_prog_eff = _encode_early_wrist_empty_neg(
            model, early_wrist_imgs, Z_vis_t, img_mean, img_std, prog_t=prog_t, early_prog=early_prog_eff
        )

    loss_v_prog, loss_dv, loss_fail, out_t, critic_t, _ = _compute_visual_critic_losses(
        model=model,
        Z_vis_t=Z_vis_t,
        Z_vis_fut=Z_vis_fut,
        Z_hat_neg=Z_hat_neg,
        delta_a_neg=delta_a_neg,
        prog_t=prog_t,
        prog_fut=prog_fut,
        eff_horizons=eff_horizons,
        ep_idx=batch.get("ep_idx"),
        Z_hat_pos=None,
        Z_hat_stall=None,
        Z_empty_late=Z_empty_late,
        early_prog=early_prog_eff,
        label_smooth=0.02,
    )

    dim_w = _build_action_dim_weights(bimanual, train_cfg.w_pos, train_cfg.w_rot6d, train_cfg.w_finger, device=device)
    a_idm_tgt = action_jepa[:, : min(2, action_jepa.shape[1])].float().mean(dim=1)
    loss_idm = (F.smooth_l1_loss(out_t["a_idm"].float(), a_idm_tgt, beta=0.2, reduction="none") * dim_w[None, :]).mean()

    # 8. v6.2 Flow-Matching Loss (front-loaded + stationary vel + fine wrist KV + 3-scale quadrant mem + tied drops!)
    z_mem = batch.get("z_mem")
    if z_mem is None and bool(model.cfg.use_episodic_mem):
        z_mem = _simulate_episodic_mem(
            Z_vis_ctx,
            context_offsets=model.cfg.context_offsets,
            decay=float(model.cfg.episodic_mem_decay),
            training=model.training,
        )

    wrist_mem_q = batch.get("wrist_mem_q")
    if wrist_mem_q is None and bool(getattr(model.cfg, "use_quadrant_wrist_mem", False)) and V_w > 0:
        # Clean causal 3-scale fallback from frozen blk7 context frames if dataset did not precompute wrist_mem_q
        with torch.no_grad():
            q_ctx = model.vis_encoder.extract_wrist_quadrants(prefix_all[:, :ctx_len, 1:])  # (B, ctx_len, V_w, 4, 384)
            offs = torch.tensor(list(model.cfg.context_offsets), device=device, dtype=torch.float32).abs()
            gammas = tuple(float(g) for g in getattr(model.cfg, "quadrant_mem_gammas", (0.960, 0.990, 0.997)))
            q_scales = []
            for g_val in gammas:
                wg = torch.pow(torch.tensor(g_val, device=device, dtype=torch.float32), offs)
                wg = (wg / wg.sum().clamp(min=1e-6)).view(1, ctx_len, 1, 1, 1)
                q_scales.append((q_ctx * wg).sum(dim=1))
            wrist_mem_q = torch.stack(q_scales, dim=1)  # (B, 3, V_w, 4, 384)

    # v6.3 Step 1: 3-scale slow-decay causal ego quadrant memory (with clean fallback if not precomputed)
    ego_mem_q = batch.get("ego_mem_q")
    if ego_mem_q is None and bool(getattr(model.cfg, "use_ego_mem", False)):
        with torch.no_grad():
            qe_ctx = model.vis_encoder.extract_ego_quadrants(prefix_all[:, :ctx_len, 0])  # (B, ctx_len, 4, 384)
            offs_e = torch.tensor(list(model.cfg.context_offsets), device=device, dtype=torch.float32).abs()
            egammas = tuple(float(g) for g in getattr(model.cfg, "ego_mem_gammas", (0.9867, 0.9960, 0.9987)))
            e_scales = []
            for g_val in egammas:
                wg = torch.pow(torch.tensor(g_val, device=device, dtype=torch.float32), offs_e)
                wg = (wg / wg.sum().clamp(min=1e-6)).view(1, ctx_len, 1, 1)
                e_scales.append((qe_ctx * wg).sum(dim=1))
            ego_mem_q = torch.stack(e_scales, dim=1)  # (B, 3, 4, 384)

    # v6.3 Step 2: 4L Rolling Ego Planner on frozen DINOv2 blk11 4x4 ego grids -> Plan-Conditioned Wrist Flow-IDM
    loss_ego_plan = Z_vis_t.new_zeros((), dtype=torch.float32)
    ego_plan_tokens: Optional[torch.Tensor] = None
    ego_plan_diag: Dict[str, torch.Tensor] = {}
    if getattr(model, "ego_planner", None) is not None:
        ego_ctx_b11 = batch.get("ego_ctx_blk11")
        ego_fut_b11 = batch.get("ego_fut_blk11")
        g_plan = int(getattr(model.cfg, "ego_plan_grid", 4))
        if ego_ctx_b11 is None:
            with torch.no_grad():
                ego_ctx_b11 = model.vis_encoder.forward_frozen_ego_blk11_4x4(
                    prefix_all[:, :ctx_len, 0], target_grid=g_plan
                )
        if ego_fut_b11 is None:
            with torch.no_grad():
                f_b11 = model.vis_encoder.forward_frozen_ego_blk11_4x4(
                    prefix_all[:, ctx_len:, 0], target_grid=g_plan
                )
                n_slots = int(model.ego_planner.num_slots)
                if f_b11.shape[1] < n_slots:
                    pad_rep = f_b11[:, -1:].expand(B, n_slots - f_b11.shape[1], -1, -1)
                    ego_fut_b11 = torch.cat([f_b11, pad_rep], dim=1)
                else:
                    ego_fut_b11 = f_b11[:, :n_slots]
        loss_ego_plan, ego_plan_tokens, ego_plan_diag = model.ego_planner.compute_training_loss_and_plan(
            ego_ctx_b11.to(device=device, dtype=Z_pol_ctx.dtype),
            ego_fut_b11.to(device=device, dtype=Z_pol_ctx.dtype),
            ego_mem_q=ego_mem_q,
            static_prop_t=prop_pol_static[:, -1],
        )

    sample_weights = batch.get("sample_weights")
    if sample_weights is None and "is_expert" in batch:
        sample_weights = batch["is_expert"].float() * batch.get("phase_weight", torch.ones(B, device=device)).float()

    loss_fm = compute_flow_matching_loss_v6(
        policy_dit=model.policy_dit,
        Z_pol_ctx=Z_pol_ctx,
        static_prop_t=prop_pol_static[:, -1],
        A_gt=action_pol,
        dim_weights=dim_w,
        z_mem=z_mem,
        action_is_pad=batch.get("action_is_pad"),
        sample_weights=sample_weights,
        bimanual=bimanual,
        fine_wrist_grid_t=fine_wrist_grid_t,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=ego_mem_q,
        ego_plan_tokens=ego_plan_tokens,
        prop_drop_mask=seq_pdrop,
        vis_drop_mask=seq_vdrop,
        fm_step_base=float(getattr(train_cfg, "fm_step_base", 0.35)),
        fm_step_amp=float(getattr(train_cfg, "fm_step_amp", 3.15)),
        fm_step_tau=float(getattr(train_cfg, "fm_step_tau", 5.0)),
        fm_vel_weight=float(getattr(train_cfg, "fm_vel_weight", 1.50)),
        fm_init_weight=float(getattr(train_cfg, "fm_init_weight", 0.50)),
    )

    total = (
        w.get("fm", 2.50) * loss_fm
        + w.get("ego_plan", 1.00) * loss_ego_plan
        + w.get("jepa_fine", 1.00) * loss_jepa_fine
        + w.get("jepa_multi", 0.60) * loss_jepa_multi
        + w.get("macro", 0.50) * loss_jepa_macro
        + w.get("act_sens", 0.25) * loss_act_sens
        + w.get("view_inv", 0.15) * loss_view_inv
        + w.get("sigreg", 0.008) * loss_sigreg
        + w.get("sadl", 0.08) * loss_sadl
        + w.get("vicreg_var", 0.20) * loss_vicreg
        + w.get("v_prog", 0.40) * loss_v_prog
        + w.get("dv_delta", 0.30) * loss_dv
        + w.get("fail_aux", 0.35) * loss_fail
        + w.get("idm", 0.25) * loss_idm
    )

    # ONE single GPU->CPU transfer for all scalars (zero per-step `.item()` stalls!)
    scalar_t: Dict[str, torch.Tensor] = {
        "total": total,
        "fm": loss_fm,
        "jepa_fine": loss_jepa_fine,
        "jepa_multi": loss_jepa_multi,
        "jepa_macro": loss_jepa_macro,
        "act_sens": loss_act_sens,
        "view_inv": loss_view_inv,
        "sigreg": loss_sigreg,
        "sadl": loss_sadl,
        "vicreg": loss_vicreg,
        "idm": loss_idm,
        "sadl_q": q_v,
        "sadl_k": k_v,
        "cos_macro": cos_tensors[f"cos_h{eff_horizons[-1]}"],
    }
    if getattr(model, "ego_planner", None) is not None:
        scalar_t["ego_plan"] = loss_ego_plan
        scalar_t.update(ego_plan_diag)
    scalar_t.update(cos_tensors)
    scalar_t.update(critic_t)
    metrics = _batch_sync_scalars(scalar_t)
    if compute_erank:
        metrics["erank_vis"] = effective_rank(Z_vis_mean)
        metrics["erank_wrist"] = effective_rank(Z_wrist_mean)
    return total, metrics


def compute_stage2_critic_loss(
    model,
    batch: Dict[str, torch.Tensor],
    target_model=None,
    cfg: Optional[DexJoCoTrainConfig] = None,
    tcfg: Optional[DexJoCoTrainConfig] = None,
    weights: Optional[Dict[str, float]] = None,
    step: int = 0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Stage 2 Critic Sharpening (v6.1): frozen encoder+predictor+policy, calibrates pure-visual critics on:
    - Detached real `Z_vis` & true-action imagined `Z_hat_pos`
    - Multi-scale smooth near-policy counterfactuals (`sigma in {0.15, 0.35, 0.75}`), pure TCP-miss, finger-drop
    - Zero-action stall rollout `Z_hat_stall` calibrating `dV_vis(Z_t, Z_hat_stall) -> 0.0`
    - Strong corrupted rollout hinge `dV_vis(Z_t, Z_hat_neg) <= -0.10`
    - Cross-episode desync on `fail_joint_logit` ONLY (wrist head stays 100% immune to `rand_full` ego shifts!).
    """
    del target_model, step, cfg, tcfg
    w = {"v_prog": 1.0, "dv_delta": 0.85, "fail_aux": 1.0}
    if weights:
        for k in ("v_prog", "dv_delta", "fail_aux"):
            if k in weights:
                w[k] = float(weights[k])

    ctx_len = int(model.cfg.context_len)
    horizons = tuple(model.cfg.jepa_horizons)
    bimanual = bool(model.cfg.bimanual)
    n_vis = int(model.num_vis_tokens)

    (
        imgs_ctx,
        imgs_fut,
        _prop_pol,
        prop_ctx_jepa,
        _act_pol,
        action_jepa,
        eff_horizons,
        prog_t,
        prog_fut,
    ) = _unpack_dexjoco_batch(batch, context_len=ctx_len, horizons=horizons, bimanual=bimanual)
    B = imgs_ctx.shape[0]
    H_h = len(eff_horizons)

    img_mean = model.vis_encoder.img_mean
    img_std = model.vis_encoder.img_std

    with torch.no_grad():
        imgs_all = _ensure_imagenet_norm_gpu(torch.cat([imgs_ctx, imgs_fut], dim=1), img_mean, img_std)
        T_all = imgs_all.shape[1]
        _, Z_vis_flat = model.encode_visual(
            imgs_all.reshape(B * T_all, *imgs_all.shape[2:]), apply_imagenet_norm=False
        )
        Z_vis_all = Z_vis_flat.reshape(B, T_all, n_vis, -1)
        Z_vis_ctx = Z_vis_all[:, :ctx_len]
        Z_vis_fut = Z_vis_all[:, ctx_len:]
        Z_vis_t = Z_vis_ctx[:, -1]

        prop_static = prop_ctx_jepa[..., : model.cfg.static_dim]
        _, Z_prop_flat = model.projector.forward_static_prop(prop_static.reshape(B * ctx_len, model.cfg.static_dim))
        Z_prop_ctx = Z_prop_flat.reshape(B, ctx_len, model.num_arms, -1)
        Z_jepa_ctx = torch.cat([Z_vis_ctx, Z_prop_ctx.to(Z_vis_ctx.dtype)], dim=2)

        # True-action imagined rollout + share detached prefix_kvs for ALL counterfactual rollouts!
        Z_hat_pos, prefix_kvs = model.predict_multi_horizon(
            Z_jepa_ctx, action_jepa, horizons=eff_horizons, return_prefix_kvs=True
        )

        cf_h_idxs = (min(1, H_h - 1), H_h - 1) if H_h >= 2 else (0,)
        cf_horizons = tuple(eff_horizons[i] for i in cf_h_idxs)
        H_cf = len(cf_horizons)

        # Near-policy hard counterfactuals: smooth {0.15, 0.35, 0.75}, pure TCP-miss, finger-drop, & physical zero-motion stall!
        act_mild, da_mild = _make_counterfactual_actions(action_jepa, sigma_noise=0.15, mode="smooth", bimanual=bimanual)
        act_med, da_med = _make_counterfactual_actions(action_jepa, sigma_noise=0.35, mode="smooth", bimanual=bimanual)
        act_strong, da_strong = _make_counterfactual_actions(action_jepa, sigma_noise=0.75, mode="mixed", bimanual=bimanual)
        act_tcp, da_tcp = _make_counterfactual_actions(action_jepa, sigma_noise=0.25, mode="tcp_miss", bimanual=bimanual)
        act_drop, da_drop = _make_counterfactual_actions(action_jepa, sigma_noise=0.55, mode="finger_drop", bimanual=bimanual)

        # v6.2: Shrink stall toward EXACT normalized physical zero-motion identity `a_zero_norm` (NOT 0.0 = act_mean!)
        a_zero = batch.get("a_zero_norm")
        if a_zero is None and "act_mean" in batch and "act_std" in batch:
            am = batch["act_mean"].float().reshape(-1)[: action_jepa.shape[-1]]
            asd = batch["act_std"].float().reshape(-1)[: action_jepa.shape[-1]].clamp(min=1e-4)
            a_id = torch.zeros_like(am)
            for arm in range(2 if bimanual else 1):
                a_id[arm * 25 + 3] = 1.0
                a_id[arm * 25 + 7] = 1.0
            a_zero = (a_id - am) / asd
        elif a_zero is None and hasattr(model, "a_zero_norm_valid") and bool(model.a_zero_norm_valid.item()):
            a_zero = model.a_zero_norm
        if a_zero is not None:
            az = a_zero.to(device=action_jepa.device, dtype=action_jepa.dtype).reshape(1, 1, -1)
            act_stall = az + 0.03 * (action_jepa - az)
        else:
            act_stall = 0.05 * action_jepa

        # Mix realistic near-policy negatives across batch for fast batched rollout
        sel = torch.arange(B, device=action_jepa.device) % 3
        act_hard = torch.where(
            (sel == 0).view(B, 1, 1), act_tcp, torch.where((sel == 1).view(B, 1, 1), act_drop, act_med)
        )
        da_hard = torch.where(sel == 0, da_tcp, torch.where(sel == 1, da_drop, da_med))

        Z_hat_mild = model.predict_multi_horizon(
            Z_jepa_ctx, act_mild, horizons=cf_horizons, precomputed_prefix_kvs=prefix_kvs
        )
        Z_hat_hard = model.predict_multi_horizon(
            Z_jepa_ctx, act_hard, horizons=cf_horizons, precomputed_prefix_kvs=prefix_kvs
        )
        Z_hat_strong = model.predict_multi_horizon(
            Z_jepa_ctx, act_strong, horizons=cf_horizons, precomputed_prefix_kvs=prefix_kvs
        )
        Z_hat_stall = model.predict_multi_horizon(
            Z_jepa_ctx, act_stall, horizons=cf_horizons, precomputed_prefix_kvs=prefix_kvs
        )

    Z_empty_late: Optional[torch.Tensor] = None
    early_prog_eff: Optional[torch.Tensor] = batch.get("early_progress")
    early_wrist_imgs = batch.get("early_wrist_imgs")
    if early_wrist_imgs is not None and early_prog_eff is not None and bool(getattr(model.heads, "use_dual_v_vis", False)):
        Z_empty_late, early_prog_eff = _encode_early_wrist_empty_neg(
            model, early_wrist_imgs, Z_vis_t, img_mean, img_std, prog_t=prog_t, early_prog=early_prog_eff
        )

    loss_v_prog, loss_dv, loss_fail_hard, out_t, info_t, out_pos = _compute_visual_critic_losses(
        model=model,
        Z_vis_t=Z_vis_t.detach(),
        Z_vis_fut=Z_vis_fut.detach(),
        Z_hat_neg=Z_hat_hard.detach(),
        delta_a_neg=da_hard.detach(),
        prog_t=prog_t,
        prog_fut=prog_fut,
        eff_horizons=eff_horizons,
        ep_idx=batch.get("ep_idx"),
        Z_hat_pos=Z_hat_pos.detach(),
        Z_hat_stall=Z_hat_stall.detach(),
        Z_empty_late=Z_empty_late,
        early_prog=early_prog_eff,
        label_smooth=0.02,
    )

    # Extra calibration on mild (0.15) & strong (0.75) smooth counterfactuals (both wrist & joint heads!)
    out_mild = model.eval_visual_heads(Z_hat_mild.detach().reshape(B * H_cf, n_vis, -1))
    y_mild = (da_mild.float() / 0.50).clamp(0.15, 0.85).unsqueeze(1).expand(B, H_cf).reshape(B * H_cf, 1)
    loss_fail_mild = 0.70 * F.binary_cross_entropy_with_logits(
        out_mild["Fail_wrist_logit"].float(), y_mild
    ) + 0.30 * F.binary_cross_entropy_with_logits(out_mild["Fail_joint_logit"].float(), y_mild)

    out_strong = model.eval_visual_heads(Z_hat_strong.detach().reshape(B * H_cf, n_vis, -1))
    y_strong = (da_strong.float() / 0.50).clamp(0.45, 0.98).unsqueeze(1).expand(B, H_cf).reshape(B * H_cf, 1)
    loss_fail_strong = 0.70 * F.binary_cross_entropy_with_logits(
        out_strong["Fail_wrist_logit"].float(), y_strong
    ) + 0.30 * F.binary_cross_entropy_with_logits(out_strong["Fail_joint_logit"].float(), y_strong)

    # v6.2: Counterfactual value suppression & ranking on Z_hat_strong (reuses out_strong & out_pos, zero extra fwd!)
    V_strong = out_strong["V_vis"].float().reshape(B, H_cf)
    V_t_det = out_t["V_vis"].detach().float().reshape(B, 1)
    loss_v_cf_sup = F.relu(V_strong - (V_t_det - 0.03)).square().mean()
    if out_pos is not None:
        V_pos_sel = out_pos["V_vis"].float().reshape(B, H_h)[:, list(cf_h_idxs)]
        loss_v_cf_rank = F.relu(0.12 - (V_pos_sel - V_strong)).mean()
    else:
        loss_v_cf_rank = V_strong.new_zeros(())
    loss_v_prog = loss_v_prog + 0.60 * loss_v_cf_sup + 0.50 * loss_v_cf_rank

    # Push dV_vis(Z_t, Z_hat_strong) <= -0.10 so bad MPC rollouts never receive positive progress delta!
    vt_cf = out_t["vis_pooled"].detach().unsqueeze(1).expand(B, H_cf, -1).reshape(B * H_cf, -1)
    wt_cf = out_t["wrist_pooled"].detach().unsqueeze(1).expand(B, H_cf, -1).reshape(B * H_cf, -1)
    dv_strong = model.heads.eval_delta_v_from_pooled(
        vt_cf, wt_cf, out_strong["vis_pooled"], out_strong["wrist_pooled"]
    ).float()
    loss_dv = loss_dv + 0.35 * F.relu(dv_strong + 0.10).square().mean()

    loss_fail = 0.50 * loss_fail_hard + 0.25 * loss_fail_mild + 0.25 * loss_fail_strong

    total = (
        w.get("v_prog", 1.0) * loss_v_prog
        + w.get("dv_delta", 0.85) * loss_dv
        + w.get("fail_aux", 1.0) * loss_fail
    )

    info_t["total"] = total.detach()
    info_t["v_prog"] = loss_v_prog.detach()
    info_t["v_cf_sup"] = loss_v_cf_sup.detach()
    info_t["v_cf_rank"] = loss_v_cf_rank.detach()
    info_t["fail_aux"] = loss_fail.detach()
    info_t["dv_delta"] = loss_dv.detach()
    info_t["fail_cf_strong_prob"] = out_strong["Fail_vis"].detach().mean()
    info_t["dv_strong_mean"] = dv_strong.detach().mean()
    return total, _batch_sync_scalars(info_t)
