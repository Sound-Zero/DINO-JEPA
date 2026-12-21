"""Comprehensive CUDA verification & latency/VRAM benchmark suite for Adroit-Pen DINO-JEPA v5.

Verifies EVERY frozen contract invariant on our 20 GB CUDA GPU:
1. Zero BatchNorm layers anywhere, exact ~45M parameter breakdown, DINOv2 blocks 0..7 frozen / 8..11+norm trainable.
2. Exact `VelSens == 0.00000`: perturbing `vel_prop` (both explicitly and via 48D `proprio[..., 24:]`) produces
   exact `0.00e+00` diff on `encode_frame`, `encode_sequence`, `policy_dit` (forward + ODE), ALL pure-visual heads,
   `V_vis`, `Fail_vis`, `MultiHorizonJEPAPredictor`, AND `PenJEPAMPC` (both `policy_only` and `K=20`)!
3. Exact `0.00e+00` proprio leakage into `Z_vis` (slots `0..101`) and ALL pure-visual heads (`pred_pen_pos_rel`,
   `pred_pen_orien`, `pred_target_orien`, `pred_orien_sim`, `geo_orien_sim`, `pred_in_hand_logit`, `V_vis`,
   `Fail_vis_logit`), PLUS anti-copycat `0.00e+00` sensitivity of `FlowMatchingPolicyDiT` to `[t-2, t-1]` proprio history,
   PLUS causal action-prefix isolation in `MultiHorizonJEPAPredictor` (horizon `k` ignores actions `k..11`!).
4. Full `bf16` training forward + backward pass at `batch_size=32` (both `sharpen_rollout=False` and `True`),
   measuring exact peak CUDA VRAM, verifying zero NaNs, finite gradients on every trainable parameter, and zero
   gradients on frozen & EMA parameters.
5. `PenJEPAMPC` functional tests (`policy_only=True`, `K=20` multi-horizon `k in (2,4,8)`, clamping to `[-1, 1]`,
   margin-gated override, temporal ensembling `temporal_ensemble_decay=0.5`, and `act()` closed-loop helper).
6. Single-step `policy_only` and `K=20` `PenJEPAMPC` GPU latency benchmark (target `< 45 ms`).
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import MPCConfig, ModelConfig
from models.jepa_pen import AdroitPenDINOJEPA
from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss, effective_rank
from models.mpc_controller import PenJEPAMPC

REQUIRED_METRIC_KEYS = {
    "total",
    "jepa_fine",
    "jepa_multi",
    "jepa_macro",
    "sigreg",
    "sadl",
    "vicreg",
    "fm",
    "aux",
    "idm",
    "val",
    "fail",
    "in_hand",
    "in_hand_acc",
    "pen_pos",
    "pen_pos_mm",
    "pen_orien",
    "pen_orien_deg",
    "target_orien",
    "target_orien_deg",
    "orien_sim",
    "cos_h1",
    "cos_h2",
    "cos_h4",
    "cos_h8",
    "cos_macro",
    "sadl_q",
    "sadl_k",
}


def make_synthetic_batch(B: int, cfg: ModelConfig, device: torch.device) -> dict[str, torch.Tensor]:
    """Create a realistic ImageNet-normalized batch with 7 temporal frames `[t-2,t-1,t, t+1,t+2,t+4,t+8]`."""
    T_total = cfg.context_len + len(cfg.jepa_horizons)  # 3 + 4 = 7
    pen_orien = F.normalize(torch.randn(B, 3, device=device, dtype=torch.float32), p=2, dim=-1)
    tgt_orien = F.normalize(torch.randn(B, 3, device=device, dtype=torch.float32), p=2, dim=-1)
    orien_sim_t = (pen_orien * tgt_orien).sum(dim=-1)
    orien_sim_last = torch.empty(B, device=device, dtype=torch.float32).uniform_(-1.0, 1.0)

    # Mix of expert (70%), dropped-pen failure (15%), and empty-hand decoy (15%)
    is_decoy = (torch.arange(B, device=device) % 7 == 6).float()
    is_expert = ((torch.arange(B, device=device) % 7) < 5).float()
    y_in_hand_t = torch.where(is_decoy > 0.5, torch.zeros(B, device=device), (torch.rand(B, device=device) > 0.25).float())
    y_in_hand_last = torch.where(is_decoy > 0.5, torch.zeros(B, device=device), (torch.rand(B, device=device) > 0.25).float())
    y_val_t = torch.where(is_decoy > 0.5, torch.zeros(B, device=device), torch.rand(B, device=device))
    y_val_last = torch.where(is_decoy > 0.5, torch.zeros(B, device=device), torch.rand(B, device=device))
    y_fail_t = torch.where(is_decoy > 0.5, torch.ones(B, device=device), (torch.rand(B, device=device) > 0.8).float())
    y_fail_last = torch.where(is_decoy > 0.5, torch.ones(B, device=device), (torch.rand(B, device=device) > 0.8).float())

    return {
        # ImageNet-normalized float32 RGB tensors
        "top_imgs": torch.randn(B, T_total, 3, cfg.img_size, cfg.img_size, device=device, dtype=torch.float32),
        "wrist_imgs": torch.randn(B, T_total, 3, cfg.img_size, cfg.img_size, device=device, dtype=torch.float32),
        # Strictly 24D static Shadow Hand qpos[0:24]
        "static_prop": torch.randn(B, T_total, cfg.static_dim, device=device, dtype=torch.float32),
        "vel_prop": torch.randn(B, T_total, cfg.vel_dim, device=device, dtype=torch.float32),
        "action_chunk": torch.randn(B, cfg.chunk_len, cfg.action_dim, device=device, dtype=torch.float32).clamp(-1.0, 1.0),
        "y_value": torch.stack([y_val_t, y_val_last], dim=1),
        "y_fail": torch.stack([y_fail_t, y_fail_last], dim=1),
        "y_in_hand": torch.stack([y_in_hand_t, y_in_hand_last], dim=1),
        "y_pen_pos_rel": torch.randn(B, 3, device=device, dtype=torch.float32) * 0.5,
        "y_pen_orien": pen_orien,
        "y_target_orien": tgt_orien,
        "y_orien_sim": torch.stack([orien_sim_t, orien_sim_last], dim=1),
        "is_expert": is_expert,
        "is_decoy": is_decoy,
        "phase_weight": torch.rand(B, device=device, dtype=torch.float32) + 0.5,
    }


def test_1_architecture_params_and_zero_bn(model: AdroitPenDINOJEPA) -> dict[str, int]:
    print("\n[1/6] Architecture, Parameter Count (~45M), DINOv2 Freezing & Zero-BatchNorm Check")
    pb = model.parameter_breakdown()
    for k, v in pb.items():
        print(f"  {k:24s}: {v:>11,d} ({v / 1e6:.2f}M)")

    assert 41_000_000 <= pb["total"] <= 50_000_000, f"Total params outside ~45M range: {pb['total']}"
    assert model.num_vis_tokens == 102, f"Expected 102 pure visual tokens, got {model.num_vis_tokens}"
    assert model.num_latent_tokens == 103, f"Expected 103 total latent tokens, got {model.num_latent_tokens}"
    assert model.static_prop_slot == 102, f"Expected static_prop at slot 102, got {model.static_prop_slot}"

    # Verify ZERO BatchNorm anywhere
    bn_modules = [
        name
        for name, m in model.named_modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    ]
    assert len(bn_modules) == 0, f"Found forbidden BatchNorm modules: {bn_modules}"

    # Verify DINOv2 freezing: blocks 0..7 frozen, blocks 8..11 + norm trainable
    dino = model.vis_encoder.dino
    for i in range(8):
        assert all(not p.requires_grad for p in dino.blocks[i].parameters()), f"DINO block {i} should be frozen!"
    for i in range(8, len(dino.blocks)):
        assert all(p.requires_grad for p in dino.blocks[i].parameters()), f"DINO block {i} should be trainable!"
    assert all(p.requires_grad for p in dino.norm.parameters()), "DINO norm should be trainable!"

    # Verify pure-visual goal_latent buffer
    assert tuple(model.goal_latent.shape) == (102, 256), f"Bad goal_latent shape: {model.goal_latent.shape}"
    assert model.goal_latent_valid.dtype == torch.bool and not bool(model.goal_latent_valid.item())

    print("  PASS: ~45M params, 0 BatchNorm, DINO 0..7 frozen / 8..11+norm trainable, 102 vis + 1 static_prop = 103 tokens.")
    return pb


def test_2_vel_sens_zero(model: AdroitPenDINOJEPA, device: torch.device) -> None:
    print("\n[2/6] Strict Mathematical VelSens == 0.00000 Audit (Encoder, Visual Heads, Predictor, Policy, MPC)")
    model.eval()
    B, T_ctx = 3, model.cfg.context_len
    torch.manual_seed(777)

    top_seq = torch.randn(B, T_ctx, 3, 192, 192, device=device)
    wrist_seq = torch.randn(B, T_ctx, 3, 192, 192, device=device)
    static_seq = torch.randn(B, T_ctx, 24, device=device)
    vel_a = torch.randn(B, T_ctx, 24, device=device)
    vel_b = vel_a + 100.0 * torch.randn_like(vel_a)

    # Also test 48D concatenated [static_prop, vel_prop]
    prop48_a = torch.cat([static_seq, vel_a], dim=-1)
    prop48_b = torch.cat([static_seq, vel_b], dim=-1)

    A_tau = torch.randn(B, model.cfg.chunk_len, model.cfg.action_dim, device=device)
    tau = torch.rand(B, device=device)
    noise = torch.randn_like(A_tau)
    action_chunk = torch.randn(B, model.cfg.chunk_len, model.cfg.action_dim, device=device).clamp(-1.0, 1.0)

    with torch.no_grad():
        _, Z_a = model.encode_sequence(top_seq, wrist_seq, prop48_a, vel_prop=vel_a)
        _, Z_b = model.encode_sequence(top_seq, wrist_seq, prop48_b, vel_prop=vel_b)
        diff_z = float((Z_a - Z_b).abs().max().item())

        h_a = model.eval_heads(Z_a[:, -1], vel_prop=vel_a[:, -1])
        h_b = model.eval_heads(Z_b[:, -1], vel_prop=vel_b[:, -1])
        diff_v_vis = float((h_a["V_vis"] - h_b["V_vis"]).abs().max().item())
        diff_fail_vis = float((h_a["Fail_vis_logit"] - h_b["Fail_vis_logit"]).abs().max().item())
        diff_vis_heads = max(
            float((h_a[k] - h_b[k]).abs().max().item())
            for k in (
                "pred_pen_pos_rel",
                "pred_pen_orien",
                "pred_target_orien",
                "pred_orien_sim",
                "pred_in_hand_logit",
                "V_vis",
                "Fail_vis_logit",
            )
        )

        # JEPA multi-horizon predictor
        pred_a = model.predict_multi_horizon(Z_a, action_chunk, horizons=(1, 2, 4, 8))
        pred_b = model.predict_multi_horizon(Z_b, action_chunk, horizons=(1, 2, 4, 8))
        diff_pred = float((pred_a - pred_b).abs().max().item())

        # Policy DiT forward + ODE
        v_a = model.policy_dit(A_tau, tau, Z_a, in_hand_prob=h_a["pred_in_hand_prob"], orien_sim=h_a["pred_orien_sim"])
        v_b = model.policy_dit(A_tau, tau, Z_b, in_hand_prob=h_b["pred_in_hand_prob"], orien_sim=h_b["pred_orien_sim"])
        diff_pol_fwd = float((v_a - v_b).abs().max().item())

        ode_a = model.policy_dit.sample_ode(Z_a, noise, in_hand_prob=h_a["pred_in_hand_prob"], orien_sim=h_a["pred_orien_sim"], steps=8)
        ode_b = model.policy_dit.sample_ode(Z_b, noise, in_hand_prob=h_b["pred_in_hand_prob"], orien_sim=h_b["pred_orien_sim"], steps=8)
        diff_pol_ode = float((ode_a - ode_b).abs().max().item())

    # MPC VelSens check (both policy_only and K=20 with fixed RNG seed)
    top_np = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    wrist_np = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    p24 = np.random.randn(24).astype(np.float32)
    v24_a = np.random.randn(24).astype(np.float32)
    v24_b = v24_a + 100.0 * np.random.randn(24).astype(np.float32)
    p48_a = np.concatenate([p24, v24_a], axis=0)
    p48_b = np.concatenate([p24, v24_b], axis=0)

    ctrl_pol_a = PenJEPAMPC(model, device=device, cfg=MPCConfig(policy_only=True))
    ctrl_pol_b = PenJEPAMPC(model, device=device, cfg=MPCConfig(policy_only=True))
    act_pol_a, _ = ctrl_pol_a.plan(top_np, wrist_np, p48_a, vel_prop=v24_a)
    act_pol_b, _ = ctrl_pol_b.plan(top_np, wrist_np, p48_b, vel_prop=v24_b)
    diff_mpc_pol = float(np.abs(act_pol_a - act_pol_b).max())

    ctrl_mpc_a = PenJEPAMPC(model, device=device, cfg=MPCConfig(policy_only=False, num_candidates=20))
    ctrl_mpc_b = PenJEPAMPC(model, device=device, cfg=MPCConfig(policy_only=False, num_candidates=20))
    torch.manual_seed(999)
    act_mpc_a, _ = ctrl_mpc_a.plan(top_np, wrist_np, p48_a, vel_prop=v24_a)
    torch.manual_seed(999)
    act_mpc_b, _ = ctrl_mpc_b.plan(top_np, wrist_np, p48_b, vel_prop=v24_b)
    diff_mpc_k20 = float(np.abs(act_mpc_a - act_mpc_b).max())

    print(
        f"  VelSens diffs: Z={diff_z:.2e}, V_vis={diff_v_vis:.2e}, Fail_vis={diff_fail_vis:.2e}, "
        f"vis_heads={diff_vis_heads:.2e}, pred={diff_pred:.2e}, pol_fwd={diff_pol_fwd:.2e}, "
        f"pol_ode={diff_pol_ode:.2e}, mpc_pol={diff_mpc_pol:.2e}, mpc_k20={diff_mpc_k20:.2e}"
    )
    for name, val in [
        ("Z", diff_z),
        ("V_vis", diff_v_vis),
        ("Fail_vis", diff_fail_vis),
        ("vis_heads", diff_vis_heads),
        ("predictor", diff_pred),
        ("policy_fwd", diff_pol_fwd),
        ("policy_ode", diff_pol_ode),
        ("mpc_policy_only", diff_mpc_pol),
        ("mpc_k20", diff_mpc_k20),
    ]:
        assert val == 0.0, f"VelSens violation in {name}: diff={val}"
    print("  PASS: VelSens == 0.00000 across ALL modules (encoder, visual heads, predictor, policy, MPC)!")


def test_3_proprio_leakage_anti_copycat_and_causal_horizon(model: AdroitPenDINOJEPA, device: torch.device) -> None:
    print("\n[3/6] Zero Proprio Leakage into Z_vis/Visual Heads, Anti-Copycat Policy & Causal Horizon Masking")
    model.eval()
    B = 4
    torch.manual_seed(456)
    top = torch.randn(B, 3, 192, 192, device=device)
    wrist = torch.randn(B, 3, 192, 192, device=device)
    prop_a = torch.randn(B, 24, device=device)
    prop_b = prop_a + 50.0 * torch.randn_like(prop_a)

    with torch.no_grad():
        _, Z_vis_direct = model.encode_visual(top, wrist)
        _, Z_a = model.encode_frame(top, wrist, prop_a)
        _, Z_b = model.encode_frame(top, wrist, prop_b)
        h_a = model.eval_heads(Z_a)
        h_b = model.eval_heads(Z_b)

    diff_direct = float((Z_vis_direct - Z_a[:, :102]).abs().max().item())
    diff_z_vis = float((Z_a[:, :102] - Z_b[:, :102]).abs().max().item())
    diff_z_prop = float((Z_a[:, 102:] - Z_b[:, 102:]).abs().max().item())

    pure_vis_keys = [
        "pred_pen_pos_rel",
        "pred_pen_orien",
        "pred_target_orien",
        "pred_orien_sim",
        "geo_orien_sim",
        "pred_in_hand_logit",
        "pred_in_hand_prob",
        "V_vis",
        "Fail_vis_logit",
        "Fail_vis",
    ]
    head_diffs = {k: float((h_a[k] - h_b[k]).abs().max().item()) for k in pure_vis_keys}
    diff_v_full = float((h_a["V_full"] - h_b["V_full"]).abs().max().item())

    # Verify exact unit norm on pred_pen_orien & pred_target_orien and [-1, 1] on pred_orien_sim
    pen_o_norm_err = float((h_a["pred_pen_orien"].norm(dim=-1) - 1.0).abs().max().item())
    tgt_o_norm_err = float((h_a["pred_target_orien"].norm(dim=-1) - 1.0).abs().max().item())
    assert pen_o_norm_err < 1e-5, f"pred_pen_orien not unit norm: err={pen_o_norm_err}"
    assert tgt_o_norm_err < 1e-5, f"pred_target_orien not unit norm: err={tgt_o_norm_err}"
    assert float(h_a["pred_orien_sim"].min().item()) >= -1.0 and float(h_a["pred_orien_sim"].max().item()) <= 1.0

    assert diff_direct == 0.0, f"encode_visual != encode_frame[:, :102]: diff={diff_direct}"
    assert diff_z_vis == 0.0, f"Proprio leaked into Z_vis! diff={diff_z_vis}"
    for k, v in head_diffs.items():
        assert v == 0.0, f"Proprio leaked into pure-visual head '{k}'! diff={v}"
    assert diff_z_prop > 0.0 and diff_v_full > 0.0, "Static proprio unexpectedly ignored by slot 102 / V_full!"

    # Anti-copycat check: PolicyDiT must have 0.00e+00 sensitivity to [t-2, t-1] static_prop history!
    Z_ctx = torch.randn(B, model.cfg.context_len, model.num_latent_tokens, model.cfg.latent_dim, device=device)
    Z_ctx_hist_pert = Z_ctx.clone()
    Z_ctx_hist_pert[:, :-1, 102, :] += 100.0 * torch.randn_like(Z_ctx_hist_pert[:, :-1, 102, :])
    Z_ctx_cur_pert = Z_ctx.clone()
    Z_ctx_cur_pert[:, -1, 102, :] += 2.0 * torch.randn_like(Z_ctx_cur_pert[:, -1, 102, :])

    A_tau = torch.randn(B, model.cfg.chunk_len, model.cfg.action_dim, device=device)
    tau = torch.rand(B, device=device)
    noise = torch.randn_like(A_tau)
    ihp = torch.rand(B, 1, device=device)
    osim = torch.empty(B, 1, device=device).uniform_(-1.0, 1.0)

    with torch.no_grad():
        v0 = model.policy_dit(A_tau, tau, Z_ctx, in_hand_prob=ihp, orien_sim=osim)
        v_hist = model.policy_dit(A_tau, tau, Z_ctx_hist_pert, in_hand_prob=ihp, orien_sim=osim)
        v_cur = model.policy_dit(A_tau, tau, Z_ctx_cur_pert, in_hand_prob=ihp, orien_sim=osim)
        ode0 = model.policy_dit.sample_ode(Z_ctx, noise, in_hand_prob=ihp, orien_sim=osim, steps=4)
        ode_hist = model.policy_dit.sample_ode(Z_ctx_hist_pert, noise, in_hand_prob=ihp, orien_sim=osim, steps=4)

        # Verify KV-cached ODE matches uncached forward() and shared-context broadcast
        A_ref = noise.clone()
        dt = 0.25
        for i in range(4):
            t0 = torch.full((B,), i * dt, device=device, dtype=torch.float32)
            vf0 = model.policy_dit(A_ref, t0, Z_ctx, in_hand_prob=ihp, orien_sim=osim)
            tm = torch.full((B,), (i + 0.5) * dt, device=device, dtype=torch.float32)
            vfm = model.policy_dit(A_ref + 0.5 * dt * vf0, tm, Z_ctx, in_hand_prob=ihp, orien_sim=osim)
            A_ref = A_ref + dt * vfm
        ode_cache_err = float((ode0 - A_ref).abs().max().item())
        assert ode_cache_err < 1e-5, f"KV-cached ODE diverged: {ode_cache_err}"

        noise_k = torch.randn(5, model.cfg.chunk_len, model.cfg.action_dim, device=device)
        ode_shared = model.policy_dit.sample_ode(Z_ctx[:1], noise_k, in_hand_prob=ihp[:1], orien_sim=osim[:1], steps=4)
        ode_exp = model.policy_dit.sample_ode(
            Z_ctx[:1].expand(5, -1, -1, -1), noise_k, in_hand_prob=ihp[:1].expand(5, -1), orien_sim=osim[:1].expand(5, -1), steps=4
        )
        assert float((ode_shared - ode_exp).abs().max().item()) < 1e-5

    # Autograd zero-grad check on [t-2, t-1] static_prop history
    Z_grad = Z_ctx.clone().requires_grad_(True)
    model.policy_dit(A_tau, tau, Z_grad, in_hand_prob=ihp, orien_sim=osim).square().sum().backward()
    grad_hist = float(Z_grad.grad[:, :-1, 102, :].abs().max().item())

    diff_hist = float((v0 - v_hist).abs().max().item())
    diff_ode_hist = float((ode0 - ode_hist).abs().max().item())
    diff_cur = float((v0 - v_cur).abs().max().item())
    assert diff_hist == 0.0 and diff_ode_hist == 0.0 and grad_hist == 0.0, (
        f"Proprio history leaked into policy! diff_hist={diff_hist}, ode={diff_ode_hist}, grad={grad_hist}"
    )
    assert diff_cur > 0.0, "Policy unexpectedly ignored current static_prop!"

    # Causal action prefix check on MultiHorizonJEPAPredictor: horizon k=2 MUST ignore actions 2..11!
    act_a = torch.randn(B, 12, 24, device=device)
    act_b = act_a.clone()
    act_b[:, 2:, :] += 50.0 * torch.randn_like(act_b[:, 2:, :])
    with torch.no_grad():
        zh_a = model.predict_horizon(Z_ctx, act_a, horizon=2)
        zh_b = model.predict_horizon(Z_ctx, act_b, horizon=2)
        zh_multi_a = model.predict_multi_horizon(Z_ctx, act_a, horizons=(1, 2, 4, 8))
        zh_single_4 = model.predict_horizon(Z_ctx, act_a, horizon=4)
    diff_causal = float((zh_a - zh_b).abs().max().item())
    diff_batch_vs_single = float((zh_multi_a[:, 2] - zh_single_4).abs().max().item())
    assert diff_causal == 0.0, f"Future actions leaked into k=2 predictor! diff={diff_causal}"
    assert diff_batch_vs_single < 1e-5, f"Multi-horizon batch mismatch: {diff_batch_vs_single}"

    print(
        f"  max|diff| Z_vis={diff_z_vis:.1e}, all_vis_heads={max(head_diffs.values()):.1e}, "
        f"policy_prop_hist={diff_hist:.1e} (grad={grad_hist:.1e}), pred_causal_k2={diff_causal:.1e}"
    )
    print(f"  non-vacuity: Z_prop={diff_z_prop:.3e}, V_full={diff_v_full:.3e}, policy_cur_prop={diff_cur:.3e}")
    print("  PASS: 0.00e+00 proprio leakage into Z_vis & ALL 10 pure-visual outputs, anti-copycat & causal horizons OK!")


def test_4_bf16_train_and_vram_b32(model: AdroitPenDINOJEPA, device: torch.device) -> float:
    print("\n[4/6] bf16 Training Forward + Backward Peak VRAM Benchmark (batch_size=32 + EMA target)")
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)

    model.train()
    peak_vram_gb = 0.0
    for sharpen in (False, True):
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        batch = make_synthetic_batch(B=32, cfg=model.cfg, device=device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss, metrics = compute_total_loss(
                model=model,
                batch=batch,
                sigreg_fn=sigreg_fn,
                sadl_fn=sadl_fn,
                step=100,
                sharpen_rollout=sharpen,
                target_model=ema_model,
            )

        assert torch.isfinite(loss), f"Non-finite total loss (sharpen={sharpen}): {loss}"
        missing = REQUIRED_METRIC_KEYS - set(metrics.keys())
        assert not missing, f"Missing metric keys: {missing}"
        for mk, mv in metrics.items():
            assert np.isfinite(mv), f"Non-finite metric {mk}={mv}"

        loss.backward()
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t0) * 1000.0
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        peak_vram_gb = max(peak_vram_gb, vram_gb)

        grad_checked = 0
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing gradient on trainable param: {name}"
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
                grad_checked += 1
            else:
                assert p.grad is None, f"Frozen param received gradient: {name}"
        for name, p in ema_model.named_parameters():
            assert p.grad is None, f"EMA param received gradient: {name}"

        opt.step()
        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite weight after step on {name}"

        print(
            f"  B=32 sharpen={str(sharpen):5s} | peak_VRAM={vram_gb:5.2f} GB | fwd+bwd={step_ms:6.1f} ms | "
            f"total={metrics['total']:.3f} | jepa_f={metrics['jepa_fine']:.3f} | jepa_m={metrics['jepa_multi']:.3f} | "
            f"fm={metrics['fm']:.3f} | pos={metrics['pen_pos_mm']:.1f}mm | deg={metrics['pen_orien_deg']:.1f} | "
            f"grads_ok={grad_checked}"
        )

    assert peak_vram_gb < 19.5, f"Peak VRAM {peak_vram_gb:.2f} GB exceeded 20 GB budget!"

    # Also verify exact 8-frame AdroitPenDataset batch layout (uint8 RGB + pen_pos_rel_norm/pen_orien/y_mc_return/future_*)
    ds_batch = make_synthetic_batch(B=4, cfg=model.cfg, device=device)
    ds_batch["top_imgs"] = torch.randint(0, 256, (4, 8, 3, 192, 192), device=device, dtype=torch.uint8)
    ds_batch["wrist_imgs"] = torch.randint(0, 256, (4, 8, 3, 192, 192), device=device, dtype=torch.uint8)
    ds_batch["static_prop"] = torch.randn(4, 8, 24, device=device)
    ds_batch["pen_pos_rel_norm"] = ds_batch.pop("y_pen_pos_rel")
    ds_batch["pen_orien"] = ds_batch.pop("y_pen_orien")
    ds_batch["target_orien"] = ds_batch.pop("y_target_orien")
    ds_batch["y_mc_return"] = ds_batch.pop("y_value")
    ds_batch["future_mc_return"] = torch.rand(4, 4, device=device)
    ds_batch["future_fail"] = (torch.rand(4, 4, device=device) > 0.8).float()
    ds_batch["future_in_hand"] = (torch.rand(4, 4, device=device) > 0.2).float()
    ds_batch["future_orien_sim"] = torch.empty(4, 4, device=device).uniform_(-1.0, 1.0)
    ds_batch["action_is_pad"] = torch.zeros(4, 12, device=device, dtype=torch.bool)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        ds_loss, ds_metrics = compute_total_loss(
            model=model, batch=ds_batch, sigreg_fn=sigreg_fn, sadl_fn=sadl_fn, sharpen_rollout=True, target_model=ema_model
        )
    assert torch.isfinite(ds_loss) and "cos_h12" in ds_metrics
    ds_loss.backward()
    opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        _, Z_vis = model.encode_visual(
            torch.randn(8, 3, 192, 192, device=device),
            torch.randn(8, 3, 192, 192, device=device),
        )
        er = effective_rank(Z_vis)
        assert er > 1.0 and np.isfinite(er), f"Bad effective_rank: {er}"
        print(
            f"  PASS: B=32 bf16 peak VRAM={peak_vram_gb:.2f} GB (< 20 GB), zero NaNs, "
            f"8-frame AdroitPenDataset layout OK, Z_vis eRank={er:.2f}."
        )
    return peak_vram_gb


def test_5_mpc_functional_and_temporal_ensemble(model: AdroitPenDINOJEPA, device: torch.device) -> None:
    print("\n[5/6] PenJEPAMPC Functional, Anti-Drop Override, Clamping & Temporal Ensembling Tests")
    model.eval()
    action_stats = {"scale": np.ones(24, dtype=np.float32) * 1.4, "offset": np.zeros(24, dtype=np.float32)}
    proprio_stats = {"mean": np.zeros(24, dtype=np.float32), "std": np.ones(24, dtype=np.float32)}

    top_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    wrist_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    static_prop = np.random.randn(24).astype(np.float32)

    # 1. K=20 Multi-Horizon MPC
    ctrl_mpc = PenJEPAMPC(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=False, num_candidates=20))
    ctrl_mpc.reset()
    obs_diag = ctrl_mpc.observe(top_rgb, wrist_rgb, static_prop)
    assert {"cur_val", "cur_V_vis", "cur_in_hand", "cur_fail", "cur_orien_sim"} <= set(obs_diag.keys())

    chunk1, diag1 = ctrl_mpc.plan(top_rgb, wrist_rgb, static_prop, already_observed=True)
    assert chunk1.shape == (12, 24), f"Bad chunk shape: {chunk1.shape}"
    assert float(chunk1.min()) >= -1.0 and float(chunk1.max()) <= 1.0, "MPC chunk not clamped to [-1, 1]!"
    # Second plan exercises warm-start & boundary jerk smoothness
    chunk2, diag2 = ctrl_mpc.plan(top_rgb, wrist_rgb, static_prop, already_observed=False)
    assert chunk2.shape == (12, 24)
    assert float(chunk2.min()) >= -1.0 and float(chunk2.max()) <= 1.0

    # Test goal_latent branch
    model.set_goal_latent(torch.randn(102, 256, device=device))
    assert bool(model.goal_latent_valid.item())
    chunk_goal, _ = ctrl_mpc.plan(top_rgb, wrist_rgb, static_prop, already_observed=True)
    assert chunk_goal.shape == (12, 24)
    model.goal_latent_valid.fill_(False)

    # 2. Policy-only mode + CUDA Graph vs Eager equivalence check
    ctrl_pol = PenJEPAMPC(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=True), use_cuda_graph=True)
    ctrl_pol_eager = PenJEPAMPC(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=True), use_cuda_graph=False)
    ctrl_pol.reset()
    ctrl_pol_eager.reset()
    chunk_pol, diag_pol = ctrl_pol.plan(top_rgb, wrist_rgb, static_prop, already_observed=False)
    chunk_pol_eager, _ = ctrl_pol_eager.plan(top_rgb, wrist_rgb, static_prop, already_observed=False)
    assert chunk_pol.shape == (12, 24)
    assert float(chunk_pol.min()) >= -1.0 and float(chunk_pol.max()) <= 1.0
    assert diag_pol["overridden"] == 0.0
    graph_vs_eager = float(np.abs(chunk_pol - chunk_pol_eager).max())
    assert graph_vs_eager < 1e-2, f"CUDA Graph diverged from eager mode: {graph_vs_eager}"

    # 3. Temporal ensembling + step-level act() at exec_stride=4
    ctrl_te = PenJEPAMPC(
        model,
        action_stats,
        proprio_stats,
        device,
        cfg=MPCConfig(policy_only=False, num_candidates=20, exec_stride=4),
        temporal_ensemble_decay=0.5,
    )
    ctrl_te.reset()
    replan_flags = []
    for step in range(9):
        a_step, d_step = ctrl_te.act(top_rgb, wrist_rgb, static_prop)
        assert a_step.shape == (24,)
        assert float(a_step.min()) >= -1.0 and float(a_step.max()) <= 1.0
        replan_flags.append(int(d_step["replanned"]))
    assert replan_flags == [1, 0, 0, 0, 1, 0, 0, 0, 1], f"Unexpected replan schedule: {replan_flags}"

    print(
        f"  PASS: K=20 chunk={chunk1.shape} in [{chunk1.min():.3f}, {chunk1.max():.3f}] "
        f"(best_idx={int(diag2['best_idx'])}, score={diag2['best_score']:.3f}), "
        f"policy_only OK, temporal_ensemble + exec_stride=4 schedule={replan_flags} OK."
    )


def test_6_gpu_latency_benchmark(model: AdroitPenDINOJEPA, device: torch.device) -> dict[str, float]:
    print("\n[6/6] CUDA GPU Latency Benchmark (target < 45 ms for K=20 PenJEPAMPC!)")
    model.eval()
    action_stats = {"scale": np.ones(24, dtype=np.float32), "offset": np.zeros(24, dtype=np.float32)}
    proprio_stats = {"mean": np.zeros(24, dtype=np.float32), "std": np.ones(24, dtype=np.float32)}

    top_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    wrist_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    static_prop = np.random.randn(24).astype(np.float32)

    ctrl_mpc = PenJEPAMPC(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=False, num_candidates=20))
    ctrl_pol = PenJEPAMPC(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=True))

    def _bench(fn, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times_ms)), float(np.percentile(times_ms, 50))

    ctrl_mpc.reset()
    ctrl_pol.reset()
    ctrl_mpc.observe(top_rgb, wrist_rgb, static_prop)
    ctrl_pol.observe(top_rgb, wrist_rgb, static_prop)

    obs_mean, obs_p50 = _bench(lambda: ctrl_mpc.observe(top_rgb, wrist_rgb, static_prop))
    pol_plan_mean, pol_plan_p50 = _bench(lambda: ctrl_pol.plan(top_rgb, wrist_rgb, static_prop, already_observed=True))
    pol_e2e_mean, pol_e2e_p50 = _bench(lambda: ctrl_pol.plan(top_rgb, wrist_rgb, static_prop, already_observed=False))
    mpc_plan_mean, mpc_plan_p50 = _bench(lambda: ctrl_mpc.plan(top_rgb, wrist_rgb, static_prop, already_observed=True))
    mpc_e2e_mean, mpc_e2e_p50 = _bench(lambda: ctrl_mpc.plan(top_rgb, wrist_rgb, static_prop, already_observed=False))

    results = {
        "observe_mean_ms": obs_mean,
        "observe_p50_ms": obs_p50,
        "policy_only_plan_mean_ms": pol_plan_mean,
        "policy_only_plan_p50_ms": pol_plan_p50,
        "policy_only_e2e_mean_ms": pol_e2e_mean,
        "policy_only_e2e_p50_ms": pol_e2e_p50,
        "mpc_k20_plan_mean_ms": mpc_plan_mean,
        "mpc_k20_plan_p50_ms": mpc_plan_p50,
        "mpc_k20_e2e_mean_ms": mpc_e2e_mean,
        "mpc_k20_e2e_p50_ms": mpc_e2e_p50,
    }
    print(f"  observe()                            : mean={obs_mean:6.2f} ms | p50={obs_p50:6.2f} ms")
    print(f"  policy_only plan (observed=True)     : mean={pol_plan_mean:6.2f} ms | p50={pol_plan_p50:6.2f} ms")
    print(f"  policy_only plan (end-to-end)        : mean={pol_e2e_mean:6.2f} ms | p50={pol_e2e_p50:6.2f} ms")
    print(f"  PenJEPAMPC K=20 plan (observed=True) : mean={mpc_plan_mean:6.2f} ms | p50={mpc_plan_p50:6.2f} ms")
    print(f"  PenJEPAMPC K=20 plan (end-to-end)    : mean={mpc_e2e_mean:6.2f} ms | p50={mpc_e2e_p50:6.2f} ms")

    assert mpc_e2e_p50 < 45.0, f"K=20 PenJEPAMPC e2e p50 latency {mpc_e2e_p50:.2f} ms >= 45 ms target!"
    print(f"  PASS: K=20 PenJEPAMPC e2e p50={mpc_e2e_p50:.2f} ms (< 45 ms target)!")
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for this test suite!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    print(
        f"Running Adroit-Pen DINO-JEPA v5 Model & MPC Tests on {gpu_name} "
        f"({total_vram_gb:.1f} GB VRAM, PyTorch {torch.__version__})"
    )

    cfg = ModelConfig()
    model = AdroitPenDINOJEPA(cfg=cfg, pretrained_dino=True).to(device)

    test_1_architecture_params_and_zero_bn(model)
    # Run bf16 training steps FIRST so AdaLN-Zero gates become non-zero -> makes all zero-leakage tests 100% non-vacuous!
    test_4_bf16_train_and_vram_b32(model, device)
    test_2_vel_sens_zero(model, device)
    test_3_proprio_leakage_anti_copycat_and_causal_horizon(model, device)
    test_5_mpc_functional_and_temporal_ensemble(model, device)
    test_6_gpu_latency_benchmark(model, device)

    print("\nALL 6 TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
