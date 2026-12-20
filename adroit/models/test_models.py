"""Comprehensive CUDA verification suite & latency benchmark for Adroit-DINO-JEPA v5."""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Ensure project root is importable when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import MPCConfig, ModelConfig
from models.jepa_adroit import AdroitDINOJEPA
from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss, effective_rank
from models.mpc_controller import AdroitJEPAMPCController


REQUIRED_METRIC_KEYS = {
    "total",
    "jepa_fine",
    "jepa_macro",
    "sigreg",
    "sadl",
    "vicreg",
    "fm",
    "aux",
    "val",
    "grasp_acc",
    "cos_macro",
    "sadl_q",
    "sadl_k",
    "spatial",
    "ball_world_mm",
    "ball_rel_mm",
}


def make_synthetic_batch(B: int, cfg: ModelConfig, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "top_imgs": torch.rand(B, 6, 3, cfg.img_size, cfg.img_size, device=device, dtype=torch.float32),
        "wrist_imgs": torch.rand(B, 6, 3, cfg.img_size, cfg.img_size, device=device, dtype=torch.float32),
        "proprio": torch.randn(B, 6, cfg.proprio_dim, device=device, dtype=torch.float32),
        "a_fine": torch.randn(B, 4, cfg.action_dim, device=device, dtype=torch.float32).clamp(-1.0, 1.0),
        "a_macro": torch.randn(B, cfg.chunk_len, cfg.action_dim, device=device, dtype=torch.float32).clamp(-1.0, 1.0),
        "y_progress": torch.rand(B, 2, device=device, dtype=torch.float32),
        "y_grasped": (torch.rand(B, 2, device=device) > 0.5).float(),
        "y_fail": (torch.rand(B, 2, device=device) > 0.8).float(),
        "y_spatial_world": torch.randn(B, 6, device=device, dtype=torch.float32) * 0.5,
        "y_spatial_rel": torch.randn(B, 6, device=device, dtype=torch.float32) * 0.5,
        "is_expert": (torch.rand(B, device=device) > 0.2).float(),
        "phase_weight": torch.rand(B, device=device, dtype=torch.float32) + 0.5,
    }


def test_architecture_and_params(model: AdroitDINOJEPA) -> dict[str, int]:
    print("\n[1/6] Architecture, Parameter Count, Freezing & Zero-BatchNorm Check")
    pb = model.parameter_breakdown()
    for k, v in pb.items():
        print(f"  {k:24s}: {v:>11,d} ({v / 1e6:.2f}M)")

    assert 40_000_000 <= pb["total"] <= 52_000_000, f"Unexpected total params: {pb['total']}"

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
        assert all(not p.requires_grad for p in dino.blocks[i].parameters()), f"Block {i} should be frozen!"
    for i in range(8, len(dino.blocks)):
        assert all(p.requires_grad for p in dino.blocks[i].parameters()), f"Block {i} should be trainable!"
    assert all(p.requires_grad for p in dino.norm.parameters()), "DINO norm should be trainable!"

    # Verify goal_latent buffers
    assert tuple(model.goal_latent.shape) == (102, 256), f"Bad goal_latent shape: {model.goal_latent.shape}"
    assert model.goal_latent_valid.dtype == torch.bool and not bool(model.goal_latent_valid.item())

    print("  PASS: ~45M params, DINO blocks 0..7 frozen / 8..11+norm trainable, 0 BatchNorm, buffers OK.")
    return pb


def test_forward_backward_bf16(model: AdroitDINOJEPA, device: torch.device) -> None:
    print("\n[2/6] Full Forward + Backward Pass of compute_total_loss (bfloat16 + EMA target)")
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    model.train()
    for sharpen in (False, True):
        opt.zero_grad(set_to_none=True)
        batch = make_synthetic_batch(B=4, cfg=model.cfg, device=device)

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

        # Verify finite gradients on trainable params and zero grad on frozen/EMA params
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
            f"  sharpen={str(sharpen):5s} | total={metrics['total']:.4f} | jepa_f={metrics['jepa_fine']:.4f} | "
            f"jepa_m={metrics['jepa_macro']:.4f} | fm={metrics['fm']:.4f} | sigreg={metrics['sigreg']:.4f} | "
            f"sadl={metrics['sadl']:.4f} | vicreg={metrics['vicreg']:.4f} | "
            f"ball_w={metrics['ball_world_mm']:.1f}mm | ball_r={metrics['ball_rel_mm']:.1f}mm | "
            f"grads_ok={grad_checked}"
        )

    # Also test effective_rank helper
    with torch.no_grad():
        H, Z = model.encode_frame(
            torch.rand(4, 3, 192, 192, device=device),
            torch.rand(4, 3, 192, 192, device=device),
            torch.randn(4, 63, device=device),
        )
        er = effective_rank(Z[:, :100])
        assert er > 1.0 and np.isfinite(er), f"Bad effective_rank: {er}"
        print(f"  PASS: bfloat16 forward+backward zero NaNs, all {len(REQUIRED_METRIC_KEYS)} metrics OK, Z_vis eRank={er:.2f}.")


def test_policy_anti_copycat_isolation(model: AdroitDINOJEPA, device: torch.device) -> None:
    print("\n[3/6] Anti-Copycat Causal-Confusion Isolation Test (FlowMatchingPolicyDiT)")
    model.eval()
    B, T_ctx, N_tok, D = 3, model.cfg.context_len, model.cfg.num_latent_tokens, model.cfg.latent_dim
    assert N_tok == 102

    torch.manual_seed(123)
    Z_base = torch.randn(B, T_ctx, N_tok, D, device=device)
    A_tau = torch.randn(B, model.cfg.chunk_len, model.cfg.action_dim, device=device)
    tau = torch.rand(B, device=device)
    noise = torch.randn_like(A_tau)
    grasp_prob = torch.rand(B, device=device)

    # Perturb ONLY forbidden slots: proprio history Z[:, :-1, 100] and ALL velocity tokens Z[:, :, 101]
    Z_pert_hist = Z_base.clone()
    Z_pert_hist[:, :-1, 100, :] += 100.0 * torch.randn_like(Z_pert_hist[:, :-1, 100, :])

    Z_pert_vel = Z_base.clone()
    Z_pert_vel[:, :, 101, :] += 100.0 * torch.randn_like(Z_pert_vel[:, :, 101, :])

    Z_pert_both = Z_pert_hist.clone()
    Z_pert_both[:, :, 101, :] = Z_pert_vel[:, :, 101, :]

    # Perturb allowed slots (non-vacuity check)
    Z_pert_cur_pos = Z_base.clone()
    Z_pert_cur_pos[:, -1, 100, :] += 2.0 * torch.randn_like(Z_pert_cur_pos[:, -1, 100, :])

    Z_pert_vis = Z_base.clone()
    Z_pert_vis[:, :, :100, :] += 2.0 * torch.randn_like(Z_pert_vis[:, :, :100, :])

    with torch.no_grad():
        v_base = model.policy_dit(A_tau, tau, Z_base, grasped_prob=grasp_prob)
        v_hist = model.policy_dit(A_tau, tau, Z_pert_hist, grasped_prob=grasp_prob)
        v_vel = model.policy_dit(A_tau, tau, Z_pert_vel, grasped_prob=grasp_prob)
        v_both = model.policy_dit(A_tau, tau, Z_pert_both, grasped_prob=grasp_prob)
        v_cur_pos = model.policy_dit(A_tau, tau, Z_pert_cur_pos, grasped_prob=grasp_prob)
        v_vis = model.policy_dit(A_tau, tau, Z_pert_vis, grasped_prob=grasp_prob)

        ode_base = model.policy_dit.sample_ode(Z_base, noise, grasped_prob=grasp_prob, steps=4)
        ode_both = model.policy_dit.sample_ode(Z_pert_both, noise, grasped_prob=grasp_prob, steps=4)

        # Verify cached KV sample_ode matches uncached forward() ODE and shared-context broadcast
        A_ref = noise.clone()
        dt = 1.0 / 4
        for i in range(4):
            t0 = torch.full((B,), i * dt, device=device, dtype=torch.float32)
            v0 = model.policy_dit(A_ref, t0, Z_base, grasped_prob=grasp_prob)
            t_mid = torch.full((B,), (i + 0.5) * dt, device=device, dtype=torch.float32)
            v_mid = model.policy_dit(A_ref + 0.5 * dt * v0, t_mid, Z_base, grasped_prob=grasp_prob)
            A_ref = A_ref + dt * v_mid
        ode_cache_err = float((ode_base - A_ref).abs().max().item())
        assert ode_cache_err < 1e-5, f"KV-cached ODE diverged from uncached forward(): {ode_cache_err}"

        # Shared Z_ctx (1, 3, 102, D) with K=5 noises matches expanded Z_ctx (5, 3, 102, D)
        noise_k = torch.randn(5, model.cfg.chunk_len, model.cfg.action_dim, device=device)
        ode_shared = model.policy_dit.sample_ode(Z_base[:1], noise_k, grasped_prob=grasp_prob[:1], steps=4)
        ode_exp = model.policy_dit.sample_ode(
            Z_base[:1].expand(5, -1, -1, -1), noise_k, grasped_prob=grasp_prob[:1].expand(5), steps=4
        )
        shared_err = float((ode_shared - ode_exp).abs().max().item())
        assert shared_err < 1e-5, f"Shared-context ODE mismatch: {shared_err}"

    diff_hist = float((v_base - v_hist).abs().max().item())
    diff_vel = float((v_base - v_vel).abs().max().item())
    diff_both = float((v_base - v_both).abs().max().item())
    diff_ode = float((ode_base - ode_both).abs().max().item())
    diff_cur_pos = float((v_base - v_cur_pos).abs().max().item())
    diff_vis = float((v_base - v_vis).abs().max().item())

    # Also verify exact zero autograd sensitivity w.r.t. Z_ctx[:, :-1, 100] and Z_ctx[:, :, 101]
    Z_grad = Z_base.clone().requires_grad_(True)
    out = model.policy_dit(A_tau, tau, Z_grad, grasped_prob=grasp_prob)
    out.square().sum().backward()
    grad_hist = float(Z_grad.grad[:, :-1, 100, :].abs().max().item())
    grad_vel = float(Z_grad.grad[:, :, 101, :].abs().max().item())

    print(
        f"  max|diff| hist_pos={diff_hist:.1e}, vel={diff_vel:.1e}, both={diff_both:.1e}, ode={diff_ode:.1e} | "
        f"grad_hist={grad_hist:.1e}, grad_vel={grad_vel:.1e}"
    )
    print(f"  non-vacuity check: max|diff| cur_pos={diff_cur_pos:.4e}, vis={diff_vis:.4e}")

    assert diff_hist == 0.0, f"Leakage from proprio history! diff={diff_hist}"
    assert diff_vel == 0.0, f"Leakage from velocity tokens! diff={diff_vel}"
    assert diff_both == 0.0, f"Leakage from history+vel! diff={diff_both}"
    assert diff_ode == 0.0, f"Leakage in sample_ode! diff={diff_ode}"
    assert grad_hist == 0.0, f"Non-zero grad to proprio history! grad={grad_hist}"
    assert grad_vel == 0.0, f"Non-zero grad to velocity tokens! grad={grad_vel}"
    assert diff_cur_pos > 0.0, "PolicyDiT unexpectedly ignored current static pose!"
    assert diff_vis > 0.0, "PolicyDiT unexpectedly ignored visual tokens!"
    print("  PASS: ZERO sensitivity to proprio history [t-2, t-1] and ALL velocity tokens!")


def test_pure_visual_heads_isolation(model: AdroitDINOJEPA, device: torch.device) -> None:
    print("\n[4/6] Pure-Visual Critic & Spatial Grounding Zero-Proprio-Leakage Test")
    model.eval()
    B = 4
    torch.manual_seed(456)
    top = torch.rand(B, 3, 192, 192, device=device)
    wrist = torch.rand(B, 3, 192, 192, device=device)
    prop_a = torch.randn(B, 63, device=device)
    prop_b = prop_a + 50.0 * torch.randn_like(prop_a)

    with torch.no_grad():
        _, Z_a = model.encode_frame(top, wrist, prop_a)
        _, Z_b = model.encode_frame(top, wrist, prop_b)
        h_a = model.eval_heads(Z_a)
        h_b = model.eval_heads(Z_b)

    diff_z_vis = float((Z_a[:, :100] - Z_b[:, :100]).abs().max().item())
    diff_z_prop = float((Z_a[:, 100:] - Z_b[:, 100:]).abs().max().item())

    pure_vis_keys = [
        "vis_value",
        "vis_fail_logit",
        "grasped_logit",
        "spatial_world_pred",
        "spatial_rel_pred",
    ]
    diffs = {k: float((h_a[k] - h_b[k]).abs().max().item()) for k in pure_vis_keys}
    diff_full_val = float((h_a["value"] - h_b["value"]).abs().max().item())
    diff_full_fail = float((h_a["fail_logit"] - h_b["fail_logit"]).abs().max().item())

    print(f"  max|diff| Z_vis={diff_z_vis:.1e}, Z_prop={diff_z_prop:.4e}")
    print("  pure-visual heads max|diff|:", {k: f"{v:.1e}" for k, v in diffs.items()})
    print(f"  full heads non-vacuity check: value={diff_full_val:.4e}, fail_logit={diff_full_fail:.4e}")

    assert diff_z_vis == 0.0, f"Proprio leaked into Z_vis! diff={diff_z_vis}"
    for k, v in diffs.items():
        assert v == 0.0, f"Proprio leaked into pure-visual head '{k}'! diff={v}"
    assert diff_z_prop > 0.0 and (diff_full_val > 0.0 or diff_full_fail > 0.0), "Full heads ignored proprio!"
    print("  PASS: ZERO proprio sensitivity in Z_vis and ALL 5 pure-visual heads!")


def test_mpc_controller(model: AdroitDINOJEPA, device: torch.device) -> None:
    print("\n[5/6] AdroitJEPAMPCController Functional & Clamping Tests")
    model.eval()
    action_stats = {"scale": np.ones(30, dtype=np.float32) * 1.5, "offset": np.zeros(30, dtype=np.float32)}
    proprio_stats = {"mean": np.zeros(63, dtype=np.float32), "std": np.ones(63, dtype=np.float32)}

    top_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    wrist_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    proprio = np.random.randn(63).astype(np.float32)

    # 1. Full MPC (K=20)
    ctrl_mpc = AdroitJEPAMPCController(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=False))
    ctrl_mpc.reset()
    obs_diag = ctrl_mpc.observe(top_rgb, wrist_rgb, proprio)
    assert {"cur_val", "cur_grasped", "cur_fail"} <= set(obs_diag.keys())
    chunk_mpc, diag_mpc = ctrl_mpc.plan(top_rgb, wrist_rgb, proprio, already_observed=True)
    assert chunk_mpc.shape == (16, 30), f"Bad chunk shape: {chunk_mpc.shape}"
    assert float(chunk_mpc.min()) >= -1.0 and float(chunk_mpc.max()) <= 1.0, "Actions not clamped to [-1, 1]!"
    # Second step exercises warm-start & smoothness penalty
    chunk_mpc2, diag_mpc2 = ctrl_mpc.plan(top_rgb, wrist_rgb, proprio, already_observed=False)
    assert chunk_mpc2.shape == (16, 30)
    assert float(chunk_mpc2.min()) >= -1.0 and float(chunk_mpc2.max()) <= 1.0

    # Test goal_latent branch
    model.goal_latent.copy_(torch.randn_like(model.goal_latent))
    model.goal_latent_valid.fill_(True)
    chunk_goal, _ = ctrl_mpc.plan(top_rgb, wrist_rgb, proprio, already_observed=True)
    assert chunk_goal.shape == (16, 30)
    model.goal_latent_valid.fill_(False)

    # 2. Policy-only mode
    ctrl_pol = AdroitJEPAMPCController(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=True))
    ctrl_pol.reset()
    chunk_pol, diag_pol = ctrl_pol.plan(top_rgb, wrist_rgb, proprio, already_observed=False)
    assert chunk_pol.shape == (16, 30)
    assert float(chunk_pol.min()) >= -1.0 and float(chunk_pol.max()) <= 1.0
    assert diag_pol["overridden"] == 0.0

    print(
        f"  PASS: MPC chunk={chunk_mpc.shape} in [{chunk_mpc.min():.3f}, {chunk_mpc.max():.3f}] "
        f"(best_idx={int(diag_mpc2['best_idx'])}, score={diag_mpc2['best_score']:.3f}), policy_only OK."
    )


def benchmark_gpu_latency(model: AdroitDINOJEPA, device: torch.device) -> dict[str, float]:
    print("\n[6/6] CUDA GPU Latency Benchmark (observe vs plan K=20 vs plan policy_only)")
    model.eval()
    action_stats = {"scale": np.ones(30, dtype=np.float32), "offset": np.zeros(30, dtype=np.float32)}
    proprio_stats = {"mean": np.zeros(63, dtype=np.float32), "std": np.ones(63, dtype=np.float32)}
    top_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    wrist_rgb = np.random.randint(0, 256, size=(192, 192, 3), dtype=np.uint8)
    proprio = np.random.randn(63).astype(np.float32)

    ctrl_mpc = AdroitJEPAMPCController(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=False))
    ctrl_pol = AdroitJEPAMPCController(model, action_stats, proprio_stats, device, cfg=MPCConfig(policy_only=True))

    def _bench(fn, warmup: int = 5, iters: int = 25) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times_ms)), float(np.percentile(times_ms, 50))

    ctrl_mpc.reset()
    ctrl_pol.reset()
    ctrl_mpc.observe(top_rgb, wrist_rgb, proprio)
    ctrl_pol.observe(top_rgb, wrist_rgb, proprio)

    obs_mean, obs_p50 = _bench(lambda: ctrl_mpc.observe(top_rgb, wrist_rgb, proprio))
    mpc_plan_mean, mpc_plan_p50 = _bench(lambda: ctrl_mpc.plan(top_rgb, wrist_rgb, proprio, already_observed=True))
    mpc_e2e_mean, mpc_e2e_p50 = _bench(lambda: ctrl_mpc.plan(top_rgb, wrist_rgb, proprio, already_observed=False))
    pol_plan_mean, pol_plan_p50 = _bench(lambda: ctrl_pol.plan(top_rgb, wrist_rgb, proprio, already_observed=True))
    pol_e2e_mean, pol_e2e_p50 = _bench(lambda: ctrl_pol.plan(top_rgb, wrist_rgb, proprio, already_observed=False))

    results = {
        "observe_mean_ms": obs_mean,
        "observe_p50_ms": obs_p50,
        "plan_mpc_k20_only_mean_ms": mpc_plan_mean,
        "plan_mpc_k20_only_p50_ms": mpc_plan_p50,
        "plan_mpc_k20_e2e_mean_ms": mpc_e2e_mean,
        "plan_mpc_k20_e2e_p50_ms": mpc_e2e_p50,
        "plan_policy_only_mean_ms": pol_plan_mean,
        "plan_policy_only_p50_ms": pol_plan_p50,
        "plan_policy_only_e2e_mean_ms": pol_e2e_mean,
        "plan_policy_only_e2e_p50_ms": pol_e2e_p50,
    }
    print(f"  observe()                        : mean={obs_mean:6.2f} ms | p50={obs_p50:6.2f} ms")
    print(f"  plan(K=20, already_observed=True): mean={mpc_plan_mean:6.2f} ms | p50={mpc_plan_p50:6.2f} ms")
    print(f"  plan(K=20, end-to-end)           : mean={mpc_e2e_mean:6.2f} ms | p50={mpc_e2e_p50:6.2f} ms")
    print(f"  plan(policy_only, observed=True) : mean={pol_plan_mean:6.2f} ms | p50={pol_plan_p50:6.2f} ms")
    print(f"  plan(policy_only, end-to-end)    : mean={pol_e2e_mean:6.2f} ms | p50={pol_e2e_p50:6.2f} ms")
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for this test suite!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running Adroit-DINO-JEPA v5 Model & MPC Tests on {gpu_name} (PyTorch {torch.__version__})")

    cfg = ModelConfig()
    model = AdroitDINOJEPA(cfg=cfg, pretrained_dino=True).to(device)

    test_architecture_and_params(model)
    test_forward_backward_bf16(model, device)
    test_policy_anti_copycat_isolation(model, device)
    test_pure_visual_heads_isolation(model, device)
    test_mpc_controller(model, device)
    benchmark_gpu_latency(model, device)

    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
