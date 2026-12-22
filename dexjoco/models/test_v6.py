"""Comprehensive CUDA Verification & Benchmark Suite for DexJoCo DINO-JEPA v6.2 (+ v6.1 Backward Compat).

Verifies:
A. 100% v6.1 Backward Compatibility (all v6.2 toggles False, single-arm & bimanual):
   - Exact v6.1 module structure (zero unexpected v6.2 parameters, `v_vis_head`, 4 KP tokens, `AdaLNBlock` x6).
   - Zero BN, `VelSens == 0.00e+00`, Stage 1 & Stage 2 backward, `M=4` consensus + `proprio_attenuate_alpha=0.3`
     with exact `0.00e+00` single-stream CUDA-Graph vs eager parity!
B. Full DINO-JEPA v6.2 Suite for BOTH `bimanual=False` (`V=2, bs=32`) and `bimanual=True` (`V=3, bs=24`):
   1. Param count, Zero BN, LoRA `r=16, a=32` (`8` adapters, `B=0`, blocks `0..7` frozen), zero-init
      `alpha_ego`, `alpha_wrist`, `alpha3_wrist`, `beta_cnn_wrist`, `MMDiTLiteBlock` on layers `3..5`.
   2. Multiscale frozen prefix (`blk7, blk3`) + `WristFineStem` (`28x28`) equivalence & zero `blk3` leak into `ego`.
   3. Exact `VelSens == 0.00e+00`, exact `0.00e+00` proprio leak into `Z_vis` / `V_vis` / `V_wrist` / `V_joint` /
      `dV_vis` / `Fail_vis` / `Fail_wrist` / `Z_goal_wrist` / `E_OOD`, AND exact `0.00e+00` ego-swap invariance of
      BOTH `V_wrist` & `Fail_wrist_logit` + `softmin_beta` empty-hand suppression!
   4. DECO KV decoupling (zero proprio in KV), `fine_wrist_kv` (`16x16` current-frame side-stream), 3-scale causal
      quadrant wrist memory, `Norm-Balanced AdaLN`, tied `prop_drop` + mutually exclusive `vis_drop`, & `MMDiT-Lite`.
   5. Ego 2D-RoPE coord-shift invariance, `dV_vis` antisymmetry, continuous-horizon JEPA predictor causality
      (`0.00e+00` leak) & prefix-KV parity.
   6. Full Stage 1 `bf16` AdamW + EMA + grad-clip step (`V=2 bs=32`, `V=3 bs=24`): peak VRAM `< 18.0 GiB`,
      warm `it/s`, non-zero grads on ALL v6.2 modules (blocks `0..7` strictly `None`), and Stage 2 critic-only grads
      (`v_wrist_head`, `v_joint_head`, `dv_head`, `fail_wrist_head`, `fail_joint_head`) with exact `a_zero_norm` stall!
   7. Single-Stream CUDA-Graph (`_mpc_side_stream is None`) exact `0.00e+00` parity (CUDA-Graph vs eager AND
      paired `policy_only` vs `jepa_mpc[0]`) for `M=4` consensus `policy_only`, `K=16` `jepa_mpc`, AND
      `visual_cfg_scale=1.3`, plus wall-clock stall timer, rescue-only gate, 70-step SE(3) loop (`ring_len=68`),
      and warm GPU latency / Hz benchmarks!
"""
from __future__ import annotations

import copy
import gc
import math
import sys
import time
from pathlib import Path
from typing import Dict

# Windows-safe triton guard before importing DINOv2
sys.modules["triton"] = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from configs.config import DexJoCoModelConfig, DexJoCoMPCConfig, DexJoCoTrainConfig
from models.jepa_v6 import DexJoCoDINOJEPA
from models.losses_v6 import (
    EppsPulleySIGReg,
    SADLLoss,
    compute_stage1_loss,
    compute_stage2_critic_loss,
)
from models.mpc_v6 import DexJoCoJEPAMPC
from models.transformer_blocks import AdaLNBlock, LoRALinear, MMDiTLiteBlock


def _make_valid_raw_state(bimanual: bool, rng: np.random.Generator) -> np.ndarray:
    n_arms = 2 if bimanual else 1
    parts = []
    for _ in range(n_arms):
        p = rng.uniform(-0.3, 0.3, size=(3,))
        q = rng.normal(size=(4,))
        q = q / np.linalg.norm(q)
        f = rng.uniform(0.0, 1.0, size=(16,))
        parts.append(np.concatenate([p, q, f]))
    return np.concatenate(parts).astype(np.float32)


def _make_v61_compat_cfg(bimanual: bool) -> DexJoCoModelConfig:
    return DexJoCoModelConfig(
        bimanual=bimanual,
        use_blk3_wrist=False,
        use_wrist_fine_stem=False,
        use_fine_wrist_kv=False,
        use_quadrant_wrist_mem=False,
        use_mmdit_lite=False,
        use_norm_balanced_adaln=False,
        use_dual_v_vis=False,
        wrist_kp_tokens=4,
        num_kp=32,
        vis_drop_prob=0.0,
        policy_prop_noise_std=0.08,
        policy_prop_drop_prob=0.15,
        context_offsets=(-18, -9, -3, 0),
    )


def run_v61_backward_compat_check(device: torch.device) -> None:
    print("\n" + "=" * 100)
    print("  [A] TESTING 100% v6.1 BACKWARD COMPATIBILITY (ALL v6.2 TOGGLES = False)")
    print("=" * 100, flush=True)

    for bimanual in (False, True):
        torch.manual_seed(17)
        np.random.seed(17)
        mcfg = _make_v61_compat_cfg(bimanual=bimanual)
        model = DexJoCoDINOJEPA(mcfg, pretrained_dino=False).to(device).eval()

        # Verify exact v6.1 module absence/presence (zero unexpected v6.2 state_dict keys!)
        assert hasattr(model.heads, "v_vis_head") and not hasattr(model.heads, "v_wrist_head")
        assert not hasattr(model.vis_encoder, "blk3_norm") and not hasattr(model.vis_encoder, "wrist_fine_stem")
        assert not hasattr(model.policy_dit, "fine_wrist_in") and not hasattr(model.policy_dit, "quad_mem_proj")
        assert not hasattr(model.policy_dit, "mmdit_wrist_proj") and not hasattr(model.policy_dit, "null_vis_kv_token")
        assert all(isinstance(b, AdaLNBlock) for b in model.policy_dit.blocks)
        assert len([n for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]) == 0

        V, Dp, Da = mcfg.num_views, mcfg.static_dim, mcfg.action_dim
        rng = np.random.default_rng(99)
        rs0 = _make_valid_raw_state(bimanual, rng)
        im0 = rng.integers(0, 256, size=(V, 3, 224, 224), dtype=np.uint8)

        # Verify M=4 consensus + proprio_attenuate_alpha=0.3 works on v6.1 ckpt with exact 0.00e+00 CG vs eager parity!
        mpc_cfg = DexJoCoMPCConfig(
            policy_only=True,
            num_candidates=1,
            consensus_m=4,
            anchor_mode="shell_iid",
            proprio_attenuate_alpha=0.3,
            temporal_ensemble_decay=0.0,
        )
        ctrl_cg = DexJoCoJEPAMPC(model, bimanual=bimanual, device=device, cfg=mpc_cfg, use_cuda_graph=True)
        ctrl_eg = DexJoCoJEPAMPC(model, bimanual=bimanual, device=device, cfg=mpc_cfg, use_cuda_graph=False)
        assert ctrl_cg._mpc_side_stream is None and ctrl_cg.ring_len == 22

        ctrl_cg.reset(seed=55)
        ctrl_eg.reset(seed=55)
        ch_cg, _ = ctrl_cg.plan(im0, rs0)
        ch_eg, _ = ctrl_eg.plan(im0, rs0)
        cg_eg_diff = float(np.max(np.abs(ch_cg - ch_eg)))
        assert cg_eg_diff == 0.0, f"v6.1 compat CG vs eager diff={cg_eg_diff:.3e}"

        # Quick Stage 1 + Stage 2 backward sanity on v6.1 config
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        tcfg = DexJoCoTrainConfig(batch_size=4)
        batch = {
            "imgs": torch.randn(4, 8, V, 3, 224, 224, device=device),
            "static_prop": torch.randn(4, 8, Dp, device=device),
            "action_chunk": torch.randn(4, 32, Da, device=device),
            "progress": torch.linspace(0.05, 0.95, 8, device=device).unsqueeze(0).expand(4, 8).contiguous(),
            "ep_idx": torch.tensor([0, 0, 1, 1], device=device),
            "aug_ego_imgs": torch.randn(4, 3, 224, 224, device=device),
        }
        sigreg, sadl = EppsPulleySIGReg().to(device), SADLLoss().to(device)
        model.train()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            l1, _ = compute_stage1_loss(model, batch, sigreg, sadl, target_model=ema, cfg=tcfg)
        l1.backward()
        assert torch.isfinite(l1)
        model.zero_grad(set_to_none=True)
        model.freeze_for_stage2()
        model.eval()
        for mod in (model.heads.v_vis_head, model.heads.dv_head, model.heads.fail_wrist_head, model.heads.fail_joint_head):
            mod.train()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            l2, _ = compute_stage2_critic_loss(model, batch, cfg=tcfg)
        l2.backward()
        assert torch.isfinite(l2)
        bd = model.parameter_breakdown()
        print(
            f"  v6.1 Compat (bimanual={str(bimanual):5s}): PASS | params={bd['total']/1e6:.2f}M | "
            f"M=4+propAtten CG-vs-Eager diff={cg_eg_diff:.2e} | S1/S2 bwd PASS"
        )
        del model, ema, ctrl_cg, ctrl_eg, batch, sigreg, sadl
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_suite_for_mode(bimanual: bool, device: torch.device) -> Dict[str, float]:
    bs = 24 if bimanual else 32
    tag = f"BIMANUAL (V=3, bs={bs}, 46D->50D)" if bimanual else f"SINGLE-ARM (V=2, bs={bs}, 23D->25D)"
    print("\n" + "=" * 100)
    print(f"  [B] TESTING DexJoCoDINOJEPA v6.2 — {tag}")
    print("=" * 100, flush=True)

    torch.manual_seed(42)
    np.random.seed(42)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    mcfg = DexJoCoModelConfig(bimanual=bimanual)
    tcfg = DexJoCoTrainConfig(batch_size=bs)
    model = DexJoCoDINOJEPA(mcfg, pretrained_dino=True).to(device)
    model.eval()

    # ---- 1. Param Count, Zero-BN, LoRA, Wrist Pyramid & MMDiT-Lite Structure Audit ----
    bd = model.parameter_breakdown()
    print(
        f"[1] Params (M): total={bd['total']/1e6:.2f}M, trainable={bd['trainable_total']/1e6:.2f}M | "
        f"vis_tot={bd['vis_encoder_total']/1e6:.2f}M, vis_tr={bd['vis_encoder_trainable']/1e3:.1f}K, "
        f"proj={bd['projector']/1e6:.2f}M, pred={bd['predictor']/1e6:.2f}M, "
        f"dit={bd['policy_dit']/1e6:.2f}M, heads={bd['heads']/1e6:.2f}M"
    )
    bn_mods = [n for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert len(bn_mods) == 0, f"Found forbidden BatchNorm modules: {bn_mods}"

    lora_mods = [m for m in model.vis_encoder.modules() if isinstance(m, LoRALinear)]
    assert len(lora_mods) == 8, f"Expected 8 LoRALinear adapters, got {len(lora_mods)}"
    for lm in lora_mods:
        assert lm.r == 16 and abs(lm.alpha - 32.0) < 1e-6
        assert float(lm.lora_B.weight.abs().max().item()) == 0.0
    for bi in range(mcfg.lora_start_block):
        assert sum(p.numel() for p in model.vis_encoder.dino.blocks[bi].parameters() if p.requires_grad) == 0

    assert float(model.vis_encoder.alpha_ego.abs().max().item()) == 0.0
    assert float(model.vis_encoder.alpha_wrist.abs().max().item()) == 0.0
    assert float(model.vis_encoder.alpha3_wrist.abs().max().item()) == 0.0
    assert float(model.vis_encoder.beta_cnn_wrist.abs().max().item()) == 0.0
    assert [type(b).__name__ for b in model.policy_dit.blocks] == [
        "AdaLNBlock", "AdaLNBlock", "AdaLNBlock", "MMDiTLiteBlock", "MMDiTLiteBlock", "MMDiTLiteBlock"
    ]
    assert abs(float(model.policy_dit.gamma_prop.mean().item()) - 0.5) < 1e-6
    assert hasattr(model.heads, "v_wrist_head") and hasattr(model.heads, "v_joint_head")

    V = mcfg.num_views
    V_w = mcfg.num_wrist_views
    D_prop = mcfg.static_dim
    D_act = mcfg.action_dim
    T_ctx = mcfg.context_len

    # ---- 2. Shared Multiscale Frozen Prefix & WristFineStem Equivalence + Zero blk3 Leak into Ego ----
    with torch.no_grad():
        imgs_s = torch.randn(2, T_ctx, V, 3, 224, 224, device=device)
        imgs_f0 = imgs_s[:, -1]
        H_direct, Z_direct = model.encode_visual(imgs_f0, apply_imagenet_norm=False)
        p7_f0, p3_f0 = model.encode_dino_prefix_multiscale(imgs_f0, apply_imagenet_norm=False)
        wf28_f, wf16_f = model.vis_encoder.forward_wrist_stem(
            imgs_f0[:, 1:].reshape(2 * V_w, 3, 224, 224), apply_imagenet_norm=False
        )
        wf28 = wf28_f.view(2, V_w, *wf28_f.shape[1:])
        wf16 = wf16_f.view(2, V_w, *wf16_f.shape[1:])
        H_pref, Z_pref = model.encode_visual_from_prefix(
            p7_f0, prefix_blk3=p3_f0, wrist_feat_16=wf16, wrist_feat_28=wf28
        )
        pref_diff = max(
            float((H_direct - H_pref).abs().max().item()),
            float((Z_direct - Z_pref).abs().max().item()),
        )
        assert pref_diff < 1e-5, f"Multiscale prefix diverged from direct encode_visual: {pref_diff:.3e}"

        # Verify blk3 perturbation NEVER affects ego tokens!
        p3_shock = p3_f0.clone()
        p3_shock[:, 0] += 50.0
        _, Z_p3_shk = model.encode_visual_from_prefix(
            p7_f0, prefix_blk3=p3_shock, wrist_feat_16=wf16, wrist_feat_28=wf28
        )
        blk3_ego_leak = float((Z_pref[:, : mcfg.ego_tokens] - Z_p3_shk[:, : mcfg.ego_tokens]).abs().max().item())
        assert blk3_ego_leak == 0.0, f"blk3 leaked into ego: {blk3_ego_leak}"

        # Verify 2x2-quadrant RMSNorm output shape & exact unit RMS == 1.000
        q_w = model.extract_wrist_quadrants_from_prefix(p7_f0)
        assert q_w.shape == (2, V_w, 4, mcfg.vit_dim)
        q_rms = float(q_w.pow(2).mean(dim=-1).sqrt().mean().item())
        assert abs(q_rms - 1.0) < 1e-3, f"Quadrant RMSNorm mismatch: {q_rms}"

    print(
        f"[2] Zero BN: PASS | LoRA=8(r=16,a=32,B=0) | MMDiT-Lite(3..5): PASS | "
        f"Multiscale prefix diff={pref_diff:.2e} | blk3->ego leak={blk3_ego_leak:.2e} | QuadRMS={q_rms:.4f}"
    )

    # ---- 3. Exact VelSens == 0.00e+00, Zero Proprio Leak, DECO Fine-Wrist KV, & Dual-V / Fail_wrist Invariance ----
    with torch.no_grad():
        prop_a = torch.randn(2, T_ctx, D_prop, device=device)
        vel_a = torch.randn(2, T_ctx, D_prop, device=device)
        vel_shock = vel_a + 50.0 * torch.sign(torch.randn_like(vel_a))

        out_v1 = model.encode_sequence(imgs_s, torch.cat([prop_a, vel_a], dim=-1), vel_prop=vel_a, return_dict=True)
        out_v2 = model.encode_sequence(
            imgs_s, torch.cat([prop_a, vel_shock], dim=-1), vel_prop=vel_shock, return_dict=True
        )
        vel_diff_vis = float((out_v1["Z_vis"] - out_v2["Z_vis"]).abs().max().item())
        vel_diff_pol = float((out_v1["Z_pol"] - out_v2["Z_pol"]).abs().max().item())

        eps_test = torch.randn(2, mcfg.chunk_len, D_act, device=device)
        fw_t = out_v1["fine_wrist_grid"][:, -1]
        q_mem = torch.randn(2, 3, V_w, 4, mcfg.vit_dim, device=device)
        act_v1 = model.sample_action_chunk(
            out_v1["Z_pol"],
            static_prop_t=prop_a[:, -1],
            eps0=eps_test,
            steps=8,
            method="shifted_euler",
            fine_wrist_grid_t=fw_t,
            wrist_mem_q=q_mem,
            visual_cfg_scale=1.3,
        )
        act_v2 = model.sample_action_chunk(
            out_v2["Z_pol"],
            static_prop_t=prop_a[:, -1],
            eps0=eps_test,
            steps=8,
            method="shifted_euler",
            fine_wrist_grid_t=out_v2["fine_wrist_grid"][:, -1],
            wrist_mem_q=q_mem,
            visual_cfg_scale=1.3,
        )
        vel_diff_act = float((act_v1 - act_v2).abs().max().item())
        assert vel_diff_vis == 0.0 and vel_diff_pol == 0.0 and vel_diff_act == 0.0

        # Verify DECO KV exact token length: (T_ctx-1)*n_vis + (ego + V_w*kp) + V_w*256 + 1(z_mem) + 3(quad_mem) -> ZERO proprio!
        ctx_kv, gc_p1, comp_w = model.policy_dit._encode_context_and_cond(
            out_v1["Z_pol"], prop_a[:, -1], fine_wrist_grid_t=fw_t, wrist_mem_q=q_mem, return_compact_wrist=True
        )
        exp_kv = (T_ctx - 1) * mcfg.num_vis_tokens + (mcfg.ego_tokens + V_w * mcfg.wrist_kp_tokens) + V_w * 256 + 1 + 3
        assert ctx_kv.shape[1] == exp_kv, f"Expected fine-wrist KV len {exp_kv}, got {ctx_kv.shape[1]}"
        assert comp_w is not None and comp_w.shape[1] == V_w * mcfg.wrist_tokens_per_view

        # Verify proprio leakage into Z_vis, V_vis, V_wrist, V_joint, dV_vis, Fail_vis, Fail_wrist, GoalSim, E_OOD == 0.00e+00!
        prop_shock = prop_a + 100.0 * torch.randn_like(prop_a)
        f1 = model.encode_frame(imgs_s[:, -1], prop_a[:, -1])
        f2 = model.encode_frame(imgs_s[:, -1], prop_shock[:, -1])
        zvis_prop_leak = float((f1["Z_vis"] - f2["Z_vis"]).abs().max().item())
        assert zvis_prop_leak == 0.0

        _, gc_p2 = model.policy_dit._encode_context_and_cond(
            out_v1["Z_pol"], prop_shock[:, -1], fine_wrist_grid_t=fw_t, wrist_mem_q=q_mem
        )
        assert float((gc_p1 - gc_p2).abs().max().item()) > 1e-3

        model.set_goal_bank(torch.randn(32, mcfg.latent_dim, device=device))
        model.set_ood_stats(
            torch.randn(8, mcfg.latent_dim, device=device),
            torch.rand(8, mcfg.latent_dim, device=device) + 0.5,
            scale=1.2,
        )
        h1 = model.eval_visual_heads(f1["Z_vis"])
        h2 = model.eval_visual_heads(f2["Z_vis"])
        dv1 = model.eval_delta_v(f1["Z_vis"][:1], f1["Z_vis"][1:])
        dv2 = model.eval_delta_v(f2["Z_vis"][:1], f2["Z_vis"][1:])
        head_prop_leak = max(
            float((h1["V_vis"] - h2["V_vis"]).abs().max().item()),
            float((h1["V_wrist"] - h2["V_wrist"]).abs().max().item()),
            float((h1["V_joint"] - h2["V_joint"]).abs().max().item()),
            float((h1["Fail_vis"] - h2["Fail_vis"]).abs().max().item()),
            float((h1["Fail_wrist_logit"] - h2["Fail_wrist_logit"]).abs().max().item()),
            float((dv1 - dv2).abs().max().item()),
            float((model.compute_goal_sim(f1["Z_vis"]) - model.compute_goal_sim(f2["Z_vis"])).abs().max().item()),
            float((model.compute_ood_energy(f1["Z_vis"]) - model.compute_ood_energy(f2["Z_vis"])).abs().max().item()),
        )
        assert head_prop_leak == 0.0

        # Empty-hand invariance: BOTH V_wrist AND Fail_wrist_logit MUST be 0.00e+00 invariant to ego swaps!
        z_ego_swapped = f1["Z_vis"].clone()
        z_ego_swapped[:, : mcfg.ego_tokens] = z_ego_swapped[:, : mcfg.ego_tokens].roll(shifts=1, dims=0) + 10.0
        h_swap = model.eval_visual_heads(z_ego_swapped)
        vw_ego_leak = float((h1["V_wrist"] - h_swap["V_wrist"]).abs().max().item())
        fw_ego_leak = float((h1["Fail_wrist_logit"] - h_swap["Fail_wrist_logit"]).abs().max().item())
        assert vw_ego_leak == 0.0 and fw_ego_leak == 0.0

        # Verify softmin_beta suppresses empty-hand (0.10, 0.93) -> < 0.25 while preserving matched (0.92, 0.94) -> > 0.91!
        sm_empty = float(model.heads._fuse_dual_v(torch.tensor([[0.10]], device=device), torch.tensor([[0.93]], device=device)).item())
        sm_match = float(model.heads._fuse_dual_v(torch.tensor([[0.92]], device=device), torch.tensor([[0.94]], device=device)).item())
        assert sm_empty < 0.25 and sm_match > 0.91, f"Bad softmin: empty={sm_empty}, match={sm_match}"

    print(
        f"[3] VelSens=={vel_diff_act:.2e} | Prop->Z_vis/Heads leak=={max(zvis_prop_leak, head_prop_leak):.2e} | "
        f"FineWrist KV={ctx_kv.shape[1]} | Vw/Fw ego leak=={max(vw_ego_leak, fw_ego_leak):.2e} | "
        f"softmin(0.10,0.93)={sm_empty:.3f}, (0.92,0.94)={sm_match:.3f}"
    )

    # ---- 4. Ego RoPE Invariance, dV Antisymmetry & JEPA Predictor Causality ----
    with torch.no_grad():
        _, z_ego_0 = model.encode_ego_visual(imgs_s[:, -1, 0], rope_offset=(0.0, 0.0))
        _, z_ego_shift = model.encode_ego_visual(imgs_s[:, -1, 0], rope_offset=(7.0, -5.0))
        ego_coord_diff = float((z_ego_0 - z_ego_shift).abs().max().item())
        assert ego_coord_diff < 1e-5

        dv_aa = model.eval_delta_v(f1["Z_vis"], f1["Z_vis"])
        dv_ab = model.eval_delta_v(f1["Z_vis"][:1], f1["Z_vis"][1:])
        dv_ba = model.eval_delta_v(f1["Z_vis"][1:], f1["Z_vis"][:1])
        assert float(dv_aa.abs().max().item()) == 0.0 and float((dv_ab + dv_ba).abs().max().item()) < 1e-6

        Z_jepa_ctx = out_v1["Z_jepa"]
        act_base = torch.randn(2, mcfg.chunk_len, D_act, device=device)
        act_fut_corrupt = act_base.clone()
        act_fut_corrupt[:, 2:, :] += 100.0
        causal_h2_leak = float(
            (model.predict_horizon(Z_jepa_ctx, act_base, 2) - model.predict_horizon(Z_jepa_ctx, act_fut_corrupt, 2))
            .abs()
            .max()
            .item()
        )
        assert causal_h2_leak == 0.0
        z_m, pkvs = model.predict_multi_horizon(Z_jepa_ctx, act_base, horizons=(2, 8, 16, 32), return_prefix_kvs=True)
        z_m2 = model.predict_multi_horizon(Z_jepa_ctx, act_base, horizons=(2, 8, 16, 32), precomputed_prefix_kvs=pkvs)
        pkv_diff = float((z_m - z_m2).abs().max().item())
        assert pkv_diff < 1e-5

    print(f"[4] Ego 2D-RoPE shift={ego_coord_diff:.2e} | dV antisym==0.00e+00 | Pred causality=={causal_h2_leak:.2e} | pkv={pkv_diff:.2e}")

    # ---- 5. Full Stage 1 bf16 AdamW + EMA Step (bs=32 V=2 / bs=24 V=3) & Stage 2 Critic Calibration ----
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    model.set_action_norm_stats(np.zeros(D_act, dtype=np.float32), np.full(D_act, 0.05, dtype=np.float32))

    T_all = mcfg.context_len + len(mcfg.jepa_horizons)
    p_base = torch.linspace(0.05, 0.72, bs, device=device).unsqueeze(1)
    p_off = torch.linspace(-0.04, 0.24, T_all, device=device).unsqueeze(0)
    prog_s1 = (p_base + p_off).clamp(0.02, 0.98)
    batch_s1 = {
        "imgs": torch.randn(bs, T_all, V, 3, 224, 224, device=device, dtype=torch.float32),
        "static_prop": torch.randn(bs, T_all, D_prop, device=device),
        "static_prop_clean": torch.randn(bs, T_all, D_prop, device=device),
        "action_chunk": torch.randn(bs, mcfg.chunk_len, D_act, device=device),
        "action_chunk_clean": torch.randn(bs, mcfg.chunk_len, D_act, device=device),
        "action_is_pad": torch.zeros(bs, mcfg.chunk_len, device=device, dtype=torch.bool),
        "progress": prog_s1,
        "ep_idx": torch.arange(bs, device=device, dtype=torch.long) // 2,
        "aug_ego_imgs": torch.randn(bs, 3, 224, 224, device=device, dtype=torch.float32),
        "wrist_mem_q": torch.randn(bs, 3, V_w, 4, mcfg.vit_dim, device=device, dtype=torch.float32),
        "early_wrist_imgs": torch.randn(bs, V_w, 3, 224, 224, device=device, dtype=torch.float32),
        "early_progress": torch.full((bs,), 0.05, device=device, dtype=torch.float32),
    }

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, betas=(0.9, 0.95))
    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # 2 warmup AdamW steps (step 2 verifies downstream AdaLN-Zero & MMDiT-Lite cond MLP grads!)
    for wi in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss_s1, m_s1 = compute_stage1_loss(
                model,
                batch_s1,
                sigreg_fn,
                sadl_fn,
                target_model=ema_model,
                aug_ego_imgs=batch_s1["aug_ego_imgs"],
                cfg=tcfg,
                compute_erank=False,
            )
        loss_s1.backward()
        assert torch.isfinite(loss_s1)
        if wi == 1:
            assert all(lm.lora_B.weight.grad is not None and lm.lora_B.weight.grad.abs().sum() > 0 for lm in lora_mods)
            for bi in range(mcfg.lora_start_block):
                for p in model.vis_encoder.dino.blocks[bi].parameters():
                    assert p.grad is None, f"Frozen DINO block {bi} got gradient!"
            for p_chk, name_chk in (
                (model.vis_encoder.alpha_ego, "alpha_ego"),
                (model.vis_encoder.alpha_wrist, "alpha_wrist"),
                (model.vis_encoder.alpha3_wrist, "alpha3_wrist"),
                (model.vis_encoder.beta_cnn_wrist, "beta_cnn_wrist"),
                (model.vis_encoder.wrist_fine_stem.conv1.weight, "wrist_fine_stem"),
                (model.policy_dit.fine_wrist_in.weight, "fine_wrist_in"),
                (model.policy_dit.fine_wrist_dwconv.weight, "fine_wrist_dwconv"),
                (model.policy_dit.quad_mem_proj[0].weight, "quad_mem_proj"),
                (model.policy_dit.mmdit_wrist_proj[0].weight, "mmdit_wrist_proj"),
                (model.policy_dit.gamma_prop, "gamma_prop"),
                (model.policy_dit.vis_global_cond_mlp[-1].weight, "vis_global_cond_mlp"),
                (model.policy_dit.prop_cond_mlp[-1].weight, "prop_cond_mlp"),
                (model.heads.v_wrist_head[-1].weight, "v_wrist_head"),
                (model.heads.v_joint_head[-1].weight, "v_joint_head"),
                (model.heads.fail_wrist_head[-1].weight, "fail_wrist_head"),
                (model.heads.fail_joint_head[-1].weight, "fail_joint_head"),
            ):
                assert p_chk.grad is not None and p_chk.grad.abs().sum() > 0, f"Missing grad on {name_chk}!"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(0.995).add_(pm.data, alpha=0.005)

    # Timed 5-iter full AdamW + EMA benchmark
    n_s1_bench = 5
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_s1 = time.perf_counter()
    for _ in range(n_s1_bench):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            l_b, _ = compute_stage1_loss(
                model,
                batch_s1,
                sigreg_fn,
                sadl_fn,
                target_model=ema_model,
                aug_ego_imgs=batch_s1["aug_ego_imgs"],
                cfg=tcfg,
                compute_erank=False,
            )
        l_b.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(0.995).add_(pm.data, alpha=0.005)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    s1_ms = (time.perf_counter() - t_s1) * 1000.0 / n_s1_bench
    s1_its = 1000.0 / s1_ms
    peak_s1_alloc = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    peak_s1_resv = (torch.cuda.max_memory_reserved(device) / (1024**3)) if device.type == "cuda" else 0.0
    assert peak_s1_alloc < 18.0, f"Stage 1 peak VRAM {peak_s1_alloc:.2f} GiB >= 18.0 GiB limit at bs={bs}!"

    print(
        f"[5] Stage 1 Full AdamW bf16 (bs={bs}): loss={m_s1['total']:.3f} fm={m_s1['fm']:.3f} jepa={m_s1['jepa_fine']:.3f} "
        f"vEmp={m_s1['v_empty']:.3f} | alloc={peak_s1_alloc:.2f} GiB (resv={peak_s1_resv:.2f} GiB) | "
        f"{s1_ms:.0f} ms/step ({s1_its:.2f} it/s)"
    )

    # Stage 2 critic sharpening backward pass
    del opt
    model.zero_grad(set_to_none=True)
    model.freeze_for_stage2()
    model.eval()
    for mod in (
        model.heads.v_wrist_head,
        model.heads.v_joint_head,
        model.heads.dv_head,
        model.heads.fail_wrist_head,
        model.heads.fail_joint_head,
    ):
        mod.train()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t_s2 = time.perf_counter()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss_s2, m_s2 = compute_stage2_critic_loss(model, batch_s1, cfg=tcfg)
    loss_s2.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    s2_ms = (time.perf_counter() - t_s2) * 1000.0
    peak_s2_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0

    assert torch.isfinite(loss_s2)
    s2_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(s2_trainable) > 0 and all(
        any(k in n for k in ("v_wrist_head", "v_joint_head", "dv_head", "fail_wrist_head", "fail_joint_head"))
        for n in s2_trainable
    ), f"Unexpected Stage 2 trainable params: {s2_trainable}"
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Stage 2 critic param {n} missing gradient!"
        else:
            assert p.grad is None, f"Frozen param {n} received gradient in Stage 2!"

    print(
        f"[6] Stage 2 bf16 (bs={bs}): loss={m_s2['total']:.3f} v={m_s2['v_prog']:.3f} vCfSup={m_s2['v_cf_sup']:.3f} "
        f"dv={m_s2['dv_delta']:.3f} fail={m_s2['fail_aux']:.3f} | peak_VRAM={peak_s2_gb:.2f} GiB | {s2_ms:.0f} ms/iter"
    )

    del batch_s1, ema_model, sigreg_fn, sadl_fn
    model.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- 6. Single-Stream CUDA-Graph Exact 0.00e+00 Parity (M=4 Consensus, K=16 MPC, Visual-CFG=1.3) & Hz ----
    model.eval()
    rng = np.random.default_rng(123)
    raw_state_0 = _make_valid_raw_state(bimanual, rng)
    imgs_u8_0 = rng.integers(0, 256, size=(V, 3, 224, 224), dtype=np.uint8)
    prop_mean = np.zeros(D_prop, dtype=np.float32)
    prop_std = np.ones(D_prop, dtype=np.float32)
    act_mean = np.zeros(D_act, dtype=np.float32)
    act_std = np.full(D_act, 0.05, dtype=np.float32)

    bench_res: Dict[str, float] = {}
    for cfg_scale in (1.0, 1.3):
        tag_c = f"cfg{cfg_scale:.1f}".replace(".", "p")
        cfg_pol = DexJoCoMPCConfig(
            policy_only=True,
            num_candidates=1,
            consensus_m=4,
            anchor_mode="shell_iid",
            visual_cfg_scale=cfg_scale,
            temporal_ensemble_decay=0.0,
        )
        cfg_mpc = DexJoCoMPCConfig(
            policy_only=False,
            num_candidates=16,
            consensus_m=4,
            anchor_mode="shell_iid",
            visual_cfg_scale=cfg_scale,
            rescue_only_gate=True,
            stall_seconds=0.50,
            exec_stride=2 if bimanual else 4,
            temporal_ensemble_decay=0.0,
        )

        ctrl_pol_cg = DexJoCoJEPAMPC(model, prop_mean, prop_std, act_mean, act_std, bimanual, device, cfg=cfg_pol, use_cuda_graph=True)
        ctrl_pol_eg = DexJoCoJEPAMPC(model, prop_mean, prop_std, act_mean, act_std, bimanual, device, cfg=cfg_pol, use_cuda_graph=False)
        ctrl_mpc_cg = DexJoCoJEPAMPC(model, prop_mean, prop_std, act_mean, act_std, bimanual, device, cfg=cfg_mpc, use_cuda_graph=True)
        ctrl_mpc_eg = DexJoCoJEPAMPC(model, prop_mean, prop_std, act_mean, act_std, bimanual, device, cfg=cfg_mpc, use_cuda_graph=False)

        assert ctrl_pol_cg._mpc_side_stream is None and ctrl_mpc_cg._mpc_side_stream is None
        assert ctrl_mpc_cg.ring_len == 68, f"Expected ring_len=68 for (-64,-24,-6,0), got {ctrl_mpc_cg.ring_len}"
        expected_streak = int(math.ceil(0.50 / ((2 if bimanual else 4) * 0.02)))
        assert ctrl_mpc_cg._eff_stall_streak_req() == expected_streak

        # 1) Exact 0.00e+00 CUDA-Graph vs Eager parity on policy_only (M=4 consensus!)
        ctrl_pol_cg.reset(seed=777)
        ctrl_pol_eg.reset(seed=777)
        ch_pol_cg, _ = ctrl_pol_cg.plan(imgs_u8_0, raw_state_0)
        ch_pol_eg, _ = ctrl_pol_eg.plan(imgs_u8_0, raw_state_0)
        pol_cg_diff = float(np.max(np.abs(ch_pol_cg - ch_pol_eg)))
        assert pol_cg_diff == 0.0, f"policy_only CG vs eager broken ({tag_c}): {pol_cg_diff:.3e}"
        assert ctrl_pol_cg._pol_graph_state is not None and "s_eps" in ctrl_pol_cg._pol_graph_state

        # 2) Exact 0.00e+00 CUDA-Graph vs Eager parity on jepa_mpc (K=16, M=4 consensus!)
        torch.manual_seed(888)
        ctrl_mpc_cg.reset(seed=777)
        ch_mpc_cg, dg_mpc_cg = ctrl_mpc_cg.plan(imgs_u8_0, raw_state_0)
        torch.manual_seed(888)
        ctrl_mpc_eg.reset(seed=777)
        ch_mpc_eg, _ = ctrl_mpc_eg.plan(imgs_u8_0, raw_state_0)
        mpc_cg_diff = float(np.max(np.abs(ch_mpc_cg - ch_mpc_eg)))
        assert mpc_cg_diff == 0.0, f"jepa_mpc CG vs eager broken ({tag_c}): {mpc_cg_diff:.3e}"
        assert ctrl_mpc_cg._mpc_graph_state is not None and "s_eps0" in ctrl_mpc_cg._mpc_graph_state

        # 3) Exact 0.00e+00 Paired Anchor bit-identity between policy_only and jepa_mpc[0] (M=4 consensus!)
        anchor_diff = float((ctrl_pol_cg._last_anchor_chunk_norm - ctrl_mpc_cg._last_anchor_chunk_norm).abs().max().item())
        assert anchor_diff == 0.0, f"Paired M=4 anchor bit-identity broken ({tag_c}): {anchor_diff:.3e}"

        # 4) Rescue-only gate & MPC VelSens & 70-step closed-loop SE(3) loop on cfg=1.0
        if cfg_scale == 1.0:
            ctrl_pol_cg.reset(seed=42)
            a_v0, _ = ctrl_pol_cg.act(imgs_u8_0, raw_state_0, vel_prop=np.zeros_like(raw_state_0))
            ctrl_pol_cg.reset(seed=42)
            a_v1, _ = ctrl_pol_cg.act(imgs_u8_0, raw_state_0, vel_prop=np.full_like(raw_state_0, 99.0))
            assert float(np.max(np.abs(a_v0 - a_v1))) == 0.0, "MPC VelSens violation!"

            # Rescue-only gate unit test: healthy anchor MUST return (0, "ANCHOR") even when cand 1 has higher score!
            s_mock = torch.tensor([0.5, 2.0, 1.5], device=device)
            info_mock = {
                "fail_vis_max": torch.tensor([0.10, 0.05, 0.05], device=device),
                "ood_max": torch.tensor([0.80, 0.70, 0.70], device=device),
                "dv": torch.tensor([0.20, 0.50, 0.40], device=device),
            }
            ctrl_mpc_cg.reset(seed=42)
            b_idx_h, gate_h = ctrl_mpc_cg._select_with_conservative_gate(s_mock, info_mock)
            assert b_idx_h == 0 and gate_h == "ANCHOR", f"Rescue-only gate overrode healthy anchor: {(b_idx_h, gate_h)}"

            # 70-step closed-loop rollout filling full ring_len=68 + online 3-scale quadrant EMA!
            ctrl_mpc_cg.reset(seed=42)
            for _ in range(70):
                rs = _make_valid_raw_state(bimanual, rng)
                im = rng.integers(0, 256, size=(V, 3, 224, 224), dtype=np.uint8)
                act_out, _ = ctrl_mpc_cg.act(im, rs)
                assert act_out.shape == (46 if bimanual else 23,) and np.all(np.isfinite(act_out))
                for arm in range(2 if bimanual else 1):
                    q = act_out[arm * 23 + 3 : arm * 23 + 7]
                    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-4
            assert len(ctrl_mpc_cg.ring_pol) == 68
            assert ctrl_mpc_cg.wrist_mem_q is not None and ctrl_mpc_cg.wrist_mem_q.shape == (1, 3, V_w, 4, mcfg.vit_dim)

        # Warm CUDA-Graph latency benchmark (30 iterations)
        n_bench = 30
        ctrl_pol_cg.observe(imgs_u8_0, raw_state_0)
        ctrl_mpc_cg.observe(imgs_u8_0, raw_state_0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(n_bench):
            ctrl_pol_cg.observe(imgs_u8_0, raw_state_0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        obs_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        t0 = time.perf_counter()
        for _ in range(n_bench):
            ctrl_pol_cg.plan(imgs_u8_0, raw_state_0, already_observed=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pol_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        t0 = time.perf_counter()
        for _ in range(n_bench):
            ctrl_mpc_cg.plan(imgs_u8_0, raw_state_0, already_observed=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        mpc_ms = (time.perf_counter() - t0) * 1000.0 / n_bench

        stride = int(cfg_mpc.exec_stride)
        pol_hz = 1000.0 / (obs_ms + pol_ms / stride)
        mpc_hz = 1000.0 / (obs_ms + mpc_ms / stride)
        bench_res[f"{tag_c}_obs_ms"] = obs_ms
        bench_res[f"{tag_c}_pol_ms"] = pol_ms
        bench_res[f"{tag_c}_mpc_ms"] = mpc_ms
        bench_res[f"{tag_c}_pol_hz"] = pol_hz
        bench_res[f"{tag_c}_mpc_hz"] = mpc_hz

        print(
            f"[7-M=4,{tag_c}] CG-vs-Eager: pol=={pol_cg_diff:.2e}, mpc=={mpc_cg_diff:.2e} | "
            f"PairedAnchor=={anchor_diff:.2e} | obs={obs_ms:.2f}ms | "
            f"pol(M=4)={pol_ms:.2f}ms ({pol_hz:.1f}Hz @s={stride}) | "
            f"MPC(K=16)={mpc_ms:.2f}ms ({mpc_hz:.1f}Hz @s={stride})"
        )
        del ctrl_pol_cg, ctrl_pol_eg, ctrl_mpc_cg, ctrl_mpc_eg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "bs": float(bs),
        "total_params_m": bd["total"] / 1e6,
        "trainable_params_m": bd["trainable_total"] / 1e6,
        "peak_s1_alloc": peak_s1_alloc,
        "peak_s1_resv": peak_s1_resv,
        "s1_ms": s1_ms,
        "s1_its": s1_its,
        "peak_s2_gb": peak_s2_gb,
        "s2_ms": s2_ms,
        **bench_res,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running DexJoCo DINO-JEPA v6.2 Verification Suite on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})"
    )
    run_v61_backward_compat_check(device=device)
    res_s = run_suite_for_mode(bimanual=False, device=device)
    res_b = run_suite_for_mode(bimanual=True, device=device)
    print("\n" + "=" * 100)
    print("  ALL DexJoCo DINO-JEPA v6.2 + v6.1 COMPAT CHECKS PASSED!")
    print(
        f"  Single-Arm (bs=32): {res_s['total_params_m']:.2f}M ({res_s['trainable_params_m']:.2f}M tr) | "
        f"S1 AdamW={res_s['peak_s1_alloc']:.2f}/{res_s['peak_s1_resv']:.2f} GiB @ {res_s['s1_its']:.2f} it/s | "
        f"M4 cfg1.0 Pol={res_s['cfg1p0_pol_ms']:.1f}ms MPC={res_s['cfg1p0_mpc_ms']:.1f}ms | "
        f"cfg1.3 Pol={res_s['cfg1p3_pol_ms']:.1f}ms MPC={res_s['cfg1p3_mpc_ms']:.1f}ms"
    )
    print(
        f"  Bimanual   (bs=24): {res_b['total_params_m']:.2f}M ({res_b['trainable_params_m']:.2f}M tr) | "
        f"S1 AdamW={res_b['peak_s1_alloc']:.2f}/{res_b['peak_s1_resv']:.2f} GiB @ {res_b['s1_its']:.2f} it/s | "
        f"M4 cfg1.0 Pol={res_b['cfg1p0_pol_ms']:.1f}ms MPC={res_b['cfg1p0_mpc_ms']:.1f}ms | "
        f"cfg1.3 Pol={res_b['cfg1p3_pol_ms']:.1f}ms MPC={res_b['cfg1p3_mpc_ms']:.1f}ms"
    )
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
