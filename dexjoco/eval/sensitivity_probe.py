"""Causal-Confusion & Non-Privileged Compliance Sensitivity Probe for DexJoCo DINO-JEPA v6.

Runs on the held-out validation split of `DexJoCoMultiHorizonDataset` and measures exact
deterministic Flow-Matching ODE action deflections under controlled cross-episode swaps:
1. `EgoSens`   — swapping `ego` camera (view 0) across episodes
2. `WristSens` — swapping wrist camera(s) (`wrist` for single-arm; `wrist_left` + `wrist_right` for bimanual,
                 plus per-wrist `WristLeftSens` & `WristRightSens` for bimanual tasks!)
3. `VisSens`   — swapping ALL camera views simultaneously
4. `PropSens`  — swapping static proprioception `static_prop` (`25D` single-arm / `50D` bimanual) across episodes
5. `VelSens`   — swapping + adding +/-5.0 shock to velocity slice `proprio[:, :, D_prop:]`
                 -> HARD `assert vel_max == 0.0` (mathematical proof of zero velocity leakage!)

Computes `Vis/Prop` ratio (`VisSens / PropSens`) across 3 normalized progress phase buckets
(`early_reach`, `mid_manip`, `late_finish`) + overall, and saves `outputs/eval/{regime}/{task}_probe.json`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.modules["triton"] = None
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import CACHE_DIR, CHECKPOINT_DIR, EVAL_DIR, TASK_SPECS, DexJoCoModelConfig, get_task_spec
from eval.eval_dexjoco import (
    _V62_MODEL_TOGGLES,
    _extract_norm_stats,
    _infer_ckpt_version_tag,
    load_dexjoco_model,
    resolve_default_ckpt,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

PROGRESS_BUCKETS: List[Tuple[str, float, float, str]] = [
    ("early_reach", 0.00, 0.34, "Early Reach (prog 0.00-0.33)"),
    ("mid_manip", 0.34, 0.67, "Mid Manip   (prog 0.34-0.66)"),
    ("late_finish", 0.67, 1.01, "Late Finish (prog 0.67-1.00)"),
]


def make_cross_episode_perm(ep_ids: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """Build a permutation guaranteeing `ep_ids[perm[i]] != ep_ids[i]` whenever >=2 episodes exist."""
    n = len(ep_ids)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    groups: Dict[int, List[int]] = {}
    for i, ep in enumerate(ep_ids):
        groups.setdefault(int(ep), []).append(i)
    ep_keys = list(groups.keys())
    rng.shuffle(ep_keys)
    ordered: List[int] = []
    max_grp = 0
    for k in ep_keys:
        g = groups[k]
        rng.shuffle(g)
        ordered.extend(g)
        max_grp = max(max_grp, len(g))
    shift = max(1, max_grp) if max_grp < n else 1
    perm = np.empty(n, dtype=np.int64)
    for pos, src_idx in enumerate(ordered):
        perm[src_idx] = ordered[(pos + shift) % n]
    return perm


def _deflection_metrics(A_pert: torch.Tensor, A_base: torch.Tensor, bimanual: bool) -> Dict[str, float]:
    """Compute relative action chunk deflection (overall, pos, rot6d, fingers) in internal physical units."""
    diff = (A_pert - A_base).float()  # (B, chunk_len, 25 or 50)
    if bimanual:
        diff_pos = torch.cat([diff[:, :, 0:3], diff[:, :, 25:28]], dim=-1)
        diff_rot = torch.cat([diff[:, :, 3:9], diff[:, :, 28:34]], dim=-1)
        diff_fin = torch.cat([diff[:, :, 9:25], diff[:, :, 34:50]], dim=-1)
    else:
        diff_pos = diff[:, :, 0:3]
        diff_rot = diff[:, :, 3:9]
        diff_fin = diff[:, :, 9:25]
    return {
        "overall_l2": float(diff.norm(dim=-1).mean().item()),
        "pos_l2": float(diff_pos.norm(dim=-1).mean().item()),
        "rot6d_l2": float(diff_rot.norm(dim=-1).mean().item()),
        "finger_l2": float(diff_fin.norm(dim=-1).mean().item()),
        "overall_mae": float(diff.abs().mean().item()),
        "max_abs": float(diff.abs().max().item()),
    }


def _encode_ctx_compat(
    model: Any,
    imgs_b: torch.Tensor,
    static_b: torch.Tensor,
    vel_b: torch.Tensor,
) -> Dict[str, Optional[torch.Tensor]]:
    """Invoke `DexJoCoDINOJEPA.encode_sequence` passing `vel_prop` explicitly to prove `VelSens == 0.000000`!

    Extracts `Z_pol` plus optional v6.2 current-frame fine/compact wrist streams (`fine_wrist_t`, `compact_wrist_t`).
    """
    sig = inspect.signature(model.encode_sequence)
    kw: Dict[str, Any] = {
        "vel_prop": vel_b,
        "apply_imagenet_norm": False,
        "apply_ego_dropout": False,
    }
    if "return_dict" in sig.parameters:
        kw["return_dict"] = True
    enc = model.encode_sequence(imgs_b, static_b, **kw)

    fine_wrist_t: Optional[torch.Tensor] = None
    compact_wrist_t: Optional[torch.Tensor] = None
    ego_blk11_4x4: Optional[torch.Tensor] = None
    t_ctx = int(imgs_b.shape[1])
    if isinstance(enc, dict):
        Z_pol = enc["Z_pol"]
        if isinstance(enc.get("fine_wrist_t"), torch.Tensor):
            fw = enc["fine_wrist_t"]
            fine_wrist_t = fw[:, -1] if (fw.ndim >= 4 and fw.shape[1] == t_ctx) else fw
        elif isinstance(enc.get("fine_wrist"), torch.Tensor):
            fw = enc["fine_wrist"]
            fine_wrist_t = fw[:, -1] if (fw.ndim >= 4 and fw.shape[1] == t_ctx) else fw
        if isinstance(enc.get("compact_wrist_t"), torch.Tensor):
            cw = enc["compact_wrist_t"]
            compact_wrist_t = cw[:, -1] if (cw.ndim >= 4 and cw.shape[1] == t_ctx) else cw
        elif isinstance(enc.get("compact_wrist"), torch.Tensor):
            cw = enc["compact_wrist"]
            compact_wrist_t = cw[:, -1] if (cw.ndim >= 4 and cw.shape[1] == t_ctx) else cw
        if isinstance(enc.get("ego_blk11_4x4"), torch.Tensor):
            ego_blk11_4x4 = enc["ego_blk11_4x4"]
    elif isinstance(enc, tuple):
        Z_pol = enc[1]
    else:
        Z_pol = enc
    return {
        "Z_pol": Z_pol,
        "fine_wrist_t": fine_wrist_t,
        "compact_wrist_t": compact_wrist_t,
        "ego_blk11_4x4": ego_blk11_4x4,
    }


def _sample_policy_ode_compat(
    model: Any,
    Z_pol_ctx: torch.Tensor,
    static_prop_t: torch.Tensor,
    eps0: torch.Tensor,
    ode_steps: int,
    ode_method: str = "midpoint",
    wrist_mem_q: Optional[torch.Tensor] = None,
    ego_mem_q: Optional[torch.Tensor] = None,
    ego_plan_tokens: Optional[torch.Tensor] = None,
    fine_wrist_t: Optional[torch.Tensor] = None,
    compact_wrist_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Call deterministic policy cleanly, forwarding `static_prop_t` + v6.2/v6.3 wrist & ego conditioning streams."""
    opt_v62 = {
        "wrist_mem_q": wrist_mem_q,
        "ego_mem_q": ego_mem_q,
        "ego_plan_tokens": ego_plan_tokens,
        "fine_wrist_t": fine_wrist_t,
        "compact_wrist_t": compact_wrist_t,
    }
    if hasattr(model, "sample_actions"):
        fn = model.sample_actions
        sig = inspect.signature(fn)
        has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        kw: Dict[str, Any] = {
            "static_prop_t": static_prop_t,
            "eps": eps0,
            "z_mem": None,
            "steps": int(ode_steps),
            "method": str(ode_method),
        }
        for k, v in opt_v62.items():
            if v is not None and (k in sig.parameters or has_vkw):
                kw[k] = v
        return fn(Z_pol_ctx, **kw)

    fn = getattr(model.policy_dit, "sample_ode", getattr(model.policy_dit, "sample"))
    sig = inspect.signature(fn)
    has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kw = {
        "z_mem": None,
        "steps": int(ode_steps),
        "method": str(ode_method),
    }
    for k, v in opt_v62.items():
        if v is not None and (k in sig.parameters or has_vkw):
            kw[k] = v
    return fn(Z_pol_ctx, static_prop_t, eps0, **kw)


@torch.no_grad()
def predict_deterministic_actions(
    model: Any,
    imgs_ctx: torch.Tensor,
    proprio_ctx_2d: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    ode_steps: int = 5,
    batch_size: int = 16,
    ode_method: str = "midpoint",
    wrist_mem_q: Optional[torch.Tensor] = None,
    ego_mem_q: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run deterministic fp32 ODE action prediction passing `(static_prop, vel_prop)` + `static_prop_t` + v6.2 wrist conditioning."""
    n = imgs_ctx.shape[0]
    static_dim = int(model.cfg.static_dim)
    preds: List[torch.Tensor] = []

    for i in range(0, n, batch_size):
        im_b = imgs_ctx[i : i + batch_size]
        p_b = proprio_ctx_2d[i : i + batch_size]
        wmq_b = wrist_mem_q[i : i + batch_size] if wrist_mem_q is not None else None
        emq_b = ego_mem_q[i : i + batch_size] if ego_mem_q is not None else None
        static_b = p_b[:, :, :static_dim]
        vel_b = p_b[:, :, static_dim : 2 * static_dim]

        enc = _encode_ctx_compat(model, im_b, static_b, vel_b)
        Z_pol_ctx = enc["Z_pol"]
        assert Z_pol_ctx is not None
        eps0 = torch.zeros(
            Z_pol_ctx.shape[0],
            int(model.cfg.chunk_len),
            int(model.cfg.action_dim),
            device=Z_pol_ctx.device,
            dtype=torch.float32,
        )
        # Pass current-frame static_prop_t (required by DECO decoupled AdaLN!) — strictly [:static_dim], zero velocity!
        static_prop_t = static_b[:, -1]
        ego_plan_b = None
        if getattr(model, "ego_planner", None) is not None:
            ego_b11_seq = enc.get("ego_blk11_4x4")
            if ego_b11_seq is not None:
                B_cur = ego_b11_seq.shape[0]
                planner = model.ego_planner
                zero_noise = torch.zeros(
                    B_cur, planner.num_slots, planner.num_spatial, planner.vit_dim,
                    device=ego_b11_seq.device, dtype=ego_b11_seq.dtype,
                )
                ego_plan_b = planner.cold_start_plan(
                    ego_b11_seq,
                    ego_mem_q=emq_b,
                    static_prop_t=static_prop_t,
                    n_steps=4,
                    noise=zero_noise,
                )
        A_norm = _sample_policy_ode_compat(
            model,
            Z_pol_ctx,
            static_prop_t,
            eps0,
            ode_steps=ode_steps,
            ode_method=ode_method,
            wrist_mem_q=wmq_b,
            ego_mem_q=emq_b,
            ego_plan_tokens=ego_plan_b,
            fine_wrist_t=enc.get("fine_wrist_t"),
            compact_wrist_t=enc.get("compact_wrist_t"),
        ).float()
        A_phys = A_norm * act_std[None, None, :] + act_mean[None, None, :]
        preds.append(A_phys)
    return torch.cat(preds, dim=0)


def _swap_single_wrist_mem_q(
    wrist_mem_q: Optional[torch.Tensor],
    perm: torch.Tensor,
    wrist_idx: int,
    num_wrist_views: int,
) -> Optional[torch.Tensor]:
    """Swap a single wrist view slice inside `wrist_mem_q` when per-wrist layout is unambiguous."""
    if wrist_mem_q is None:
        return None
    if num_wrist_views <= 1:
        return wrist_mem_q[perm]
    if wrist_mem_q.ndim >= 3 and wrist_mem_q.shape[1] == num_wrist_views:
        out = wrist_mem_q.clone()
        out[:, wrist_idx] = wrist_mem_q[perm, wrist_idx]
        return out
    if wrist_mem_q.ndim >= 4 and wrist_mem_q.shape[2] == num_wrist_views:
        out = wrist_mem_q.clone()
        out[:, :, wrist_idx] = wrist_mem_q[perm, :, wrist_idx]
        return out
    return wrist_mem_q


@torch.no_grad()
def run_probe_on_tensors(
    model: Any,
    imgs_ctx: torch.Tensor,
    proprio_ctx_2d: torch.Tensor,
    ep_ids: Sequence[int],
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    ode_steps: int,
    rng: np.random.Generator,
    a_gt: Optional[torch.Tensor] = None,
    ode_method: str = "midpoint",
    wrist_mem_q: Optional[torch.Tensor] = None,
    ego_mem_q: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run baseline + causal swap probes (`EgoSens`, `WristSens`, `VisSens`, `PropSens`, `VelSens`)."""
    device = imgs_ctx.device
    bimanual = bool(model.cfg.bimanual)
    static_dim = int(model.cfg.static_dim)
    num_views = int(imgs_ctx.shape[2])

    perm_np = make_cross_episode_perm(ep_ids, rng)
    perm = torch.from_numpy(perm_np).to(device=device, dtype=torch.long)
    cross_ep_frac = (
        float(np.mean([ep_ids[perm_np[i]] != ep_ids[i] for i in range(len(ep_ids))])) if len(ep_ids) > 1 else 0.0
    )

    A_base = predict_deterministic_actions(
        model,
        imgs_ctx,
        proprio_ctx_2d,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=ego_mem_q,
    )

    gt_metrics: Optional[Dict[str, float]] = None
    if a_gt is not None:
        gt_m = _deflection_metrics(A_base, a_gt, bimanual=bimanual)
        gt_m["first4_mae"] = float((A_base[:, :4] - a_gt[:, :4]).abs().mean().item())
        gt_metrics = gt_m

    # 1. Ego Camera Swap (view 0 + ego_mem_q; wrist memory unchanged)
    imgs_ego = imgs_ctx.clone()
    imgs_ego[:, :, 0] = imgs_ctx[perm, :, 0]
    emq_swapped = ego_mem_q[perm] if ego_mem_q is not None else None
    A_ego = predict_deterministic_actions(
        model,
        imgs_ego,
        proprio_ctx_2d,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=emq_swapped,
    )
    ego_sens = _deflection_metrics(A_ego, A_base, bimanual=bimanual)

    # 2. Wrist Camera(s) Swap (views 1..V-1 + wrist_mem_q)
    imgs_wrist = imgs_ctx.clone()
    imgs_wrist[:, :, 1:] = imgs_ctx[perm, :, 1:]
    wmq_swapped = wrist_mem_q[perm] if wrist_mem_q is not None else None
    A_wrist = predict_deterministic_actions(
        model,
        imgs_wrist,
        proprio_ctx_2d,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wmq_swapped,
        ego_mem_q=ego_mem_q,
    )
    wrist_sens = _deflection_metrics(A_wrist, A_base, bimanual=bimanual)

    extra_wrist: Dict[str, Dict[str, float]] = {}
    if bimanual and num_views >= 3:
        imgs_wl = imgs_ctx.clone()
        imgs_wl[:, :, 1] = imgs_ctx[perm, :, 1]
        wmq_wl = _swap_single_wrist_mem_q(wrist_mem_q, perm, wrist_idx=0, num_wrist_views=2)
        A_wl = predict_deterministic_actions(
            model,
            imgs_wl,
            proprio_ctx_2d,
            act_mean,
            act_std,
            ode_steps=ode_steps,
            ode_method=ode_method,
            wrist_mem_q=wmq_wl,
            ego_mem_q=ego_mem_q,
        )
        extra_wrist["WristLeftSens"] = _deflection_metrics(A_wl, A_base, bimanual=bimanual)

        imgs_wr = imgs_ctx.clone()
        imgs_wr[:, :, 2] = imgs_ctx[perm, :, 2]
        wmq_wr = _swap_single_wrist_mem_q(wrist_mem_q, perm, wrist_idx=1, num_wrist_views=2)
        A_wr = predict_deterministic_actions(
            model,
            imgs_wr,
            proprio_ctx_2d,
            act_mean,
            act_std,
            ode_steps=ode_steps,
            ode_method=ode_method,
            wrist_mem_q=wmq_wr,
            ego_mem_q=ego_mem_q,
        )
        extra_wrist["WristRightSens"] = _deflection_metrics(A_wr, A_base, bimanual=bimanual)

    # 3. All Visual Views Swap (`VisSens`, including `wrist_mem_q`)
    A_vis = predict_deterministic_actions(
        model,
        imgs_ctx[perm],
        proprio_ctx_2d,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wmq_swapped,
        ego_mem_q=emq_swapped,
    )
    vis_sens = _deflection_metrics(A_vis, A_base, bimanual=bimanual)

    # 4. Static Proprio Swap (`PropSens`)
    prop_swapped = proprio_ctx_2d.clone()
    prop_swapped[:, :, :static_dim] = proprio_ctx_2d[perm, :, :static_dim]
    A_prop = predict_deterministic_actions(
        model,
        imgs_ctx,
        prop_swapped,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=ego_mem_q,
    )
    prop_sens = _deflection_metrics(A_prop, A_base, bimanual=bimanual)

    # 5. Velocity-Only Perturbation (`VelSens`: cross-episode swap + +/-5.0 shock on dims D_prop:2*D_prop!)
    prop_vel = proprio_ctx_2d.clone()
    vel_slice = prop_vel[:, :, static_dim:]
    signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=vel_slice.shape).astype(np.float32)).to(device)
    prop_vel[:, :, static_dim:] = proprio_ctx_2d[perm, :, static_dim:] + 5.0 * signs
    A_vel = predict_deterministic_actions(
        model,
        imgs_ctx,
        prop_vel,
        act_mean,
        act_std,
        ode_steps=ode_steps,
        ode_method=ode_method,
        wrist_mem_q=wrist_mem_q,
        ego_mem_q=ego_mem_q,
    )
    vel_sens = _deflection_metrics(A_vel, A_base, bimanual=bimanual)

    vis_to_prop_l2 = float(vis_sens["overall_l2"] / max(prop_sens["overall_l2"], 1e-8))
    vis_to_prop_mae = float(vis_sens["overall_mae"] / max(prop_sens["overall_mae"], 1e-8))

    out: Dict[str, Any] = {
        "num_samples": int(imgs_ctx.shape[0]),
        "num_unique_episodes": len(set(int(e) for e in ep_ids)),
        "cross_episode_swap_rate": cross_ep_frac,
        "gt_error": gt_metrics,
        "EgoSens": ego_sens,
        "WristSens": wrist_sens,
        **extra_wrist,
        "VisSens": vis_sens,
        "PropSens": prop_sens,
        "VelSens": vel_sens,
        "vis_to_prop_ratio": vis_to_prop_l2,
        "vis_to_prop_l2_ratio": vis_to_prop_l2,
        "vis_to_prop_mae_ratio": vis_to_prop_mae,
        "vel_isolated_exact": bool(vel_sens["max_abs"] == 0.0),
    }
    if "WristLeftSens" in extra_wrist and "WristRightSens" in extra_wrist:
        out["wrist_right_to_left_ratio"] = float(
            extra_wrist["WristRightSens"]["overall_l2"] / max(extra_wrist["WristLeftSens"]["overall_l2"], 1e-8)
        )
    return out


def _collect_val_buckets(
    ds: Any,
    mcfg: DexJoCoModelConfig,
    samples_per_bucket: int,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    rng: np.random.Generator,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, List[int], Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """Collect context windows `(imgs_ctx, proprio_ctx_2d, ep_ids, a_gt, wrist_mem_q)` stratified into 3 progress buckets."""
    ctx_len = int(mcfg.context_len)
    ctx_anchor = ctx_len - 1
    static_dim = int(mcfg.static_dim)

    n_tot = len(ds)
    if n_tot == 0:
        return {}

    # Scan candidate indices (cap scan for speed if dataset is large)
    scan_cap = min(n_tot, max(samples_per_bucket * 25, 1500))
    scan_idxs = (
        rng.choice(n_tot, size=scan_cap, replace=False).tolist()
        if n_tot > scan_cap
        else list(range(n_tot))
    )

    bucket_items: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {b[0]: [] for b in PROGRESS_BUCKETS}
    for idx in scan_idxs:
        item = ds[idx]
        prog_t = item.get("progress")
        if prog_t is not None:
            p_val = float(prog_t[ctx_anchor].item()) if isinstance(prog_t, torch.Tensor) and prog_t.ndim >= 1 else float(prog_t)
        else:
            p_val = 0.5
        ep_i = int(item["ep_idx"].item()) if isinstance(item.get("ep_idx"), torch.Tensor) else int(item.get("ep_idx", idx))
        for b_name, lo, hi, _ in PROGRESS_BUCKETS:
            if lo <= p_val < hi:
                bucket_items[b_name].append((ep_i, item))
                break

    out: Dict[str, Tuple[torch.Tensor, torch.Tensor, List[int], Optional[torch.Tensor], Optional[torch.Tensor]]] = {}
    for b_name, _, _, _ in PROGRESS_BUCKETS:
        rows = bucket_items[b_name]
        if len(rows) < 2:
            continue
        # Round-robin across episodes for maximum cross-episode diversity
        by_ep: Dict[int, List[Dict[str, Any]]] = {}
        for ep_i, it in rows:
            by_ep.setdefault(ep_i, []).append(it)
        eps = list(by_ep.keys())
        rng.shuffle(eps)
        for e in eps:
            rng.shuffle(by_ep[e])

        chosen_items: List[Dict[str, Any]] = []
        chosen_eps: List[int] = []
        rk = 0
        while len(chosen_items) < samples_per_bucket:
            added = False
            for e in eps:
                if rk < len(by_ep[e]):
                    chosen_items.append(by_ep[e][rk])
                    chosen_eps.append(e)
                    added = True
                    if len(chosen_items) >= samples_per_bucket:
                        break
            if not added:
                break
            rk += 1

        imgs_raw = torch.stack([it["imgs"][:ctx_len] for it in chosen_items], dim=0).to(device)
        if imgs_raw.dtype == torch.uint8:
            imgs_norm = (imgs_raw.float() / 255.0 - mean_t) / std_t
        else:
            x = imgs_raw.float()
            in_unit = bool((x.amin() >= -1e-3) and (x.amax() <= 1.0 + 1e-3))
            imgs_norm = (x - mean_t) / std_t if in_unit else x

        if "proprio" in chosen_items[0] and chosen_items[0]["proprio"].shape[-1] >= 2 * static_dim:
            prop_2d = torch.stack([it["proprio"][:ctx_len, : 2 * static_dim] for it in chosen_items], dim=0).to(
                device, dtype=torch.float32
            )
        else:
            st = torch.stack([it["static_prop"][:ctx_len, :static_dim] for it in chosen_items], dim=0).to(
                device, dtype=torch.float32
            )
            prop_2d = torch.cat([st, torch.zeros_like(st)], dim=-1)

        a_gt = None
        if "action_chunk" in chosen_items[0]:
            a_gt_norm = torch.stack([it["action_chunk"] for it in chosen_items], dim=0).to(device, dtype=torch.float32)
            a_gt = a_gt_norm * act_std[None, None, :] + act_mean[None, None, :]

        wrist_mem_q = None
        for mem_k in ("wrist_mem_q", "wrist_blk7_mem", "quadrant_wrist_mem"):
            if mem_k in chosen_items[0] and isinstance(chosen_items[0][mem_k], torch.Tensor):
                wrist_mem_q = torch.stack([it[mem_k] for it in chosen_items], dim=0).to(device, dtype=torch.float32)
                break

        ego_mem_q = None
        if "ego_mem_q" in chosen_items[0] and isinstance(chosen_items[0]["ego_mem_q"], torch.Tensor):
            ego_mem_q = torch.stack([it["ego_mem_q"] for it in chosen_items], dim=0).to(device, dtype=torch.float32)

        out[b_name] = (imgs_norm, prop_2d, chosen_eps, a_gt, wrist_mem_q, ego_mem_q)
    return out


def _aggregate_overall(bucket_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not bucket_results:
        return {}
    keys = list(bucket_results.keys())
    weights = np.array([bucket_results[k]["num_samples"] for k in keys], dtype=np.float64)
    w_sum = max(weights.sum(), 1.0)

    def wavg(sec: str, metric: str) -> float:
        return float(sum(bucket_results[k][sec][metric] * bucket_results[k]["num_samples"] for k in keys) / w_sum)

    overall: Dict[str, Any] = {"num_samples": int(weights.sum())}
    if bucket_results[keys[0]].get("gt_error") is not None:
        overall["gt_error"] = {m: wavg("gt_error", m) for m in bucket_results[keys[0]]["gt_error"]}
    else:
        overall["gt_error"] = None

    sections = ["EgoSens", "WristSens", "VisSens", "PropSens", "VelSens"]
    for extra in ("WristLeftSens", "WristRightSens"):
        if extra in bucket_results[keys[0]]:
            sections.append(extra)

    for sec in sections:
        overall[sec] = {m: wavg(sec, m) for m in bucket_results[keys[0]][sec] if m != "max_abs"}
        overall[sec]["max_abs"] = float(max(bucket_results[k][sec]["max_abs"] for k in keys))

    vis_to_prop_l2 = float(overall["VisSens"]["overall_l2"] / max(overall["PropSens"]["overall_l2"], 1e-8))
    vis_to_prop_mae = float(overall["VisSens"]["overall_mae"] / max(overall["PropSens"]["overall_mae"], 1e-8))
    overall["vis_to_prop_ratio"] = vis_to_prop_l2
    overall["vis_to_prop_l2_ratio"] = vis_to_prop_l2
    overall["vis_to_prop_mae_ratio"] = vis_to_prop_mae
    overall["vel_isolated_exact"] = bool(overall["VelSens"]["max_abs"] == 0.0)
    if "WristLeftSens" in overall and "WristRightSens" in overall:
        overall["wrist_right_to_left_ratio"] = float(
            overall["WristRightSens"]["overall_l2"] / max(overall["WristLeftSens"]["overall_l2"], 1e-8)
        )
    return overall


def print_probe_table(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 120)
    print(
        f"  DEXJOCO DINO-JEPA v6 CAUSAL SENSITIVITY PROBE — {report['task']} ({report['regime']}) "
        f"| split={report['split']} | bimanual={report['bimanual']}"
    )
    print("=" * 120)
    print(
        f"{'Phase Bucket':29s} | {'N':>3s} | {'GT MAE':>6s} | "
        f"{'EgoSens':>7s} {'WrstSen':>7s} {'VisSens':>7s} {'PropSen':>7s} {'VelSens':>9s} | {'Vis/Prp':>7s}"
    )
    print("-" * 120)

    def fmt_row(name: str, r: Dict[str, Any]) -> str:
        gt_s = f"{r['gt_error']['overall_mae']:6.3f}" if r.get("gt_error") else "   n/a"
        return (
            f"{name:29s} | {r['num_samples']:3d} | {gt_s} | "
            f"{r['EgoSens']['overall_l2']:7.3f} {r['WristSens']['overall_l2']:7.3f} "
            f"{r['VisSens']['overall_l2']:7.3f} {r['PropSens']['overall_l2']:7.3f} "
            f"{r['VelSens']['max_abs']:9.6f} | {r['vis_to_prop_ratio']:6.2f}x"
        )

    for b_name, _, _, b_label in PROGRESS_BUCKETS:
        if b_name in report["buckets"]:
            print(fmt_row(b_label, report["buckets"][b_name]))
    print("-" * 120)
    ov = report["overall"]
    print(fmt_row("OVERALL (ALL PHASES)", ov))
    print("-" * 120)
    for sec in ("EgoSens", "WristSens", "WristLeftSens", "WristRightSens", "VisSens", "PropSens", "VelSens"):
        if sec not in ov:
            continue
        s = ov[sec]
        print(
            f"  {sec:15s}: overall_L2={s['overall_l2']:.4f} | pos_L2={s['pos_l2']:.4f} | "
            f"rot6d_L2={s['rot6d_l2']:.4f} | finger_L2={s['finger_l2']:.4f} | max_abs={s['max_abs']:.6f}"
        )
    print("-" * 120)
    print(
        f"  [AUDIT] Anti-Copycat Velocity Isolation (VelSens == 0.000000): "
        f"{'PASS (EXACT ZERO)' if ov['vel_isolated_exact'] else 'FAIL!'} (max_abs={ov['VelSens']['max_abs']:.6f})"
    )
    print(
        f"  [AUDIT] Visual Conditioning (Ego={ov['EgoSens']['overall_l2']:.4f}, "
        f"Wrist={ov['WristSens']['overall_l2']:.4f}, Vis={ov['VisSens']['overall_l2']:.4f}, "
        f"Prop={ov['PropSens']['overall_l2']:.4f}, Vis/Prop={ov['vis_to_prop_ratio']:.2f}x)"
    )
    if "wrist_right_to_left_ratio" in ov:
        print(
            f"  [AUDIT] Bimanual Wrist Balance (WristRight/WristLeft): "
            f"{ov['wrist_right_to_left_ratio']:.2f}x "
            f"(Left={ov['WristLeftSens']['overall_l2']:.4f}, Right={ov['WristRightSens']['overall_l2']:.4f})"
        )
    print("=" * 120 + "\n", flush=True)


def run_sensitivity_probe(
    task: str,
    regime: str,
    ckpt_path: Path,
    cache_dir: Path,
    *,
    split: str = "val",
    samples_per_bucket: int = 24,
    ode_steps: int = -1,
    ode_method: str = "",
    seed: int = 42,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run held-out sensitivity probe and enforce `assert VelSens == 0.000000`."""
    from data import dexjoco_dataset as ds_mod  # type: ignore[import-not-found]

    ds_cls = getattr(ds_mod, "DexJoCoMultiHorizonDataset", getattr(ds_mod, "DexJoCoDataset"))

    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt, mcfg = load_dexjoco_model(ckpt_path, task, device)
    eff_ode_steps = int(mcfg.ode_steps) if int(ode_steps) <= 0 else int(ode_steps)
    eff_ode_method = str(ode_method).strip() or str(getattr(mcfg, "ode_method", "midpoint"))
    _, _, act_mean_np, act_std_np = _extract_norm_stats(ckpt, mcfg)
    act_mean = torch.tensor(act_mean_np, device=device, dtype=torch.float32)
    act_std = torch.tensor(act_std_np, device=device, dtype=torch.float32)

    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 1, 3, 1, 1)

    ds_sig = inspect.signature(ds_cls.__init__)
    ds_has_vkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ds_sig.parameters.values())
    ds_kw: Dict[str, Any] = {
        "split": split,
        "cfg": mcfg,
        "cache_in_ram": False,
        "augment_actions": False,
    }
    if "context_offsets" in ds_sig.parameters or ds_has_vkw:
        ds_kw["context_offsets"] = tuple(int(o) for o in mcfg.context_offsets)
    if "use_quadrant_wrist_mem" in ds_sig.parameters or ds_has_vkw:
        ds_kw["use_quadrant_wrist_mem"] = bool(getattr(mcfg, "use_quadrant_wrist_mem", False))
    if "use_ego_mem" in ds_sig.parameters or ds_has_vkw:
        ds_kw["use_ego_mem"] = bool(getattr(mcfg, "use_ego_mem", False))
    if "use_rolling_ego_planner" in ds_sig.parameters or ds_has_vkw:
        ds_kw["use_rolling_ego_planner"] = bool(getattr(mcfg, "use_rolling_ego_planner", False))
    val_ds = ds_cls(cache_dir, task, regime, **ds_kw)

    bucket_data = _collect_val_buckets(
        val_ds,
        mcfg,
        samples_per_bucket=samples_per_bucket,
        device=device,
        mean_t=mean_t,
        std_t=std_t,
        act_mean=act_mean,
        act_std=act_std,
        rng=rng,
    )

    bucket_results: Dict[str, Dict[str, Any]] = {}
    for b_name, _, _, _ in PROGRESS_BUCKETS:
        if b_name not in bucket_data:
            continue
        im_b, prop_b, ep_ids, a_gt, wmq_b, emq_b = bucket_data[b_name]
        bucket_results[b_name] = run_probe_on_tensors(
            model=model,
            imgs_ctx=im_b,
            proprio_ctx_2d=prop_b,
            ep_ids=ep_ids,
            act_mean=act_mean,
            act_std=act_std,
            ode_steps=eff_ode_steps,
            rng=rng,
            a_gt=a_gt,
            ode_method=eff_ode_method,
            wrist_mem_q=wmq_b,
            ego_mem_q=emq_b,
        )

    overall = _aggregate_overall(bucket_results)
    assert overall, f"Sensitivity probe collected zero valid phase buckets for {task} ({regime})!"
    vel_max = float(overall["VelSens"]["max_abs"])
    assert vel_max == 0.0, (
        f"CRITICAL NON-PRIVILEGED COMPLIANCE VIOLATION: VelSens max_abs={vel_max:.8f} != 0.000000!"
    )

    spec = get_task_spec(task)
    version_tag = _infer_ckpt_version_tag(ckpt, dict(ckpt.get("model_cfg") or {}))
    report = {
        "task": task,
        "paper_name": spec.paper_name,
        "bimanual": bool(spec.bimanual),
        "regime": regime,
        "version_tag": version_tag,
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step", None),
        "split": split,
        "ode_steps": int(eff_ode_steps),
        "ode_method": str(eff_ode_method),
        "wall_seconds": round(time.time() - t0, 2),
        "buckets": bucket_results,
        "overall": overall,
    }

    print_probe_table(report)
    out_p = Path(out_json) if out_json is not None else (EVAL_DIR / regime / f"{task}_probe.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe] Saved sensitivity probe to {out_p}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Sensitivity Probe for DexJoCo DINO-JEPA v6.")
    parser.add_argument("--task", type=str, default="water_plant", choices=list(TASK_SPECS.keys()))
    parser.add_argument("--regime", type=str, default="rand_full", choices=["rand_full", "rand_obj"])
    parser.add_argument("--ckpt", type=str, default="", help="Checkpoint path; auto-resolves if omitted")
    parser.add_argument("--cache-dir", type=str, default=str(CACHE_DIR))
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"])
    parser.add_argument("--samples-per-bucket", type=int, default=24)
    parser.add_argument("--ode-steps", type=int, default=-1, help="-1 uses checkpoint model_cfg.ode_steps")
    parser.add_argument("--ode-method", type=str, default="", help="Empty uses checkpoint model_cfg.ode_method (shifted_euler / midpoint)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt) if args.ckpt else resolve_default_ckpt(args.task, args.regime)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    run_sensitivity_probe(
        task=args.task,
        regime=args.regime,
        ckpt_path=ckpt_path,
        cache_dir=Path(args.cache_dir),
        split=args.split,
        samples_per_bucket=int(args.samples_per_bucket),
        ode_steps=int(args.ode_steps),
        ode_method=str(args.ode_method),
        seed=int(args.seed),
        out_json=Path(args.out_json) if args.out_json else None,
    )


if __name__ == "__main__":
    main()
