"""10-Second Causal-Confusion Sensitivity Probe for AdroitPen-DINO-JEPA (24-DoF Shadow Hand Pen Spinning).

Quantifies exactly how much the Flow-Matching Action-Chunking Policy depends on:
1. Top View (`TopSens`)      — shuffling `top_imgs` (`pen_top`) across episodes
2. Side View (`SideSens`)    — shuffling `wrist_imgs` (`pen_side`) across episodes
3. Both Views (`VisSens`)    — shuffling both cameras simultaneously
4. Proprioception (`PropSens`) — shuffling full 48D `proprio` (`static_prop` + `vel_prop`) across episodes
5. Velocity Only (`VelSens`) — shuffling ONLY `vel_prop` (`proprio[:, :, 24:48]`)
   -> MUST assert exact `VelSens == 0.00000` (mathematical proof of anti-copycat velocity isolation!).

Evaluates across 3 pen-spinning phase buckets on held-out validation episodes:
- `init_grip`   (`t = 0..10`)   Initial grip & spin onset
- `mid_spin`    (`t = 15..45`)  Mid-spin multi-finger gaiting
- `fine_align`  (`t = 50..85`)  Fine orientation alignment & hold

Saves full breakdown + `vis_to_prop_ratio` to `outputs/eval/sensitivity_probe.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, DATASET_DIR, EVAL_DIR, ModelConfig
from data.dataset import AdroitPenDataset
from models.jepa_pen import AdroitPenDINOJEPA

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

PHASE_BUCKETS: List[Tuple[str, int, int, str]] = [
    ("init_grip", 0, 10, "Init Grip / Onset (t=0..10)"),
    ("mid_spin", 15, 45, "Mid-Spin Gaiting (t=15..45)"),
    ("fine_align", 50, 85, "Fine Alignment (t=50..85)"),
]


def make_cross_episode_perm(ep_ids: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """Build a permutation guaranteeing `ep_ids[perm[i]] != ep_ids[i]` whenever multiple episodes exist."""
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
        dst_idx = ordered[(pos + shift) % n]
        perm[src_idx] = dst_idx
    return perm


def select_bucket_indices(
    ds: AdroitPenDataset,
    t_min: int,
    t_max: int,
    max_samples: int,
    rng: np.random.Generator,
) -> Tuple[List[int], List[int]]:
    """Select validation sample indices within `[t_min, t_max]` spread round-robin across episodes."""
    if hasattr(ds, "samples") and len(ds.samples) > 0:
        samples_arr = np.asarray(ds.samples)
        if samples_arr.ndim == 2 and samples_arr.shape[1] >= 2:
            by_ep: Dict[int, List[int]] = {}
            ep_is_exp = getattr(ds, "ep_is_expert", None)
            for idx in range(len(samples_arr)):
                ei = int(samples_arr[idx, 0])
                lt = int(samples_arr[idx, 1])
                if t_min <= lt <= t_max:
                    if ep_is_exp is not None and float(ep_is_exp[ei]) < 0.5:
                        continue
                    by_ep.setdefault(ei, []).append(idx)

            if not by_ep:
                for idx in range(len(samples_arr)):
                    ei = int(samples_arr[idx, 0])
                    lt = int(samples_arr[idx, 1])
                    if t_min <= lt <= t_max:
                        by_ep.setdefault(ei, []).append(idx)

            if by_ep:
                eps = list(by_ep.keys())
                rng.shuffle(eps)
                for e in eps:
                    rng.shuffle(by_ep[e])

                chosen_idx: List[int] = []
                chosen_ep: List[int] = []
                round_k = 0
                while len(chosen_idx) < max_samples:
                    added = False
                    for e in eps:
                        if round_k < len(by_ep[e]):
                            chosen_idx.append(by_ep[e][round_k])
                            chosen_ep.append(e)
                            added = True
                            if len(chosen_idx) >= max_samples:
                                break
                    if not added:
                        break
                    round_k += 1
                return chosen_idx, chosen_ep

    n_tot = len(ds)
    if n_tot == 0:
        return [], []
    k = min(max_samples, n_tot)
    idxs = rng.choice(n_tot, size=k, replace=False).tolist()
    return idxs, list(range(len(idxs)))


def _deflection_metrics(A_pert: torch.Tensor, A_base: torch.Tensor) -> Dict[str, float]:
    """Compute physical 24-DoF action deflection broken down into overall (0:24), wrist (0:2), fingers (2:24)."""
    diff = (A_pert - A_base).float()
    diff_w = diff[:, :, :2]
    diff_f = diff[:, :, 2:]
    return {
        "overall_l2": float(diff.norm(dim=-1).mean().item()),
        "wrist_l2": float(diff_w.norm(dim=-1).mean().item()),
        "finger_l2": float(diff_f.norm(dim=-1).mean().item()),
        "overall_mae": float(diff.abs().mean().item()),
        "wrist_mae": float(diff_w.abs().mean().item()),
        "finger_mae": float(diff_f.abs().mean().item()),
        "max_abs": float(diff.abs().max().item()),
    }


@torch.no_grad()
def predict_deterministic_actions(
    model: AdroitPenDINOJEPA,
    top_ctx: torch.Tensor,
    side_ctx: torch.Tensor,
    prop_ctx_48d: torch.Tensor,
    act_scale: torch.Tensor,
    act_offset: torch.Tensor,
    ode_steps: int = 8,
    batch_size: int = 16,
) -> torch.Tensor:
    """Encode 3-frame context (passing full 48D proprio to verify VelSens == 0.00000!) and run fp32 ODE."""
    N = top_ctx.shape[0]
    preds: List[torch.Tensor] = []
    static_dim = int(model.cfg.static_dim)

    for i in range(0, N, batch_size):
        t_b = top_ctx[i : i + batch_size]
        s_b = side_ctx[i : i + batch_size]
        p_b = prop_ctx_48d[i : i + batch_size]
        static_b = p_b[:, :, :static_dim]
        vel_b = p_b[:, :, static_dim:]

        # Pass BOTH static_prop and vel_prop explicitly to prove end-to-end exact zero velocity sensitivity!
        _, Z_ctx = model.encode_sequence(
            t_b, s_b, static_b, vel_prop=vel_b, apply_imagenet_norm=False
        )
        out_t = model.eval_heads(Z_ctx[:, -1], vel_prop=vel_b[:, -1])
        eps0 = torch.zeros(
            Z_ctx.shape[0],
            model.cfg.chunk_len,
            model.cfg.action_dim,
            device=Z_ctx.device,
            dtype=torch.float32,
        )
        A_norm = model.policy_dit.sample_ode(
            Z_ctx,
            eps0,
            in_hand_prob=out_t["pred_in_hand_prob"],
            orien_sim=out_t["pred_orien_sim"],
            steps=ode_steps,
            method="midpoint",
        ).float()
        A_phys = A_norm * act_scale[None, None, :] + act_offset[None, None, :]
        preds.append(A_phys)
    return torch.cat(preds, dim=0)


@torch.no_grad()
def run_probe_bucket(
    model: AdroitPenDINOJEPA,
    ds: AdroitPenDataset,
    idxs: Sequence[int],
    ep_ids: Sequence[int],
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    act_scale: torch.Tensor,
    act_offset: torch.Tensor,
    ode_steps: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Run baseline + 5 causal perturbation probes (`TopSens`, `SideSens`, `VisSens`, `PropSens`, `VelSens`)."""
    ctx_len = int(model.cfg.context_len)
    items = [ds[i] for i in idxs]

    top_01 = torch.stack([it["top_imgs"][:ctx_len] for it in items], dim=0).to(device, dtype=torch.float32) / 255.0
    side_01 = torch.stack([it["wrist_imgs"][:ctx_len] for it in items], dim=0).to(device, dtype=torch.float32) / 255.0
    top = (top_01 - mean_t) / std_t
    side = (side_01 - mean_t) / std_t

    prop = torch.stack([it["proprio"][:ctx_len] for it in items], dim=0).to(device, dtype=torch.float32)
    a_gt_norm = torch.stack([it["action_chunk"] for it in items], dim=0).to(device, dtype=torch.float32)
    a_gt = a_gt_norm * act_scale[None, None, :] + act_offset[None, None, :]

    perm_np = make_cross_episode_perm(ep_ids, rng)
    perm = torch.from_numpy(perm_np).to(device=device, dtype=torch.long)
    cross_ep_frac = (
        float(np.mean([ep_ids[perm_np[i]] != ep_ids[i] for i in range(len(ep_ids))])) if len(ep_ids) > 1 else 0.0
    )

    # Baseline deterministic ODE prediction
    A_base = predict_deterministic_actions(model, top, side, prop, act_scale, act_offset, ode_steps=ode_steps)

    # Ground-truth action tracking diagnostics
    gt_diff = A_base - a_gt
    gt_metrics = {
        "wrist_l2": float(gt_diff[:, :, :2].norm(dim=-1).mean().item()),
        "finger_l2": float(gt_diff[:, :, 2:].norm(dim=-1).mean().item()),
        "overall_l2": float(gt_diff.norm(dim=-1).mean().item()),
        "overall_mae": float(gt_diff.abs().mean().item()),
        "first4_mae": float(gt_diff[:, :4].abs().mean().item()),
    }

    # 1. Top View Shuffle (`TopSens`)
    A_top = predict_deterministic_actions(model, top[perm], side, prop, act_scale, act_offset, ode_steps=ode_steps)
    top_sens = _deflection_metrics(A_top, A_base)

    # 2. Side View Shuffle (`SideSens`)
    A_side = predict_deterministic_actions(model, top, side[perm], prop, act_scale, act_offset, ode_steps=ode_steps)
    side_sens = _deflection_metrics(A_side, A_base)

    # 3. Both Views Shuffle (`VisSens`)
    A_vis = predict_deterministic_actions(model, top[perm], side[perm], prop, act_scale, act_offset, ode_steps=ode_steps)
    vis_sens = _deflection_metrics(A_vis, A_base)

    # 4. Full 48D Proprio Shuffle (`PropSens`)
    A_prop = predict_deterministic_actions(model, top, side, prop[perm], act_scale, act_offset, ode_steps=ode_steps)
    prop_sens = _deflection_metrics(A_prop, A_base)

    # 5. Velocity-Only Shuffle (`VelSens`: dims 24:48 strictly!)
    static_dim = int(model.cfg.static_dim)
    prop_vel_shuf = prop.clone()
    prop_vel_shuf[:, :, static_dim:] = prop[perm, :, static_dim:]
    A_vel = predict_deterministic_actions(model, top, side, prop_vel_shuf, act_scale, act_offset, ode_steps=ode_steps)
    vel_sens = _deflection_metrics(A_vel, A_base)

    vis_to_prop_l2 = vis_sens["overall_l2"] / max(prop_sens["overall_l2"], 1e-8)
    vis_to_prop_mae = vis_sens["overall_mae"] / max(prop_sens["overall_mae"], 1e-8)

    return {
        "num_samples": len(idxs),
        "num_unique_episodes": len(set(ep_ids)),
        "cross_episode_swap_rate": cross_ep_frac,
        "gt_error": gt_metrics,
        "TopSens": top_sens,
        "SideSens": side_sens,
        "VisSens": vis_sens,
        "PropSens": prop_sens,
        "VelSens": vel_sens,
        "vis_to_prop_ratio": float(vis_to_prop_l2),
        "vis_to_prop_l2_ratio": float(vis_to_prop_l2),
        "vis_to_prop_mae_ratio": float(vis_to_prop_mae),
        "vel_isolated_exact": bool(vel_sens["max_abs"] == 0.0),
    }


def _aggregate_overall(bucket_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not bucket_results:
        return {}
    keys = list(bucket_results.keys())
    weights = np.array([bucket_results[k]["num_samples"] for k in keys], dtype=np.float64)
    w_sum = max(weights.sum(), 1.0)

    def wavg(section: str, metric: str) -> float:
        return float(sum(bucket_results[k][section][metric] * bucket_results[k]["num_samples"] for k in keys) / w_sum)

    overall: Dict[str, Any] = {
        "num_samples": int(weights.sum()),
        "gt_error": {m: wavg("gt_error", m) for m in bucket_results[keys[0]]["gt_error"]},
    }
    for sec in ("TopSens", "SideSens", "VisSens", "PropSens", "VelSens"):
        overall[sec] = {m: wavg(sec, m) for m in bucket_results[keys[0]][sec] if m != "max_abs"}
        overall[sec]["max_abs"] = float(max(bucket_results[k][sec]["max_abs"] for k in keys))

    vis_to_prop_l2 = float(overall["VisSens"]["overall_l2"] / max(overall["PropSens"]["overall_l2"], 1e-8))
    vis_to_prop_mae = float(overall["VisSens"]["overall_mae"] / max(overall["PropSens"]["overall_mae"], 1e-8))
    overall["vis_to_prop_ratio"] = vis_to_prop_l2
    overall["vis_to_prop_l2_ratio"] = vis_to_prop_l2
    overall["vis_to_prop_mae_ratio"] = vis_to_prop_mae
    overall["vel_isolated_exact"] = bool(overall["VelSens"]["max_abs"] == 0.0)
    return overall


def print_probe_table(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 120)
    print("  ADROIT-PEN DINO-JEPA 24-DoF CAUSAL SENSITIVITY PROBE  (Deterministic ODE, Cross-Episode Shuffle)")
    print("=" * 120)
    hdr = (
        f"{'Phase Bucket':27s} | {'N':>3s} | {'GT MAE':>6s} {'wL2':>5s} {'fL2':>5s} | "
        f"{'TopSens':>7s} {'SideSen':>7s} {'VisSens':>7s} {'PropS':>7s} {'VelSens':>8s} | {'Vis/Prp':>7s}"
    )
    print(hdr)
    print("-" * 120)

    def fmt_row(name: str, r: Dict[str, Any]) -> str:
        return (
            f"{name:27s} | {r['num_samples']:3d} | "
            f"{r['gt_error']['overall_mae']:6.3f} {r['gt_error']['wrist_l2']:5.2f} {r['gt_error']['finger_l2']:5.2f} | "
            f"{r['TopSens']['overall_l2']:7.3f} {r['SideSens']['overall_l2']:7.3f} "
            f"{r['VisSens']['overall_l2']:7.3f} {r['PropSens']['overall_l2']:7.3f} "
            f"{r['VelSens']['max_abs']:8.5f} | {r['vis_to_prop_ratio']:6.2f}x"
        )

    for b_name, _, _, b_label in PHASE_BUCKETS:
        if b_name in report["buckets"]:
            print(fmt_row(b_label[:27], report["buckets"][b_name]))
    print("-" * 120)
    ov = report["overall"]
    if ov:
        print(fmt_row("OVERALL (ALL PHASES)", ov))
        print("-" * 120)
        print("  Per-Component Deflection Breakdown (Overall L2 | Wrist[0:2] L2 | Fingers[2:24] L2 | Overall MAE):")
        for sec in ("TopSens", "SideSens", "VisSens", "PropSens", "VelSens"):
            s = ov[sec]
            print(
                f"    {sec:10s}: overall_L2={s['overall_l2']:.4f} | "
                f"wrist_L2={s['wrist_l2']:.4f} | finger_L2={s['finger_l2']:.4f} | "
                f"MAE={s['overall_mae']:.4f} | max_abs={s['max_abs']:.6f}"
            )
        vel_ok = ov["vel_isolated_exact"]
        vis_ok = ov["VisSens"]["overall_l2"] > 0.05
        print("-" * 120)
        print(
            f"  [AUDIT] Anti-Copycat Velocity Isolation (VelSens == 0.00000): "
            f"{'PASS (EXACT ZERO)' if vel_ok else 'FAIL (VELOCITY LEAKAGE!)'}  (max_abs={ov['VelSens']['max_abs']:.5f})"
        )
        print(
            f"  [AUDIT] Active Dual-View Visual Conditioning (VisSens > 0.05): "
            f"{'PASS' if vis_ok else 'WARN (LOW VISUAL SENSITIVITY)'}  "
            f"(VisSens={ov['VisSens']['overall_l2']:.4f}, Vis/Prop={ov['vis_to_prop_ratio']:.2f}x)"
        )
    print("=" * 120 + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Second Causal Sensitivity Probe for AdroitPen-DINO-JEPA (24-DoF).")
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR / "stage1_best.pt"))
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"])
    parser.add_argument("--samples-per-bucket", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default=str(EVAL_DIR / "sensitivity_probe.json"))
    args = parser.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    mcfg_dict = ckpt.get("model_cfg", {})
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    mcfg = ModelConfig(**{k: v for k, v in mcfg_dict.items() if k in valid_fields})
    model = AdroitPenDINOJEPA(mcfg, pretrained_dino=False).to(device)
    model.load_state_dict(ckpt.get("ema_state", ckpt.get("model_state")), strict=True)
    model.eval()

    ds = AdroitPenDataset(
        Path(args.data_dir),
        split=args.split,
        chunk_len=mcfg.chunk_len,
        jepa_horizons=mcfg.jepa_horizons,
        context_len=mcfg.context_len,
        cache_in_ram=False,
        augment=False,
    )
    act_stats = ckpt.get("action_stats") or {"scale": ds.act_scale, "offset": ds.act_offset}
    act_scale = torch.tensor(act_stats["scale"], device=device, dtype=torch.float32)[: mcfg.action_dim]
    act_offset = torch.tensor(act_stats["offset"], device=device, dtype=torch.float32)[: mcfg.action_dim]

    mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=torch.float32).view(1, 1, 3, 1, 1)

    print(
        f"[probe-pen] Loaded {ckpt_path} (step={ckpt.get('step', '?')}) | "
        f"split={args.split} ({len(ds):,} windows) | device={device}",
        flush=True,
    )

    bucket_results: Dict[str, Dict[str, Any]] = {}
    for b_name, t_min, t_max, b_label in PHASE_BUCKETS:
        idxs, ep_ids = select_bucket_indices(ds, t_min, t_max, args.samples_per_bucket, rng)
        if len(idxs) < 2:
            print(f"[probe-pen] Skipping bucket '{b_name}' ({b_label}): only {len(idxs)} samples found.", flush=True)
            continue
        bucket_results[b_name] = run_probe_bucket(
            model=model,
            ds=ds,
            idxs=idxs,
            ep_ids=ep_ids,
            device=device,
            mean_t=mean_t,
            std_t=std_t,
            act_scale=act_scale,
            act_offset=act_offset,
            ode_steps=args.ode_steps,
            rng=rng,
        )

    overall = _aggregate_overall(bucket_results)
    elapsed_s = float(time.time() - t0)

    # Hard mathematical assertion: VelSens MUST be exact 0.00000!
    if overall:
        vel_max = float(overall["VelSens"]["max_abs"])
        assert vel_max == 0.0, (
            f"CRITICAL CAUSAL-CONFUSION VIOLATION: VelSens max_abs={vel_max:.8f} != 0.00000!"
        )

    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step", None),
        "split": args.split,
        "ode_steps": args.ode_steps,
        "wall_seconds": round(elapsed_s, 2),
        "buckets": bucket_results,
        "overall": overall,
    }

    print_probe_table(report)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe-pen] Completed in {elapsed_s:.2f}s. Saved report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
