"""Strictly Compliant Official 3x50 DexJoCo v1.1 Evaluator & 3-Panel MP4 / Contact-Strip Exporter.

Compliance Protocol (`arXiv:2605.16257`, v1.1):
- Unmodified official DexJoCo MuJoCo environments (`offsamples=0`, `640x640`, `action_format="quaternion"`).
- Strict Apples-to-Apples cameras: `V=2 (ego, wrist)` single-arm, `V=3 (ego, wrist_left, wrist_right)` bimanual.
- Non-privileged static proprioception ONLY (`agent_pos`: 23D single-arm / 46D bimanual).
- 3 independent random seeds (`0, 1, 2`) x 50 episodes/seed = 150 distinct episodes (`ep_seed = seed_idx * 1000 + ep_i`).
- Strict paired evaluation of `policy_only` and `jepa_mpc` on the EXACT SAME episode seeds -> `dSR`, `Rescued`, `Regressed`.
- Reports `mean +/- sample_std (%)` across the 3 seeds alongside Official Table 2 baselines.
- Exports 960x360 3-panel MP4 demos & 6-keyframe contact strips (pure PIL + imageio, ZERO cv2!).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.modules["triton"] = None
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CHECKPOINT_DIR,
    EVAL_DIR,
    OFFICIAL_TABLE2_RAND_FULL,
    OFFICIAL_TABLE2_RAND_OBJ,
    TASK_SPECS,
    VIDEO_DIR,
    DexJoCoMPCConfig,
    DexJoCoModelConfig,
    get_task_spec,
)
from eval.plot_curves import plot_task_eval


def _make_compliant_env(task: str, regime: str, img_size: int = 224) -> Any:
    """Instantiate strictly compliant DexJoCo env wrapper cleanly."""
    from env import dexjoco_wrapper as env_mod  # type: ignore[import-not-found]

    if hasattr(env_mod, "DexJoCoCompliantEnv"):
        cls = getattr(env_mod, "DexJoCoCompliantEnv")
        sig = inspect.signature(cls.__init__)
        kwargs: Dict[str, Any] = {"task": task, "regime": regime}
        if "img_size" in sig.parameters:
            kwargs["img_size"] = int(img_size)
        return cls(**kwargs)
    return env_mod.DexJoCoEnvWrapper(task=task, regime=regime)


def _extract_obs_imgs_v(env: Any, obs: Dict[str, Any], img_size: int = 224) -> np.ndarray:
    """Return `(V, 3, img_size, img_size)` uint8 tensor for controller input."""
    if "imgs" in obs and obs["imgs"] is not None:
        return np.asarray(obs["imgs"], dtype=np.uint8)
    if hasattr(env, "resize_views"):
        return np.asarray(env.resize_views(obs, img_size=img_size), dtype=np.uint8)
    from env.dexjoco_wrapper import resize_views  # type: ignore[import-not-found]

    return resize_views(obs, env.cameras, img_size=img_size)


def _extract_norm_stats(ckpt: Dict[str, Any], mcfg: DexJoCoModelConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(prop_mean, prop_std, act_mean, act_std)` from checkpoint in either flat or nested format."""
    dp = int(mcfg.static_dim)
    da = int(mcfg.action_dim)

    p_stats = ckpt.get("proprio_stats") or {}
    a_stats = ckpt.get("action_stats") or {}

    prop_mean = ckpt.get("prop_mean", p_stats.get("mean", np.zeros(dp, dtype=np.float32)))
    prop_std = ckpt.get("prop_std", p_stats.get("std", np.ones(dp, dtype=np.float32)))
    act_mean = ckpt.get("act_mean", a_stats.get("mean", a_stats.get("offset", np.zeros(da, dtype=np.float32))))
    act_std = ckpt.get("act_std", a_stats.get("std", a_stats.get("scale", np.ones(da, dtype=np.float32))))

    return (
        np.asarray(prop_mean, dtype=np.float32).reshape(-1)[:dp],
        np.maximum(np.asarray(prop_std, dtype=np.float32).reshape(-1)[:dp], 1e-4),
        np.asarray(act_mean, dtype=np.float32).reshape(-1)[:da],
        np.maximum(np.asarray(act_std, dtype=np.float32).reshape(-1)[:da], 1e-4),
    )


def _restore_auxiliary_buffers(model: Any, ckpt: Dict[str, Any], device: torch.device) -> None:
    """Restore `wrist_goal_bank` and `ood_stats` onto `DexJoCoDINOJEPA` if not already populated in state_dict."""
    if not (hasattr(model, "wrist_goal_valid") and bool(model.wrist_goal_valid.item())):
        bank = ckpt.get("wrist_goal_bank")
        if bank is not None:
            bank_t = torch.as_tensor(bank, device=device, dtype=torch.float32)
            if float(bank_t.abs().sum().item()) > 0.0 and hasattr(model, "set_goal_bank"):
                model.set_goal_bank(bank_t)

    if not (hasattr(model, "ood_valid") and bool(model.ood_valid.item())):
        ood = ckpt.get("ood_stats")
        if isinstance(ood, dict) and "centroids" in ood and "inv_var" in ood and hasattr(model, "set_ood_stats"):
            model.set_ood_stats(
                torch.as_tensor(ood["centroids"], device=device, dtype=torch.float32),
                torch.as_tensor(ood["inv_var"], device=device, dtype=torch.float32),
                scale=float(ood.get("scale", 1.0)),
            )


_V61_MODEL_TOGGLES: Tuple[str, ...] = (
    "decouple_policy_prop_kv",
    "use_multiscale_dino",
    "decouple_prop_adaln",
    "decoupled_prop_adaln",
    "use_decoupled_prop",
    "decouple_prop",
    "use_deco_adaln",
    "policy_decouple_prop",
    "use_v61_arch",
)

_V62_MODEL_TOGGLES: Tuple[str, ...] = (
    "use_blk3_wrist",
    "use_wrist_fine_stem",
    "use_fine_wrist_kv",
    "use_quadrant_wrist_mem",
    "use_mmdit_lite",
    "use_norm_balanced_adaln",
    "use_dual_v_vis",
)
_V63_MODEL_TOGGLES: Tuple[str, ...] = (
    "use_ego_mem",
    "use_rolling_ego_planner",
)


def _infer_ckpt_version_tag(ckpt: Dict[str, Any], mcfg_dict: Dict[str, Any]) -> str:
    tag = str(ckpt.get("model_tag") or ckpt.get("version_tag") or "").strip()
    if tag:
        return tag
    if bool(mcfg_dict.get("use_rolling_ego_planner", False)):
        return "v6.3"
    if bool(mcfg_dict.get("use_ego_mem", False)):
        return "v6.3_step1"
    for k in _V62_MODEL_TOGGLES:
        if k in mcfg_dict and bool(mcfg_dict[k]):
            return "v6.2"
    for k in _V61_MODEL_TOGGLES:
        if k in mcfg_dict and bool(mcfg_dict[k]):
            return "v6.1"
    if "time_shift_mu" in mcfg_dict or "flow_time_shift" in mcfg_dict or "ode_method" in mcfg_dict:
        return "v6.1"
    return "v6.0"


def load_dexjoco_model(
    ckpt_path: Path,
    task: str,
    device: torch.device,
) -> Tuple[Any, Dict[str, Any], DexJoCoModelConfig]:
    """Load `DexJoCoDINOJEPA` from checkpoint (preferring EMA weights), 100% backward-compatible with v6.0, v6.1 & v6.2!"""
    from models.jepa_v6 import DexJoCoDINOJEPA  # type: ignore[import-not-found]

    spec = get_task_spec(task)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg_dict = dict(ckpt.get("model_cfg") or {})
    mcfg_dict.setdefault("bimanual", spec.bimanual)
    valid_fields = set(DexJoCoModelConfig.__dataclass_fields__.keys())

    # Preserve older v6.0 / v6.1 architectures cleanly when loading checkpoints lacking newer toggle fields
    init_kwargs = {k: v for k, v in mcfg_dict.items() if k in valid_fields}
    for tup_k in (
        "context_offsets",
        "jepa_horizons",
        "quadrant_mem_gammas",
        "ego_mem_gammas",
        "ego_plan_near_horizons",
        "ego_plan_far_horizons",
        "ego_plan_tau_start",
        "ego_plan_tau_end",
    ):
        if tup_k in init_kwargs and isinstance(init_kwargs[tup_k], list):
            init_kwargs[tup_k] = tuple(init_kwargs[tup_k])
    if mcfg_dict:
        for toggle in _V61_MODEL_TOGGLES:
            if toggle in valid_fields and toggle not in mcfg_dict:
                init_kwargs[toggle] = False
        for toggle in _V62_MODEL_TOGGLES + _V63_MODEL_TOGGLES:
            if toggle in valid_fields and toggle not in mcfg_dict:
                init_kwargs[toggle] = False
        if "vis_drop_prob" in valid_fields and "vis_drop_prob" not in mcfg_dict:
            init_kwargs["vis_drop_prob"] = 0.0
        if "ode_method" in valid_fields and "ode_method" not in mcfg_dict:
            init_kwargs["ode_method"] = "midpoint"
        if not any(bool(mcfg_dict.get(t, False)) for t in _V62_MODEL_TOGGLES):
            if "wrist_kp_tokens" in valid_fields and "wrist_kp_tokens" not in mcfg_dict:
                init_kwargs["wrist_kp_tokens"] = 4
            if "num_kp" in valid_fields and "num_kp" not in mcfg_dict:
                init_kwargs["num_kp"] = 32
            if "context_offsets" in valid_fields and "context_offsets" not in mcfg_dict:
                init_kwargs["context_offsets"] = (-18, -9, -3, 0)

    mcfg = DexJoCoModelConfig(**init_kwargs)
    if mcfg.bimanual != spec.bimanual:
        raise ValueError(f"Checkpoint bimanual={mcfg.bimanual} does not match task {task!r} (bimanual={spec.bimanual})")

    model = DexJoCoDINOJEPA(mcfg, pretrained_dino=False).to(device)
    state = ckpt.get("ema_state", ckpt.get("model_state", ckpt))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        incompat = model.load_state_dict(state, strict=False)
        print(
            f"[eval] Warning: non-strict state_dict load ({exc}); "
            f"missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)}",
            flush=True,
        )
    _restore_auxiliary_buffers(model, ckpt, device)
    model.eval()
    return model, ckpt, mcfg


def _build_mpc_config(
    *,
    num_candidates: int,
    ode_steps: int,
    exec_stride: int,
    temporal_ensemble_decay: float,
    policy_only: bool,
    mpc_horizons: Optional[Tuple[int, ...]] = None,
    ode_method: str = "",
    anchor_mode: str = "",
    consensus_m: Optional[int] = None,
    consensus_trim_frac: Optional[float] = None,
    visual_cfg_scale: Optional[float] = None,
    proprio_attenuate_alpha: Optional[float] = None,
    stall_seconds: Optional[float] = None,
    ood_trigger_thresh: Optional[float] = None,
    override_margin: Optional[float] = None,
    rescue_only_gate: Optional[bool] = None,
) -> DexJoCoMPCConfig:
    """Build `DexJoCoMPCConfig` safely passing v6.1/v6.2 fields ONLY when present in dataclass."""
    valid_fields = set(DexJoCoMPCConfig.__dataclass_fields__.keys())
    kw: Dict[str, Any] = {
        "num_candidates": int(num_candidates),
        "ode_steps": int(ode_steps),
        "exec_stride": int(exec_stride),
        "temporal_ensemble_decay": float(temporal_ensemble_decay),
        "policy_only": bool(policy_only),
    }
    if mpc_horizons is not None and "mpc_horizons" in valid_fields:
        kw["mpc_horizons"] = tuple(int(h) for h in mpc_horizons)
        if "horizon_weights" in valid_fields and len(mpc_horizons) != len(DexJoCoMPCConfig.horizon_weights):
            w_raw = np.linspace(0.20, 0.50, len(mpc_horizons), dtype=np.float64)
            kw["horizon_weights"] = tuple(float(v) for v in (w_raw / w_raw.sum()))
    if ode_method and "ode_method" in valid_fields:
        kw["ode_method"] = str(ode_method)
    if anchor_mode and "anchor_mode" in valid_fields:
        kw["anchor_mode"] = str(anchor_mode)
    optional_v62 = {
        "consensus_m": (int(consensus_m) if consensus_m is not None else None),
        "consensus_trim_frac": (float(consensus_trim_frac) if consensus_trim_frac is not None else None),
        "visual_cfg_scale": (float(visual_cfg_scale) if visual_cfg_scale is not None else None),
        "proprio_attenuate_alpha": (float(proprio_attenuate_alpha) if proprio_attenuate_alpha is not None else None),
        "stall_seconds": (float(stall_seconds) if stall_seconds is not None else None),
        "ood_trigger_thresh": (float(ood_trigger_thresh) if ood_trigger_thresh is not None else None),
        "override_margin": (float(override_margin) if override_margin is not None else None),
        "rescue_only_gate": (bool(rescue_only_gate) if rescue_only_gate is not None else None),
    }
    for k, v in optional_v62.items():
        if v is not None and k in valid_fields:
            kw[k] = v
    return DexJoCoMPCConfig(**{k: v for k, v in kw.items() if k in valid_fields})


def _build_controller(
    model: Any,
    ckpt: Dict[str, Any],
    mcfg: DexJoCoModelConfig,
    mpc_cfg: DexJoCoMPCConfig,
    device: torch.device,
    use_cuda_graph: bool,
    ode_method: str = "",
    anchor_mode: str = "",
) -> Any:
    """Instantiate `DexJoCoJEPAMPC` matching both v6.0 and v6.1 interfaces cleanly."""
    from models.mpc_v6 import DexJoCoJEPAMPC  # type: ignore[import-not-found]

    prop_mean, prop_std, act_mean, act_std = _extract_norm_stats(ckpt, mcfg)
    sig = inspect.signature(DexJoCoJEPAMPC.__init__)
    extra_kw: Dict[str, Any] = {}
    eff_ode = ode_method or str(getattr(mpc_cfg, "ode_method", ""))
    eff_anchor = anchor_mode or str(getattr(mpc_cfg, "anchor_mode", ""))
    if eff_ode and "ode_method" in sig.parameters:
        extra_kw["ode_method"] = eff_ode
    if eff_anchor and "anchor_mode" in sig.parameters:
        extra_kw["anchor_mode"] = eff_anchor

    ctrl = DexJoCoJEPAMPC(
        model,
        prop_mean,
        prop_std,
        act_mean,
        act_std,
        mcfg.bimanual,
        device,
        cfg=mpc_cfg,
        use_cuda_graph=use_cuda_graph,
        **extra_kw,
    )
    return ctrl


def _diag_float(diag: Dict[str, Any], keys: Sequence[str], default: float = 0.0) -> float:
    for k in keys:
        if k in diag and diag[k] is not None:
            try:
                v = float(diag[k])
                if np.isfinite(v):
                    return v
            except (TypeError, ValueError):
                continue
    return float(default)


def compute_action_jerk(actions: Sequence[np.ndarray], bimanual: bool) -> Tuple[float, float, float]:
    """Compute mean 2nd-difference jerk `||a_t - 2*a_{t-1} + a_{t-2}||_2` (overall, TCP pos, fingers)."""
    if len(actions) < 3:
        return 0.0, 0.0, 0.0
    A = np.stack(actions, axis=0).astype(np.float64)
    dd = A[2:] - 2.0 * A[1:-1] + A[:-2]
    overall = float(np.linalg.norm(dd, axis=-1).mean())
    if bimanual:
        tcp_dd = np.concatenate([dd[:, 0:3], dd[:, 23:26]], axis=-1)
        fin_dd = np.concatenate([dd[:, 7:23], dd[:, 30:46]], axis=-1)
    else:
        tcp_dd = dd[:, 0:3]
        fin_dd = dd[:, 7:23]
    return overall, float(np.linalg.norm(tcp_dd, axis=-1).mean()), float(np.linalg.norm(fin_dd, axis=-1).mean())


def _draw_sparkline(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    v_hist: Sequence[float],
    fail_hist: Sequence[float],
    ood_hist: Sequence[float],
) -> None:
    """Draw compact pure-PIL live trajectory sparkline of V_vis, Fail_vis, and E_OOD."""
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(14, 17, 23), outline=(48, 56, 70), width=1)
    draw.text((x0 + 8, y0 + 5), "Live Pure-Visual JEPA Trace", fill=(165, 205, 245))
    draw.text((x0 + 8, y0 + 21), "V_vis(G)  Fail_vis(R)  E_OOD/5(Y)", fill=(155, 165, 180))

    px0, py0 = x0 + 10, y0 + 40
    pw, ph = w - 20, h - 52
    draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(20, 24, 32), outline=(42, 50, 62), width=1)
    for frac in (0.25, 0.5, 0.75):
        gy = int(py0 + ph * (1.0 - frac))
        draw.line([(px0, gy), (px0 + pw, gy)], fill=(34, 40, 52), width=1)

    def plot_curve(vals: Sequence[float], color: Tuple[int, int, int], scale: float = 1.0) -> None:
        n = len(vals)
        if n < 2:
            return
        max_pts = min(n, pw)
        idxs = np.linspace(0, n - 1, max_pts).astype(int)
        pts = []
        for ii, idx in enumerate(idxs):
            val = max(0.0, min(1.0, float(vals[idx]) / scale))
            cx = px0 + int(round(ii * (pw - 1) / max(max_pts - 1, 1)))
            cy = py0 + ph - 1 - int(round(val * (ph - 2)))
            pts.append((cx, cy))
        draw.line(pts, fill=color, width=2)

    plot_curve(v_hist, (80, 235, 145), scale=1.0)
    plot_curve(fail_hist, (255, 105, 105), scale=1.0)
    plot_curve(ood_hist, (245, 200, 95), scale=5.0)


def compose_video_frame(
    images: Dict[str, np.ndarray],
    bimanual: bool,
    step_i: int,
    max_steps: int,
    diag: Dict[str, Any],
    v_hist: Sequence[float],
    fail_hist: Sequence[float],
    ood_hist: Sequence[float],
    *,
    paper_name: str,
    regime: str,
    mode_label: str,
    seed_idx: int,
    ep_i: int,
    ep_seed: int,
    is_success: bool,
    is_failed: bool,
) -> np.ndarray:
    """Compose crisp 960x360 3-panel MP4 frame (ego | wrist(s) | Live Pure-Visual JEPA HUD), pure PIL."""
    W, H = 960, 360
    canvas = Image.new("RGB", (W, H), (18, 21, 27))

    # Panel 1 (Left 0..360): ego camera (exact 1:1 aspect ratio)
    ego_arr = images.get("ego")
    if ego_arr is not None:
        canvas.paste(Image.fromarray(ego_arr).resize((360, 360), Image.Resampling.BILINEAR), (0, 0))

    draw = ImageDraw.Draw(canvas)

    # Panel 2 (Middle 360..720): wrist(s) at exact 1:1 aspect ratio
    if not bimanual:
        wrist_arr = images.get("wrist")
        if wrist_arr is not None:
            canvas.paste(Image.fromarray(wrist_arr).resize((360, 360), Image.Resampling.BILINEAR), (360, 0))
        draw.rectangle([364, 4, 430, 22], fill=(13, 16, 22))
        draw.text((370, 8), "wrist", fill=(230, 245, 255))
    else:
        wl = images.get("wrist_left")
        wr = images.get("wrist_right")
        if wl is not None:
            canvas.paste(Image.fromarray(wl).resize((180, 180), Image.Resampling.BILINEAR), (360, 0))
        if wr is not None:
            canvas.paste(Image.fromarray(wr).resize((180, 180), Image.Resampling.BILINEAR), (540, 0))
        draw.rectangle([364, 4, 444, 20], fill=(13, 16, 22))
        draw.text((368, 7), "wrist_left", fill=(230, 245, 255))
        draw.rectangle([544, 4, 632, 20], fill=(13, 16, 22))
        draw.text((548, 7), "wrist_right", fill=(230, 245, 255))
        draw.line([(540, 0), (540, 180)], fill=(58, 66, 80), width=1)
        _draw_sparkline(draw, 366, 186, 348, 168, v_hist, fail_hist, ood_hist)

    # Borders & ego badge
    draw.rectangle([4, 4, 155, 22], fill=(13, 16, 22))
    draw.text((10, 8), f"ego ({regime})", fill=(235, 245, 255))
    draw.line([(360, 0), (360, H)], fill=(58, 66, 80), width=1)
    draw.line([(720, 0), (720, H)], fill=(58, 66, 80), width=1)

    # Panel 3 (Right 720..960): Live Pure-Visual JEPA HUD
    v_vis = _diag_float(diag, ("V_vis", "v_vis", "cur_V_vis", "cur_val"), 0.0)
    dv_vis = _diag_float(diag, ("dV_vis", "dv_vis", "delta_V_vis", "best_dv"), 0.0)
    fail_vis = _diag_float(diag, ("Fail_vis", "fail_vis", "cur_fail", "fail_prob"), 0.0)
    e_ood = _diag_float(diag, ("E_OOD", "e_ood", "ood_energy"), 0.0)
    best_k = int(round(_diag_float(diag, ("best_idx", "best_k", "selected_k"), 0.0)))
    overridden = _diag_float(diag, ("overridden", "mpc_override"), 0.0) > 0.5 or best_k != 0
    best_score = _diag_float(diag, ("best_score", "score"), 0.0)
    plan_ms = _diag_float(diag, ("plan_ms", "act_ms"), 0.0)
    gate_raw = str(diag.get("gate", diag.get("gate_reason", "")))
    if not gate_raw:
        if "policy" in mode_label.lower():
            gate_raw = "POLICY"
        elif overridden:
            gate_raw = "RESCUE" if fail_vis >= 0.30 else "OVERRIDE"
        else:
            gate_raw = "ANCHOR"

    dv_col = (100, 245, 145) if dv_vis >= 0.03 else ((255, 215, 110) if dv_vis >= -0.02 else (255, 120, 115))
    fail_col = (255, 110, 110) if fail_vis >= 0.30 else ((255, 210, 105) if fail_vis >= 0.15 else (145, 235, 165))
    ood_col = (255, 165, 100) if e_ood >= 2.5 else (220, 230, 245)
    gate_col = (255, 205, 115) if overridden else (165, 195, 225)

    if is_success:
        status_txt, status_col = "STATUS: SUCCESS!", (85, 255, 130)
    elif is_failed:
        status_txt, status_col = "STATUS: FAILED", (255, 115, 105)
    else:
        status_txt, status_col = "STATUS: RUNNING", (140, 210, 255)

    x0 = 730
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        ("DexJoCo DINO-JEPA v6", (105, 235, 205)),
        (f"{paper_name[:18]} | {regime}", (225, 235, 245)),
        (f"Mode:  {mode_label[:18]}", (145, 215, 255)),
        (f"Seed:  s{seed_idx} ep{ep_i:02d} (#{ep_seed})", (195, 205, 220)),
        (f"Step:  {step_i:4d} / {max_steps:4d}", (240, 240, 240)),
        ("--- Pure-Visual JEPA ---", (130, 195, 255)),
        (f"V_vis:    {v_vis:+.3f}", (135, 240, 185)),
        (f"dV_vis:   {dv_vis:+.3f}", dv_col),
        (f"Fail_vis: {fail_vis:.3f}", fail_col),
        (f"E_OOD:    {e_ood:.2f}", ood_col),
        (f"MPC:  k={best_k:2d} [{gate_raw[:9]}]", gate_col),
        (f"Score:{best_score:+6.2f} {plan_ms:4.1f}ms", (225, 230, 240)),
    ]

    y = 10
    for txt, col in lines:
        draw.text((x0, y), txt, fill=col)
        y += 22

    # V_vis progress bar
    bar_x, bar_y, bar_w, bar_h = x0, y + 6, 218, 12
    draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], fill=(32, 38, 48), outline=(72, 82, 98))
    fill_w = int(round(max(0.0, min(1.0, v_vis)) * (bar_w - 2)))
    if fill_w > 0:
        draw.rectangle([bar_x + 1, bar_y + 1, bar_x + 1 + fill_w, bar_y + bar_h - 1], fill=(72, 215, 138))
    draw.text((bar_x, bar_y + 16), f"Progress bar (V_vis={v_vis:.2f})", fill=(155, 170, 190))

    # Status footer banner
    draw.rectangle([x0 - 2, H - 36, W - 8, H - 10], fill=(24, 30, 40), outline=status_col, width=1)
    draw.text((x0 + 8, H - 28), status_txt, fill=status_col)

    return np.asarray(canvas, dtype=np.uint8)


def save_contact_strip(
    snapshots: List[Tuple[int, Dict[str, np.ndarray], Dict[str, Any], bool]],
    bimanual: bool,
    out_png: Path,
    title: str,
) -> None:
    """Save a crisp 6-keyframe diagnostic contact strip PNG (pure PIL, ZERO cv2)."""
    if not snapshots:
        return
    if len(snapshots) > 6:
        pick = np.linspace(0, len(snapshots) - 1, 6, dtype=int).tolist()
        chosen = [snapshots[i] for i in pick]
    else:
        chosen = snapshots

    col_w = 224
    tile_h = 224
    hdr_h = 30
    foot_h = 52
    n_rows = 3 if bimanual else 2
    sub_h = 160 if bimanual else 200
    total_w = col_w * len(chosen)
    total_h = hdr_h + n_rows * sub_h + foot_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(115, 235, 205))

    cams = ("ego", "wrist_left", "wrist_right") if bimanual else ("ego", "wrist")
    for idx, (st, imgs, dg, ok) in enumerate(chosen):
        x = idx * col_w
        for ri, cam in enumerate(cams):
            arr = imgs.get(cam)
            if arr is not None:
                # Center-crop/fit square tile cleanly into (col_w, sub_h) without distorting
                im = Image.fromarray(arr).resize((sub_h, sub_h), Image.Resampling.BILINEAR)
                x_pad = x + (col_w - sub_h) // 2
                canvas.paste(im, (x_pad, hdr_h + ri * sub_h))
                draw.rectangle([x_pad + 2, hdr_h + ri * sub_h + 2, x_pad + 78, hdr_h + ri * sub_h + 16], fill=(13, 16, 22))
                draw.text((x_pad + 5, hdr_h + ri * sub_h + 4), cam, fill=(225, 240, 255))

        if idx > 0:
            draw.line([(x, hdr_h), (x, total_h)], fill=(58, 66, 78), width=1)

        y_f = hdr_h + n_rows * sub_h + 6
        v_vis = _diag_float(dg, ("V_vis", "v_vis", "cur_V_vis", "cur_val"), 0.0)
        dv_vis = _diag_float(dg, ("dV_vis", "dv_vis", "delta_V_vis"), 0.0)
        fail_v = _diag_float(dg, ("Fail_vis", "fail_vis", "cur_fail"), 0.0)
        e_ood = _diag_float(dg, ("E_OOD", "e_ood"), 0.0)
        bk = int(round(_diag_float(dg, ("best_idx", "best_k"), 0.0)))
        flag = "PASS" if ok else "RUN"
        draw.text((x + 6, y_f), f"t={st:4d} [{flag}] k={bk:2d}", fill=(100, 245, 145) if ok else (235, 240, 245))
        draw.text((x + 6, y_f + 19), f"V={v_vis:.2f} dV={dv_vis:+.2f} Pf={fail_v:.2f} O={e_ood:.1f}", fill=(165, 225, 205))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_single_episode(
    env: Any,
    ctrl: Any,
    *,
    task: str,
    regime: str,
    seed_idx: int,
    ep_i: int,
    ep_seed: int,
    img_size: int,
    max_steps: int,
    bimanual: bool,
    record: bool = False,
    mode_label: str = "",
    video_stride: int = 2,
) -> Tuple[Dict[str, Any], List[np.ndarray], List[Tuple[int, Dict[str, np.ndarray], Dict[str, Any], bool]]]:
    """Execute one strictly compliant DexJoCo episode and return full diagnostics."""
    np.random.seed(ep_seed)
    torch.manual_seed(ep_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ep_seed)

    obs, info = env.reset(seed=ep_seed)
    try:
        ctrl.reset(seed=ep_seed)
    except TypeError:
        ctrl.reset()

    spec = get_task_spec(task)
    frames: List[np.ndarray] = []
    snapshots: List[Tuple[int, Dict[str, np.ndarray], Dict[str, Any], bool]] = []
    snap_stride = max(1, max_steps // 12)

    v_hist: List[float] = []
    dv_hist: List[float] = []
    fail_hist: List[float] = []
    ood_hist: List[float] = []
    overrides: List[float] = []
    plan_times_ms: List[float] = []
    exec_actions: List[np.ndarray] = []

    success = False
    success_step = -1
    final_step = 0
    terminated = False
    truncated = False
    env_failure_reason: Optional[str] = None
    last_diag: Dict[str, Any] = {}

    t0 = time.time()
    for step_i in range(max_steps):
        imgs_v = _extract_obs_imgs_v(env, obs, img_size=img_size)
        tp0 = time.perf_counter()
        raw_action, diag = ctrl.act(imgs_v, obs["agent_pos"])
        act_ms = (time.perf_counter() - tp0) * 1000.0
        diag = dict(diag) if isinstance(diag, dict) else {}
        if "plan_ms" not in diag:
            diag["plan_ms"] = act_ms
        last_diag = diag

        v_val = _diag_float(diag, ("V_vis", "v_vis", "cur_V_vis", "cur_val"), 0.0)
        dv_val = _diag_float(diag, ("dV_vis", "dv_vis", "delta_V_vis", "best_dv"), 0.0)
        fail_val = _diag_float(diag, ("Fail_vis", "fail_vis", "cur_fail", "fail_prob"), 0.0)
        ood_val = _diag_float(diag, ("E_OOD", "e_ood", "ood_energy"), 0.0)

        v_hist.append(v_val)
        dv_hist.append(dv_val)
        fail_hist.append(fail_val)
        ood_hist.append(ood_val)

        if bool(diag.get("replanned", True)):
            plan_times_ms.append(float(diag.get("plan_ms", act_ms)))
            best_k = int(round(_diag_float(diag, ("best_idx", "best_k", "selected_k"), 0.0)))
            ovr = 1.0 if (_diag_float(diag, ("overridden", "mpc_override"), 0.0) > 0.5 or best_k != 0) else 0.0
            overrides.append(ovr)

        if record and "images" in obs and obs["images"]:
            if step_i % max(1, video_stride) == 0:
                frames.append(
                    compose_video_frame(
                        obs["images"],
                        bimanual,
                        step_i,
                        max_steps,
                        diag,
                        v_hist,
                        fail_hist,
                        ood_hist,
                        paper_name=spec.paper_name,
                        regime=regime,
                        mode_label=mode_label,
                        seed_idx=seed_idx,
                        ep_i=ep_i,
                        ep_seed=ep_seed,
                        is_success=success,
                        is_failed=False,
                    )
                )
            if step_i == 0 or (step_i % snap_stride == 0):
                snapshots.append(
                    (step_i, {k: v.copy() for k, v in obs["images"].items()}, dict(diag), success)
                )

        raw_action_np = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        exec_actions.append(raw_action_np)

        obs, reward, terminated, truncated, info = env.step(raw_action_np)
        final_step = step_i + 1

        step_ok = bool(info.get("is_success", False) or (float(reward) > 0.5))
        if step_ok and not success:
            success = True
            success_step = final_step

        if "failure_reason" in info and info["failure_reason"] is not None:
            env_failure_reason = str(info["failure_reason"])

        if terminated or truncated:
            break

    if record and "images" in obs and obs["images"]:
        snapshots.append(
            (final_step, {k: v.copy() for k, v in obs["images"].items()}, dict(last_diag), success)
        )
        end_frame = compose_video_frame(
            obs["images"],
            bimanual,
            final_step,
            max_steps,
            last_diag,
            v_hist,
            fail_hist,
            ood_hist,
            paper_name=spec.paper_name,
            regime=regime,
            mode_label=mode_label,
            seed_idx=seed_idx,
            ep_i=ep_i,
            ep_seed=ep_seed,
            is_success=success,
            is_failed=not success,
        )
        for _ in range(15 if success else 8):
            frames.append(end_frame)

    jerk_all, jerk_tcp, jerk_fin = compute_action_jerk(exec_actions, bimanual=bimanual)
    ep_res = {
        "seed_idx": int(seed_idx),
        "ep_i": int(ep_i),
        "ep_seed": int(ep_seed),
        "success": bool(success),
        "final_step": int(final_step),
        "success_step": int(success_step),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "env_failure_reason": env_failure_reason,
        "v_vis_mean": float(np.mean(v_hist)) if v_hist else 0.0,
        "v_vis_end": float(v_hist[-1]) if v_hist else 0.0,
        "v_vis_max": float(np.max(v_hist)) if v_hist else 0.0,
        "dv_vis_mean": float(np.mean(dv_hist)) if dv_hist else 0.0,
        "fail_vis_max": float(np.max(fail_hist)) if fail_hist else 0.0,
        "fail_vis_mean": float(np.mean(fail_hist)) if fail_hist else 0.0,
        "e_ood_max": float(np.max(ood_hist)) if ood_hist else 0.0,
        "e_ood_mean": float(np.mean(ood_hist)) if ood_hist else 0.0,
        "mpc_override_pct": float(np.mean(overrides) * 100.0) if overrides else 0.0,
        "mean_plan_ms": float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
        "action_jerk": float(jerk_all),
        "tcp_jerk": float(jerk_tcp),
        "finger_jerk": float(jerk_fin),
        "wall_s": round(time.time() - t0, 3),
    }
    return ep_res, frames, snapshots


def summarize_mode_results(
    mode_name: str,
    seeds: Sequence[int],
    episodes_per_seed: int,
    per_episode: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute official 3-seed mean +/- sample_std (%) and full diagnostic means."""
    seed_summaries: List[Dict[str, Any]] = []
    seed_srs: List[float] = []

    for s_idx in seeds:
        eps_s = [r for r in per_episode if int(r["seed_idx"]) == int(s_idx)]
        n_ok = sum(1 for r in eps_s if r["success"])
        n_tot = len(eps_s)
        sr_pct = (100.0 * n_ok / n_tot) if n_tot > 0 else 0.0
        seed_srs.append(sr_pct)
        seed_summaries.append(
            {
                "seed_idx": int(s_idx),
                "successes": int(n_ok),
                "episodes": int(n_tot),
                "sr_pct": float(sr_pct),
            }
        )

    mean_sr = float(np.mean(seed_srs)) if seed_srs else 0.0
    std_sr = float(np.std(seed_srs, ddof=1)) if len(seed_srs) > 1 else 0.0
    tot_ok = sum(1 for r in per_episode if r["success"])
    tot_n = len(per_episode)

    def _avg(key: str) -> float:
        return float(np.mean([float(r[key]) for r in per_episode])) if per_episode else 0.0

    succ_steps = [int(r["success_step"]) for r in per_episode if r["success"] and int(r["success_step"]) >= 0]
    fail_eps = [r for r in per_episode if not r["success"]]

    return {
        "mode": mode_name,
        "seeds": [int(s) for s in seeds],
        "episodes_per_seed": int(episodes_per_seed),
        "total_successes": int(tot_ok),
        "total_episodes": int(tot_n),
        "mean_sr_pct": mean_sr,
        "std_sr_pct": std_sr,
        "per_seed": seed_summaries,
        "mean_final_step": _avg("final_step"),
        "mean_success_step": float(np.mean(succ_steps)) if succ_steps else -1.0,
        "mean_v_vis_mean": _avg("v_vis_mean"),
        "mean_v_vis_end": _avg("v_vis_end"),
        "mean_dv_vis": _avg("dv_vis_mean"),
        "mean_fail_vis_max": _avg("fail_vis_max"),
        "mean_e_ood_max": _avg("e_ood_max"),
        "mean_mpc_override_pct": _avg("mpc_override_pct"),
        "mean_plan_ms": _avg("mean_plan_ms"),
        "mean_action_jerk": _avg("action_jerk"),
        "mean_tcp_jerk": _avg("tcp_jerk"),
        "mean_finger_jerk": _avg("finger_jerk"),
        "fail_diagnostics": {
            "count": len(fail_eps),
            "truncated_count": sum(1 for r in fail_eps if r["truncated"]),
            "early_terminated_count": sum(1 for r in fail_eps if r["terminated"] and not r["truncated"]),
            "fail_v_vis_end_mean": float(np.mean([r["v_vis_end"] for r in fail_eps])) if fail_eps else 0.0,
            "fail_fail_vis_max_mean": float(np.mean([r["fail_vis_max"] for r in fail_eps])) if fail_eps else 0.0,
            "fail_e_ood_max_mean": float(np.mean([r["e_ood_max"] for r in fail_eps])) if fail_eps else 0.0,
        },
        "per_episode": per_episode,
    }


def compute_paired_comparison(pol_sum: Dict[str, Any], mpc_sum: Dict[str, Any]) -> Dict[str, Any]:
    """Strict paired comparison on EXACT same episode seeds (`dSR`, `Rescued`, `Regressed`)."""
    pol_map = {int(r["ep_seed"]): bool(r["success"]) for r in pol_sum["per_episode"]}
    mpc_map = {int(r["ep_seed"]): bool(r["success"]) for r in mpc_sum["per_episode"]}
    common = sorted(set(pol_map.keys()) & set(mpc_map.keys()))

    rescued = [s for s in common if (not pol_map[s]) and mpc_map[s]]
    regressed = [s for s in common if pol_map[s] and (not mpc_map[s])]
    both_pass = [s for s in common if pol_map[s] and mpc_map[s]]
    both_fail = [s for s in common if (not pol_map[s]) and (not mpc_map[s])]

    per_seed_pol = {int(d["seed_idx"]): float(d["sr_pct"]) for d in pol_sum.get("per_seed", [])}
    per_seed_mpc = {int(d["seed_idx"]): float(d["sr_pct"]) for d in mpc_sum.get("per_seed", [])}
    per_seed_delta = {
        str(s): round(per_seed_mpc[s] - per_seed_pol[s], 2)
        for s in sorted(set(per_seed_pol.keys()) & set(per_seed_mpc.keys()))
    }

    return {
        "paired_episodes": len(common),
        "policy_only_mean_sr_pct": float(pol_sum["mean_sr_pct"]),
        "policy_only_std_sr_pct": float(pol_sum["std_sr_pct"]),
        "jepa_mpc_mean_sr_pct": float(mpc_sum["mean_sr_pct"]),
        "jepa_mpc_std_sr_pct": float(mpc_sum["std_sr_pct"]),
        "delta_sr_pct": float(mpc_sum["mean_sr_pct"] - pol_sum["mean_sr_pct"]),
        "per_seed_delta_sr_pct": per_seed_delta,
        "rescued_count": len(rescued),
        "regressed_count": len(regressed),
        "both_pass_count": len(both_pass),
        "both_fail_count": len(both_fail),
        "rescued_seeds": rescued,
        "regressed_seeds": regressed,
    }


def run_mode_evaluation(
    env: Any,
    ctrl: Any,
    *,
    mode_name: str,
    task: str,
    regime: str,
    seeds: Sequence[int],
    episodes_per_seed: int,
    seed_stride: int,
    seed_offset: int,
    img_size: int,
    max_steps: int,
    bimanual: bool,
    save_videos: bool,
    max_videos: int,
    video_dir: Path,
    video_fps: int = 25,
    video_stride: int = 2,
) -> Dict[str, Any]:
    """Run all `len(seeds) * episodes_per_seed` official episodes for one mode."""
    per_episode: List[Dict[str, Any]] = []
    saved_pass = 0
    saved_fail = 0
    if save_videos:
        video_dir.mkdir(parents=True, exist_ok=True)

    mode_label = "POLICY-ONLY" if mode_name == "policy_only" else f"JEPA-MPC K={ctrl.cfg.num_candidates}"

    for s_idx in seeds:
        s_ok = 0
        t_seed = time.time()
        for ep_i in range(episodes_per_seed):
            ep_seed = int(seed_offset) + int(s_idx) * int(seed_stride) + int(ep_i)
            total_saved = saved_pass + saved_fail
            need_pass = save_videos and (saved_pass < max(1, max_videos // 2 + (max_videos % 2)))
            need_fail = save_videos and (saved_fail < max(1, max_videos // 2))
            can_record = save_videos and (total_saved < max_videos) and (need_pass or need_fail)

            ep_res, frames, snapshots = run_single_episode(
                env=env,
                ctrl=ctrl,
                task=task,
                regime=regime,
                seed_idx=s_idx,
                ep_i=ep_i,
                ep_seed=ep_seed,
                img_size=img_size,
                max_steps=max_steps,
                bimanual=bimanual,
                record=can_record,
                mode_label=mode_label,
                video_stride=video_stride,
            )
            per_episode.append(ep_res)
            if ep_res["success"]:
                s_ok += 1

            if can_record and frames:
                ok = bool(ep_res["success"])
                want = (ok and need_pass) or ((not ok) and need_fail) or (total_saved < max_videos and ep_i == episodes_per_seed - 1)
                if want:
                    tag = "PASS" if ok else "FAIL"
                    stem = f"{task}_{regime}_{mode_name}_s{s_idx}_ep{ep_i:02d}_seed{ep_seed}_{tag}"
                    vp = video_dir / f"{stem}.mp4"
                    sp = video_dir / f"{stem}_strip.png"
                    imageio.mimsave(str(vp), frames, fps=video_fps, macro_block_size=None)
                    save_contact_strip(
                        snapshots,
                        bimanual=bimanual,
                        out_png=sp,
                        title=(
                            f"{task} ({regime}) | {mode_label} | s{s_idx} ep{ep_i:02d} (#{ep_seed}) | {tag} | "
                            f"step={ep_res['final_step']} V_end={ep_res['v_vis_end']:.2f} "
                            f"Pf_max={ep_res['fail_vis_max']:.2f} Ovr={ep_res['mpc_override_pct']:.0f}%"
                        ),
                    )
                    if ok:
                        saved_pass += 1
                    else:
                        saved_fail += 1

            if (ep_i + 1) % 10 == 0 or (ep_i + 1) == episodes_per_seed:
                sr_so_far = 100.0 * s_ok / (ep_i + 1)
                print(
                    f"  [{mode_name:11s} | seed {s_idx}] {ep_i + 1:2d}/{episodes_per_seed} "
                    f"SR={sr_so_far:5.1f}% ({s_ok}/{ep_i + 1}) | "
                    f"last={'PASS' if ep_res['success'] else 'FAIL'} @{ep_res['final_step']} "
                    f"V_end={ep_res['v_vis_end']:.2f} Pf_max={ep_res['fail_vis_max']:.2f} "
                    f"OOD={ep_res['e_ood_max']:.2f} Ovr={ep_res['mpc_override_pct']:4.1f}% "
                    f"Plan={ep_res['mean_plan_ms']:4.1f}ms ({time.time() - t_seed:.1f}s)",
                    flush=True,
                )

    return summarize_mode_results(mode_name, seeds, episodes_per_seed, per_episode)


def print_eval_summary(
    task: str,
    regime: str,
    modes_out: Dict[str, Dict[str, Any]],
    paired: Optional[Dict[str, Any]],
) -> None:
    """Print crisp official DexJoCo results + Table 2 comparison."""
    spec = get_task_spec(task)
    table = OFFICIAL_TABLE2_RAND_FULL if regime == "rand_full" else OFFICIAL_TABLE2_RAND_OBJ
    baselines = table.get(task, {})

    print("\n" + "=" * 124)
    print(f"  DEXJOCO v1.1 OFFICIAL EVAL — {spec.paper_name} ({task}) | regime={regime} | cameras={spec.cameras}")
    print("=" * 124)
    print(
        f"{'Mode':14s} | {'Mean +/- Std (%)':>18s} | {'Total':>9s} | {'V_end':>6s} | {'Pf_max':>6s} | "
        f"{'E_OOD':>6s} | {'Ovr%':>6s} | {'PlanMs':>6s} | {'Jerk':>6s}"
    )
    print("-" * 124)
    for m_name, ms in modes_out.items():
        print(
            f"{m_name:14s} | {ms['mean_sr_pct']:6.1f} +/- {ms['std_sr_pct']:5.1f}% | "
            f"{ms['total_successes']:3d}/{ms['total_episodes']:<5d} | "
            f"{ms['mean_v_vis_end']:6.2f} | {ms['mean_fail_vis_max']:6.2f} | "
            f"{ms['mean_e_ood_max']:6.2f} | {ms['mean_mpc_override_pct']:5.1f}% | "
            f"{ms['mean_plan_ms']:6.1f} | {ms['mean_action_jerk']:6.3f}"
        )
        per_s = "  ".join([f"s{d['seed_idx']}={d['sr_pct']:.1f}% ({d['successes']}/{d['episodes']})" for d in ms["per_seed"]])
        print(f"  -> Per-seed: {per_s}")

    if paired is not None:
        print("-" * 124)
        print(
            f"  [PAIRED JEPA-MPC GAIN] dSR = {paired['delta_sr_pct']:+5.1f}% "
            f"(Policy={paired['policy_only_mean_sr_pct']:.1f}% -> MPC={paired['jepa_mpc_mean_sr_pct']:.1f}%) | "
            f"Rescued={paired['rescued_count']}, Regressed={paired['regressed_count']} "
            f"(BothPass={paired['both_pass_count']}, BothFail={paired['both_fail_count']})"
        )

    if baselines:
        print("-" * 124)
        base_str = " | ".join([f"{k}: {v:.1f}%" for k, v in baselines.items()])
        best_k = max(baselines, key=lambda k: baselines[k])
        print(f"  [Official Table 2 ({regime})] {base_str}")
        best_ours = max(float(ms["mean_sr_pct"]) for ms in modes_out.values())
        print(f"  [Delta vs Best Paper Baseline ({best_k}={baselines[best_k]:.1f}%)] {best_ours - baselines[best_k]:+.1f}%")
    print("=" * 124 + "\n", flush=True)


def resolve_default_ckpt(task: str, regime: str) -> Path:
    base = CHECKPOINT_DIR / regime / task
    for name in ("stage2_best.pt", "stage2_final.pt", "stage1_best.pt", "stage1_final.pt"):
        p = base / name
        if p.exists():
            return p
    return base / "stage2_final.pt"


def _parse_mpc_horizons(spec_str: str) -> Optional[Tuple[int, ...]]:
    s = str(spec_str).strip()
    if not s or s == "-1":
        return None
    hs = tuple(int(x.strip()) for x in s.split(",") if x.strip() != "")
    if not hs or any(h <= 0 for h in hs):
        raise ValueError(f"Invalid --mpc-horizons value: {spec_str!r}")
    return hs


def merge_eval_reports(
    report_paths: Sequence[Path],
    out_json: Path,
    version_tag: str = "",
) -> Dict[str, Any]:
    """Merge multiple per-seed eval report JSONs into one official multi-seed report with exact 3-seed mean +/- std."""
    paths = [Path(p) for p in report_paths]
    if not paths:
        raise ValueError("merge_eval_reports requires at least one input JSON path")
    shards: List[Dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Shard report not found: {p}")
        shards.append(json.loads(p.read_text(encoding="utf-8")))

    tasks = {str(s["task"]) for s in shards}
    regimes = {str(s["regime"]) for s in shards}
    if len(tasks) != 1 or len(regimes) != 1:
        raise ValueError(f"Cannot merge heterogeneous shards! tasks={tasks}, regimes={regimes}")

    task = next(iter(tasks))
    regime = next(iter(regimes))
    spec = get_task_spec(task)
    ref = shards[0]

    # Collect per-mode episodes deduplicated strictly by `(seed_idx, ep_i, ep_seed)`
    all_mode_names: List[str] = []
    for s in shards:
        for m in s.get("modes", {}).keys():
            if m not in all_mode_names:
                all_mode_names.append(m)

    merged_seeds_set = set()
    for s in shards:
        for sd in s.get("seeds", []):
            merged_seeds_set.add(int(sd))
    merged_seeds = sorted(merged_seeds_set)

    modes_out: Dict[str, Dict[str, Any]] = {}
    eps_per_seed_vals: List[int] = []
    for m_name in all_mode_names:
        ep_by_key: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        dup_count = 0
        for s in shards:
            md = s.get("modes", {}).get(m_name)
            if not md:
                continue
            for ep in md.get("per_episode", []):
                key = (int(ep["seed_idx"]), int(ep["ep_i"]), int(ep["ep_seed"]))
                if key in ep_by_key:
                    dup_count += 1
                ep_by_key[key] = ep
        if dup_count > 0:
            print(f"[merge] Warning: deduplicated {dup_count} duplicate episodes in mode={m_name}", flush=True)

        merged_eps = [ep_by_key[k] for k in sorted(ep_by_key.keys())]
        mode_seeds = sorted({int(ep["seed_idx"]) for ep in merged_eps})
        if mode_seeds:
            per_seed_counts = [sum(1 for ep in merged_eps if int(ep["seed_idx"]) == s_id) for s_id in mode_seeds]
            eps_per_seed = int(max(per_seed_counts))
            eps_per_seed_vals.append(eps_per_seed)
            modes_out[m_name] = summarize_mode_results(m_name, mode_seeds, eps_per_seed, merged_eps)

    paired = None
    if "policy_only" in modes_out and "jepa_mpc" in modes_out:
        paired = compute_paired_comparison(modes_out["policy_only"], modes_out["jepa_mpc"])

    print_eval_summary(task, regime, modes_out, paired)

    table = OFFICIAL_TABLE2_RAND_FULL if regime == "rand_full" else OFFICIAL_TABLE2_RAND_OBJ
    eff_eps_per_seed = int(eps_per_seed_vals[0]) if eps_per_seed_vals else int(ref.get("episodes_per_seed", 50))
    eff_ver = version_tag.strip() or str(ref.get("version_tag") or "")
    wall_vals = [float(s.get("wall_seconds", 0.0)) for s in shards]

    report = {
        "task": task,
        "paper_name": spec.paper_name,
        "bimanual": bool(spec.bimanual),
        "cameras": list(spec.cameras),
        "regime": regime,
        "version_tag": eff_ver,
        "checkpoint": ref.get("checkpoint", ""),
        "checkpoint_stage": ref.get("checkpoint_stage", None),
        "checkpoint_step": ref.get("checkpoint_step", None),
        "seeds": merged_seeds,
        "episodes_per_seed": eff_eps_per_seed,
        "seed_formula": ref.get("seed_formula", "0 + seed_idx * 1000 + ep_i"),
        "exec_stride": int(ref.get("exec_stride", spec.recommended_stride)),
        "recommended_stride": int(spec.recommended_stride),
        "temporal_ensemble_decay": float(ref.get("temporal_ensemble_decay", DexJoCoMPCConfig.temporal_ensemble_decay)),
        "ode_steps": int(ref.get("ode_steps", DexJoCoMPCConfig.ode_steps)),
        "ode_method": str(ref.get("ode_method", getattr(DexJoCoMPCConfig(), "ode_method", "midpoint"))),
        "anchor_mode": str(ref.get("anchor_mode", getattr(DexJoCoMPCConfig(), "anchor_mode", "shell_iid"))),
        "consensus_m": int(ref.get("consensus_m", getattr(DexJoCoMPCConfig(), "consensus_m", 4))),
        "consensus_trim_frac": float(ref.get("consensus_trim_frac", getattr(DexJoCoMPCConfig(), "consensus_trim_frac", 0.75))),
        "visual_cfg_scale": float(ref.get("visual_cfg_scale", getattr(DexJoCoMPCConfig(), "visual_cfg_scale", 1.0))),
        "proprio_attenuate_alpha": float(
            ref.get("proprio_attenuate_alpha", getattr(DexJoCoMPCConfig(), "proprio_attenuate_alpha", 0.0))
        ),
        "stall_seconds": float(ref.get("stall_seconds", getattr(DexJoCoMPCConfig(), "stall_seconds", 0.50))),
        "ood_trigger_thresh": float(ref.get("ood_trigger_thresh", getattr(DexJoCoMPCConfig(), "ood_trigger_thresh", 1.85))),
        "override_margin": float(ref.get("override_margin", getattr(DexJoCoMPCConfig(), "override_margin", 0.40))),
        "rescue_only_gate": bool(ref.get("rescue_only_gate", getattr(DexJoCoMPCConfig(), "rescue_only_gate", True))),
        "mpc_horizons": list(ref.get("mpc_horizons", DexJoCoMPCConfig.mpc_horizons)),
        "num_candidates": int(ref.get("num_candidates", DexJoCoMPCConfig.num_candidates)),
        "max_steps": int(ref.get("max_steps", spec.max_episode_steps)),
        "official_table2_baselines": dict(table.get(task, {})),
        "modes": modes_out,
        "paired_comparison": paired,
        "merged_from": [str(p) for p in paths],
        "wall_seconds": round(sum(wall_vals), 2),
        "max_shard_wall_seconds": round(max(wall_vals) if wall_vals else 0.0, 2),
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[merge] Merged {len(paths)} shards ({len(merged_seeds)}x{eff_eps_per_seed} eps) -> {out_json}", flush=True)

    chart_png = out_json.parent / f"{task}_eval_chart.png"
    plot_task_eval(out_json, chart_png)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly Compliant Official 3x50 DexJoCo v1.1 Evaluator.")
    parser.add_argument("--task", type=str, default="water_plant", choices=list(TASK_SPECS.keys()))
    parser.add_argument("--regime", type=str, default="rand_full", choices=["rand_full", "rand_obj"])
    parser.add_argument("--ckpt", type=str, default="", help="Path to checkpoint (.pt); auto-resolves if omitted")
    parser.add_argument("--seeds", type=str, default="0,1,2", help="Comma-separated evaluation seed indices")
    parser.add_argument("--episodes-per-seed", type=int, default=50, help="Official protocol: 50 episodes per seed")
    parser.add_argument("--seed-stride", type=int, default=1000, help="Deterministic seed stride: ep_seed = seed_offset + seed_idx*seed_stride + ep_i")
    parser.add_argument("--seed-offset", type=int, default=0, help="Base seed offset (default 0 -> 0..49, 1000..1049, 2000..2049)")
    parser.add_argument("--mode", type=str, default="both", choices=["policy_only", "jepa_mpc", "both"])
    parser.add_argument("--exec-stride", type=int, default=-1, help="-1 uses TASK_SPECS[task].recommended_stride (4 standard, 2 precision)")
    parser.add_argument("--temporal-ensemble-decay", type=float, default=DexJoCoMPCConfig.temporal_ensemble_decay)
    parser.add_argument("--ode-steps", type=int, default=DexJoCoMPCConfig.ode_steps)
    parser.add_argument("--ode-method", type=str, default="", help="ODE integrator (default config; e.g. shifted_euler, midpoint, euler)")
    parser.add_argument("--anchor-mode", type=str, default="", help="Flow anchor noise mode (default config; e.g. shell_iid, shell_fixed, shell_ou, zeros)")
    parser.add_argument("--consensus-m", type=int, default=-1, help="On-shell medoid/trimmed-SE(3) consensus M (-1 uses config default 4; 1=disabled/v6.1 parity)")
    parser.add_argument("--consensus-trim-frac", type=float, default=DexJoCoMPCConfig.consensus_trim_frac, help="Trimmed-SE(3) consensus keep fraction around medoid")
    parser.add_argument("--visual-cfg-scale", type=float, default=DexJoCoMPCConfig.visual_cfg_scale, help="Visual-CFG guidance scale w_0 (1.0=off; sweep 1.25-1.45 on v6.2)")
    parser.add_argument("--proprio-attenuate-alpha", type=float, default=DexJoCoMPCConfig.proprio_attenuate_alpha, help="Optional zero-retrain proprio attenuation (0.0=off)")
    parser.add_argument("--stall-seconds", type=float, default=DexJoCoMPCConfig.stall_seconds, help="Wall-clock stall timer in seconds before rescue trigger")
    parser.add_argument("--ood-trigger-thresh", type=float, default=DexJoCoMPCConfig.ood_trigger_thresh, help="OOD energy trigger threshold (calibrated to Stage-2 Z_hat_pos p99)")
    parser.add_argument("--override-margin", type=float, default=DexJoCoMPCConfig.override_margin, help="Conservative score margin required for MPC override")
    parser.add_argument("--no-rescue-only-gate", action="store_true", help="Disable rescue-only gate (sets rescue_only_gate=False)")
    parser.add_argument("--mpc-horizons", type=str, default="-1", help="Comma-separated MPC horizons (e.g. '8,16,32'); -1 uses config default")
    parser.add_argument("--num-candidates", type=int, default=DexJoCoMPCConfig.num_candidates)
    parser.add_argument("--version-tag", type=str, default="", help="Optional version tag stored in report JSON (e.g. v6.0, v6.1, v6.2)")
    parser.add_argument("--max-steps", type=int, default=-1, help="-1 uses official TASK_SPECS[task].max_episode_steps")
    parser.add_argument("--save-videos", action="store_true", help="Save 960x360 3-panel MP4 demos & 6-keyframe contact strips")
    parser.add_argument("--max-videos", type=int, default=2, help="Max videos saved per mode (prioritizes PASS + FAIL)")
    parser.add_argument("--video-dir", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA graph replay in MPC controller")
    parser.add_argument(
        "--merge-reports",
        nargs="+",
        default=None,
        help="Merge multiple per-seed eval JSONs into one official 3-seed report (no MuJoCo/GPU needed)",
    )
    args = parser.parse_args()

    # Fast zero-GPU multi-seed shard merge mode
    if args.merge_reports:
        first_meta = json.loads(Path(args.merge_reports[0]).read_text(encoding="utf-8"))
        m_task = str(first_meta.get("task", args.task))
        m_regime = str(first_meta.get("regime", args.regime))
        out_p = Path(args.out_json) if args.out_json else (EVAL_DIR / m_regime / f"{m_task}_eval_report.json")
        merge_eval_reports([Path(p) for p in args.merge_reports], out_json=out_p, version_tag=args.version_tag)
        return

    spec = get_task_spec(args.task)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]
    if not seeds:
        raise ValueError("--seeds must specify at least one integer seed")

    exec_stride = spec.recommended_stride if args.exec_stride <= 0 else int(args.exec_stride)
    max_steps = spec.max_episode_steps if args.max_steps <= 0 else int(args.max_steps)
    mpc_horizons_override = _parse_mpc_horizons(args.mpc_horizons)
    default_mpc = DexJoCoMPCConfig()
    eff_horizons = mpc_horizons_override if mpc_horizons_override is not None else tuple(default_mpc.mpc_horizons)
    eff_ode_method = args.ode_method.strip() or str(getattr(default_mpc, "ode_method", "midpoint"))
    eff_anchor_mode = args.anchor_mode.strip() or str(getattr(default_mpc, "anchor_mode", "shell_iid"))
    eff_consensus_m = int(getattr(default_mpc, "consensus_m", 4)) if int(args.consensus_m) <= 0 else int(args.consensus_m)
    eff_rescue_only = False if args.no_rescue_only_gate else bool(getattr(default_mpc, "rescue_only_gate", True))

    ckpt_path = Path(args.ckpt) if args.ckpt else resolve_default_ckpt(args.task, args.regime)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt, mcfg = load_dexjoco_model(ckpt_path, args.task, device)
    version_tag = args.version_tag.strip() or _infer_ckpt_version_tag(ckpt, dict(ckpt.get("model_cfg") or {}))
    use_cg = not args.no_cuda_graph

    print(
        f"[eval] Task={args.task} ({spec.paper_name}, bimanual={spec.bimanual}) | regime={args.regime} | ver={version_tag} | "
        f"ckpt={ckpt_path.name} (stage={ckpt.get('stage', '?')}, step={ckpt.get('step', '?')}) | "
        f"seeds={seeds} x {args.episodes_per_seed} eps | stride={exec_stride} (rec={spec.recommended_stride}) | "
        f"TE={args.temporal_ensemble_decay} ODE={args.ode_steps}({eff_ode_method}) anchor={eff_anchor_mode} "
        f"M={eff_consensus_m} CFG={args.visual_cfg_scale:.2f} RescueOnly={eff_rescue_only} "
        f"H={eff_horizons} K={args.num_candidates} CG={use_cg} | device={device}",
        flush=True,
    )

    modes_to_run = ["policy_only", "jepa_mpc"] if args.mode == "both" else [args.mode]
    video_dir = Path(args.video_dir) if args.video_dir else (VIDEO_DIR / args.regime / args.task)
    out_json = Path(args.out_json) if args.out_json else (EVAL_DIR / args.regime / f"{args.task}_eval_report.json")

    env = _make_compliant_env(args.task, args.regime, img_size=mcfg.img_size)
    modes_out: Dict[str, Dict[str, Any]] = {}
    t_all = time.time()
    try:
        for mode_name in modes_to_run:
            is_pol = mode_name == "policy_only"
            mpc_cfg = _build_mpc_config(
                num_candidates=1 if is_pol else int(args.num_candidates),
                ode_steps=int(args.ode_steps),
                exec_stride=int(exec_stride),
                temporal_ensemble_decay=float(args.temporal_ensemble_decay),
                policy_only=is_pol,
                mpc_horizons=mpc_horizons_override,
                ode_method=eff_ode_method,
                anchor_mode=eff_anchor_mode,
                consensus_m=eff_consensus_m,
                consensus_trim_frac=float(args.consensus_trim_frac),
                visual_cfg_scale=float(args.visual_cfg_scale),
                proprio_attenuate_alpha=float(args.proprio_attenuate_alpha),
                stall_seconds=float(args.stall_seconds),
                ood_trigger_thresh=float(args.ood_trigger_thresh),
                override_margin=float(args.override_margin),
                rescue_only_gate=eff_rescue_only,
            )
            ctrl = _build_controller(
                model,
                ckpt,
                mcfg,
                mpc_cfg,
                device,
                use_cuda_graph=use_cg,
                ode_method=eff_ode_method,
                anchor_mode=eff_anchor_mode,
            )
            modes_out[mode_name] = run_mode_evaluation(
                env=env,
                ctrl=ctrl,
                mode_name=mode_name,
                task=args.task,
                regime=args.regime,
                seeds=seeds,
                episodes_per_seed=int(args.episodes_per_seed),
                seed_stride=int(args.seed_stride),
                seed_offset=int(args.seed_offset),
                img_size=int(mcfg.img_size),
                max_steps=int(max_steps),
                bimanual=bool(spec.bimanual),
                save_videos=bool(args.save_videos),
                max_videos=int(args.max_videos),
                video_dir=video_dir,
            )
    finally:
        env.close()

    paired = None
    if "policy_only" in modes_out and "jepa_mpc" in modes_out:
        paired = compute_paired_comparison(modes_out["policy_only"], modes_out["jepa_mpc"])

    print_eval_summary(args.task, args.regime, modes_out, paired)

    table = OFFICIAL_TABLE2_RAND_FULL if args.regime == "rand_full" else OFFICIAL_TABLE2_RAND_OBJ
    report = {
        "task": args.task,
        "paper_name": spec.paper_name,
        "bimanual": bool(spec.bimanual),
        "cameras": list(spec.cameras),
        "regime": args.regime,
        "version_tag": version_tag,
        "checkpoint": str(ckpt_path),
        "checkpoint_stage": ckpt.get("stage", None),
        "checkpoint_step": ckpt.get("step", None),
        "seeds": seeds,
        "episodes_per_seed": int(args.episodes_per_seed),
        "seed_formula": f"{args.seed_offset} + seed_idx * {args.seed_stride} + ep_i",
        "exec_stride": int(exec_stride),
        "recommended_stride": int(spec.recommended_stride),
        "temporal_ensemble_decay": float(args.temporal_ensemble_decay),
        "ode_steps": int(args.ode_steps),
        "ode_method": eff_ode_method,
        "anchor_mode": eff_anchor_mode,
        "consensus_m": int(eff_consensus_m),
        "consensus_trim_frac": float(args.consensus_trim_frac),
        "visual_cfg_scale": float(args.visual_cfg_scale),
        "proprio_attenuate_alpha": float(args.proprio_attenuate_alpha),
        "stall_seconds": float(args.stall_seconds),
        "ood_trigger_thresh": float(args.ood_trigger_thresh),
        "override_margin": float(args.override_margin),
        "rescue_only_gate": bool(eff_rescue_only),
        "mpc_horizons": list(eff_horizons),
        "num_candidates": int(args.num_candidates),
        "max_steps": int(max_steps),
        "official_table2_baselines": dict(table.get(args.task, {})),
        "modes": modes_out,
        "paired_comparison": paired,
        "wall_seconds": round(time.time() - t_all, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] Saved official report to {out_json}", flush=True)

    chart_png = out_json.parent / f"{args.task}_eval_chart.png"
    plot_task_eval(out_json, chart_png)


if __name__ == "__main__":
    main()
