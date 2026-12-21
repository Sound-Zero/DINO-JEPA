"""Paired Closed-Loop Benchmark & 3-Panel MP4 Exporter for AdroitPen-DINO-JEPA (24-DoF Pen Spinning).

Evaluates on the EXACT SAME unseen seeds (`base_seed + 17*i`, default `base_seed=50000`) across 4 paired suites:
1. `policy_only_clean`  (K=1,  visual_dr=0.0)
2. `jepa_mpc_clean`     (K=20, visual_dr=0.0)
3. `policy_only_dr`     (K=1,  visual_dr=1.0)
4. `jepa_mpc_dr`        (K=20, visual_dr=1.0)

Industry-Standard Pen Spinning Metrics (side-by-side):
- `DAPG-20 SR`:            aligned_steps >= 20 (`goal_dist < 0.075 & orien_sim > 0.95`)
- `Strict-25 SR`:          aligned_steps >= 25
- `Any-Step SR`:           aligned_steps >= 1
- `D4RL Normalized Score`: 100 * (return - 96.2628) / (3076.8331 - 96.2628)
- `Drop Rate`:             min_pen_z < 0.075
- `Mean Aligned Steps`, `Mean Final/Max Orien Cosine`, `Action Jerk`, `Mean Plan ms`, `MPC Override Rate`

Visual Deliverables (pure PIL + imageio, ZERO cv2):
- 3-panel MP4 demo videos (`3D Overview | Pen Top View + Pen Side View | Live 24-DoF JEPA HUD`)
- 6-keyframe diagnostic contact-strip PNGs for representative PASS/FAIL episodes under `outputs/videos/`
- `outputs/eval/stage1_eval_report.json` + `outputs/eval/stage1_benchmark.png`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, EVAL_DIR, VIDEO_DIR, EnvConfig, MPCConfig, ModelConfig
from env.adroit_pen_dualview_env import AdroitPenDualViewEnv
from eval.plot_curves import plot_eval_benchmark
from models.jepa_pen import AdroitPenDINOJEPA
from models.mpc_controller import PenJEPAMPC


def restore_goal_latent(model: AdroitPenDINOJEPA, ckpt: Dict[str, Any], device: torch.device) -> None:
    """Restore saved pure-visual goal_latent template if stored separately from state_dict."""
    if hasattr(model, "goal_latent_valid") and bool(model.goal_latent_valid.item()):
        return
    gl = ckpt.get("goal_latent")
    if gl is not None:
        gl_t = torch.as_tensor(gl, device=device, dtype=torch.float32)
        if float(gl_t.abs().sum().item()) > 0.0:
            model.set_goal_latent(gl_t)


def load_pen_model_from_ckpt(
    ckpt_path: Path, device: torch.device
) -> Tuple[AdroitPenDINOJEPA, Dict[str, Any]]:
    """Load `AdroitPenDINOJEPA` (preferring EMA weights) and restore goal_latent cleanly."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg_dict = ckpt.get("model_cfg", {})
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    mcfg = ModelConfig(**{k: v for k, v in mcfg_dict.items() if k in valid_fields})
    model = AdroitPenDINOJEPA(mcfg, pretrained_dino=False).to(device)
    state = ckpt.get("ema_state", ckpt.get("model_state"))
    model.load_state_dict(state, strict=True)
    restore_goal_latent(model, ckpt, device)
    model.eval()
    return model, ckpt


def compose_video_frame(
    overview: np.ndarray,
    top_rgb: np.ndarray,
    side_rgb: np.ndarray,
    info: Dict[str, Any],
    diag: Dict[str, float],
    label: str,
) -> np.ndarray:
    """Compose a crisp 960x360 3-panel MP4 frame with live 24-DoF Pen-JEPA HUD (pure PIL)."""
    H = 360
    ov_im = Image.fromarray(overview).resize((480, H), Image.Resampling.BILINEAR)
    top_im = Image.fromarray(top_rgb).resize((240, 180), Image.Resampling.BILINEAR)
    side_im = Image.fromarray(side_rgb).resize((240, 180), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (960, H), (20, 22, 27))
    canvas.paste(ov_im, (0, 0))
    canvas.paste(top_im, (480, 0))
    canvas.paste(side_im, (480, 180))

    draw = ImageDraw.Draw(canvas)
    draw.line([(480, 0), (480, H)], fill=(55, 62, 74), width=1)
    draw.line([(720, 0), (720, H)], fill=(55, 62, 74), width=1)
    draw.line([(480, 180), (720, 180)], fill=(55, 62, 74), width=1)

    draw.rectangle([4, 4, 290, 22], fill=(14, 17, 23))
    draw.text((10, 8), "MuJoCo 24-DoF Shadow Hand Pen (Overview)", fill=(235, 245, 255))
    draw.rectangle([484, 4, 622, 20], fill=(14, 17, 23))
    draw.text((488, 7), "Pen Top View (Overhead)", fill=(230, 245, 255))
    draw.rectangle([484, 184, 636, 200], fill=(14, 17, 23))
    draw.text((488, 187), "Pen Side View (Oblique)", fill=(230, 245, 255))

    orien_sim = float(info.get("orien_sim", 0.0))
    goal_dist_cm = float(info.get("goal_dist", 0.0)) * 100.0
    pen_z_cm = float(info.get("pen_z", 0.0)) * 100.0
    aligned_steps = int(info.get("aligned_steps", 0))
    in_hand = bool(info.get("in_hand", True))
    dropped = bool(info.get("dropped", False))
    goal_now = bool(info.get("goal_achieved", False))

    orien_col = (100, 245, 140) if orien_sim > 0.95 else ((255, 215, 110) if orien_sim > 0.80 else (235, 235, 235))
    fail_p = float(diag.get("cur_fail", 0.0))
    fail_col = (255, 115, 115) if fail_p > 0.30 else (165, 235, 175)
    best_idx = int(round(float(diag.get("best_idx", 0.0))))

    if aligned_steps >= 20:
        status_txt, status_col = "STATUS: DAPG-20 PASS!", (85, 255, 130)
    elif dropped:
        status_txt, status_col = "STATUS: PEN DROPPED", (255, 120, 110)
    elif goal_now:
        status_txt, status_col = "STATUS: ALIGNED HOLD", (130, 245, 205)
    else:
        status_txt, status_col = "STATUS: SPINNING", (200, 208, 224)

    x0 = 730
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        ("AdroitPen-DINO-JEPA (24D)", (105, 235, 205)),
        (label[:29], (190, 202, 218)),
        ("", (0, 0, 0)),
        (f"Step:         {int(info.get('step', 0)):3d} / 100", (240, 240, 240)),
        (f"Orien Cosine: {orien_sim:+6.3f}", orien_col),
        (f"Goal Dist:    {goal_dist_cm:5.1f} cm", (100, 245, 140) if goal_dist_cm < 7.5 else (230, 230, 230)),
        (f"Aligned Stps: {aligned_steps:3d} / 20", (85, 255, 130) if aligned_steps >= 20 else (235, 235, 235)),
        (f"Pen Z / Hand: {pen_z_cm:4.1f}cm / {'Y' if in_hand else 'N'}", (120, 245, 145) if in_hand else (255, 120, 110)),
        ("", (0, 0, 0)),
        ("--- JEPA Visual Critic ---", (130, 195, 255)),
        (f"Vis Value V:  {float(diag.get('cur_V_vis', diag.get('cur_val', 0.0))):.2f}", (235, 235, 235)),
        (f"P(In-Hand):   {float(diag.get('cur_in_hand', 0.0)):.2f}", (135, 240, 205)),
        (f"Pred Orien:   {float(diag.get('cur_orien_sim', 0.0)):+5.2f}", (220, 230, 245)),
        (f"P(Vis Fail):  {fail_p:.2f}", fail_col),
        (f"MPC Score:   {float(diag.get('best_score', 0.0)):+6.2f} (k={best_idx})", (235, 235, 235)),
        ("", (0, 0, 0)),
        (status_txt, status_col),
    ]
    y = 12
    for txt, col in lines:
        if txt:
            draw.text((x0, y), txt, fill=col)
        y += 19

    return np.asarray(canvas, dtype=np.uint8)


def save_contact_strip(
    snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, float]]],
    out_png: Path,
    title: str,
) -> None:
    """Save a crisp 6-keyframe diagnostic contact-strip PNG (pure PIL, zero cv2)."""
    if not snapshots:
        return
    if len(snapshots) > 6:
        pick = np.linspace(0, len(snapshots) - 1, 6, dtype=int).tolist()
        chosen = [snapshots[i] for i in pick]
    else:
        chosen = snapshots

    col_w = 216
    ov_h = 162
    cam_h = 162
    hdr_h = 26
    foot_h = 46
    total_w = col_w * len(chosen)
    total_h = hdr_h + ov_h + cam_h + cam_h + foot_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 20, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(120, 235, 205))

    for idx, (st, ov, top, side, inf, dg) in enumerate(chosen):
        x = idx * col_w
        canvas.paste(Image.fromarray(ov).resize((col_w, ov_h), Image.Resampling.BILINEAR), (x, hdr_h))
        canvas.paste(Image.fromarray(top).resize((col_w, cam_h), Image.Resampling.BILINEAR), (x, hdr_h + ov_h))
        canvas.paste(Image.fromarray(side).resize((col_w, cam_h), Image.Resampling.BILINEAR), (x, hdr_h + ov_h + cam_h))
        if idx > 0:
            draw.line([(x, hdr_h), (x, total_h)], fill=(60, 66, 78), width=1)

        y_f = hdr_h + ov_h + 2 * cam_h + 4
        osim = float(inf.get("orien_sim", 0.0))
        gdist = float(inf.get("goal_dist", 0.0)) * 100.0
        al = int(inf.get("aligned_steps", 0))
        ok_flag = "OK" if inf.get("goal_achieved", False) else ("DRP" if inf.get("dropped", False) else "..")
        draw.text((x + 5, y_f), f"t={st:3d} cos={osim:+.2f} d={gdist:4.1f}cm", fill=(235, 240, 245))
        draw.text(
            (x + 5, y_f + 18),
            f"al={al:2d} {ok_flag} V={float(dg.get('cur_V_vis', 0.0)):.2f} Pf={float(dg.get('cur_fail', 0.0)):.2f}",
            fill=(160, 225, 205),
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def compute_action_jerk(actions: List[np.ndarray]) -> Tuple[float, float, float]:
    """Compute mean ||a_t - 2*a_{t-1} + a_{t-2}||_2 for overall (24D), wrist (0:2), fingers (2:24)."""
    if len(actions) < 3:
        return 0.0, 0.0, 0.0
    A = np.stack(actions, axis=0).astype(np.float64)  # (T, 24)
    dd = A[2:] - 2.0 * A[1:-1] + A[:-2]
    overall = float(np.linalg.norm(dd, axis=-1).mean())
    wrist = float(np.linalg.norm(dd[:, :2], axis=-1).mean())
    finger = float(np.linalg.norm(dd[:, 2:], axis=-1).mean())
    return overall, wrist, finger


def run_eval_suite(
    env: AdroitPenDualViewEnv,
    ctrl: PenJEPAMPC,
    suite_name: str,
    seeds: List[int],
    visual_dr: float,
    save_videos: bool = False,
    max_videos: int = 2,
    video_dir: Path = VIDEO_DIR,
    video_fps: int = 20,
) -> Dict[str, Any]:
    """Run one evaluation suite over the exact list of unseen seeds."""
    results: List[Dict[str, Any]] = []
    saved_pass = 0
    saved_fail = 0
    if save_videos:
        video_dir.mkdir(parents=True, exist_ok=True)

    max_steps = int(env.cfg.max_episode_steps)
    stride = max(1, min(int(ctrl.cfg.exec_stride), int(ctrl.chunk_len)))
    snapshot_steps = {0, 15, 35, 55, 75, 95}

    for ei, ep_seed in enumerate(seeds):
        obs, info = env.reset(seed=ep_seed, visual_dr=visual_dr)
        ctrl.reset()

        # Record if we still want representative PASS or FAIL video slots
        need_pass = save_videos and (saved_pass < max(1, (max_videos + 1) // 2))
        need_fail = save_videos and (saved_fail < max(1, max_videos // 2))
        can_record = save_videos and ((saved_pass + saved_fail) < max_videos) and (need_pass or need_fail)

        frames: List[np.ndarray] = []
        snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, float]]] = []

        chunk: Optional[np.ndarray] = None
        chunk_idx = stride
        diag: Dict[str, float] = {}
        plan_times_ms: List[float] = []
        overrides: List[float] = []
        exec_actions: List[np.ndarray] = []

        t0 = time.time()
        for step_i in range(max_steps):
            obs_diag = ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["static_prop"])
            if chunk is None or chunk_idx >= stride:
                tp0 = time.perf_counter()
                chunk, diag = ctrl.plan(
                    obs["top_rgb"],
                    obs["wrist_rgb"],
                    obs["static_prop"],
                    already_observed=True,
                    step_idx=step_i,
                )
                plan_times_ms.append((time.perf_counter() - tp0) * 1000.0)
                overrides.append(float(diag.get("overridden", 0.0)))
                chunk_idx = 0
            else:
                diag.update(obs_diag)

            if can_record:
                ov = env.render_overview(width=480, height=360)
                frames.append(
                    compose_video_frame(ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}")
                )
                if step_i in snapshot_steps:
                    snapshots.append(
                        (step_i, ov.copy(), obs["top_rgb"].copy(), obs["wrist_rgb"].copy(), dict(info), dict(diag))
                    )

            action_24d = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
            chunk_idx += 1
            exec_actions.append(action_24d)

            obs, _, terminated, truncated, info = env.step(action_24d)
            if terminated or truncated:
                if can_record:
                    ov = env.render_overview(width=480, height=360)
                    snapshots.append(
                        (
                            int(info.get("step", step_i + 1)),
                            ov.copy(),
                            obs["top_rgb"].copy(),
                            obs["wrist_rgb"].copy(),
                            dict(info),
                            dict(diag),
                        )
                    )
                    hold_n = 8 if int(info.get("aligned_steps", 0)) >= 20 else 4
                    end_frame = compose_video_frame(
                        ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}"
                    )
                    for _ in range(hold_n):
                        frames.append(end_frame)
                break

        ep_m = env.get_episode_metrics()
        is_pass = bool(ep_m["dapg20_success"])

        if can_record and frames:
            want_this = (is_pass and need_pass) or ((not is_pass) and need_fail)
            remaining_eps = len(seeds) - ei
            remaining_slots = max_videos - (saved_pass + saved_fail)
            if want_this or remaining_eps <= remaining_slots:
                ok_tag = "PASS" if is_pass else "FAIL"
                vp = video_dir / f"{suite_name}_ep{ei}_s{ep_seed}_{ok_tag}.mp4"
                imageio.mimsave(str(vp), frames, fps=video_fps, macro_block_size=None)
                sp = video_dir / f"{suite_name}_ep{ei}_s{ep_seed}_{ok_tag}_strip.png"
                save_contact_strip(
                    snapshots,
                    sp,
                    title=(
                        f"{suite_name} | ep={ei} seed={ep_seed} | {ok_tag} | "
                        f"aligned={ep_m['aligned_steps']} d4rl={ep_m['d4rl_score']:.1f} "
                        f"finCos={ep_m['final_orien_sim']:+.2f}"
                    ),
                )
                if is_pass:
                    saved_pass += 1
                else:
                    saved_fail += 1

        jerk_all, jerk_w, jerk_f = compute_action_jerk(exec_actions)
        results.append(
            {
                "ep": ei,
                "seed": ep_seed,
                "dapg20_success": bool(ep_m["dapg20_success"]),
                "strict25_success": bool(ep_m["strict25_success"]),
                "any_success": bool(ep_m["any_success"]),
                "d4rl_score": float(ep_m["d4rl_score"]),
                "dropped": bool(ep_m["dropped"]),
                "aligned_steps": int(ep_m["aligned_steps"]),
                "final_orien_sim": float(ep_m["final_orien_sim"]),
                "max_orien_sim": float(ep_m["max_orien_sim"]),
                "min_pen_z": float(ep_m["min_pen_z"]),
                "episode_return": float(ep_m["episode_return"]),
                "action_jerk": float(jerk_all),
                "wrist_jerk": float(jerk_w),
                "finger_jerk": float(jerk_f),
                "mean_plan_ms": float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
                "mpc_override_rate": float(np.mean(overrides)) if overrides else 0.0,
                "steps": int(ep_m["num_steps"]),
                "wall_s": float(time.time() - t0),
            }
        )

    summary: Dict[str, Any] = {
        "suite": suite_name,
        "policy_only": bool(ctrl.cfg.policy_only),
        "num_candidates": int(1 if ctrl.cfg.policy_only else ctrl.cfg.num_candidates),
        "exec_stride": int(stride),
        "visual_dr": float(visual_dr),
        "episodes": len(results),
        "dapg20_sr": float(np.mean([r["dapg20_success"] for r in results])) if results else 0.0,
        "strict25_sr": float(np.mean([r["strict25_success"] for r in results])) if results else 0.0,
        "any_step_sr": float(np.mean([r["any_success"] for r in results])) if results else 0.0,
        "d4rl_normalized_score": float(np.mean([r["d4rl_score"] for r in results])) if results else 0.0,
        "drop_rate": float(np.mean([r["dropped"] for r in results])) if results else 0.0,
        "mean_aligned_steps": float(np.mean([r["aligned_steps"] for r in results])) if results else 0.0,
        "mean_final_orien_cos": float(np.mean([r["final_orien_sim"] for r in results])) if results else 0.0,
        "mean_max_orien_cos": float(np.mean([r["max_orien_sim"] for r in results])) if results else 0.0,
        "mean_return": float(np.mean([r["episode_return"] for r in results])) if results else 0.0,
        "mean_action_jerk": float(np.mean([r["action_jerk"] for r in results])) if results else 0.0,
        "mean_wrist_jerk": float(np.mean([r["wrist_jerk"] for r in results])) if results else 0.0,
        "mean_finger_jerk": float(np.mean([r["finger_jerk"] for r in results])) if results else 0.0,
        "mean_plan_ms": float(np.mean([r["mean_plan_ms"] for r in results])) if results else 0.0,
        "mpc_override_rate": float(np.mean([r["mpc_override_rate"] for r in results])) if results else 0.0,
        "per_episode": results,
    }

    print(
        f"[{suite_name:18s}] DAPG20={summary['dapg20_sr']*100:5.1f}% | "
        f"Strict25={summary['strict25_sr']*100:5.1f}% | Any={summary['any_step_sr']*100:5.1f}% | "
        f"D4RL={summary['d4rl_normalized_score']:6.1f} | Drop={summary['drop_rate']*100:4.1f}% | "
        f"Algn={summary['mean_aligned_steps']:4.1f} | "
        f"Cos(fin={summary['mean_final_orien_cos']:+.2f}, max={summary['mean_max_orien_cos']:+.2f}) | "
        f"Jerk={summary['mean_action_jerk']:.3f} | Plan={summary['mean_plan_ms']:4.1f}ms | "
        f"Ovr={summary['mpc_override_rate']*100:4.1f}%",
        flush=True,
    )
    return summary


def compute_mpc_gains(suites: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute paired MPC Net Gain (dDAPG20, dD4RL, dDrop, Rescued/Regressed) on Clean & DR."""
    by_name = {s["suite"]: s for s in suites}
    gains: Dict[str, Any] = {}
    for cond, pol_name, mpc_name in [
        ("clean", "policy_only_clean", "jepa_mpc_clean"),
        ("dr", "policy_only_dr", "jepa_mpc_dr"),
    ]:
        if pol_name in by_name and mpc_name in by_name:
            pol = by_name[pol_name]
            mpc = by_name[mpc_name]
            pol_map = {r["seed"]: bool(r["dapg20_success"]) for r in pol["per_episode"]}
            mpc_map = {r["seed"]: bool(r["dapg20_success"]) for r in mpc["per_episode"]}
            common = sorted(set(pol_map.keys()) & set(mpc_map.keys()))
            rescued = [s for s in common if (not pol_map[s]) and mpc_map[s]]
            regressed = [s for s in common if pol_map[s] and (not mpc_map[s])]
            both_pass = [s for s in common if pol_map[s] and mpc_map[s]]
            both_fail = [s for s in common if (not pol_map[s]) and (not mpc_map[s])]
            gains[cond] = {
                "policy_only_dapg20_sr": float(pol["dapg20_sr"]),
                "jepa_mpc_dapg20_sr": float(mpc["dapg20_sr"]),
                "delta_dapg20_sr": float(mpc["dapg20_sr"] - pol["dapg20_sr"]),
                "policy_only_d4rl": float(pol["d4rl_normalized_score"]),
                "jepa_mpc_d4rl": float(mpc["d4rl_normalized_score"]),
                "delta_d4rl": float(mpc["d4rl_normalized_score"] - pol["d4rl_normalized_score"]),
                "delta_drop_rate": float(mpc["drop_rate"] - pol["drop_rate"]),
                "delta_aligned_steps": float(mpc["mean_aligned_steps"] - pol["mean_aligned_steps"]),
                "paired_seeds": len(common),
                "mpc_rescued_count": len(rescued),
                "mpc_regressed_count": len(regressed),
                "both_pass_count": len(both_pass),
                "both_fail_count": len(both_fail),
                "rescued_seeds": rescued,
                "regressed_seeds": regressed,
            }
    return gains


def print_summary_table(suites: List[Dict[str, Any]], gains: Dict[str, Any]) -> None:
    print("\n" + "=" * 136)
    print("  ADROIT-PEN DINO-JEPA 24-DoF CLOSED-LOOP EVALUATION SUMMARY  (Paired Unseen Seeds)")
    print("=" * 136)
    print(
        f"{'Suite':19s} | {'DAPG20':>6s} {'Str25':>6s} {'AnySR':>6s} | {'D4RL':>6s} | "
        f"{'Drop%':>6s} | {'Algn':>5s} | {'FinCos':>6s} {'MaxCos':>6s} | {'Jerk':>6s} | {'PlanMs':>6s} | {'Ovr%':>5s}"
    )
    print("-" * 136)
    for s in suites:
        print(
            f"{s['suite']:19s} | {s['dapg20_sr']*100:5.1f}% {s['strict25_sr']*100:5.1f}% {s['any_step_sr']*100:5.1f}% | "
            f"{s['d4rl_normalized_score']:6.1f} | {s['drop_rate']*100:5.1f}% | "
            f"{s['mean_aligned_steps']:5.1f} | {s['mean_final_orien_cos']:+6.3f} {s['mean_max_orien_cos']:+6.3f} | "
            f"{s['mean_action_jerk']:6.3f} | {s['mean_plan_ms']:6.1f} | {s['mpc_override_rate']*100:4.1f}%"
        )
    if gains:
        print("-" * 136)
        for cond, g in gains.items():
            print(
                f"  [MPC Net Gain ({cond.upper():5s})] "
                f"dDAPG20 = {g['delta_dapg20_sr']*100:+5.1f}% "
                f"(Pol={g['policy_only_dapg20_sr']*100:.1f}% -> MPC={g['jepa_mpc_dapg20_sr']*100:.1f}%) | "
                f"dD4RL = {g['delta_d4rl']:+5.1f} | dDrop = {g['delta_drop_rate']*100:+5.1f}% | "
                f"Rescued={g['mpc_rescued_count']}, Regressed={g['mpc_regressed_count']}"
            )
    print("=" * 136 + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Closed-Loop Benchmark for AdroitPen-DINO-JEPA (24-DoF).")
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR / "stage1_best.pt"))
    parser.add_argument("--episodes", type=int, default=20, help="Unseen evaluation episodes per suite (e.g. 20 or 50)")
    parser.add_argument("--base-seed", type=int, default=50000, help="Base unseen seed (seeds = base_seed + 17*i)")
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites or 'all' (policy_only_clean,jepa_mpc_clean,policy_only_dr,jepa_mpc_dr)",
    )
    parser.add_argument("--num-candidates", type=int, default=20, help="MPC candidate count K")
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--exec-stride", "--stride", dest="exec_stride", type=int, default=4, help="Execution stride (e.g. 2, 4, 6, 8)")
    parser.add_argument("--temporal-ensemble-decay", type=float, default=0.0)
    parser.add_argument("--save-videos", action="store_true", help="Save MP4 + 6-keyframe contact strip PNG for representative PASS/FAIL episodes")
    parser.add_argument("--max-videos", type=int, default=2, help="Max PASS/FAIL video+strip pairs per suite when --save-videos is set")
    parser.add_argument("--video-dir", type=str, default=str(VIDEO_DIR))
    parser.add_argument("--out-json", type=str, default=str(EVAL_DIR / "stage1_eval_report.json"))
    parser.add_argument("--out-chart", type=str, default=str(EVAL_DIR / "stage1_benchmark.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        fallback = CHECKPOINT_DIR / "stage1_best.pt"
        if fallback.exists():
            print(f"[eval] {ckpt_path} not found, falling back to {fallback}", flush=True)
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, ckpt = load_pen_model_from_ckpt(ckpt_path, device)
    param_m = model.parameter_breakdown()["total"] / 1e6 if hasattr(model, "parameter_breakdown") else 0.0
    print(
        f"[eval] Loaded {ckpt_path} (step={ckpt.get('step', '?')}, params={param_m:.2f}M, "
        f"goal_latent_valid={bool(model.goal_latent_valid.item())}, stride={args.exec_stride}, "
        f"K={args.num_candidates}, device={device})",
        flush=True,
    )

    ctrl_policy = PenJEPAMPC(
        model,
        ckpt.get("action_stats"),
        ckpt.get("proprio_stats"),
        device=device,
        cfg=MPCConfig(
            num_candidates=1,
            policy_only=True,
            ode_steps=args.ode_steps,
            exec_stride=args.exec_stride,
        ),
        temporal_ensemble_decay=args.temporal_ensemble_decay,
    )
    ctrl_mpc = PenJEPAMPC(
        model,
        ckpt.get("action_stats"),
        ckpt.get("proprio_stats"),
        device=device,
        cfg=MPCConfig(
            num_candidates=args.num_candidates,
            policy_only=False,
            ode_steps=args.ode_steps,
            exec_stride=args.exec_stride,
        ),
        temporal_ensemble_decay=args.temporal_ensemble_decay,
    )

    all_suite_specs = {
        "policy_only_clean": (ctrl_policy, 0.0),
        "jepa_mpc_clean": (ctrl_mpc, 0.0),
        "policy_only_dr": (ctrl_policy, 1.0),
        "jepa_mpc_dr": (ctrl_mpc, 1.0),
    }
    if args.suites.strip().lower() == "all":
        chosen_names = list(all_suite_specs.keys())
    else:
        chosen_names = [s.strip() for s in args.suites.split(",") if s.strip() in all_suite_specs]
        if not chosen_names:
            raise ValueError(f"No valid suites requested: {args.suites}. Valid: {list(all_suite_specs.keys())}")

    # EXACT SAME unseen seeds across every suite (strictly unseen during dataset generation!)
    seeds = [args.base_seed + 17 * ei for ei in range(args.episodes)]
    env = AdroitPenDualViewEnv(EnvConfig())
    suites_out: List[Dict[str, Any]] = []
    video_dir = Path(args.video_dir)

    t_all = time.time()
    try:
        for s_name in chosen_names:
            ctrl, dr_val = all_suite_specs[s_name]
            suites_out.append(
                run_eval_suite(
                    env=env,
                    ctrl=ctrl,
                    suite_name=s_name,
                    seeds=seeds,
                    visual_dr=dr_val,
                    save_videos=args.save_videos,
                    max_videos=args.max_videos,
                    video_dir=video_dir,
                )
            )
    finally:
        env.close()

    gains = compute_mpc_gains(suites_out)
    print_summary_table(suites_out, gains)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step", None),
        "episodes_per_suite": args.episodes,
        "exec_stride": args.exec_stride,
        "num_candidates": args.num_candidates,
        "ode_steps": args.ode_steps,
        "temporal_ensemble_decay": args.temporal_ensemble_decay,
        "seeds": seeds,
        "mpc_gains": gains,
        "wall_seconds": round(time.time() - t_all, 2),
        "suites": suites_out,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] Saved evaluation report to {out_json}", flush=True)

    plot_eval_benchmark(out_json, Path(args.out_chart))


if __name__ == "__main__":
    main()
