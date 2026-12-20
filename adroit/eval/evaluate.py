"""Comprehensive COCO-Style Dexterous Evaluation & 3-Panel MP4 Exporter for Adroit-DINO-JEPA.

Evaluates on the EXACT SAME unseen seeds across 4 paired suites:
1. `policy_only_clean`  (K=1,  visual_dr=0.0)
2. `jepa_mpc_clean`     (K=20, visual_dr=0.0)
3. `policy_only_dr`     (K=1,  visual_dr=1.0)
4. `jepa_mpc_dr`        (K=20, visual_dr=1.0)

Metrics computed:
- End-to-End Closed-Loop SR (%)
- Stage-Level Funnel SR (%): Reach (<8cm) -> Grasp/Lift (h>6cm) -> Transport (<15cm) -> Relocate (<10cm hold)
- Mean Final Ball-to-Target Dist (cm) & Mean Min Ball-to-Target Dist (cm)
- Drop Rate (%) (overall & conditional given lift)
- Action Jerk (mean ||a_t - 2 a_{t-1} + a_{t-2}||_2) & Mean Replan Latency (ms)
- MPC Net Gain dSR = SR(JEPA-MPC) - SR(Policy-Only) on paired seeds (Clean & Visual DR)

Visual Deliverables (pure PIL + imageio, ZERO cv2):
- 3-panel MP4 demo videos (`3D Overview | Global View | Close-up Side View + Live 30-DoF JEPA HUD`)
- Diagnostic 6-keyframe contact-sheet storyboard PNGs
- `eval_report.json` + `benchmark_comparison.png` bar chart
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, EVAL_DIR, VIDEO_DIR, EnvConfig, MPCConfig, ModelConfig
from env.adroit_dualview_env import AdroitDualViewEnv
from eval.plot_curves import plot_eval_benchmark
from models.jepa_adroit import AdroitDINOJEPA
from models.mpc_controller import AdroitJEPAMPCController


def restore_goal_latent(model: AdroitDINOJEPA, ckpt: Dict[str, Any], device: torch.device) -> None:
    """Restore saved goal_latent template if checkpoint stored it separately from state_dict."""
    if hasattr(model, "goal_latent_valid") and bool(model.goal_latent_valid.item()):
        return
    if "goal_latent" in ckpt and ckpt["goal_latent"] is not None:
        gl = torch.as_tensor(ckpt["goal_latent"], device=device, dtype=model.goal_latent.dtype)
        if tuple(gl.shape) == tuple(model.goal_latent.shape) and float(gl.abs().sum().item()) > 0.0:
            model.goal_latent.copy_(gl)
            model.goal_latent_valid.fill_(True)


def compose_video_frame(
    overview: np.ndarray,
    top_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    info: Dict[str, Any],
    diag: Dict[str, float],
    label: str,
) -> np.ndarray:
    """Compose a crisp 960x360 3-panel MP4 frame with live 30-DoF JEPA HUD using pure PIL."""
    H = 360
    ov_im = Image.fromarray(overview).resize((480, H), Image.Resampling.BILINEAR)
    top_im = Image.fromarray(top_rgb).resize((240, 180), Image.Resampling.BILINEAR)
    wr_im = Image.fromarray(wrist_rgb).resize((240, 180), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (960, H), (20, 22, 27))
    canvas.paste(ov_im, (0, 0))
    canvas.paste(top_im, (480, 0))
    canvas.paste(wr_im, (480, 180))

    draw = ImageDraw.Draw(canvas)
    # Subtle dividers
    draw.line([(480, 0), (480, H)], fill=(55, 62, 74), width=1)
    draw.line([(720, 0), (720, H)], fill=(55, 62, 74), width=1)
    draw.line([(480, 180), (720, 180)], fill=(55, 62, 74), width=1)

    # Panel headers
    draw.rectangle([4, 4, 280, 22], fill=(14, 17, 23))
    draw.text((10, 8), "MuJoCo 30-DoF Shadow Hand (Overview)", fill=(235, 245, 255))
    draw.rectangle([484, 4, 626, 20], fill=(14, 17, 23))
    draw.text((488, 7), "Global View (Fixed)", fill=(230, 245, 255))
    draw.rectangle([484, 184, 636, 200], fill=(14, 17, 23))
    draw.text((488, 187), "Close-up Side View", fill=(230, 245, 255))

    b2t_cm = float(info.get("ball_to_target", 0.0)) * 100.0
    p2b_cm = float(info.get("palm_to_ball", 0.0)) * 100.0
    ball_h_cm = float(info.get("ball_height", 0.0)) * 100.0
    grasped = bool(info.get("grasped", False))
    lifted = bool(info.get("lifted", False))
    dropped = bool(info.get("dropped", False))
    success = bool(info.get("success", False))

    b2t_col = (100, 245, 140) if b2t_cm < 10.0 else ((255, 215, 110) if b2t_cm < 15.0 else (235, 235, 235))
    fail_p = float(diag.get("cur_fail", 0.0))
    fail_col = (255, 115, 115) if fail_p > 0.30 else (165, 235, 175)
    best_idx = int(round(float(diag.get("best_idx", 0.0))))

    if success:
        status_txt, status_col = "STATUS: SUCCESS!", (85, 255, 130)
    elif dropped:
        status_txt, status_col = "STATUS: DROPPED", (255, 140, 110)
    else:
        status_txt, status_col = "STATUS: RUNNING", (200, 208, 224)

    x0 = 730
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        ("Adroit-DINO-JEPA (30-DoF)", (105, 235, 205)),
        (label[:30], (190, 202, 218)),
        ("", (0, 0, 0)),
        (f"Step:         {int(info.get('step', 0)):3d}", (240, 240, 240)),
        (f"Ball->Target: {b2t_cm:5.1f} cm", b2t_col),
        (f"Palm->Ball:   {p2b_cm:5.1f} cm", (230, 230, 230)),
        (f"Ball Height:  {ball_h_cm:5.1f} cm", (130, 235, 200) if lifted else (225, 225, 225)),
        (f"Grasp / Lift: {'Y' if grasped else 'N'} / {'Y' if lifted else 'N'}", (120, 245, 145) if grasped else (180, 180, 190)),
        (f"Dropped:      {'YES' if dropped else 'no'}", (255, 125, 125) if dropped else (175, 215, 185)),
        ("", (0, 0, 0)),
        ("--- JEPA World Model ---", (130, 195, 255)),
        (f"Critic Value: {float(diag.get('cur_val', 0.0)):.2f}", (235, 235, 235)),
        (f"P(Grasped):   {float(diag.get('cur_grasped', 0.0)):.2f}", (135, 240, 205)),
        (f"P(Fail Risk): {fail_p:.2f}", fail_col),
        (f"MPC Score:   {float(diag.get('best_score', 0.0)):+6.2f} (k={best_idx})", (235, 235, 235)),
        ("", (0, 0, 0)),
        (status_txt, status_col),
    ]
    y = 14
    for txt, col in lines:
        if txt:
            draw.text((x0, y), txt, fill=col)
        y += 19

    return np.asarray(canvas, dtype=np.uint8)


def save_contact_sheet(
    snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, float]]],
    out_png: Path,
    title: str,
) -> None:
    """Save a crisp 6-column diagnostic contact-sheet storyboard PNG (pure PIL, zero cv2)."""
    if not snapshots:
        return
    # Pick up to 6 evenly spaced keyframes including first and last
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

    for idx, (st, ov, top, wr, inf, dg) in enumerate(chosen):
        x = idx * col_w
        canvas.paste(Image.fromarray(ov).resize((col_w, ov_h), Image.Resampling.BILINEAR), (x, hdr_h))
        canvas.paste(Image.fromarray(top).resize((col_w, cam_h), Image.Resampling.BILINEAR), (x, hdr_h + ov_h))
        canvas.paste(Image.fromarray(wr).resize((col_w, cam_h), Image.Resampling.BILINEAR), (x, hdr_h + ov_h + cam_h))
        if idx > 0:
            draw.line([(x, hdr_h), (x, total_h)], fill=(60, 66, 78), width=1)

        y_f = hdr_h + ov_h + 2 * cam_h + 4
        b2t = float(inf.get("ball_to_target", 0.0)) * 100.0
        bh = float(inf.get("ball_height", 0.0)) * 100.0
        g_flag = 1 if inf.get("grasped", False) else 0
        ok_flag = "OK" if inf.get("success", False) else ("DRP" if inf.get("dropped", False) else "..")
        draw.text((x + 5, y_f), f"t={st:3d} b2t={b2t:4.1f}cm h={bh:4.1f}cm", fill=(235, 240, 245))
        draw.text(
            (x + 5, y_f + 18),
            f"g={g_flag} {ok_flag} V={float(dg.get('cur_val', 0.0)):.2f} Pf={float(dg.get('cur_fail', 0.0)):.2f}",
            fill=(160, 225, 205),
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def compute_action_jerk(actions: List[np.ndarray]) -> Tuple[float, float, float]:
    """Compute mean ||a_t - 2*a_{t-1} + a_{t-2}||_2 for overall (30D), wrist (0:6), fingers (6:30)."""
    if len(actions) < 3:
        return 0.0, 0.0, 0.0
    A = np.stack(actions, axis=0).astype(np.float64)  # (T, 30)
    dd = A[2:] - 2.0 * A[1:-1] + A[:-2]
    overall = float(np.linalg.norm(dd, axis=-1).mean())
    wrist = float(np.linalg.norm(dd[:, :6], axis=-1).mean())
    finger = float(np.linalg.norm(dd[:, 6:30], axis=-1).mean())
    return overall, wrist, finger


def run_eval_suite(
    env: AdroitDualViewEnv,
    ctrl: AdroitJEPAMPCController,
    suite_name: str,
    seeds: List[int],
    visual_dr: float,
    record_videos: int = 0,
    video_dir: Path = VIDEO_DIR,
    storyboard_dir: Path = EVAL_DIR / "storyboards",
    video_fps: int = 20,
) -> Dict[str, Any]:
    """Run one evaluation suite over the exact list of unseen seeds."""
    results: List[Dict[str, Any]] = []
    recorded_count = 0
    video_dir.mkdir(parents=True, exist_ok=True)
    storyboard_dir.mkdir(parents=True, exist_ok=True)

    max_steps = int(env.cfg.max_episode_steps)
    stride = int(ctrl.cfg.exec_stride)

    for ei, ep_seed in enumerate(seeds):
        obs, info = env.reset(seed=ep_seed, visual_dr=visual_dr)
        ctrl.reset()

        need_video = recorded_count < record_videos
        frames: List[np.ndarray] = []
        snapshots: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, float]]] = []
        snapshot_steps = {0, 25, 55, 90, 130, 170}

        chunk: Optional[np.ndarray] = None
        chunk_idx = stride
        diag: Dict[str, float] = {}
        plan_times_ms: List[float] = []
        overrides: List[float] = []
        exec_actions: List[np.ndarray] = []

        t0 = time.time()
        ep_return = 0.0
        min_p2b = float(info.get("palm_to_ball", 9.9))
        min_b2t = float(info.get("ball_to_target", 9.9))
        max_ball_h = float(info.get("ball_height", 0.0))
        max_pen_mm = float(info.get("table_penetration_mm", 0.0))
        ever_reached = bool(info.get("reached", False)) or (min_p2b < 0.08)
        ever_grasped = bool(info.get("grasped", False))
        ever_lifted = bool(info.get("lifted", False)) or (max_ball_h > 0.06)
        ever_transported = bool(info.get("success", False))
        ever_dropped = bool(info.get("dropped", False))

        for step_i in range(max_steps):
            obs_diag = ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
            if chunk is None or chunk_idx >= stride:
                tp0 = time.perf_counter()
                chunk, diag = ctrl.plan(
                    obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
                )
                plan_times_ms.append((time.perf_counter() - tp0) * 1000.0)
                overrides.append(float(diag.get("overridden", 0.0)))
                chunk_idx = 0
            else:
                diag.update(obs_diag)

            if need_video:
                ov = env.render_overview(width=480, height=360)
                frames.append(
                    compose_video_frame(ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}")
                )
                if step_i in snapshot_steps:
                    snapshots.append(
                        (step_i, ov.copy(), obs["top_rgb"].copy(), obs["wrist_rgb"].copy(), dict(info), dict(diag))
                    )

            action_30d = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
            chunk_idx += 1
            exec_actions.append(action_30d)

            obs, reward, terminated, truncated, info = env.step(action_30d)
            ep_return += float(reward)

            p2b = float(info.get("palm_to_ball", 9.9))
            b2t = float(info.get("ball_to_target", 9.9))
            bh = float(info.get("ball_height", 0.0))
            min_p2b = min(min_p2b, p2b)
            min_b2t = min(min_b2t, float(info.get("min_ball_to_target", b2t)), b2t)
            max_ball_h = max(max_ball_h, bh)
            max_pen_mm = max(max_pen_mm, float(info.get("table_penetration_mm", 0.0)))

            ever_reached = ever_reached or bool(info.get("reached", False)) or (p2b < 0.08)
            ever_grasped = ever_grasped or bool(info.get("grasped", False))
            ever_lifted = ever_lifted or bool(info.get("lifted", False)) or (bh > 0.06)
            if (ever_lifted or ever_grasped) and (b2t < 0.15):
                ever_transported = True
            if bool(info.get("success", False)):
                ever_transported = True
            if bool(info.get("dropped", False)) or (
                ever_lifted and (bh < 0.04) and (not bool(info.get("grasped", False))) and (not bool(info.get("success", False)))
            ):
                ever_dropped = True

            if terminated or truncated:
                if need_video:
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
                    hold_n = 8 if bool(info.get("success", False)) else 4
                    end_frame = compose_video_frame(
                        ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}"
                    )
                    for _ in range(hold_n):
                        frames.append(end_frame)
                break

        # If max_steps finished without explicit terminated/truncated, add final snapshot
        if need_video and frames and (not snapshots or snapshots[-1][0] != int(info.get("step", max_steps))):
            ov = env.render_overview(width=480, height=360)
            snapshots.append(
                (int(info.get("step", max_steps)), ov.copy(), obs["top_rgb"].copy(), obs["wrist_rgb"].copy(), dict(info), dict(diag))
            )

        success = bool(info.get("success", False))
        if need_video and frames:
            ok_tag = "PASS" if success else "FAIL"
            # Prefer saving PASS demos early; save remaining slots near the end so we inspect real rollouts honestly
            remaining_eps = len(seeds) - ei
            remaining_slots = record_videos - recorded_count
            if success or remaining_eps <= remaining_slots:
                vp = video_dir / f"{suite_name}_ep{ei}_s{ep_seed}_{ok_tag}.mp4"
                imageio.mimsave(str(vp), frames, fps=video_fps, macro_block_size=None)
                sp = storyboard_dir / f"{suite_name}_ep{ei}_s{ep_seed}_{ok_tag}.png"
                save_contact_sheet(
                    snapshots,
                    sp,
                    title=f"{suite_name} | ep={ei} seed={ep_seed} | {ok_tag} | final_b2t={float(info.get('ball_to_target', 0.0))*100:.1f}cm",
                )
                recorded_count += 1

        jerk_all, jerk_w, jerk_f = compute_action_jerk(exec_actions)
        final_b2t = float(info.get("ball_to_target", min_b2t))

        results.append(
            {
                "ep": ei,
                "seed": ep_seed,
                "success": success,
                "reached": bool(ever_reached),
                "grasped": bool(ever_grasped),
                "lifted": bool(ever_lifted),
                "transported": bool(ever_transported),
                "dropped": bool(ever_dropped),
                "final_dist_cm": float(final_b2t * 100.0),
                "min_dist_cm": float(min_b2t * 100.0),
                "min_palm_to_ball_cm": float(min_p2b * 100.0),
                "max_ball_height_cm": float(max_ball_h * 100.0),
                "max_table_pen_mm": float(max_pen_mm),
                "action_jerk": float(jerk_all),
                "wrist_jerk": float(jerk_w),
                "finger_jerk": float(jerk_f),
                "mean_plan_ms": float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
                "mpc_override_rate": float(np.mean(overrides)) if overrides else 0.0,
                "steps": int(info.get("step", len(exec_actions))),
                "episode_return": float(ep_return),
                "wall_s": float(time.time() - t0),
            }
        )

    lifted_eps = [r for r in results if r["lifted"]]
    summary: Dict[str, Any] = {
        "suite": suite_name,
        "policy_only": bool(ctrl.cfg.policy_only),
        "num_candidates": int(1 if ctrl.cfg.policy_only else ctrl.cfg.num_candidates),
        "exec_stride": int(stride),
        "visual_dr": float(visual_dr),
        "episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])) if results else 0.0,
        "reach_rate": float(np.mean([r["reached"] for r in results])) if results else 0.0,
        "grasp_rate": float(np.mean([r["grasped"] for r in results])) if results else 0.0,
        "lift_rate": float(np.mean([r["lifted"] for r in results])) if results else 0.0,
        "transport_rate": float(np.mean([r["transported"] for r in results])) if results else 0.0,
        "drop_rate": float(np.mean([r["dropped"] for r in results])) if results else 0.0,
        "drop_rate_given_lift": (
            float(np.mean([r["dropped"] for r in lifted_eps])) if lifted_eps else 0.0
        ),
        "mean_final_dist_cm": float(np.mean([r["final_dist_cm"] for r in results])) if results else 0.0,
        "mean_min_dist_cm": float(np.mean([r["min_dist_cm"] for r in results])) if results else 0.0,
        "mean_action_jerk": float(np.mean([r["action_jerk"] for r in results])) if results else 0.0,
        "mean_wrist_jerk": float(np.mean([r["wrist_jerk"] for r in results])) if results else 0.0,
        "mean_finger_jerk": float(np.mean([r["finger_jerk"] for r in results])) if results else 0.0,
        "mean_plan_ms": float(np.mean([r["mean_plan_ms"] for r in results])) if results else 0.0,
        "mean_table_pen_mm": float(np.mean([r["max_table_pen_mm"] for r in results])) if results else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in results])) if results else 0.0,
        "mean_return": float(np.mean([r["episode_return"] for r in results])) if results else 0.0,
        "mpc_override_rate": float(np.mean([r["mpc_override_rate"] for r in results])) if results else 0.0,
        "per_episode": results,
    }

    print(
        f"[{suite_name:18s}] SR={summary['success_rate']*100:5.1f}% | "
        f"Reach={summary['reach_rate']*100:5.1f}% -> Lift={summary['lift_rate']*100:5.1f}% -> "
        f"Trans={summary['transport_rate']*100:5.1f}% | "
        f"Dist(fin={summary['mean_final_dist_cm']:4.1f}cm, min={summary['mean_min_dist_cm']:4.1f}cm) | "
        f"Drop={summary['drop_rate']*100:4.1f}% | Jerk={summary['mean_action_jerk']:.3f} | "
        f"Plan={summary['mean_plan_ms']:5.1f}ms | Ovr={summary['mpc_override_rate']*100:4.1f}%",
        flush=True,
    )
    return summary


def compute_mpc_gains(suites: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute paired MPC Net Gain dSR = SR(JEPA-MPC) - SR(Policy-Only) on Clean & DR."""
    by_name = {s["suite"]: s for s in suites}
    gains: Dict[str, Any] = {}
    for cond, pol_name, mpc_name in [
        ("clean", "policy_only_clean", "jepa_mpc_clean"),
        ("dr", "policy_only_dr", "jepa_mpc_dr"),
    ]:
        if pol_name in by_name and mpc_name in by_name:
            pol = by_name[pol_name]
            mpc = by_name[mpc_name]
            pol_map = {r["seed"]: bool(r["success"]) for r in pol["per_episode"]}
            mpc_map = {r["seed"]: bool(r["success"]) for r in mpc["per_episode"]}
            common = sorted(set(pol_map.keys()) & set(mpc_map.keys()))
            rescued = [s for s in common if (not pol_map[s]) and mpc_map[s]]
            regressed = [s for s in common if pol_map[s] and (not mpc_map[s])]
            both_pass = [s for s in common if pol_map[s] and mpc_map[s]]
            both_fail = [s for s in common if (not pol_map[s]) and (not mpc_map[s])]
            gains[cond] = {
                "policy_only_sr": float(pol["success_rate"]),
                "jepa_mpc_sr": float(mpc["success_rate"]),
                "delta_sr": float(mpc["success_rate"] - pol["success_rate"]),
                "delta_final_dist_cm": float(mpc["mean_final_dist_cm"] - pol["mean_final_dist_cm"]),
                "delta_drop_rate": float(mpc["drop_rate"] - pol["drop_rate"]),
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
    print("\n" + "=" * 120)
    print("  ADROIT-DINO-JEPA 30-DoF CLOSED-LOOP EVALUATION SUMMARY  (Paired Unseen Seeds)")
    print("=" * 120)
    print(
        f"{'Suite':19s} | {'SR%':>6s} | {'Reach%':>6s} {'Lift%':>6s} {'Tran%':>6s} | "
        f"{'FinCM':>6s} {'MinCM':>6s} | {'Drop%':>6s} | {'Jerk':>6s} | {'PlanMs':>7s} | {'Ovr%':>5s}"
    )
    print("-" * 120)
    for s in suites:
        print(
            f"{s['suite']:19s} | {s['success_rate']*100:5.1f}% | "
            f"{s['reach_rate']*100:5.1f}% {s['lift_rate']*100:5.1f}% {s['transport_rate']*100:5.1f}% | "
            f"{s['mean_final_dist_cm']:6.1f} {s['mean_min_dist_cm']:6.1f} | "
            f"{s['drop_rate']*100:5.1f}% | {s['mean_action_jerk']:6.3f} | "
            f"{s['mean_plan_ms']:7.1f} | {s['mpc_override_rate']*100:4.1f}%"
        )
    if gains:
        print("-" * 120)
        for cond, g in gains.items():
            print(
                f"  [MPC Net Gain ({cond.upper():5s})] "
                f"dSR = {g['delta_sr']*100:+5.1f}% "
                f"(Policy={g['policy_only_sr']*100:.1f}% -> JEPA-MPC={g['jepa_mpc_sr']*100:.1f}%) | "
                f"dDist={g['delta_final_dist_cm']:+5.1f}cm | dDrop={g['delta_drop_rate']*100:+5.1f}% | "
                f"Rescued={g['mpc_rescued_count']}, Regressed={g['mpc_regressed_count']}"
            )
    print("=" * 120 + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO-style Dexterous Evaluation & 3-Panel MP4 Exporter.")
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR / "stage1_best.pt"))
    parser.add_argument("--episodes", type=int, default=20, help="Unseen episodes per suite")
    parser.add_argument("--base-seed", type=int, default=50000, help="Shared base seed across all suites")
    parser.add_argument(
        "--suites",
        type=str,
        default="all",
        help="Comma-separated suites or 'all' (policy_only_clean,jepa_mpc_clean,policy_only_dr,jepa_mpc_dr)",
    )
    parser.add_argument("--num-candidates", type=int, default=20, help="MPC candidate count K")
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--stride", type=int, default=8, help="Action-chunk execution stride")
    parser.add_argument("--record", type=int, default=2, help="Max MP4 demos & storyboards per MPC suite")
    parser.add_argument("--record-policy", type=int, default=1, help="Max MP4 demos per Policy-Only suite")
    parser.add_argument("--video-dir", type=str, default=str(VIDEO_DIR))
    parser.add_argument("--out-json", type=str, default=str(EVAL_DIR / "eval_report.json"))
    parser.add_argument("--out-chart", type=str, default=str(EVAL_DIR / "benchmark_comparison.png"))
    parser.add_argument("--stage2-report", type=str, default="", help="Optional Stage-2 eval JSON to overlay on chart")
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

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg_dict = ckpt.get("model_cfg", {})
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    mcfg = ModelConfig(**{k: v for k, v in mcfg_dict.items() if k in valid_fields})
    model = AdroitDINOJEPA(mcfg).to(device)
    model.load_state_dict(ckpt.get("ema_state", ckpt.get("model_state")))
    restore_goal_latent(model, ckpt, device)
    model.eval()

    param_m = model.parameter_breakdown()["total"] / 1e6 if hasattr(model, "parameter_breakdown") else 0.0
    print(
        f"[eval] Loaded {ckpt_path} (step={ckpt.get('step', '?')}, params={param_m:.2f}M, "
        f"goal_latent_valid={bool(model.goal_latent_valid.item())}, device={device})",
        flush=True,
    )

    ctrl_policy = AdroitJEPAMPCController(
        model,
        ckpt["action_stats"],
        ckpt["proprio_stats"],
        device,
        cfg=MPCConfig(
            num_candidates=1,
            policy_only=True,
            ode_steps=args.ode_steps,
            exec_stride=args.stride,
        ),
    )
    ctrl_mpc = AdroitJEPAMPCController(
        model,
        ckpt["action_stats"],
        ckpt["proprio_stats"],
        device,
        cfg=MPCConfig(
            num_candidates=args.num_candidates,
            policy_only=False,
            ode_steps=args.ode_steps,
            exec_stride=args.stride,
        ),
    )

    all_suite_specs = {
        "policy_only_clean": (ctrl_policy, 0.0, args.record_policy),
        "jepa_mpc_clean": (ctrl_mpc, 0.0, args.record),
        "policy_only_dr": (ctrl_policy, 1.0, args.record_policy),
        "jepa_mpc_dr": (ctrl_mpc, 1.0, args.record),
    }
    if args.suites.strip().lower() == "all":
        chosen_names = list(all_suite_specs.keys())
    else:
        chosen_names = [s.strip() for s in args.suites.split(",") if s.strip() in all_suite_specs]
        if not chosen_names:
            raise ValueError(f"No valid suites requested: {args.suites}. Valid: {list(all_suite_specs.keys())}")

    # EXACT SAME unseen seeds across every suite for strict paired comparison!
    seeds = [args.base_seed + ei * 17 for ei in range(args.episodes)]
    env = AdroitDualViewEnv(EnvConfig())
    suites_out: List[Dict[str, Any]] = []
    video_dir = Path(args.video_dir)
    storyboard_dir = Path(args.out_json).parent / "storyboards"

    t_all = time.time()
    try:
        for s_name in chosen_names:
            ctrl, dr_val, rec_n = all_suite_specs[s_name]
            suites_out.append(
                run_eval_suite(
                    env=env,
                    ctrl=ctrl,
                    suite_name=s_name,
                    seeds=seeds,
                    visual_dr=dr_val,
                    record_videos=rec_n,
                    video_dir=video_dir,
                    storyboard_dir=storyboard_dir,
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
        "seeds": seeds,
        "mpc_gains": gains,
        "wall_seconds": round(time.time() - t_all, 2),
        "suites": suites_out,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval] Saved full evaluation report to {out_json}", flush=True)

    plot_eval_benchmark(
        out_json,
        Path(args.out_chart),
        stage2_report_json=Path(args.stage2_report) if args.stage2_report else None,
    )


if __name__ == "__main__":
    main()
