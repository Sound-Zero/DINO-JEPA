"""Comprehensive Isaac Sim 4.5 RTX Robustness Evaluation & Multi-View MP4 Demo Exporter.

Evaluates the trained PiPER-LeWAM JEPA model across 4 progressively harder real-physics RTX suites:
1. Nominal RTX Tabletop (DR = 0.0, JEPA-MPC K=24)
2. Full Domain Randomization (DR = 1.0, JEPA-MPC K=24)
3. Extreme OOD Stress Test (DR = 1.5, JEPA-MPC K=24)
4. Ablation: Zero-Search Flow Policy (DR = 1.0, K=1) vs JEPA World-Model MPC

Exports crisp 3-panel MP4 demo videos (`3D RTX Overview | Overhead RTX | Wrist RTX + Live JEPA HUD`)
using pure PIL + imageio (zero `cv2` imports inside the Isaac Sim Kit process!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import imageio
import numpy as np
from PIL import Image, ImageDraw

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, DRConfig, EVAL_DIR, SimConfig, VIDEO_DIR


def compose_video_frame(
    overview: np.ndarray,
    top_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    info: Dict[str, Any],
    diag: Dict[str, float],
    label: str,
) -> np.ndarray:
    """Compose a 960x360 crisp 3-panel RTX demo frame with live JEPA latent HUD using pure PIL."""
    H = 360
    ov_im = Image.fromarray(overview).resize((480, H), Image.Resampling.BILINEAR)
    top_im = Image.fromarray(top_rgb).resize((240, 180), Image.Resampling.BILINEAR)
    wr_im = Image.fromarray(wrist_rgb).resize((240, 180), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (960, H), (22, 24, 28))
    canvas.paste(ov_im, (0, 0))
    canvas.paste(top_im, (480, 0))
    canvas.paste(wr_im, (480, 180))

    draw = ImageDraw.Draw(canvas)
    # Camera header banners
    draw.rectangle([4, 4, 295, 22], fill=(15, 18, 24))
    draw.text((10, 8), "Isaac Sim 4.5 RTX PBR (240Hz PhysX)", fill=(235, 245, 255))
    draw.rectangle([484, 4, 600, 20], fill=(15, 18, 24))
    draw.text((488, 7), "Overhead RTX", fill=(230, 245, 255))
    draw.rectangle([484, 184, 580, 200], fill=(15, 18, 24))
    draw.text((488, 187), "Wrist RTX", fill=(230, 245, 255))

    # Right HUD telemetry
    x0 = 732
    lines = [
        ("PiPER-DINO-JEPA v5 (45M)", (110, 235, 205)),
        (label[:28], (195, 205, 215)),
        ("", (0, 0, 0)),
        (f"Step:         {info['step']:3d}", (240, 240, 240)),
        (f"Init Mode:    {'FLIP (-Z)' if info['start_face']=='-Z' else 'DIRECT (+Z)'}", (255, 210, 110)),
        (f"Coated+Z cos: {info['coated_cos']:+.3f}", (120, 245, 145) if info["coated_up"] else (255, 140, 120)),
        (f"Tilt angle:   {info['tilt_deg']:5.1f} deg", (230, 230, 230)),
        (f"Place dist:   {info['dist_place']*100:4.1f} cm", (230, 230, 230)),
        (f"Grasped:      {'YES' if info['grasped'] else 'no'}", (120, 240, 140) if info["grasped"] else (165, 165, 175)),
        ("", (0, 0, 0)),
        ("--- JEPA World Model ---", (130, 195, 255)),
        (f"Critic Value: {diag.get('cur_val', 0.0):.2f}", (235, 235, 235)),
        (f"P(Coated UP): {diag.get('cur_coated_up', 0.0):.2f}", (135, 240, 205)),
        (f"P(Fail Risk): {diag.get('cur_fail', 0.0):.2f}", (255, 125, 125) if diag.get("cur_fail", 0.0) > 0.35 else (175, 235, 175)),
        (f"MPC Score:    {diag.get('best_score', 0.0):+.2f}", (235, 235, 235)),
        ("", (0, 0, 0)),
        ("STATUS: SUCCESS!" if info["success"] else "STATUS: RUNNING", (85, 255, 125) if info["success"] else (200, 205, 220)),
    ]
    y = 16
    for txt, col in lines:
        if txt:
            draw.text((x0, y), txt, fill=col)
        y += 19

    return np.asarray(canvas, dtype=np.uint8)


def run_eval_suite(
    env,
    ctrl,
    suite_name: str,
    num_episodes: int,
    dr_strength: float,
    base_seed: int,
    record_videos: int = 0,
    video_dir: Path = VIDEO_DIR,
) -> Dict[str, Any]:
    results = []
    recorded_flip = 0
    recorded_direct = 0
    max_per_side = max(1, record_videos // 2) if record_videos > 0 else 0
    video_dir.mkdir(parents=True, exist_ok=True)

    for ei in range(num_episodes):
        face = "-Z" if ei % 2 == 0 else "+Z"
        ep_seed = base_seed + ei * 17
        obs, info = env.reset(seed=ep_seed, face_up=face, dr_strength=dr_strength)
        ctrl.reset()

        do_rec = (
            (face == "-Z" and recorded_flip < max_per_side)
            or (face == "+Z" and recorded_direct < max_per_side)
        ) and ((recorded_flip + recorded_direct) < record_videos)
        frames = []
        stride = ctrl.cfg.exec_stride
        chunk = None
        chunk_idx = stride
        q_anchor = obs["proprio"][:6].astype(np.float64)
        diag: Dict[str, float] = {}
        t0 = time.time()
        plan_times = []
        ori_correct_init = None

        for _ in range(env.sim_cfg.max_episode_steps):
            obs_diag = ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
            if chunk is None or chunk_idx >= stride:
                tp0 = time.time()
                chunk, diag = ctrl.plan(
                    obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
                )
                plan_times.append((time.time() - tp0) * 1000.0)
                chunk_idx = 0
                q_anchor = obs["proprio"][:6].astype(np.float64)
                if ori_correct_init is None:
                    pred_up = diag["cur_coated_up"] >= 0.5
                    ori_correct_init = bool(pred_up == (face == "+Z"))
            else:
                diag.update(obs_diag)

            if do_rec:
                ov = env.render_overview(480, 360)
                frames.append(
                    compose_video_frame(ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}")
                )

            dq = chunk[chunk_idx, :6].astype(np.float64)
            g_cmd = float(np.clip(chunk[chunk_idx, 6], 0.0, 1.0))
            q_cmd = np.clip(q_anchor + dq, env.arm_ll, env.arm_ul)
            chunk_idx += 1

            obs, _, terminated, truncated, info = env.step(q_cmd, g_cmd, add_noise=(dr_strength > 0.0))
            if terminated:
                if do_rec:
                    for _ in range(6):
                        ov = env.render_overview(480, 360)
                        frames.append(
                            compose_video_frame(ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"{suite_name} ep{ei}")
                        )
                break
            if truncated:
                break

        if do_rec and frames:
            tag = "flip" if face == "-Z" else "direct"
            ok_tag = "PASS" if info["success"] else "FAIL"
            # Save PASS demos cleanly; if an episode fails, keep looking for a PASS demo within the suite
            # (or save the last FAIL if none pass yet so we always inspect real behavior honestly).
            if info["success"] or ei >= num_episodes - 2:
                vp = video_dir / f"{suite_name}_{tag}_ep{ei}_{ok_tag}.mp4"
                imageio.mimsave(str(vp), frames, fps=10, macro_block_size=None)
                if face == "-Z":
                    recorded_flip += 1
                else:
                    recorded_direct += 1

        results.append(
            {
                "ep": ei,
                "seed": ep_seed,
                "start_face": face,
                "success": bool(info["success"]),
                "coated_up_final": bool(info["coated_up"]),
                "in_place_zone": bool(info["in_place_zone"]),
                "ever_lifted": bool(info["ever_lifted"]),
                "tilt_deg": float(info["tilt_deg"]),
                "dist_place_cm": float(info["dist_place"] * 100.0),
                "table_hits": int(info["table_hits"]),
                "steps": int(info["step"]),
                "init_ori_probe_ok": bool(ori_correct_init),
                "mean_plan_ms": float(np.mean(plan_times)) if plan_times else 0.0,
                "wall_s": float(time.time() - t0),
            }
        )

    mZ = [r for r in results if r["start_face"] == "-Z"]
    pZ = [r for r in results if r["start_face"] == "+Z"]
    summary = {
        "suite": suite_name,
        "dr_strength": dr_strength,
        "episodes": num_episodes,
        "success_rate": float(np.mean([r["success"] for r in results])),
        "flip_success_rate": float(np.mean([r["success"] for r in mZ])) if mZ else 0.0,
        "direct_success_rate": float(np.mean([r["success"] for r in pZ])) if pZ else 0.0,
        "coated_up_final_rate": float(np.mean([r["coated_up_final"] for r in results])),
        "lift_rate": float(np.mean([r["ever_lifted"] for r in results])),
        "init_ori_probe_acc": float(np.mean([r["init_ori_probe_ok"] for r in results])),
        "mean_tilt_deg": float(np.mean([r["tilt_deg"] for r in results if r["success"]])) if any(r["success"] for r in results) else -1.0,
        "mean_dist_cm": float(np.mean([r["dist_place_cm"] for r in results if r["success"]])) if any(r["success"] for r in results) else -1.0,
        "zero_table_hit_rate": float(np.mean([r["table_hits"] == 0 for r in results])),
        "mean_plan_ms": float(np.mean([r["mean_plan_ms"] for r in results])),
        "per_episode": results,
    }
    print(
        f"[{suite_name:22s}] SR={summary['success_rate']*100:5.1f}% "
        f"(Flip={summary['flip_success_rate']*100:5.1f}%, Direct={summary['direct_success_rate']*100:5.1f}%) | "
        f"CoatedUp={summary['coated_up_final_rate']*100:5.1f}% | Lift={summary['lift_rate']*100:5.1f}% | "
        f"OriProbe={summary['init_ori_probe_acc']*100:5.1f}% | ZeroTblHit={summary['zero_table_hit_rate']*100:5.1f}% | "
        f"Plan={summary['mean_plan_ms']:.1f}ms",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR.parent / "checkpoints_v5" / "stage2_best.pt"))
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per benchmark suite")
    parser.add_argument("--record", type=int, default=4, help="Demo videos to record in full-DR suite")
    parser.add_argument("--out-json", type=str, default=str(EVAL_DIR / "robustness_report_v5.json"))
    args = parser.parse_args()

    from env.isaac_tabletop_env import IsaacPiperBracketEnv

    env = IsaacPiperBracketEnv(
        sim_cfg=SimConfig(img_size=192),
        dr_cfg=DRConfig(enabled=True, strength=1.0),
        seed=50000,
        enable_overview=True,
        render_ticks=2,
    )

    import torch
    from models.jepa_lewam import ModelConfig, PiPERLeWAM
    from models.mpc_controller import JEPAMPCController, MPCConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        fallback = CHECKPOINT_DIR.parent / "checkpoints_v5" / "stage1_best.pt"
        print(f"[eval] {ckpt_path} not found, falling back to {fallback}", flush=True)
        ckpt_path = fallback

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_cfg"])
    model = PiPERLeWAM(mcfg).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()
    print(
        f"[eval] Loaded {ckpt_path} (step={ckpt.get('step', '?')}, "
        f"params={model.parameter_breakdown()['total']/1e6:.2f}M)",
        flush=True,
    )

    ctrl_mpc = JEPAMPCController(
        model,
        ckpt["action_stats"],
        ckpt["proprio_stats"],
        device,
        cfg=MPCConfig(num_candidates=20, ode_steps=8, lookahead_macro_steps=2, noise_steering_steps=0),
    )
    ctrl_policy = JEPAMPCController(
        model,
        ckpt["action_stats"],
        ckpt["proprio_stats"],
        device,
        cfg=MPCConfig(policy_only=True, ode_steps=8),
    )

    suites = []
    try:
        suites.append(run_eval_suite(env, ctrl_mpc, "nominal_mpc", args.episodes, dr_strength=0.0, base_seed=50000, record_videos=2))
        suites.append(run_eval_suite(env, ctrl_mpc, "full_dr_mpc", args.episodes, dr_strength=1.0, base_seed=60000, record_videos=args.record))
        suites.append(run_eval_suite(env, ctrl_mpc, "extreme_ood_dr15_mpc", args.episodes, dr_strength=1.5, base_seed=70000, record_videos=2))
        suites.append(run_eval_suite(env, ctrl_policy, "full_dr_policy_only", args.episodes, dr_strength=1.0, base_seed=60000, record_videos=0))
    finally:
        env.close()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"checkpoint": str(ckpt_path), "suites": suites}, indent=2), encoding="utf-8")
    print(f"[eval] Saved full Isaac Sim RTX robustness report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
