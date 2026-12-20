"""Hard OOD Stress Test, 50-Seed Verification, and Empty-Hand Critic Anti-Hacking Audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, EVAL_DIR, EnvConfig, MPCConfig, ModelConfig
from env.adroit_dualview_env import AdroitDualViewEnv
from models.jepa_adroit import AdroitDINOJEPA
from models.mpc_controller import AdroitJEPAMPCController


def run_empty_hand_critic_audit(env: AdroitDualViewEnv, model: AdroitDINOJEPA, ckpt: Dict, device: torch.device) -> Dict[str, float]:
    """Verify Pure-Visual Critic NEVER rewards empty hand inside the green target (anti-v1 Reward Hacking!)."""
    prop_mean = np.asarray(ckpt["proprio_stats"]["mean"], dtype=np.float32)
    prop_std = np.maximum(np.asarray(ckpt["proprio_stats"]["std"], dtype=np.float32), 1e-4)

    empty_vis_v, empty_full_v, empty_vis_f, empty_grasp = [], [], [], []
    for seed in range(70000, 70010):
        obs, info = env.reset(seed=seed, visual_dr=0.0)
        # Drive empty hand directly into target_pos without touching the ball (simple kinematic/PD decoy)
        tgt = info["target_pos"].copy()
        for _ in range(55):
            palm = info["palm_pos"]
            err = tgt - palm
            act = np.zeros(30, dtype=np.float32)
            # AdroitHandRelocate-v1 wrist translation axes: [0]=x, [1]=y, [2]=z
            act[0:3] = np.clip(err * 5.0, -1.0, 1.0)
            act[6:] = 0.55  # curl fingers empty-handed
            obs, _, _, _, info = env.step(act)
            if np.linalg.norm(info["palm_pos"] - tgt) < 0.08:
                break

        # Ensure ball is still untouched on table while empty hand sits inside green target
        if info["ball_height"] < 0.05:
            top_t = torch.from_numpy(obs["top_rgb"].transpose(2, 0, 1)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            wr_t = torch.from_numpy(obs["wrist_rgb"].transpose(2, 0, 1)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            p_norm = np.clip((obs["proprio"] - prop_mean) / prop_std, -8.0, 8.0)
            p_t = torch.from_numpy(p_norm).unsqueeze(0).to(device, dtype=torch.float32)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, Z = model.encode_frame(top_t, wr_t, p_t)
                h = model.eval_heads(Z)
            empty_vis_v.append(float(h["vis_value"].item()))
            empty_full_v.append(float(h["value"].item()))
            empty_vis_f.append(float(torch.sigmoid(h["vis_fail_logit"]).item()))
            empty_grasp.append(float(torch.sigmoid(h["grasped_logit"]).item()))

    return {
        "n_decoys_tested": len(empty_vis_v),
        "empty_hand_vis_value": float(np.mean(empty_vis_v)) if empty_vis_v else -1.0,
        "empty_hand_full_value": float(np.mean(empty_full_v)) if empty_full_v else -1.0,
        "empty_hand_vis_fail": float(np.mean(empty_vis_f)) if empty_vis_f else -1.0,
        "empty_hand_p_grasped": float(np.mean(empty_grasp)) if empty_grasp else -1.0,
    }


def eval_regime(
    env: AdroitDualViewEnv,
    ctrl: AdroitJEPAMPCController,
    seeds: List[int],
    visual_dr: float,
    phys_ood: bool = False,
    push_ball: bool = False,
    action_noise_std: float = 0.0,
) -> Dict[str, Any]:
    mj_model = env.model
    mj_data = env.data
    ball_bid = int(env.obj_body_id)
    orig_mass = float(mj_model.body_mass[ball_bid])
    ball_gids = [g for g in range(mj_model.ngeom) if int(mj_model.geom_bodyid[g]) == ball_bid]
    orig_frics = [mj_model.geom_friction[g].copy() for g in ball_gids]

    sr_list, reach_list, lift_list, drop_list, fin_cm, min_cm, pen_list = [], [], [], [], [], [], []
    ovr_total, plan_total = 0, 0
    per_seed_sr = []

    try:
        for s in seeds:
            rng = np.random.default_rng(s + 999)
            obs, info = env.reset(seed=s, visual_dr=visual_dr)
            if phys_ood:
                # Harder physics: 1.5x heavier + 0.55x slipperier ball!
                mj_model.body_mass[ball_bid] = orig_mass * 1.50
                for g, f0 in zip(ball_gids, orig_frics):
                    mj_model.geom_friction[g] = f0 * np.array([0.55, 0.55, 0.55])
            else:
                mj_model.body_mass[ball_bid] = orig_mass
                for g, f0 in zip(ball_gids, orig_frics):
                    mj_model.geom_friction[g] = f0

            ctrl.reset()
            stride = ctrl.cfg.exec_stride
            chunk = None
            chunk_idx = stride
            ever_reached, ever_lifted, ever_dropped = False, False, False
            max_pen = 0.0
            pushed = False

            for step_i in range(env.cfg.max_episode_steps):
                # External perturbation: knock ball 4 cm sideways during approach (t=12)
                if push_ball and not pushed and step_i == 12:
                    pushed = True
                    # Ball qpos sits right after 30 hand joints (qpos[30:33])
                    angle = rng.uniform(0, 2 * np.pi)
                    dx, dy = 0.045 * np.cos(angle), 0.045 * np.sin(angle)
                    mj_data.qpos[30] = np.clip(mj_data.qpos[30] + dx, -0.18, 0.18)
                    mj_data.qpos[31] = np.clip(mj_data.qpos[31] + dy, -0.15, 0.30)
                    import mujoco
                    mujoco.mj_forward(mj_model, mj_data)
                    obs = env._build_obs()

                ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
                if chunk is None or chunk_idx >= stride:
                    chunk, diag = ctrl.plan(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True)
                    chunk_idx = 0
                    plan_total += 1
                    if diag.get("overridden", False):
                        ovr_total += 1

                act = chunk[chunk_idx].copy()
                if action_noise_std > 0.0:
                    act = np.clip(act + rng.normal(0.0, action_noise_std, size=act.shape).astype(np.float32), -1.0, 1.0)
                chunk_idx += 1

                obs, _, terminated, truncated, info = env.step(act)
                ever_reached = ever_reached or bool(info["reached"])
                ever_lifted = ever_lifted or bool(info["lifted"])
                ever_dropped = ever_dropped or bool(info["dropped"])
                max_pen = max(max_pen, float(info.get("table_penetration_mm", 0.0)))
                if terminated or truncated:
                    break

            ok = bool(info["success"])
            sr_list.append(float(ok))
            per_seed_sr.append(ok)
            reach_list.append(float(ever_reached))
            lift_list.append(float(ever_lifted))
            drop_list.append(float(ever_dropped))
            fin_cm.append(float(info["ball_to_target"]) * 100.0)
            min_cm.append(float(info["min_ball_to_target"]) * 100.0)
            pen_list.append(max_pen)
    finally:
        mj_model.body_mass[ball_bid] = orig_mass
        for g, f0 in zip(ball_gids, orig_frics):
            mj_model.geom_friction[g] = f0

    return {
        "n_episodes": len(seeds),
        "sr": float(np.mean(sr_list)),
        "reach": float(np.mean(reach_list)),
        "lift": float(np.mean(lift_list)),
        "drop": float(np.mean(drop_list)),
        "final_cm": float(np.mean(fin_cm)),
        "min_cm": float(np.mean(min_cm)),
        "mean_table_pen_mm": float(np.mean(pen_list)),
        "override_rate": float(ovr_total / max(plan_total, 1)),
        "per_seed_sr": per_seed_sr,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CHECKPOINT_DIR / "stage1_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**{k: v for k, v in ckpt.get("model_cfg", {}).items() if k in ModelConfig.__dataclass_fields__})
    model = AdroitDINOJEPA(mcfg).to(device)
    model.load_state_dict(ckpt.get("ema_state", ckpt.get("model_state")))
    if "goal_latent" in ckpt:
        model.goal_latent.copy_(ckpt["goal_latent"].to(device))
        model.goal_latent_valid.fill_(True)
    model.eval()

    env = AdroitDualViewEnv(EnvConfig())
    t0 = time.time()

    # 1. Empty-hand Critic Anti-Reward-Hacking Audit
    audit = run_empty_hand_critic_audit(env, model, ckpt, device)
    print(f"[AUDIT] Empty-Hand Decoy at Green Target (n={audit['n_decoys_tested']}): "
          f"vis_V={audit['empty_hand_vis_value']:.3f} | full_V={audit['empty_hand_full_value']:.3f} | "
          f"vis_Fail={audit['empty_hand_vis_fail']:.3f} | P(grasped)={audit['empty_hand_p_grasped']:.3f}", flush=True)

    ctrl_pol = AdroitJEPAMPCController(model, ckpt["action_stats"], ckpt["proprio_stats"], device, MPCConfig(num_candidates=1, policy_only=True, exec_stride=8))
    ctrl_mpc = AdroitJEPAMPCController(model, ckpt["action_stats"], ckpt["proprio_stats"], device, MPCConfig(num_candidates=20, policy_only=False, exec_stride=8))

    # 2. 50-Seed Statistical Verification (Visual DR=1.0)
    seeds_50 = [60000 + i * 19 for i in range(50)]
    r50_mpc = eval_regime(env, ctrl_mpc, seeds_50, visual_dr=1.0)
    print(f"[50-SEED DR=1.0 JEPA-MPC] SR={r50_mpc['sr']*100:.1f}% ({int(round(r50_mpc['sr']*50))}/50) | "
          f"Lift={r50_mpc['lift']*100:.1f}% | Fin={r50_mpc['final_cm']:.2f}cm | Drop={r50_mpc['drop']*100:.1f}% | TablePen={r50_mpc['mean_table_pen_mm']:.2f}mm", flush=True)

    # 3. Hard L3 OOD Stress Test (30 paired seeds: visual_dr=1.5 + 1.5x mass + 0.55x friction + 4.5cm mid-approach ball push + action noise 0.08)
    seeds_30 = [80000 + i * 23 for i in range(30)]
    r_ood_pol = eval_regime(env, ctrl_pol, seeds_30, visual_dr=1.5, phys_ood=True, push_ball=True, action_noise_std=0.08)
    r_ood_mpc = eval_regime(env, ctrl_mpc, seeds_30, visual_dr=1.5, phys_ood=True, push_ball=True, action_noise_std=0.08)
    rescued = sum(1 for a, b in zip(r_ood_pol["per_seed_sr"], r_ood_mpc["per_seed_sr"]) if (not a) and b)
    regressed = sum(1 for a, b in zip(r_ood_pol["per_seed_sr"], r_ood_mpc["per_seed_sr"]) if a and (not b))

    print(f"[L3 HARD OOD Policy-Only (K=1)] SR={r_ood_pol['sr']*100:.1f}% | Lift={r_ood_pol['lift']*100:.1f}% | Fin={r_ood_pol['final_cm']:.2f}cm | Drop={r_ood_pol['drop']*100:.1f}%", flush=True)
    print(f"[L3 HARD OOD JEPA-MPC   (K=20)] SR={r_ood_mpc['sr']*100:.1f}% | Lift={r_ood_mpc['lift']*100:.1f}% | Fin={r_ood_mpc['final_cm']:.2f}cm | Drop={r_ood_mpc['drop']*100:.1f}% | Ovr={r_ood_mpc['override_rate']*100:.1f}% | Rescued={rescued}, Regressed={regressed}", flush=True)

    env.close()
    report = {
        "empty_hand_audit": audit,
        "verify_50_seed_dr10_mpc": {k: v for k, v in r50_mpc.items() if k != "per_seed_sr"},
        "hard_ood_l3_policy": {k: v for k, v in r_ood_pol.items() if k != "per_seed_sr"},
        "hard_ood_l3_mpc": {k: v for k, v in r_ood_mpc.items() if k != "per_seed_sr"},
        "hard_ood_mpc_delta_sr": float(r_ood_mpc["sr"] - r_ood_pol["sr"]),
        "hard_ood_rescued": rescued,
        "hard_ood_regressed": regressed,
        "wall_seconds": round(time.time() - t0, 1),
    }
    out = EVAL_DIR / "stress_test_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out} in {report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
