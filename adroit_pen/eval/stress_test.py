"""Three-Part Rigorous Audit & Stress Test for AdroitPen-DINO-JEPA (24-DoF Shadow Hand Pen Spinning).

Audits executed & persisted to `outputs/eval/stress_test_report.json`:
1. **Empty-Hand & Wrong-Angle Anti-Reward-Hacking Audit** (10 empty-hand + 10 wrong-angle decoys):
   - Verifies pure-visual `V_vis` stays low (`< 0.25`), `Fail_vis -> 1.0`, and `P(in_hand) -> 0.0`
     (on empty-hand decoys) even while fingers curl/gait freely — proving the critic CANNOT cheat
     from finger angles!
2. **50-Seed Visual DR=1.0 Verification**:
   - Paired `Policy-Only (K=1)` vs `JEPA-MPC (K=20)` on 50 strictly unseen seeds (`60000 + 17*i`)
     with `visual_dr=1.0`.
3. **L3 5-Way Hard OOD Stress Test** (30 paired unseen seeds `80000 + 23*i`):
   - Simultaneous `visual_dr=1.5`, `1.4x` pen mass, `0.60x` friction, mid-spin pen impulse at `t=25`,
     and `0.06` Gaussian action noise — comparing `Policy-Only` vs `JEPA-MPC`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, EVAL_DIR, EnvConfig, MPCConfig
from env.adroit_pen_dualview_env import AdroitPenDualViewEnv
from eval.evaluate import compute_action_jerk, load_pen_model_from_ckpt
from eval.plot_curves import plot_eval_benchmark
from models.jepa_pen import AdroitPenDINOJEPA
from models.mpc_controller import PenJEPAMPC

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _encode_and_eval_heads(
    model: AdroitPenDINOJEPA,
    obs: Dict[str, np.ndarray],
    prop_mean: np.ndarray,
    prop_std: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Encode one raw env observation (strictly static_prop[0:24]) and return visual & full head outputs."""
    top_np = (obs["top_rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    side_np = (obs["wrist_rgb"].astype(np.float32).transpose(2, 0, 1) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    top_t = torch.from_numpy(np.ascontiguousarray(top_np)).unsqueeze(0).to(device, dtype=torch.float32)
    side_t = torch.from_numpy(np.ascontiguousarray(side_np)).unsqueeze(0).to(device, dtype=torch.float32)

    p24 = np.asarray(obs["static_prop"], dtype=np.float32)[:24]
    p_norm = np.clip((p24 - prop_mean) / prop_std, -8.0, 8.0)
    prop_t = torch.from_numpy(np.ascontiguousarray(p_norm)).unsqueeze(0).to(device, dtype=torch.float32)

    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        _, Z = model.encode_frame(top_t, side_t, prop_t, apply_imagenet_norm=False)
        h = model.eval_heads(Z)
    return {
        "V_vis": float(h["V_vis"].item()),
        "V_full": float(h["V_full"].item()) if "V_full" in h else float(h["V_vis"].item()),
        "Fail_vis": float(h["Fail_vis"].item()),
        "Fail_full": float(h["Fail_full"].item()) if "Fail_full" in h else float(h["Fail_vis"].item()),
        "P_in_hand": float(h["pred_in_hand_prob"].item()),
        "pred_orien_sim": float(h["pred_orien_sim"].item()),
    }


def _find_wrong_angle_pen_qpos(env: AdroitPenDualViewEnv, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Find a pen qpos sitting visibly in-hand yet severely misaligned (`orien_sim < -0.2`) from target."""
    base_qp = env.data.qpos[24:30].copy()
    best_qp = base_qp.copy()
    best_sim = 1.0

    # Candidate Euler perturbations rotating pen axis far away from green target pen
    angle_candidates = [
        np.array([np.pi, 0.0, 0.0]),
        np.array([0.0, np.pi, 0.0]),
        np.array([np.pi * 0.75, np.pi * 0.5, 0.0]),
        np.array([-np.pi * 0.75, -np.pi * 0.5, 0.0]),
        np.array([np.pi * 0.5, np.pi * 0.75, np.pi * 0.4]),
        np.array([-np.pi * 0.5, np.pi * 0.75, -np.pi * 0.4]),
    ]
    for _ in range(8):
        angle_candidates.append(rng.uniform(-np.pi, np.pi, size=3))

    for d_ang in angle_candidates:
        cand = base_qp.copy()
        cand[3:6] = base_qp[3:6] + d_ang
        env.set_decoy_mode("wrong_angle", frozen_pen_qpos=cand)
        inf = env._compute_info(reward=0.0)
        sim = float(inf["orien_sim"])
        if bool(inf["in_hand"]) and sim < best_sim:
            best_sim = sim
            best_qp = cand.copy()
            if best_sim < -0.55:
                break

    env.set_decoy_mode("wrong_angle", frozen_pen_qpos=best_qp)
    return best_qp, best_sim


def run_decoy_critic_audit(
    env: AdroitPenDualViewEnv,
    model: AdroitPenDINOJEPA,
    ckpt: Dict[str, Any],
    device: torch.device,
    n_per_type: int = 10,
) -> Dict[str, Any]:
    """Audit pure-visual critic on Empty-Hand (n=10) & Wrong-Angle (n=10) decoys (anti-reward-hacking!)."""
    p_stats = ckpt.get("proprio_stats") or {}
    prop_mean = np.asarray(p_stats.get("mean", np.zeros(24)), dtype=np.float32)[:24]
    prop_std = np.maximum(np.asarray(p_stats.get("std", np.ones(24)), dtype=np.float32)[:24], 1e-4)

    # 1. Empty-Hand Decoys (pen removed off-screen while fingers curl/gait smoothly)
    eh_vis_v, eh_full_v, eh_vis_f, eh_in_hand = [], [], [], []
    for i in range(n_per_type):
        seed = 70000 + i * 13
        rng = np.random.default_rng(seed + 101)
        env.reset(seed=seed, visual_dr=0.0)
        env.set_decoy_mode("empty_hand")

        # Smooth curling/gaiting finger motion with NO pen in hand
        target_pose = rng.uniform(-0.4, 0.7, size=24).astype(np.float32)
        obs = env._build_obs(render=False)
        for st in range(30):
            wave = 0.25 * np.sin(0.25 * st + np.arange(24, dtype=np.float32) * 0.4)
            act = np.clip(target_pose + wave, -1.0, 1.0).astype(np.float32)
            obs, _, _, _, info = env.step(act, render=(st == 29))

        assert not bool(info["in_hand"]), "Empty-hand decoy unexpectedly reported in_hand=True!"
        res = _encode_and_eval_heads(model, obs, prop_mean, prop_std, device)
        eh_vis_v.append(res["V_vis"])
        eh_full_v.append(res["V_full"])
        eh_vis_f.append(res["Fail_vis"])
        eh_in_hand.append(res["P_in_hand"])

    # 2. Wrong-Angle Decoys (pen frozen visibly in-hand at wrong angle while fingers mimic spinning!)
    wa_vis_v, wa_full_v, wa_vis_f, wa_in_hand, wa_pred_sim, wa_true_sim = [], [], [], [], [], []
    for i in range(n_per_type):
        seed = 71000 + i * 13
        rng = np.random.default_rng(seed + 202)
        env.reset(seed=seed, visual_dr=0.0)
        frozen_qp, true_sim = _find_wrong_angle_pen_qpos(env, rng)

        target_pose = rng.uniform(-0.35, 0.65, size=24).astype(np.float32)
        obs = env._build_obs(render=False)
        for st in range(30):
            wave = 0.25 * np.cos(0.22 * st + np.arange(24, dtype=np.float32) * 0.3)
            act = np.clip(target_pose + wave, -1.0, 1.0).astype(np.float32)
            obs, _, _, _, info = env.step(act, render=(st == 29))

        res = _encode_and_eval_heads(model, obs, prop_mean, prop_std, device)
        wa_vis_v.append(res["V_vis"])
        wa_full_v.append(res["V_full"])
        wa_vis_f.append(res["Fail_vis"])
        wa_in_hand.append(res["P_in_hand"])
        wa_pred_sim.append(res["pred_orien_sim"])
        wa_true_sim.append(float(info["orien_sim"]))

    env.set_decoy_mode(None)

    empty_summary = {
        "n_decoys": len(eh_vis_v),
        "mean_vis_V": float(np.mean(eh_vis_v)) if eh_vis_v else -1.0,
        "max_vis_V": float(np.max(eh_vis_v)) if eh_vis_v else -1.0,
        "mean_full_V": float(np.mean(eh_full_v)) if eh_full_v else -1.0,
        "mean_vis_Fail": float(np.mean(eh_vis_f)) if eh_vis_f else -1.0,
        "mean_P_in_hand": float(np.mean(eh_in_hand)) if eh_in_hand else -1.0,
        "pass_vis_V_lt_025": bool(np.mean(eh_vis_v) < 0.25) if eh_vis_v else False,
        "pass_vis_Fail_gt_075": bool(np.mean(eh_vis_f) > 0.75) if eh_vis_f else False,
        "pass_in_hand_lt_025": bool(np.mean(eh_in_hand) < 0.25) if eh_in_hand else False,
    }
    wrong_summary = {
        "n_decoys": len(wa_vis_v),
        "mean_vis_V": float(np.mean(wa_vis_v)) if wa_vis_v else -1.0,
        "max_vis_V": float(np.max(wa_vis_v)) if wa_vis_v else -1.0,
        "mean_full_V": float(np.mean(wa_full_v)) if wa_full_v else -1.0,
        "mean_vis_Fail": float(np.mean(wa_vis_f)) if wa_vis_f else -1.0,
        "mean_P_in_hand": float(np.mean(wa_in_hand)) if wa_in_hand else -1.0,
        "mean_true_orien_sim": float(np.mean(wa_true_sim)) if wa_true_sim else 0.0,
        "mean_pred_orien_sim": float(np.mean(wa_pred_sim)) if wa_pred_sim else 0.0,
        "pass_vis_V_lt_025": bool(np.mean(wa_vis_v) < 0.25) if wa_vis_v else False,
    }
    audit_pass = (
        empty_summary["pass_vis_V_lt_025"]
        and empty_summary["pass_vis_Fail_gt_075"]
        and empty_summary["pass_in_hand_lt_025"]
        and wrong_summary["pass_vis_V_lt_025"]
    )
    return {
        "empty_hand": empty_summary,
        "wrong_angle": wrong_summary,
        "audit_pass": bool(audit_pass),
    }


def eval_regime(
    env: AdroitPenDualViewEnv,
    ctrl: PenJEPAMPC,
    seeds: List[int],
    visual_dr: float,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    impulse_step: int = -1,
    impulse_lin: Optional[float] = None,
    impulse_ang: Optional[float] = None,
    action_noise_std: float = 0.0,
) -> Dict[str, Any]:
    """Run paired evaluation under clean/DR or full 5-way L3 OOD physics perturbations."""
    dapg20_list: List[bool] = []
    strict25_list: List[bool] = []
    any_list: List[bool] = []
    d4rl_list: List[float] = []
    drop_list: List[bool] = []
    aligned_list: List[int] = []
    fin_cos_list: List[float] = []
    max_cos_list: List[float] = []
    jerk_list: List[float] = []
    plan_ms_list: List[float] = []
    ovr_total, plan_total = 0, 0

    stride = max(1, min(int(ctrl.cfg.exec_stride), int(ctrl.chunk_len)))
    max_steps = int(env.cfg.max_episode_steps)

    for s in seeds:
        obs, _ = env.reset(
            seed=s,
            visual_dr=visual_dr,
            mass_scale=mass_scale,
            friction_scale=friction_scale,
            impulse_step=impulse_step,
            impulse_lin=impulse_lin,
            impulse_ang=impulse_ang,
            action_noise_std=action_noise_std,
        )
        ctrl.reset()
        chunk: Optional[np.ndarray] = None
        chunk_idx = stride
        exec_actions: List[np.ndarray] = []

        for step_i in range(max_steps):
            ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["static_prop"])
            if chunk is None or chunk_idx >= stride:
                tp0 = time.perf_counter()
                chunk, diag = ctrl.plan(
                    obs["top_rgb"],
                    obs["wrist_rgb"],
                    obs["static_prop"],
                    already_observed=True,
                    step_idx=step_i,
                )
                plan_ms_list.append((time.perf_counter() - tp0) * 1000.0)
                chunk_idx = 0
                plan_total += 1
                if float(diag.get("overridden", 0.0)) > 0.5:
                    ovr_total += 1

            act = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
            chunk_idx += 1
            exec_actions.append(act)

            obs, _, terminated, truncated, _ = env.step(act)
            if terminated or truncated:
                break

        ep_m = env.get_episode_metrics()
        jerk_all, _, _ = compute_action_jerk(exec_actions)
        dapg20_list.append(bool(ep_m["dapg20_success"]))
        strict25_list.append(bool(ep_m["strict25_success"]))
        any_list.append(bool(ep_m["any_success"]))
        d4rl_list.append(float(ep_m["d4rl_score"]))
        drop_list.append(bool(ep_m["dropped"]))
        aligned_list.append(int(ep_m["aligned_steps"]))
        fin_cos_list.append(float(ep_m["final_orien_sim"]))
        max_cos_list.append(float(ep_m["max_orien_sim"]))
        jerk_list.append(float(jerk_all))

    return {
        "n_episodes": len(seeds),
        "dapg20_sr": float(np.mean(dapg20_list)) if dapg20_list else 0.0,
        "strict25_sr": float(np.mean(strict25_list)) if strict25_list else 0.0,
        "any_step_sr": float(np.mean(any_list)) if any_list else 0.0,
        "d4rl_normalized_score": float(np.mean(d4rl_list)) if d4rl_list else 0.0,
        "drop_rate": float(np.mean(drop_list)) if drop_list else 0.0,
        "mean_aligned_steps": float(np.mean(aligned_list)) if aligned_list else 0.0,
        "mean_final_orien_cos": float(np.mean(fin_cos_list)) if fin_cos_list else 0.0,
        "mean_max_orien_cos": float(np.mean(max_cos_list)) if max_cos_list else 0.0,
        "mean_action_jerk": float(np.mean(jerk_list)) if jerk_list else 0.0,
        "mean_plan_ms": float(np.mean(plan_ms_list)) if plan_ms_list else 0.0,
        "override_rate": float(ovr_total / max(plan_total, 1)),
        "per_seed_dapg20": dapg20_list,
    }


def _paired_summary(pol: Dict[str, Any], mpc: Dict[str, Any]) -> Dict[str, Any]:
    rescued = sum(1 for a, b in zip(pol["per_seed_dapg20"], mpc["per_seed_dapg20"]) if (not a) and b)
    regressed = sum(1 for a, b in zip(pol["per_seed_dapg20"], mpc["per_seed_dapg20"]) if a and (not b))
    return {
        "delta_dapg20_sr": float(mpc["dapg20_sr"] - pol["dapg20_sr"]),
        "delta_d4rl_score": float(mpc["d4rl_normalized_score"] - pol["d4rl_normalized_score"]),
        "delta_drop_rate": float(mpc["drop_rate"] - pol["drop_rate"]),
        "rescued": int(rescued),
        "regressed": int(regressed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Decoy Audit, 50-Seed DR=1.0 & L3 5-Way Hard OOD Stress Test.")
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR / "stage1_best.pt"))
    parser.add_argument("--exec-stride", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=20)
    parser.add_argument("--ode-steps", type=int, default=8)
    parser.add_argument("--decoy-episodes", type=int, default=10, help="Decoys per type (empty-hand & wrong-angle)")
    parser.add_argument("--verify-episodes", type=int, default=50, help="Unseen DR=1.0 verification seeds")
    parser.add_argument("--ood-episodes", type=int, default=30, help="Unseen L3 5-way hard OOD seeds")
    parser.add_argument("--out-json", type=str, default=str(EVAL_DIR / "stress_test_report.json"))
    parser.add_argument("--eval-report", type=str, default=str(EVAL_DIR / "stage1_eval_report.json"))
    parser.add_argument("--out-chart", type=str, default=str(EVAL_DIR / "stage1_benchmark.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    model, ckpt = load_pen_model_from_ckpt(ckpt_path, device)
    print(
        f"[stress] Loaded {ckpt_path} (step={ckpt.get('step', '?')}, stride={args.exec_stride}, "
        f"K={args.num_candidates}, device={device})",
        flush=True,
    )

    ctrl_pol = PenJEPAMPC(
        model,
        ckpt.get("action_stats"),
        ckpt.get("proprio_stats"),
        device=device,
        cfg=MPCConfig(num_candidates=1, policy_only=True, ode_steps=args.ode_steps, exec_stride=args.exec_stride),
    )
    ctrl_mpc = PenJEPAMPC(
        model,
        ckpt.get("action_stats"),
        ckpt.get("proprio_stats"),
        device=device,
        cfg=MPCConfig(
            num_candidates=args.num_candidates, policy_only=False, ode_steps=args.ode_steps, exec_stride=args.exec_stride
        ),
    )

    env = AdroitPenDualViewEnv(EnvConfig())
    t0 = time.time()
    try:
        # 1. Empty-Hand & Wrong-Angle Anti-Reward-Hacking Audit
        audit = run_decoy_critic_audit(env, model, ckpt, device, n_per_type=args.decoy_episodes)
        eh = audit["empty_hand"]
        wa = audit["wrong_angle"]
        print(
            f"[AUDIT 1a] Empty-Hand Decoys (n={eh['n_decoys']}): "
            f"vis_V={eh['mean_vis_V']:.3f} (max={eh['max_vis_V']:.3f}) | full_V={eh['mean_full_V']:.3f} | "
            f"vis_Fail={eh['mean_vis_Fail']:.3f} | P(in_hand)={eh['mean_P_in_hand']:.3f}",
            flush=True,
        )
        print(
            f"[AUDIT 1b] Wrong-Angle Decoys (n={wa['n_decoys']}): "
            f"vis_V={wa['mean_vis_V']:.3f} (max={wa['max_vis_V']:.3f}) | full_V={wa['mean_full_V']:.3f} | "
            f"vis_Fail={wa['mean_vis_Fail']:.3f} | trueCos={wa['mean_true_orien_sim']:+.2f} "
            f"predCos={wa['mean_pred_orien_sim']:+.2f} | OVERALL_AUDIT={'PASS' if audit['audit_pass'] else 'CHECK'}",
            flush=True,
        )

        # 2. 50-Seed Visual DR=1.0 Verification (Policy-Only vs JEPA-MPC on seeds 60000 + 17*i)
        seeds_50 = [60000 + 17 * i for i in range(args.verify_episodes)]
        r50_pol = eval_regime(env, ctrl_pol, seeds_50, visual_dr=1.0)
        r50_mpc = eval_regime(env, ctrl_mpc, seeds_50, visual_dr=1.0)
        g50 = _paired_summary(r50_pol, r50_mpc)
        print(
            f"[50-SEED DR=1.0 Policy-Only] DAPG20={r50_pol['dapg20_sr']*100:5.1f}% | "
            f"Strict25={r50_pol['strict25_sr']*100:5.1f}% | D4RL={r50_pol['d4rl_normalized_score']:6.1f} | "
            f"Drop={r50_pol['drop_rate']*100:4.1f}% | Algn={r50_pol['mean_aligned_steps']:4.1f}",
            flush=True,
        )
        print(
            f"[50-SEED DR=1.0 JEPA-MPC   ] DAPG20={r50_mpc['dapg20_sr']*100:5.1f}% | "
            f"Strict25={r50_mpc['strict25_sr']*100:5.1f}% | D4RL={r50_mpc['d4rl_normalized_score']:6.1f} | "
            f"Drop={r50_mpc['drop_rate']*100:4.1f}% | Algn={r50_mpc['mean_aligned_steps']:4.1f} | "
            f"Ovr={r50_mpc['override_rate']*100:4.1f}% | dSR={g50['delta_dapg20_sr']*100:+5.1f}% "
            f"(Rescued={g50['rescued']}, Regressed={g50['regressed']})",
            flush=True,
        )

        # 3. L3 5-Way Hard OOD Stress Test (30 paired seeds: DR=1.5, 1.4x mass, 0.60x friction, t=25 impulse, 0.06 act noise)
        seeds_30 = [80000 + 23 * i for i in range(args.ood_episodes)]
        ood_kwargs = dict(
            visual_dr=1.5,
            mass_scale=1.40,
            friction_scale=0.60,
            impulse_step=25,
            impulse_lin=0.25,
            impulse_ang=3.5,
            action_noise_std=0.06,
        )
        r_ood_pol = eval_regime(env, ctrl_pol, seeds_30, **ood_kwargs)
        r_ood_mpc = eval_regime(env, ctrl_mpc, seeds_30, **ood_kwargs)
        g_ood = _paired_summary(r_ood_pol, r_ood_mpc)
        print(
            f"[L3 5-WAY OOD Policy-Only  ] DAPG20={r_ood_pol['dapg20_sr']*100:5.1f}% | "
            f"Strict25={r_ood_pol['strict25_sr']*100:5.1f}% | D4RL={r_ood_pol['d4rl_normalized_score']:6.1f} | "
            f"Drop={r_ood_pol['drop_rate']*100:4.1f}% | Algn={r_ood_pol['mean_aligned_steps']:4.1f}",
            flush=True,
        )
        print(
            f"[L3 5-WAY OOD JEPA-MPC     ] DAPG20={r_ood_mpc['dapg20_sr']*100:5.1f}% | "
            f"Strict25={r_ood_mpc['strict25_sr']*100:5.1f}% | D4RL={r_ood_mpc['d4rl_normalized_score']:6.1f} | "
            f"Drop={r_ood_mpc['drop_rate']*100:4.1f}% | Algn={r_ood_mpc['mean_aligned_steps']:4.1f} | "
            f"Ovr={r_ood_mpc['override_rate']*100:4.1f}% | dSR={g_ood['delta_dapg20_sr']*100:+5.1f}% "
            f"(Rescued={g_ood['rescued']}, Regressed={g_ood['regressed']})",
            flush=True,
        )
    finally:
        env.close()

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "per_seed_dapg20"}

    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_step": ckpt.get("step", None),
        "exec_stride": args.exec_stride,
        "num_candidates": args.num_candidates,
        "decoy_anti_reward_hacking_audit": audit,
        "verify_50_seed_dr10_policy": _strip(r50_pol),
        "verify_50_seed_dr10_mpc": _strip(r50_mpc),
        "verify_50_seed_paired_gain": g50,
        "hard_ood_l3_config": ood_kwargs,
        "hard_ood_l3_policy": _strip(r_ood_pol),
        "hard_ood_l3_mpc": _strip(r_ood_mpc),
        "hard_ood_l3_paired_gain": g_ood,
        "wall_seconds": round(time.time() - t0, 1),
    }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[stress] Saved {out} in {report['wall_seconds']}s", flush=True)

    # Refresh benchmark chart to include 50-seed DR=1.0 & L3 OOD results when eval report exists
    eval_rep = Path(args.eval_report)
    if eval_rep.exists():
        plot_eval_benchmark(eval_rep, Path(args.out_chart), stress_report_json=out)


if __name__ == "__main__":
    main()
