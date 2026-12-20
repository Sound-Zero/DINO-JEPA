"""Stage 2: Closed-Loop Online RL & Failure-Contrastive Finetuning for Adroit-DINO-JEPA (30-DoF).

Eliminates online covariate shift and drop failure modes inside live MuJoCo (`AdroitHandRelocate-v1`):
1. Rolls out the current `AdroitJEPAMPCController` closed-loop in `AdroitDualViewEnv` under a
   curriculum visual DR schedule (default `0.0, 0.5, 1.0`).
2. Successful online trajectories receive Advantage-Weighted RL weights:
      `w_ep = clip(exp(beta * (R_ep - baseline)), 0.6, 2.5)`
   favoring accurate, fast, smooth (low action jerk), drop-free ball relocations.
3. Failed online trajectories are added with `sample_weight = 0.0` (`is_expert = 0.0`) so the Policy FM
   head NEVER imitates failures, while the JEPA World Model & Failure Critic train directly on real
   online failure / drop states to patch blind spots!
4. Optionally harvests clean pre-drop high-progress prefix segments from near-miss rollouts when
   `--harvest-partial` is enabled.
5. Finetunes using 50/50 replay mixing via `MergedAdroitDataset(base_ds, online_buffer, chunk_len=16)`,
   conservative visual encoder LR (`vis_lr_mult = 0.15`), active `EppsPulleySIGReg` + `SADLLoss` +
   `sharpen_rollout = True` + strict EMA target encoder (`ema_decay = 0.992`).
6. Saves `stage2_best.pt`, `stage2_final.pt`, `stage2_history.json`, and `stage2_rl_curves.png`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, DATASET_DIR, EVAL_DIR, EnvConfig, MPCConfig, ModelConfig, TrainConfig
from data.dataset import AdroitJEPADataset, GPUVisualAugmentor, MergedAdroitDataset
from env.adroit_dualview_env import AdroitDualViewEnv
from eval.evaluate import compute_action_jerk, restore_goal_latent
from eval.plot_curves import plot_stage2
from models.jepa_adroit import AdroitDINOJEPA
from models.losses import EppsPulleySIGReg, SADLLoss
from models.mpc_controller import AdroitJEPAMPCController
from train.train_stage1 import (
    _call_total_loss,
    compute_batch_eranks,
    compute_goal_latent_template,
    extract_dataset_stats,
    save_checkpoint,
    set_seed,
    update_ema,
)


def rollout_online_episode(
    env: AdroitDualViewEnv,
    ctrl: AdroitJEPAMPCController,
    seed: int,
    visual_dr: float,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode in AdroitDualViewEnv and package full trajectory arrays."""
    obs, info = env.reset(seed=seed, visual_dr=visual_dr)
    ctrl.reset()

    limit = int(max_steps or env.cfg.max_episode_steps)
    stride = int(ctrl.cfg.exec_stride)
    chunk: Optional[np.ndarray] = None
    chunk_idx = stride

    records: List[Dict[str, Any]] = []
    exec_actions: List[np.ndarray] = []

    min_p2b = float(info.get("palm_to_ball", 9.9))
    min_b2t = float(info.get("ball_to_target", 9.9))
    max_ball_h = float(info.get("ball_height", 0.0))
    ever_reached = bool(info.get("reached", False)) or (min_p2b < 0.08)
    ever_grasped = bool(info.get("grasped", False))
    ever_lifted = bool(info.get("lifted", False)) or (max_ball_h > 0.06)
    ever_transported = bool(info.get("success", False))
    ever_dropped = bool(info.get("dropped", False))
    first_drop_t = -1
    raw_env_return = 0.0

    for step_i in range(limit):
        # Always observe every control frame so z_buffer maintains exact [t-2, t-1, t] context
        ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
        if chunk is None or chunk_idx >= stride:
            chunk, _ = ctrl.plan(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True)
            chunk_idx = 0

        act = np.clip(chunk[chunk_idx], -1.0, 1.0).astype(np.float32)
        chunk_idx += 1
        exec_actions.append(act)

        ball_pos = np.asarray(info["ball_pos"], dtype=np.float32)
        target_pos = np.asarray(info["target_pos"], dtype=np.float32)
        palm_pos = np.asarray(info["palm_pos"], dtype=np.float32)
        records.append(
            {
                "top_rgb": obs["top_rgb"].copy(),
                "wrist_rgb": obs["wrist_rgb"].copy(),
                "proprio": obs["proprio"].astype(np.float32).copy(),
                "action": act.copy(),
                "progress": np.float32(info.get("progress", 0.0)),
                "grasped": np.float32(1.0 if info.get("grasped", False) else 0.0),
                "fail_now": np.float32(1.0 if info.get("fail_now", False) else 0.0),
                "ball_pos": ball_pos,
                "target_pos": target_pos,
                "palm_pos": palm_pos,
            }
        )

        obs, reward, terminated, truncated, info = env.step(act)
        raw_env_return += float(reward)

        p2b = float(info.get("palm_to_ball", 9.9))
        b2t = float(info.get("ball_to_target", 9.9))
        bh = float(info.get("ball_height", 0.0))
        min_p2b = min(min_p2b, p2b)
        min_b2t = min(min_b2t, float(info.get("min_ball_to_target", b2t)), b2t)
        max_ball_h = max(max_ball_h, bh)

        ever_reached = ever_reached or bool(info.get("reached", False)) or (p2b < 0.08)
        ever_grasped = ever_grasped or bool(info.get("grasped", False))
        ever_lifted = ever_lifted or bool(info.get("lifted", False)) or (bh > 0.06)
        if (ever_lifted or ever_grasped) and (b2t < 0.15):
            ever_transported = True
        if bool(info.get("success", False)):
            ever_transported = True
        dropped_now = bool(info.get("dropped", False)) or (
            ever_lifted
            and (bh < 0.04)
            and (not bool(info.get("grasped", False)))
            and (not bool(info.get("success", False)))
        )
        if dropped_now:
            ever_dropped = True
            if first_drop_t < 0:
                first_drop_t = step_i + 1

        if terminated or truncated:
            break

    # Append terminal observation sentinel frame
    last_act = exec_actions[-1] if exec_actions else np.zeros(env.cfg.action_dim, dtype=np.float32)
    records.append(
        {
            "top_rgb": obs["top_rgb"].copy(),
            "wrist_rgb": obs["wrist_rgb"].copy(),
            "proprio": obs["proprio"].astype(np.float32).copy(),
            "action": last_act.copy(),
            "progress": np.float32(info.get("progress", 0.0)),
            "grasped": np.float32(1.0 if info.get("grasped", False) else 0.0),
            "fail_now": np.float32(1.0 if info.get("fail_now", False) else 0.0),
            "ball_pos": np.asarray(info["ball_pos"], dtype=np.float32),
            "target_pos": np.asarray(info["target_pos"], dtype=np.float32),
            "palm_pos": np.asarray(info["palm_pos"], dtype=np.float32),
        }
    )

    T = len(records)
    success = bool(info.get("success", False))
    final_b2t = float(info.get("ball_to_target", min_b2t))
    action_jerk, _, _ = compute_action_jerk(exec_actions)

    raw_fail = np.array([r["fail_now"] for r in records], dtype=np.float32)
    raw_prog = np.array([r["progress"] for r in records], dtype=np.float32)
    grasped_arr = np.array([r["grasped"] for r in records], dtype=np.float32)
    ball_pos_arr = np.stack([r["ball_pos"] for r in records], axis=0).astype(np.float32)
    target_pos_arr = np.stack([r["target_pos"] for r in records], axis=0).astype(np.float32)
    palm_pos_arr = np.stack([r["palm_pos"] for r in records], axis=0).astype(np.float32)

    spatial_world = np.concatenate([ball_pos_arr, target_pos_arr], axis=-1).astype(np.float32)  # (T, 6)
    spatial_rel = np.concatenate([ball_pos_arr - palm_pos_arr, target_pos_arr - palm_pos_arr], axis=-1).astype(np.float32)

    if success:
        t_prog = np.linspace(0.05, 1.0, T, dtype=np.float32)
        progress = np.maximum(raw_prog, 0.65 * t_prog).astype(np.float32)
        progress[-5:] = 1.0
        fail_horizon = np.zeros(T, dtype=np.float32)
        # Shaped return favoring accurate, fast, smooth, drop-free relocations
        ep_return = float(
            1.0
            - 2.0 * final_b2t
            - 0.15 * (T / float(max(limit, 1)))
            - 0.04 * action_jerk
            - (0.25 if ever_dropped else 0.0)
        )
    else:
        progress = (raw_prog * 0.45).astype(np.float32)
        fail_horizon = np.zeros(T, dtype=np.float32)
        fail_idxs = np.where(raw_fail > 0.5)[0]
        if first_drop_t >= 0:
            fail_horizon[max(0, first_drop_t - 16) :] = 1.0
        elif len(fail_idxs) > 0:
            fail_horizon[max(0, int(fail_idxs[0]) - 16) :] = 1.0
        else:
            fail_horizon[max(0, T - 36) :] = 1.0
        ep_return = float(max(0.0, 0.35 * float(raw_prog.max()) - 0.5 * final_b2t))

    acts_arr = np.stack([r["action"] for r in records], axis=0)
    return {
        "top_rgb": np.stack([r["top_rgb"] for r in records], axis=0),
        "wrist_rgb": np.stack([r["wrist_rgb"] for r in records], axis=0),
        "proprio": np.stack([r["proprio"] for r in records], axis=0),
        "actions": acts_arr,
        "action": acts_arr,
        "progress": progress,
        "raw_progress": raw_prog,
        "grasped": grasped_arr,
        "fail_horizon": fail_horizon,
        "fail_now": raw_fail,
        "ball_pos": ball_pos_arr,
        "target_pos": target_pos_arr,
        "palm_pos": palm_pos_arr,
        "spatial_world": spatial_world,
        "spatial_rel": spatial_rel,
        "success": success,
        "is_expert": 1.0 if success else 0.0,
        "sample_weight": 1.0 if success else 0.0,
        "ep_return": ep_return,
        "raw_env_return": raw_env_return,
        "reached": bool(ever_reached),
        "ever_grasped": bool(ever_grasped),
        "lifted": bool(ever_lifted),
        "transported": bool(ever_transported),
        "dropped": bool(ever_dropped),
        "first_drop_t": int(first_drop_t),
        "final_dist_cm": float(final_b2t * 100.0),
        "min_dist_cm": float(min_b2t * 100.0),
        "action_jerk": float(action_jerk),
        "steps": int(T - 1),
        "seed": int(seed),
        "visual_dr": float(visual_dr),
    }


def maybe_harvest_partial_segment(ep: Dict[str, Any], min_peak_progress: float = 0.48) -> Optional[Dict[str, Any]]:
    """Optionally extract a clean pre-drop high-progress prefix from a near-miss episode."""
    if ep["success"]:
        return None
    raw_prog = ep["raw_progress"]
    peak_t = int(np.argmax(raw_prog))
    peak_val = float(raw_prog[peak_t])
    if peak_val < min_peak_progress or (not ep["lifted"]):
        return None

    # Stop strictly before any drop event and before progress stalls
    stop_t = peak_t
    if ep["first_drop_t"] > 0:
        stop_t = min(stop_t, ep["first_drop_t"] - 10)
    if stop_t < 24:
        return None

    sl = slice(0, stop_t + 1)
    w_partial = float(np.clip(0.35 * peak_val, 0.15, 0.45))
    part_acts = ep["actions"][sl].copy()
    return {
        "top_rgb": ep["top_rgb"][sl].copy(),
        "wrist_rgb": ep["wrist_rgb"][sl].copy(),
        "proprio": ep["proprio"][sl].copy(),
        "actions": part_acts,
        "action": part_acts,
        "progress": raw_prog[sl].copy(),
        "grasped": ep["grasped"][sl].copy(),
        "fail_horizon": np.zeros(stop_t + 1, dtype=np.float32),
        "fail_now": np.zeros(stop_t + 1, dtype=np.float32),
        "ball_pos": ep["ball_pos"][sl].copy(),
        "target_pos": ep["target_pos"][sl].copy(),
        "palm_pos": ep["palm_pos"][sl].copy(),
        "spatial_world": ep["spatial_world"][sl].copy(),
        "spatial_rel": ep["spatial_rel"][sl].copy(),
        "success": False,
        "is_expert": w_partial,
        "sample_weight": w_partial,
        "ep_return": float(peak_val * 0.5),
        "is_partial_harvest": True,
    }


def build_stage2_optimizer(
    model: AdroitDINOJEPA,
    lr: float = 6e-5,
    vis_lr_mult: float = 0.15,
    weight_decay: float = 0.02,
) -> torch.optim.Optimizer:
    """Conservative differential-LR AdamW for Stage-2 online RL without catastrophic forgetting."""
    vis_params = [p for p in model.vis_encoder.parameters() if p.requires_grad]
    proj_params = [p for p in model.spatial_proj.parameters() if p.requires_grad]
    pred_params = [p for p in model.predictor.parameters() if p.requires_grad]
    pol_params = [p for p in model.policy_dit.parameters() if p.requires_grad]
    head_params = [p for p in model.heads.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": vis_params, "lr": lr * vis_lr_mult, "weight_decay": weight_decay},
            {"params": proj_params, "lr": lr * 0.60, "weight_decay": weight_decay},
            {"params": pred_params, "lr": lr * 0.85, "weight_decay": weight_decay},
            {"params": pol_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr, "weight_decay": weight_decay},
        ],
        betas=(0.9, 0.95),
    )


def summarize_rollouts(eps: List[Dict[str, Any]]) -> Dict[str, float]:
    n = max(len(eps), 1)
    return {
        "episodes": len(eps),
        "online_sr": float(np.mean([e["success"] for e in eps])) if eps else 0.0,
        "reach_rate": float(np.mean([e["reached"] for e in eps])) if eps else 0.0,
        "grasp_rate": float(np.mean([e["ever_grasped"] for e in eps])) if eps else 0.0,
        "lift_rate": float(np.mean([e["lifted"] for e in eps])) if eps else 0.0,
        "transport_rate": float(np.mean([e["transported"] for e in eps])) if eps else 0.0,
        "drop_rate": float(np.mean([e["dropped"] for e in eps])) if eps else 0.0,
        "mean_final_dist_cm": float(np.mean([e["final_dist_cm"] for e in eps])) if eps else 0.0,
        "mean_min_dist_cm": float(np.mean([e["min_dist_cm"] for e in eps])) if eps else 0.0,
        "mean_action_jerk": float(np.mean([e["action_jerk"] for e in eps])) if eps else 0.0,
        "mean_return": float(np.mean([e["ep_return"] for e in eps])) if eps else 0.0,
        "num_success": int(sum(1 for e in eps if e["success"])),
        "num_fail": int(sum(1 for e in eps if not e["success"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Closed-Loop Online RL & Failure-Contrastive Finetuning.")
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR / "stage1_best.pt"))
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(CHECKPOINT_DIR))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rollouts-per-round", type=int, default=20)
    parser.add_argument("--finetune-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--vis-lr-mult", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--beta", type=float, default=2.0, help="Advantage-weighting inverse temperature")
    parser.add_argument("--dr-schedule", type=str, default="0.0,0.5,1.0", help="Per-round visual DR levels")
    parser.add_argument("--num-candidates", type=int, default=20)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--harvest-partial", action="store_true", help="Also harvest clean pre-drop high-progress prefixes")
    parser.add_argument("--max-buffer-eps", type=int, default=240)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dr_sched = [float(x.strip()) for x in args.dr_schedule.split(",") if x.strip()]
    if not dr_sched:
        dr_sched = [0.0]
    while len(dr_sched) < args.rounds:
        dr_sched.append(dr_sched[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    mcfg_dict = ckpt.get("model_cfg", {})
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    mcfg = ModelConfig(**{k: v for k, v in mcfg_dict.items() if k in valid_fields})
    model = AdroitDINOJEPA(mcfg).to(device)
    model.load_state_dict(ckpt.get("ema_state", ckpt.get("model_state")))
    restore_goal_latent(model, ckpt, device)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    base_ds = AdroitJEPADataset(Path(args.data_dir), split="train", chunk_len=mcfg.chunk_len)
    stats = extract_dataset_stats(base_ds)
    tcfg = TrainConfig()

    optimizer = build_stage2_optimizer(model, lr=args.lr, vis_lr_mult=args.vis_lr_mult, weight_decay=0.02)
    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2).to(device)

    env = AdroitDualViewEnv(EnvConfig())
    online_buffer: List[Dict[str, Any]] = []
    history: Dict[str, Any] = {
        "init_ckpt": str(ckpt_path),
        "rounds": [],
        "final_check": {},
        "args": vars(args),
    }
    log_jsonl = out_dir / "train_stage2_rl_log.jsonl"
    history_json = out_dir / "stage2_history.json"
    best_score = -1.0
    running_baseline = 0.60
    goal_latent = ema_model.goal_latent.detach().float().clone()
    t_start = time.time()

    print(
        f"[stage2] Loaded {ckpt_path} (step={ckpt.get('step', '?')}) | "
        f"rounds={args.rounds}, rollouts/round={args.rollouts_per_round}, "
        f"finetune_steps={args.finetune_steps}, vis_lr_mult={args.vis_lr_mult}, "
        f"dr_schedule={dr_sched[:args.rounds]}, harvest_partial={args.harvest_partial}",
        flush=True,
    )

    try:
        for rnd in range(1, args.rounds + 1):
            cur_dr = dr_sched[rnd - 1]
            print(
                f"\n=== [Stage 2 Online RL Round {rnd}/{args.rounds}] "
                f"Collecting {args.rollouts_per_round} closed-loop rollouts (visual_dr={cur_dr:.2f}) ===",
                flush=True,
            )
            mpc_cfg = MPCConfig(
                num_candidates=args.num_candidates,
                ode_steps=8,
                lookahead_macro_steps=2,
                exec_stride=args.stride,
                policy_only=False,
            )
            ctrl = AdroitJEPAMPCController(
                ema_model, stats["action_stats"], stats["proprio_stats"], device, cfg=mpc_cfg
            )

            rnd_t0 = time.time()
            rnd_eps: List[Dict[str, Any]] = []
            for ei in range(args.rollouts_per_round):
                ep_seed = args.seed * 1000 + rnd * 100 + ei
                ep = rollout_online_episode(env, ctrl, seed=ep_seed, visual_dr=cur_dr)
                rnd_eps.append(ep)

            # Compute Advantage-Weighted RL weights across this round's successful trajectories
            succ_returns = [e["ep_return"] for e in rnd_eps if e["success"]]
            if succ_returns:
                round_mean_ret = float(np.mean(succ_returns))
                running_baseline = 0.5 * running_baseline + 0.5 * round_mean_ret

            n_partial = 0
            weights_succ: List[float] = []
            for ep in rnd_eps:
                if ep["success"]:
                    adv = ep["ep_return"] - running_baseline
                    w_ep = float(np.clip(np.exp(args.beta * adv), 0.6, 2.5))
                    ep["sample_weight"] = w_ep
                    ep["is_expert"] = w_ep
                    weights_succ.append(w_ep)
                    online_buffer.append(ep)
                else:
                    # Strictly 0.0 weight on Policy FM; full weight on JEPA dynamics + Failure Critic!
                    ep["sample_weight"] = 0.0
                    ep["is_expert"] = 0.0
                    online_buffer.append(ep)
                    if args.harvest_partial:
                        part = maybe_harvest_partial_segment(ep)
                        if part is not None:
                            online_buffer.append(part)
                            n_partial += 1

            if len(online_buffer) > args.max_buffer_eps:
                online_buffer = online_buffer[-args.max_buffer_eps :]

            rnd_sum = summarize_rollouts(rnd_eps)
            rnd_sum["round"] = rnd
            rnd_sum["visual_dr"] = cur_dr
            rnd_sum["baseline_return"] = float(running_baseline)
            rnd_sum["mean_succ_weight"] = float(np.mean(weights_succ)) if weights_succ else 0.0
            rnd_sum["partial_harvested"] = n_partial
            rnd_sum["buffer_eps"] = len(online_buffer)
            rnd_sum["rollout_wall_s"] = round(time.time() - rnd_t0, 1)

            print(
                f"[Round {rnd} Online Eval (DR={cur_dr:.2f})] "
                f"SR={rnd_sum['online_sr']*100:5.1f}% ({rnd_sum['num_success']}/{rnd_sum['episodes']}) | "
                f"Reach={rnd_sum['reach_rate']*100:4.1f}% Lift={rnd_sum['lift_rate']*100:4.1f}% "
                f"Trans={rnd_sum['transport_rate']*100:4.1f}% | "
                f"Dist(fin={rnd_sum['mean_final_dist_cm']:4.1f}cm, min={rnd_sum['mean_min_dist_cm']:4.1f}cm) | "
                f"Drop={rnd_sum['drop_rate']*100:4.1f}% | Jerk={rnd_sum['mean_action_jerk']:.3f} | "
                f"w_succ={rnd_sum['mean_succ_weight']:.2f} partial={n_partial} buf={len(online_buffer)} "
                f"({rnd_sum['rollout_wall_s']:.1f}s)",
                flush=True,
            )

            # Track best checkpoint (slight bonus for achieving high SR at higher DR)
            eff_score = rnd_sum["online_sr"] + 0.04 * cur_dr - 0.002 * rnd_sum["mean_final_dist_cm"]
            if eff_score >= best_score:
                best_score = eff_score
                save_checkpoint(
                    out_dir / "stage2_best.pt",
                    model,
                    ema_model,
                    optimizer,
                    rnd * args.finetune_steps,
                    stats,
                    mcfg,
                    goal_latent,
                    history,
                    best_val_fm=float(ckpt.get("best_val_fm", -1.0)),
                    val_metrics=rnd_sum,
                )

            # Build 50/50 mixed replay dataset (base Stage-1 offline + Stage-2 online buffer)
            merged_ds = MergedAdroitDataset(base_ds, online_buffer, chunk_len=mcfg.chunk_len)
            merged_loader = DataLoader(
                merged_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=0,
                pin_memory=use_amp,
                drop_last=(len(merged_ds) >= args.batch_size),
            )
            merged_iter = iter(merged_loader)

            print(
                f"  Finetuning {args.finetune_steps} steps on 50/50 MergedAdroitDataset "
                f"(B={args.batch_size} x accum={args.grad_accum}, vis_lr={args.lr*args.vis_lr_mult:.1e})...",
                flush=True,
            )
            model.train()
            running: Dict[str, List[float]] = {}
            ft_logs: List[Dict[str, float]] = []
            optimizer.zero_grad(set_to_none=True)

            for st in range(1, args.finetune_steps + 1):
                last_batch = None
                for _acc in range(args.grad_accum):
                    try:
                        batch = next(merged_iter)
                    except StopIteration:
                        merged_iter = iter(merged_loader)
                        batch = next(merged_iter)

                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    top = batch["top_imgs"].float() / 255.0
                    wrist = batch["wrist_imgs"].float() / 255.0
                    aug_s = max(0.5, min(1.0, cur_dr))
                    batch["top_imgs"], batch["wrist_imgs"] = augmentor(top, wrist, strength=aug_s)
                    last_batch = batch

                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        loss, metrics = _call_total_loss(
                            model=model,
                            batch=batch,
                            sigreg_fn=sigreg_fn,
                            sadl_fn=sadl_fn,
                            step=10000 + rnd * 1000 + st,
                            sharpen_rollout=True,
                            weights=tcfg.loss_weights,
                            target_model=ema_model,
                            spatial_stats=stats["spatial_stats"],
                        )
                    (loss / args.grad_accum).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema_model, model, args.ema_decay)

                for k, v in metrics.items():
                    if k.endswith("_mm") and v < 0:
                        continue
                    running.setdefault(k, []).append(float(v))

                if st % 100 == 0 or st == args.finetune_steps:
                    avg = {k: float(np.mean(vs)) for k, vs in running.items() if vs}
                    running.clear()
                    if last_batch is not None:
                        er = compute_batch_eranks(
                            ema_model, last_batch["top_imgs"], last_batch["wrist_imgs"], last_batch["proprio"], device
                        )
                        avg.update(er)
                    ft_logs.append({"step": float(st), **avg})
                    print(
                        f"  [R{rnd} ft {st:4d}/{args.finetune_steps}] tot={avg.get('total', 0):.3f} "
                        f"fm={avg.get('fm', 0):.3f} jM={avg.get('jepa_macro', 0):.3f} "
                        f"ballW={avg.get('ball_world_mm', -1):.1f}mm ballRel={avg.get('ball_rel_mm', -1):.1f}mm "
                        f"grasp={avg.get('grasp_acc', 0)*100:4.1f}% sig={avg.get('sigreg', 0):.2f} "
                        f"eRank(H={avg.get('erank_H', 0):.1f}, Z={avg.get('erank_Z', 0):.1f}, Vis={avg.get('erank_vis', 0):.1f})",
                        flush=True,
                    )

            # Refresh terminal goal_latent template with updated EMA encoder
            goal_latent = compute_goal_latent_template(ema_model, base_ds, device, max_frames=256)
            rnd_sum["finetune_logs"] = ft_logs
            history["rounds"].append(rnd_sum)
            with open(log_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(rnd_sum) + "\n")
            history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        # Final post-finetuning verification check on held-out seeds (Clean + DR)
        print("\n=== [Stage 2 Final Verification Check] ===", flush=True)
        ctrl_final = AdroitJEPAMPCController(
            ema_model,
            stats["action_stats"],
            stats["proprio_stats"],
            device,
            cfg=MPCConfig(
                num_candidates=args.num_candidates,
                ode_steps=8,
                lookahead_macro_steps=2,
                exec_stride=args.stride,
                policy_only=False,
            ),
        )
        n_check = max(6, min(args.rollouts_per_round, 12))
        final_checks: Dict[str, Any] = {}
        for cond_name, dr_val in [("clean", 0.0), ("dr", 1.0)]:
            chk_eps = [
                rollout_online_episode(env, ctrl_final, seed=args.seed * 1000 + 9000 + ei, visual_dr=dr_val)
                for ei in range(n_check)
            ]
            c_sum = summarize_rollouts(chk_eps)
            final_checks[cond_name] = c_sum
            print(
                f"  [Final {cond_name.upper():5s} (DR={dr_val:.1f})] "
                f"SR={c_sum['online_sr']*100:5.1f}% ({c_sum['num_success']}/{c_sum['episodes']}) | "
                f"Lift={c_sum['lift_rate']*100:4.1f}% Trans={c_sum['transport_rate']*100:4.1f}% | "
                f"FinDist={c_sum['mean_final_dist_cm']:4.1f}cm Drop={c_sum['drop_rate']*100:4.1f}%",
                flush=True,
            )

        history["final_check"] = final_checks
        history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")

        final_metric = {
            "final_clean_sr": final_checks["clean"]["online_sr"],
            "final_dr_sr": final_checks["dr"]["online_sr"],
            "final_clean_dist_cm": final_checks["clean"]["mean_final_dist_cm"],
            "final_dr_dist_cm": final_checks["dr"]["mean_final_dist_cm"],
        }
        save_checkpoint(
            out_dir / "stage2_final.pt",
            model,
            ema_model,
            optimizer,
            args.rounds * args.finetune_steps,
            stats,
            mcfg,
            goal_latent,
            history,
            best_val_fm=float(ckpt.get("best_val_fm", -1.0)),
            val_metrics=final_metric,
        )
        final_eff = (
            0.5 * (final_checks["clean"]["online_sr"] + final_checks["dr"]["online_sr"])
            + 0.04
            - 0.002 * final_checks["dr"]["mean_final_dist_cm"]
        )
        if final_eff >= best_score or not (out_dir / "stage2_best.pt").exists():
            save_checkpoint(
                out_dir / "stage2_best.pt",
                model,
                ema_model,
                optimizer,
                args.rounds * args.finetune_steps,
                stats,
                mcfg,
                goal_latent,
                history,
                best_val_fm=float(ckpt.get("best_val_fm", -1.0)),
                val_metrics=final_metric,
            )

        plot_stage2(history_json, EVAL_DIR / "stage2_rl_curves.png")
    finally:
        env.close()

    print(
        f"[stage2] Complete in {(time.time() - t_start) / 60.0:.2f} min! "
        f"Saved stage2_best.pt, stage2_final.pt & stage2_history.json in {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
