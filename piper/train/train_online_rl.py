"""Stage 2: Online Closed-Loop RL & DAgger Finetuning for PiPER-LeWAM in Isaac Sim 4.5 RTX.

Eliminates covariate shift and boosts Sim2Real physical + visual robustness without Reward Hacking:
1. Rolls out the current JEPA-MPC controller closed-loop in Isaac Sim 4.5 RTX PBR + 240 Hz PhysX TGS
   under heightened visual & physical Domain Randomization (`dr_strength = 1.15`).
2. Successful online rollouts receive Advantage-Weighted RL weights favoring collision-free, smooth,
   well-centered coated-side-UP placements.
3. Failed online rollouts are fed with `sample_weight = 0.0` into the JEPA Predictor & Failure Critic
   (eliminating on-policy world-model blind spots!), while a targeted privileged DAgger demonstration
   is collected on the exact same hard failure seed (`sample_weight = 1.8`).
4. Finetunes with 50/50 replay mix (Stage-1 base + Stage-2 online buffer), conservative visual encoder LR,
   shared-VRAM-safe microbatching (`B=16` x `grad_accum=2`), and active SIGReg + SADL + rollout critic sharpening.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Disable triton before launching Isaac Sim / PyTorch
sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, DATASET_DIR, DRConfig, SimConfig


def rollout_policy_episode(
    env,
    controller,
    seed: int,
    face_up: str,
    dr_strength: float,
    max_steps: int = 145,
) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed, face_up=face_up, dr_strength=dr_strength)
    controller.reset()
    stride = controller.cfg.exec_stride

    records: List[Dict[str, Any]] = []
    chunk: np.ndarray | None = None
    chunk_idx = stride
    q_anchor = obs["proprio"][:6].astype(np.float64)
    smooth_pen_sum = 0.0
    prev_q_cmd = env.prev_q_cmd.copy()
    b4_loc = np.array(
        env.sim_cfg.grasp_b4r_minus_z if face_up == "-Z" else env.sim_cfg.grasp_b4r_plus_z,
        dtype=np.float64,
    )
    min_d_b4 = 999.0
    ever_grasped = False

    for _ in range(max_steps):
        # Always observe EVERY 10 Hz frame so z_buffer maintains exact consecutive [t-2, t-1, t] context!
        controller.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
        if chunk is None or chunk_idx >= stride:
            chunk, _ = controller.plan(
                obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
            )
            chunk_idx = 0
            q_anchor = obs["proprio"][:6].astype(np.float64)

        orig_now, R_b_now, _ = env.get_bracket_pose()
        tcp_now, _ = env.get_tcp_pose()
        b4_w = orig_now + R_b_now @ b4_loc
        min_d_b4 = min(min_d_b4, float(np.linalg.norm(tcp_now - b4_w)))
        ever_grasped = ever_grasped or bool(info["grasped"])

        dq = chunk[chunk_idx, :6].astype(np.float64)
        g_cmd = float(np.clip(chunk[chunk_idx, 6], 0.0, 1.0))
        q_cmd = np.clip(q_anchor + dq, env.arm_ll, env.arm_ul)
        smooth_pen_sum += float(np.linalg.norm(q_cmd - prev_q_cmd))
        prev_q_cmd = q_cmd.copy()
        chunk_idx += 1

        records.append(
            {
                "top_rgb": obs["top_rgb"],
                "wrist_rgb": obs["wrist_rgb"],
                "proprio": obs["proprio"],
                "q_cmd": q_cmd.astype(np.float32),
                "grip_cmd": np.float32(g_cmd),
                "coated_up": np.float32(1.0 if info["coated_up"] else 0.0),
                "progress": np.float32(info["progress"]),
                "fail_now": np.float32(1.0 if info["fail_now"] else 0.0),
            }
        )
        obs, _, terminated, truncated, info = env.step(q_cmd, g_cmd, add_noise=True)
        if terminated or truncated:
            break

    records.append(
        {
            "top_rgb": obs["top_rgb"],
            "wrist_rgb": obs["wrist_rgb"],
            "proprio": obs["proprio"],
            "q_cmd": prev_q_cmd.astype(np.float32),
            "grip_cmd": np.float32(1.0),
            "coated_up": np.float32(1.0 if info["coated_up"] else 0.0),
            "progress": np.float32(info["progress"]),
            "fail_now": np.float32(1.0 if info["fail_now"] else 0.0),
        }
    )

    T = len(records)
    success = bool(info["success"])
    raw_fail = np.array([r["fail_now"] for r in records], dtype=np.float32)
    raw_prog = np.array([r["progress"] for r in records], dtype=np.float32)

    if success:
        t_prog = np.linspace(0.05, 1.0, T, dtype=np.float32)
        progress = np.maximum(raw_prog, 0.7 * t_prog)
        progress[-5:] = 1.0
        fail_horizon = np.zeros(T, dtype=np.float32)
        ep_return = (
            1.0
            - 1.5 * float(info["dist_place"])
            - 0.15 * min(int(info["table_hits"]), 5)
            - 0.02 * (smooth_pen_sum / max(T, 1))
        )
        sample_weight = float(np.clip(np.exp(1.5 * (ep_return - 0.75)), 0.7, 2.2))
    else:
        progress = raw_prog * 0.35
        fail_horizon = np.zeros(T, dtype=np.float32)
        f_idx = np.where(raw_fail > 0.5)[0]
        if len(f_idx) > 0:
            fail_horizon[max(0, int(f_idx[0]) - 16) :] = 1.0
        else:
            fail_horizon[max(0, T - 36) :] = 1.0
        ep_return = 0.0
        sample_weight = 0.0

    return {
        "top_rgb": np.stack([r["top_rgb"] for r in records], axis=0),
        "wrist_rgb": np.stack([r["wrist_rgb"] for r in records], axis=0),
        "proprio": np.stack([r["proprio"] for r in records], axis=0),
        "q_cmd": np.stack([r["q_cmd"] for r in records], axis=0),
        "grip_cmd": np.array([r["grip_cmd"] for r in records], dtype=np.float32),
        "coated_up": np.array([r["coated_up"] for r in records], dtype=np.float32),
        "progress": progress,
        "fail_horizon": fail_horizon,
        "success": success,
        "is_expert": 1.0 if success else 0.0,
        "sample_weight": sample_weight,
        "ep_return": ep_return,
        "start_face": info["start_face"],
        "tilt_deg": float(info["tilt_deg"]),
        "dist_place": float(info["dist_place"]),
        "table_hits": int(info["table_hits"]),
        "min_b4_mm": float(min_d_b4 * 1000.0),
        "ever_grasped": bool(ever_grasped),
        "ever_lifted": bool(info["ever_lifted"]),
        "steps": T,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR.parent / "checkpoints_v5" / "stage1_best.pt"))
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(CHECKPOINT_DIR.parent / "checkpoints_v5"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--rollouts-per-round", type=int, default=20)
    parser.add_argument("--finetune-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16, help="Microbatch size (safe alongside Isaac RTX)")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--dr-schedule", type=str, default="0.7,1.0,1.0,1.15,1.25", help="Per-round curriculum DR strengths")
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    dr_sched = [float(x) for x in args.dr_schedule.split(",")]
    while len(dr_sched) < args.rounds:
        dr_sched.append(dr_sched[-1])

    # Launch Isaac Sim FIRST so Kit initializes Vulkan/RTX/PhysX cleanly before PyTorch allocations
    from env.isaac_expert import IsaacBracketExpert
    from env.isaac_tabletop_env import IsaacPiperBracketEnv

    env = IsaacPiperBracketEnv(
        sim_cfg=SimConfig(img_size=192),
        dr_cfg=DRConfig(enabled=True, strength=dr_sched[0]),
        seed=args.seed,
        enable_overview=False,
        render_ticks=2,
    )
    expert = IsaacBracketExpert(env)

    import torch
    from torch.utils.data import DataLoader

    from data.dataset import GPUVisualAugmentor, InMemoryRolloutDataset, PiperJEPADataset
    from models.jepa_lewam import ModelConfig, PiPERLeWAM
    from models.losses import EppsPulleySIGReg, SADLLoss, compute_total_loss
    from models.mpc_controller import JEPAMPCController, MPCConfig
    from train.train_jepa import compute_goal_latent_template, save_checkpoint, set_seed, update_ema

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    mcfg = ModelConfig(**ckpt["model_cfg"])
    model = PiPERLeWAM(mcfg).to(device)
    model.load_state_dict(ckpt["ema_state"])
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    base_ds = PiperJEPADataset(Path(args.data_dir), split="train", chunk_len=mcfg.chunk_len)
    base_loader = DataLoader(
        base_ds,
        batch_size=args.batch_size // 2,
        shuffle=True,
        num_workers=0,  # Zero spawned subprocesses inside Isaac Sim Kit process!
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.vis_encoder.parameters() if p.requires_grad], "lr": 1.0e-5, "weight_decay": 0.02},
            {"params": model.qformer_proj.parameters(), "lr": 3.0e-5, "weight_decay": 0.02},
            {"params": model.predictor.parameters(), "lr": 4.0e-5, "weight_decay": 0.02},
            {"params": model.policy_dit.parameters(), "lr": 5.0e-5, "weight_decay": 0.02},
            {"params": model.heads.parameters(), "lr": 5.0e-5, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.95),
    )

    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2).to(device)

    online_buffer: List[Dict[str, Any]] = []
    best_sr = -1.0
    log_path = out_dir / "train_stage2_rl_log.jsonl"
    base_iter = iter(base_loader)
    t_start = time.time()

    try:
        for rnd in range(1, args.rounds + 1):
            cur_dr = dr_sched[rnd - 1]
            print(
                f"\n=== [Stage 2 Isaac RTX RL + HG-DAgger Round {rnd}/{args.rounds}] "
                f"Collecting {args.rollouts_per_round} closed-loop rollouts (DR={cur_dr}) ===",
                flush=True,
            )
            mpc_cfg = MPCConfig(
                num_candidates=16, ode_steps=8, lookahead_macro_steps=2, noise_steering_steps=0, exec_stride=8
            )
            ctrl = JEPAMPCController(
                ema_model, ckpt["action_stats"], ckpt["proprio_stats"], device, cfg=mpc_cfg
            )

            n_ok = 0
            n_ok_mZ, n_tot_mZ = 0, 0
            n_ok_pZ, n_tot_pZ = 0, 0
            n_grasp, n_lift = 0, 0
            min_b4_list: List[float] = []
            n_dagger = 0
            n_handoff = 0
            rnd_t0 = time.time()

            for ei in range(args.rollouts_per_round):
                face = "-Z" if ei % 2 == 0 else "+Z"
                ep_seed = args.seed * 1000 + rnd * 100 + ei
                ep = rollout_policy_episode(
                    env, ctrl, seed=ep_seed, face_up=face, dr_strength=cur_dr
                )
                online_buffer.append(ep)
                if face == "-Z":
                    n_tot_mZ += 1
                    n_ok_mZ += int(ep["success"])
                else:
                    n_tot_pZ += 1
                    n_ok_pZ += int(ep["success"])
                n_ok += int(ep["success"])
                n_grasp += int(ep["ever_grasped"])
                n_lift += int(ep["ever_lifted"])
                min_b4_list.append(ep["min_b4_mm"])

                if not ep["success"]:
                    # 1. Interactive HG-DAgger handoff from the policy's own visited visual error state!
                    ho_steps = [8, 14, 16, 20][ei % 4]
                    ho = expert.collect_dagger_handoff_episode(
                        ctrl,
                        seed=ep_seed,
                        face_up=face,
                        dr_strength=cur_dr,
                        handoff_steps=ho_steps,
                        add_noise=True,
                    )
                    if ho["success"] and len(ho["top_rgb"]) >= 20:
                        ho["sample_weight"] = 2.4
                        online_buffer.append(ho)
                        n_handoff += 1

                    # 2. Clean hard-seed full demonstration on the exact same failure seed
                    corr = expert.collect_episode(
                        mode="expert",
                        seed=ep_seed,
                        face_up=face,
                        dr_strength=cur_dr,
                        add_noise=True,
                    )
                    if corr["success"]:
                        corr["sample_weight"] = 1.6
                        online_buffer.append(corr)
                        n_dagger += 1

            sr = n_ok / max(args.rollouts_per_round, 1)
            mean_b4 = float(np.mean(min_b4_list)) if min_b4_list else 0.0
            print(
                f"[Round {rnd} Online Eval (DR={cur_dr})] Success: {n_ok}/{args.rollouts_per_round} ({sr*100:.1f}%) | "
                f"-Z Flip: {n_ok_mZ}/{n_tot_mZ} | +Z Direct: {n_ok_pZ}/{n_tot_pZ} | "
                f"meanMinB4={mean_b4:.1f}mm | Grasp={n_grasp}/{args.rollouts_per_round} | Lift={n_lift}/{args.rollouts_per_round} | "
                f"HG-DAgger={n_handoff}, expert={n_dagger} | buf={len(online_buffer)} ({time.time()-rnd_t0:.1f}s)",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "round": rnd,
                            "dr_strength": cur_dr,
                            "online_sr": sr,
                            "sr_minus_z": n_ok_mZ / max(n_tot_mZ, 1),
                            "sr_plus_z": n_ok_pZ / max(n_tot_pZ, 1),
                            "mean_min_b4_mm": mean_b4,
                            "grasp_rate": n_grasp / max(args.rollouts_per_round, 1),
                            "lift_rate": n_lift / max(args.rollouts_per_round, 1),
                            "handoff_added": n_handoff,
                            "dagger_added": n_dagger,
                            "buffer_eps": len(online_buffer),
                        }
                    )
                    + "\n"
                )

            # Weight best checkpoint preference toward DR >= 1.0 once reached
            eff_score = sr + (0.05 if cur_dr >= 1.0 else 0.0)
            if eff_score >= best_sr:
                best_sr = eff_score
                save_checkpoint(
                    out_dir / "stage2_best.pt",
                    model,
                    ema_model,
                    optimizer,
                    rnd * args.finetune_steps,
                    base_ds.meta,
                    mcfg,
                    {"round": rnd, "dr_strength": cur_dr, "online_sr": sr},
                )

            if len(online_buffer) > 260:
                online_buffer = online_buffer[-260:]

            online_ds = InMemoryRolloutDataset(
                online_buffer,
                prop_mean=base_ds.prop_mean,
                prop_std=base_ds.prop_std,
                act_scale=base_ds.act_scale,
                act_offset=base_ds.act_offset,
                chunk_len=mcfg.chunk_len,
            )
            online_loader = DataLoader(
                online_ds,
                batch_size=args.batch_size // 2,
                shuffle=True,
                num_workers=0,
                drop_last=True,
            )
            online_iter = iter(online_loader)

            print(
                f"  Finetuning {args.finetune_steps} mixed-replay steps (B={args.batch_size} x accum={args.grad_accum})...",
                flush=True,
            )
            model.train()
            running: Dict[str, list[float]] = {}
            optimizer.zero_grad(set_to_none=True)
            for st in range(1, args.finetune_steps + 1):
                for _acc in range(args.grad_accum):
                    try:
                        b_base = next(base_iter)
                    except StopIteration:
                        base_iter = iter(base_loader)
                        b_base = next(base_iter)
                    try:
                        b_onl = next(online_iter)
                    except StopIteration:
                        online_iter = iter(online_loader)
                        b_onl = next(online_iter)

                    batch = {
                        k: torch.cat([b_base[k], b_onl[k]], dim=0).to(device, non_blocking=True)
                        for k in b_base.keys()
                    }
                    top = batch["top_imgs"].float() / 255.0
                    wrist = batch["wrist_imgs"].float() / 255.0
                    batch["top_imgs"], batch["wrist_imgs"] = augmentor(top, wrist, strength=1.0)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, metrics = compute_total_loss(
                            model,
                            batch,
                            sigreg_fn,
                            sadl_fn,
                            step=10000 + st,
                            warmup_macro_detach_steps=0,
                            sharpen_rollout=True,
                            target_model=ema_model,
                        )
                        (loss / args.grad_accum).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema_model, model, 0.992)

                for k, v in metrics.items():
                    if k in ("b4_world_mm", "b4_wrist_mm") and v < 0:
                        continue
                    running.setdefault(k, []).append(v)
                if st % 100 == 0 or st == args.finetune_steps:
                    avg = {k: float(np.mean(vs)) for k, vs in running.items()}
                    running.clear()
                    print(
                        f"  [R{rnd} step {st:4d}/{args.finetune_steps}] tot={avg['total']:.3f} "
                        f"fm={avg['fm']:.3f} jepa_m={avg['jepa_macro']:.3f} "
                        f"b4W={avg.get('b4_world_mm',-1):.1f}mm b4Wr={avg.get('b4_wrist_mm',-1):.1f}mm "
                        f"ori={avg['ori_acc']*100:.1f}% sig={avg['sigreg']:.2f}",
                        flush=True,
                    )

            compute_goal_latent_template(ema_model, base_ds, device)
            torch.cuda.empty_cache()
            gc.collect()

        # Final post-finetuning verification evaluation at DR=1.0
        print("\n=== [Stage 2 Final Online Check (DR=1.0)] ===", flush=True)
        ctrl_final = JEPAMPCController(
            ema_model,
            ckpt["action_stats"],
            ckpt["proprio_stats"],
            device,
            cfg=MPCConfig(num_candidates=20, ode_steps=8, lookahead_macro_steps=2, exec_stride=8),
        )
        n_ok_f, n_ok_f_mZ, n_ok_f_pZ = 0, 0, 0
        final_b4 = []
        for ei in range(args.rollouts_per_round):
            face = "-Z" if ei % 2 == 0 else "+Z"
            ep = rollout_policy_episode(
                env, ctrl_final, seed=args.seed * 1000 + 999 + ei, face_up=face, dr_strength=1.0
            )
            n_ok_f += int(ep["success"])
            final_b4.append(ep["min_b4_mm"])
            if face == "-Z":
                n_ok_f_mZ += int(ep["success"])
            else:
                n_ok_f_pZ += int(ep["success"])
        sr_f = n_ok_f / max(args.rollouts_per_round, 1)
        print(
            f"[Stage 2 Final Online Check (DR=1.0)] Success: {n_ok_f}/{args.rollouts_per_round} ({sr_f*100:.1f}%) | "
            f"-Z Flip: {n_ok_f_mZ}/{args.rollouts_per_round//2} | +Z Direct: {n_ok_f_pZ}/{args.rollouts_per_round//2} | "
            f"meanMinB4={float(np.mean(final_b4)):.1f}mm",
            flush=True,
        )

        save_checkpoint(
            out_dir / "stage2_final.pt",
            model,
            ema_model,
            optimizer,
            args.rounds * args.finetune_steps,
            base_ds.meta,
            mcfg,
            {"final_online_sr": sr_f},
        )
        if (sr_f + 0.05) >= best_sr:
            save_checkpoint(
                out_dir / "stage2_best.pt",
                model,
                ema_model,
                optimizer,
                args.rounds * args.finetune_steps,
                base_ds.meta,
                mcfg,
                {"final_online_sr": sr_f},
            )
    finally:
        env.close()
    print(f"[Stage 2] Complete in {(time.time()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
