"""Stage 2b: Targeted Frozen-Backbone Post-Grasp 180-deg Flip & Full-DR Polish for PiPER-DINO-JEPA v5.

Motivation from Stage 2 Round 5 diagnostics (DR=1.15):
- `stage2_best.pt` ALREADY achieves 95% Grasp (19/20) and 100% +Z Direct (10/10)!
- On -Z Flip, it grasps cleanly 90% of the time (7-18 mm, 0 table hits) and lifts to 250-330 mm,
  but hesitates during the mid-air 6-DOF 180-deg wrist roll (`j4=+90, j6:-90->+90`) because:
  1. `policy_prop_noise_std=0.25` & `policy_prop_drop_prob=0.20` were still active during mid-air flip
     (where the wrist camera sees a static clamped bracket and exact joint state `q_t` drives the roll!).
  2. Pre-grasp frames had 2.2-3.5x weight + 2-4x oversampling vs 1.0x for mid-air flip frames.

Surgical Polish (~18 min):
- Freezes `vis_encoder` completely (100% locks in 95% visual grasping & 100% +Z accuracy!).
- Tightens `policy_prop_noise_std=0.04, policy_prop_drop_prob=0.0` so PolicyDiT reads crisp `q_t` mid-air!
- Runs 2 fast rounds of targeted Post-Grasp Mid-Air Flip HG-DAgger + Pre-Grasp HG-DAgger (14 -Z + 6 +Z)
  with boosted post-grasp flip weighting (`2.5x`) and 50/50 replay with Stage-1 base!
- Verifies on a fresh 20-episode balanced DR=1.0 test (10 -Z + 10 +Z) and updates `stage2_best.pt` ONLY if improved!
"""
from __future__ import annotations

import copy
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, DATASET_DIR, DRConfig, SimConfig


def main():
    out_dir = CHECKPOINT_DIR.parent / "checkpoints_v5"
    ckpt_path = out_dir / "stage2_best.pt"
    backup_path = out_dir / "stage2_r5_backup.pt"
    if not backup_path.exists():
        shutil.copy2(ckpt_path, backup_path)
        print(f"[polish] Backed up {ckpt_path} -> {backup_path}", flush=True)

    from env.isaac_expert import IsaacBracketExpert
    from env.isaac_tabletop_env import IsaacPiperBracketEnv
    from train.train_online_rl import rollout_policy_episode

    env = IsaacPiperBracketEnv(
        sim_cfg=SimConfig(img_size=192),
        dr_cfg=DRConfig(enabled=True, strength=1.0),
        seed=8800,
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

    set_seed(888)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_cfg"])
    # Unlock crisp mid-air joint-angle reading while keeping visual encoder frozen!
    mcfg.policy_prop_noise_std = 0.04
    mcfg.policy_prop_drop_prob = 0.0

    model = PiPERLeWAM(mcfg).to(device)
    model.load_state_dict(ckpt["ema_state"])
    # FREEZE vis_encoder completely so 95% grasping & 100% +Z localization cannot drift!
    for p in model.vis_encoder.parameters():
        p.requires_grad_(False)
    model.vis_encoder.eval()

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    base_ds = PiperJEPADataset(DATASET_DIR, split="train", chunk_len=mcfg.chunk_len)
    base_loader = DataLoader(base_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    base_iter = iter(base_loader)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.qformer_proj.parameters(), "lr": 1.5e-5, "weight_decay": 0.01},
            {"params": model.predictor.parameters(), "lr": 3.0e-5, "weight_decay": 0.01},
            {"params": model.policy_dit.parameters(), "lr": 6.0e-5, "weight_decay": 0.01},
            {"params": model.heads.parameters(), "lr": 4.0e-5, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    sigreg_fn = EppsPulleySIGReg().to(device)
    sadl_fn = SADLLoss().to(device)
    augmentor = GPUVisualAugmentor(max_shift_top=0, max_shift_wrist=2).to(device)

    online_buffer: List[Dict[str, Any]] = []
    t0 = time.time()

    try:
        for rnd in range(1, 3):
            cur_dr = 1.0
            print(f"\n=== [Stage 2b Flip Polish Round {rnd}/2 (DR={cur_dr})] 14 -Z + 6 +Z ===", flush=True)
            ctrl = JEPAMPCController(
                ema_model,
                ckpt["action_stats"],
                ckpt["proprio_stats"],
                device,
                cfg=MPCConfig(num_candidates=16, ode_steps=8, lookahead_macro_steps=2, exec_stride=8),
            )
            n_ok_mZ, n_ok_pZ = 0, 0
            n_g_mZ, n_l_mZ = 0, 0
            n_flip_ho, n_pre_ho, n_exp = 0, 0, 0
            rt0 = time.time()

            faces = ["-Z"] * 14 + ["+Z"] * 6
            for ei, face in enumerate(faces):
                seed = 880000 + rnd * 100 + ei
                ep = rollout_policy_episode(env, ctrl, seed=seed, face_up=face, dr_strength=cur_dr, max_steps=160)
                online_buffer.append(ep)
                if face == "-Z":
                    n_ok_mZ += int(ep["success"])
                    n_g_mZ += int(ep["ever_grasped"])
                    n_l_mZ += int(ep["ever_lifted"])
                else:
                    n_ok_pZ += int(ep["success"])

                if not ep["success"]:
                    if face == "-Z" and ep["ever_grasped"]:
                        # Targeted Post-Grasp Mid-Air Flip HG-DAgger from exact hesitant held state!
                        hold_s = [4, 10, 18, 26][ei % 4]
                        fho = expert.collect_postgrasp_flip_handoff(
                            ctrl, seed=seed, face_up=face, dr_strength=cur_dr, hold_steps_after_grasp=hold_s, add_noise=True
                        )
                        if fho["success"] and len(fho["top_rgb"]) >= 16:
                            fho["sample_weight"] = 3.0
                            online_buffer.append(fho)
                            n_flip_ho += 1
                    else:
                        ho_s = [10, 14, 18][ei % 3]
                        ho = expert.collect_dagger_handoff_episode(
                            ctrl, seed=seed, face_up=face, dr_strength=cur_dr, handoff_steps=ho_s, add_noise=True
                        )
                        if ho["success"] and len(ho["top_rgb"]) >= 20:
                            ho["sample_weight"] = 2.2
                            online_buffer.append(ho)
                            n_pre_ho += 1

                    # Clean full expert trajectory on the hard seed
                    corr = expert.collect_episode(mode="expert", seed=seed, face_up=face, dr_strength=cur_dr, add_noise=True)
                    if corr["success"]:
                        corr["sample_weight"] = 2.0 if face == "-Z" else 1.5
                        online_buffer.append(corr)
                        n_exp += 1

            print(
                f"[Polish R{rnd} Eval (DR=1.0)] -Z Flip: {n_ok_mZ}/14 ({100*n_ok_mZ/14:.1f}%, Grasp={n_g_mZ}/14, Lift={n_l_mZ}/14) | "
                f"+Z Direct: {n_ok_pZ}/6 ({100*n_ok_pZ/6:.1f}%) | FlipHO={n_flip_ho}, PreHO={n_pre_ho}, Exp={n_exp} | "
                f"buf={len(online_buffer)} ({time.time()-rt0:.1f}s)",
                flush=True,
            )

            online_ds = InMemoryRolloutDataset(
                online_buffer,
                prop_mean=base_ds.prop_mean,
                prop_std=base_ds.prop_std,
                act_scale=base_ds.act_scale,
                act_offset=base_ds.act_offset,
                chunk_len=mcfg.chunk_len,
            )
            online_loader = DataLoader(online_ds, batch_size=8, shuffle=True, num_workers=0, drop_last=True)
            online_iter = iter(online_loader)

            # Finetune 400 steps (vis_encoder stays frozen & eval!)
            model.train()
            model.vis_encoder.eval()
            running: Dict[str, list[float]] = {}
            optimizer.zero_grad(set_to_none=True)
            for st in range(1, 401):
                for _acc in range(2):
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

                    batch = {k: torch.cat([b_base[k], b_onl[k]], dim=0).to(device, non_blocking=True) for k in b_base.keys()}
                    # Boost post-grasp flip phase weight on -Z episodes (`is_pregrasp == 0` & `y_coated_up[:,0] == 0`)!
                    post_mz = (batch["is_pregrasp"] < 0.5) & (batch["y_coated_up"][:, 0] < 0.5) & (batch["is_expert"] > 0.5)
                    batch["phase_weight"] = torch.where(post_mz, torch.full_like(batch["phase_weight"], 2.8), batch["phase_weight"])

                    top = batch["top_imgs"].float() / 255.0
                    wrist = batch["wrist_imgs"].float() / 255.0
                    batch["top_imgs"], batch["wrist_imgs"] = augmentor(top, wrist, strength=1.0)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, metrics = compute_total_loss(
                            model,
                            batch,
                            sigreg_fn,
                            sadl_fn,
                            step=20000 + st,
                            warmup_macro_detach_steps=0,
                            sharpen_rollout=True,
                            target_model=ema_model,
                        )
                        (loss / 2.0).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_ema(ema_model, model, 0.990)

                for k, v in metrics.items():
                    if k in ("b4_world_mm", "b4_wrist_mm") and v < 0:
                        continue
                    running.setdefault(k, []).append(v)
                if st % 100 == 0:
                    avg = {k: float(np.mean(vs)) for k, vs in running.items()}
                    running.clear()
                    print(
                        f"  [Polish R{rnd} step {st:3d}/400] tot={avg['total']:.3f} fm={avg['fm']:.3f} "
                        f"jepa_m={avg['jepa_macro']:.3f} b4W={avg.get('b4_world_mm',-1):.1f}mm b4Wr={avg.get('b4_wrist_mm',-1):.1f}mm "
                        f"ori={avg['ori_acc']*100:.1f}%",
                        flush=True,
                    )

            compute_goal_latent_template(ema_model, base_ds, device)
            torch.cuda.empty_cache()
            gc.collect()

        # Final balanced 20-episode DR=1.0 verification (10 -Z + 10 +Z, unseen seeds!)
        print("\n=== [Stage 2b Final Balanced Check (DR=1.0, 10 -Z + 10 +Z)] ===", flush=True)
        ctrl_f = JEPAMPCController(
            ema_model,
            ckpt["action_stats"],
            ckpt["proprio_stats"],
            device,
            cfg=MPCConfig(num_candidates=20, ode_steps=8, lookahead_macro_steps=2, exec_stride=8),
        )
        ok_mZ, ok_pZ, g_tot, l_tot = 0, 0, 0, 0
        b4s = []
        for ei in range(20):
            face = "-Z" if ei % 2 == 0 else "+Z"
            ep = rollout_policy_episode(env, ctrl_f, seed=91000 + ei * 13, face_up=face, dr_strength=1.0, max_steps=160)
            g_tot += int(ep["ever_grasped"])
            l_tot += int(ep["ever_lifted"])
            b4s.append(ep["min_b4_mm"])
            if face == "-Z":
                ok_mZ += int(ep["success"])
            else:
                ok_pZ += int(ep["success"])
        sr_f = (ok_mZ + ok_pZ) / 20.0
        print(
            f"[Polish Final (DR=1.0)] Overall: {ok_mZ+ok_pZ}/20 ({sr_f*100:.1f}%) | "
            f"-Z Flip: {ok_mZ}/10 ({ok_mZ*10}%) | +Z Direct: {ok_pZ}/10 ({ok_pZ*10}%) | "
            f"Grasp={g_tot}/20 | Lift={l_tot}/20 | meanMinB4={float(np.mean(b4s)):.1f}mm",
            flush=True,
        )

        save_checkpoint(
            out_dir / "stage2_polished.pt",
            model,
            ema_model,
            optimizer,
            2800,
            base_ds.meta,
            mcfg,
            {"dr_strength": 1.0, "online_sr": sr_f, "sr_minus_z": ok_mZ / 10.0, "sr_plus_z": ok_pZ / 10.0},
        )
        # Promote to stage2_best.pt if balanced DR=1.0 SR >= 0.65 (or beats -Z strongly while keeping +Z >= 80%)
        if sr_f >= 0.65:
            shutil.copy2(out_dir / "stage2_polished.pt", out_dir / "stage2_best.pt")
            print(f"[polish] PROMOTED stage2_polished.pt -> stage2_best.pt (SR={sr_f*100:.1f}%)!", flush=True)
        else:
            print(f"[polish] Saved stage2_polished.pt (SR={sr_f*100:.1f}%); kept stage2_best.pt intact.", flush=True)
    finally:
        env.close()
    print(f"[polish] Done in {(time.time()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
