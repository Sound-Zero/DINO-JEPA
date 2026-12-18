"""Fast 12-episode closed-loop verification of PiPER-DINO-JEPA in Isaac Sim 4.5 RTX."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import DRConfig, EVAL_DIR, OUTPUTS_DIR, SimConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(OUTPUTS_DIR / "checkpoints_v4" / "stage1_best.pt"))
    parser.add_argument("--tag", type=str, default="v4")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=6)
    args = parser.parse_args()

    from env.isaac_tabletop_env import IsaacPiperBracketEnv

    env = IsaacPiperBracketEnv(
        sim_cfg=SimConfig(img_size=192),
        dr_cfg=DRConfig(enabled=True, strength=1.0),
        seed=60000,
        enable_overview=True,
        render_ticks=2,
    )

    import torch
    from models.jepa_lewam import ModelConfig, PiPERLeWAM
    from models.mpc_controller import JEPAMPCController, MPCConfig

    device = torch.device("cuda")
    ckpt_p = Path(args.ckpt)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_cfg"])
    model = PiPERLeWAM(mcfg).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()
    print(f"[{args.tag}-check] Loaded {ckpt_p} (step={ckpt['step']}, stride={args.stride})", flush=True)

    def run_ep(label, policy_only, dr_s, face, seed, save_story=False):
        ctrl = JEPAMPCController(
            model,
            ckpt["action_stats"],
            ckpt["proprio_stats"],
            device,
            cfg=MPCConfig(
                num_candidates=1 if policy_only else 20,
                policy_only=policy_only,
                exec_stride=args.stride,
                ode_steps=8,
                lookahead_macro_steps=2,
            ),
        )
        obs, info = env.reset(seed=seed, face_up=face, dr_strength=dr_s)
        ctrl.reset()

        min_d_b4 = 999.0
        max_com_z = 0.0
        ever_grasped = False
        max_coated_cos = -2.0
        frames = []
        chunk = None
        cidx = args.stride
        q_anchor = obs["proprio"][:6].astype(np.float64)
        diag = {}
        init_cup = None

        for step in range(145):
            obs_diag = ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
            if chunk is None or cidx >= args.stride:
                chunk, diag = ctrl.plan(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True)
                cidx = 0
                q_anchor = obs["proprio"][:6].astype(np.float64)
                if init_cup is None:
                    init_cup = diag["cur_coated_up"]
            else:
                diag.update(obs_diag)

            if save_story and step in (0, 20, 40, 65, 90, 115):
                frames.append((step, obs["top_rgb"].copy(), obs["wrist_rgb"].copy(), dict(info), dict(diag)))

            orig, R_b, com_w = env.get_bracket_pose()
            tcp, _ = env.get_tcp_pose()
            b4_w = orig + R_b @ np.array(env.sim_cfg.grasp_b4r_minus_z if face == "-Z" else env.sim_cfg.grasp_b4r_plus_z)
            min_d_b4 = min(min_d_b4, float(np.linalg.norm(tcp - b4_w)))
            max_com_z = max(max_com_z, float(com_w[2]))
            ever_grasped = ever_grasped or bool(info["grasped"])
            max_coated_cos = max(max_coated_cos, float(info["coated_cos"]))

            q_cmd = np.clip(q_anchor + chunk[cidx, :6], env.arm_ll, env.arm_ul)
            g_cmd = float(np.clip(chunk[cidx, 6], 0.0, 1.0))
            cidx += 1
            obs, _, terminated, truncated, info = env.step(q_cmd, g_cmd, add_noise=(dr_s > 0.0))
            if terminated or truncated:
                break

        print(
            f"  [{label:16s}] face={face} dr={dr_s} seed={seed} | ok={str(info['success']):5s} | "
            f"P(up0)={init_cup:.2f} | minB4={min_d_b4*1000:4.1f}mm | grasp={int(ever_grasped)} | "
            f"maxZ={max_com_z*1000:5.1f}mm | endCos={info['coated_cos']:+.2f} | "
            f"dist={info['dist_place']*100:4.1f}cm | steps={info['step']:3d} | hits={info['table_hits']}",
            flush=True,
        )
        if save_story and frames:
            W = 192
            canvas = Image.new("RGB", (W * len(frames), W * 2 + 24), (20, 22, 26))
            draw = ImageDraw.Draw(canvas)
            for i, (st, top, wr, inf, dg) in enumerate(frames):
                canvas.paste(Image.fromarray(top), (i * W, 0))
                canvas.paste(Image.fromarray(wr), (i * W, W))
                draw.text((i * W + 4, 2 * W + 4), f"t={st} g={int(inf['grasped'])} v={dg.get('cur_val',0):.2f} u={dg.get('cur_coated_up',0):.2f}", fill=(230, 230, 230))
            EVAL_DIR.mkdir(parents=True, exist_ok=True)
            canvas.save(EVAL_DIR / f"{args.tag}_check_{label}_{face}_{seed}.png")
        return bool(info["success"])

    try:
        for mode_lbl, p_only in [(f"{args.tag}_mpc20", False), (f"{args.tag}_policy", True)]:
            oks = []
            for i in range(args.episodes):
                face = "-Z" if i % 2 == 0 else "+Z"
                dr_s = 0.0 if i < 2 else 1.0
                oks.append(run_ep(mode_lbl, p_only, dr_s, face, 51000 + i * 13, save_story=(mode_lbl == f"{args.tag}_mpc20" and i < 4)))
            print(f"==> [{mode_lbl}] Summary: {sum(oks)}/{len(oks)} PASS ({100*sum(oks)/len(oks):.1f}%)\n", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
