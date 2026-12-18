"""Live Tkinter RTX Viewer to watch the trained PiPER-LeWAM JEPA model operate in Isaac Sim 4.5.
(Avoids native Kit Vulkan GUI crashes by reading offscreen RTX frames into a lightweight Tk window.)
"""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk

sys.modules["triton"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.config import CHECKPOINT_DIR, DRConfig, SimConfig
from eval.evaluate import compose_video_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(CHECKPOINT_DIR.parent / "checkpoints_v5" / "stage2_best.pt"))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--dr", type=float, default=1.0)
    parser.add_argument("--face", type=str, default="alt", choices=["alt", "-Z", "+Z"])
    args = parser.parse_args()

    from env.isaac_tabletop_env import IsaacPiperBracketEnv

    env = IsaacPiperBracketEnv(
        sim_cfg=SimConfig(img_size=192),
        dr_cfg=DRConfig(enabled=(args.dr > 0), strength=args.dr),
        seed=9000,
        enable_overview=True,
        render_ticks=2,
    )

    import torch
    from models.jepa_lewam import ModelConfig, PiPERLeWAM
    from models.mpc_controller import JEPAMPCController, MPCConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        ckpt_path = CHECKPOINT_DIR.parent / "checkpoints_v5" / "stage1_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_cfg"])
    model = PiPERLeWAM(mcfg).to(device)
    model.load_state_dict(ckpt["ema_state"])
    model.eval()

    ctrl = JEPAMPCController(
        model,
        ckpt["action_stats"],
        ckpt["proprio_stats"],
        device,
        cfg=MPCConfig(num_candidates=24, ode_steps=6, lookahead_macro_steps=2),
    )

    root = tk.Tk()
    root.title("PiPER-LeWAM JEPA | Isaac Sim 4.5 RTX Live Demo")
    panel = tk.Label(root)
    panel.pack()
    closed = {"v": False}
    root.protocol("WM_DELETE_WINDOW", lambda: (closed.__setitem__("v", True), root.destroy()))

    try:
        for ei in range(args.episodes):
            if closed["v"]:
                break
            face = ("-Z" if ei % 2 == 0 else "+Z") if args.face == "alt" else args.face
            obs, info = env.reset(seed=9000 + ei, face_up=face, dr_strength=args.dr)
            ctrl.reset()
            chunk = None
            cidx = ctrl.cfg.exec_stride
            q_anchor = obs["proprio"][:6].astype(np.float64)
            diag = {}

            for _ in range(env.sim_cfg.max_episode_steps):
                if closed["v"]:
                    break
                obs_diag = ctrl.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
                if chunk is None or cidx >= ctrl.cfg.exec_stride:
                    chunk, diag = ctrl.plan(
                        obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
                    )
                    cidx = 0
                    q_anchor = obs["proprio"][:6].astype(np.float64)
                else:
                    diag.update(obs_diag)

                ov = env.render_overview(480, 360)
                frame = compose_video_frame(ov, obs["top_rgb"], obs["wrist_rgb"], info, diag, f"Live Demo ep{ei+1}")
                tk_img = ImageTk.PhotoImage(Image.fromarray(frame))
                panel.configure(image=tk_img)
                panel.image = tk_img
                root.update()

                q_cmd = np.clip(q_anchor + chunk[cidx, :6], env.arm_ll, env.arm_ul)
                g_cmd = float(np.clip(chunk[cidx, 6], 0.0, 1.0))
                cidx += 1
                obs, _, terminated, truncated, info = env.step(q_cmd, g_cmd, add_noise=False)
                if terminated or truncated:
                    break
            print(
                f"[Live ep {ei+1}] face={face} -> {'SUCCESS' if info['success'] else 'FAIL'} "
                f"(tilt={info['tilt_deg']:.1f}deg, dist={info['dist_place']*100:.1f}cm)",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
