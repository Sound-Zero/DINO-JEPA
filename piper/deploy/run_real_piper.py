"""Real-Robot 10 Hz Deployment Runner for AgileX PiPER + Dual RealSense D435.

Automatically handles BOTH local desktop (OpenCV GUI) AND SSH / headless terminals (live browser
preview at http://<HOST_IP>:8765/ + terminal telemetry — NEVER crashes on missing $DISPLAY!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from check_camera_alignment import close_cam, open_camera, read_cam
from inference import DeployConfig, PiperJEPAInference
from web_preview import LiveWebPreview


class PiperSDKAdapter:
    """Thin adapter around AgileX official `piper_sdk` (`C_PiperInterface_V2`)."""

    RAD_TO_MDEG = 180.0 / math.pi * 1000.0
    MDEG_TO_RAD = math.pi / 180.0 / 1000.0

    def __init__(self, can_name: str = "can0", dry_run: bool = True, speed_pct: int = 30):
        self.can_name = can_name
        self.dry_run = dry_run
        self.speed_pct = int(np.clip(speed_pct, 5, 100))
        self.piper = None
        self._last_q = np.array([0.0, 0.55, -0.95, 0.0, 0.85, 0.0], dtype=np.float64)
        self._last_t = time.perf_counter()

        from piper_sdk import C_PiperInterface_V2

        self.piper = C_PiperInterface_V2(can_name)
        self.piper.ConnectPort()
        time.sleep(0.25)

        if not dry_run:
            t_wait = time.time()
            while not self.piper.EnablePiper():
                time.sleep(0.02)
                if time.time() - t_wait > 5.0:
                    raise TimeoutError(f"Failed to enable PiPER on {can_name} within 5s")
            self.piper.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)
            self.piper.GripperCtrl(50000, 1000, 0x01, 0)
            time.sleep(0.2)
            print(f"[piper] LIVE mode enabled on {can_name} (speed={self.speed_pct}%)", flush=True)
        else:
            print(f"[piper] DRY-RUN mode on {can_name} (READ-ONLY CAN feedback, ZERO motion commands sent!)", flush=True)

        q_init, _, _ = self.read_state()
        self._last_q = q_init.copy()

    def read_state(self) -> Tuple[np.ndarray, np.ndarray, float]:
        now = time.perf_counter()
        dt = max(now - self._last_t, 1e-3)
        jm = self.piper.GetArmJointMsgs().joint_state
        q = np.array(
            [jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=np.float64
        ) * self.MDEG_TO_RAD
        qd = (q - self._last_q) / dt
        self._last_q = q.copy()
        self._last_t = now

        gm = self.piper.GetArmGripperMsgs().gripper_state
        grip_width_m = float(np.clip(gm.grippers_angle * 1e-6, 0.0, 0.100))
        return q, qd, grip_width_m

    def send_command(self, q_rad: np.ndarray, grip_width_m: float, grip_effort: int = 1200):
        if self.dry_run:
            return
        j_mdeg = [int(round(float(x) * self.RAD_TO_MDEG)) for x in q_rad]
        g_um = int(round(float(np.clip(grip_width_m, 0.0, 0.068)) * 1e6))
        self.piper.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)
        self.piper.JointCtrl(*j_mdeg)
        self.piper.GripperCtrl(g_um, int(grip_effort), 0x01, 0)

    def move_smooth_to(self, q_target: np.ndarray, grip_width_m: float = 0.050, duration_s: float = 2.5):
        if self.dry_run:
            print(f"[piper] (dry-run) skipping move_smooth_to({np.round(q_target, 3)})", flush=True)
            return
        q0, _, _ = self.read_state()
        steps = max(1, int(round(duration_s * 20.0)))
        for k in range(1, steps + 1):
            a = k / steps
            q_interp = (1.0 - a) * q0 + a * q_target
            self.send_command(q_interp, grip_width_m)
            time.sleep(0.05)

    def safe_stop(self):
        if not self.dry_run and self.piper is not None:
            try:
                self.piper.MotionCtrl_1(0x01, 0, 0)
            except Exception:
                pass


def main():
    import cv2

    parser = argparse.ArgumentParser(description="Run PiPER-DINO-JEPA v5 on real AgileX PiPER.")
    parser.add_argument("--can", type=str, default="can0", help="CAN interface (can0 / can1)")
    parser.add_argument("--dry-run", action="store_true", help="Read live cameras & CAN state, compute actions, ZERO motion")
    parser.add_argument("--headless", action="store_true", help="Force no OpenCV X11 window (auto-enabled if $DISPLAY unset)")
    parser.add_argument("--port", type=int, default=8765, help="Live browser MJPEG HUD port (0 to disable)")
    parser.add_argument("--auto-start", action="store_true", help="Skip interactive Enter prompt and run 1 episode")
    parser.add_argument("--top-serial", type=str, default="", help="RealSense D435 serial for Overhead RGB")
    parser.add_argument("--top-cam", type=int, default=-1, help="Optional OpenCV index for Overhead if not RealSense")
    parser.add_argument("--wrist-serial", type=str, default="", help="RealSense D435 serial for Wrist RGB")
    parser.add_argument("--wrist-cv-idx", type=int, default=-1, help="Optional OpenCV index instead of pyrealsense2")
    parser.add_argument("--top-rot", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--wrist-rot", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--mode", type=str, default="mpc", choices=["mpc", "policy"], help="mpc (K=20) or policy (K=1)")
    parser.add_argument("--max-dq", type=float, default=0.12, help="Safety max delta-q per 10Hz step in rad (default 0.12)")
    parser.add_argument("--speed-pct", type=int, default=30, help="PiPER SDK joint speed percent (5-100)")
    parser.add_argument("--max-steps", type=int, default=160, help="Max 10 Hz steps per episode (16.0 s)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-dir", type=str, default=str(PKG_ROOT / "real_logs"))
    args = parser.parse_args()

    use_gui = (not args.headless) and bool(os.environ.get("DISPLAY"))
    if not use_gui:
        print("[run] Headless/SSH terminal detected (no $DISPLAY) — OpenCV X11 window disabled (using terminal + Web HUD).", flush=True)

    cfg = DeployConfig(
        device=args.device,
        policy_only=(args.mode == "policy"),
        exec_stride=8,
        max_dq_per_step_rad=args.max_dq,
        input_is_bgr=True,
        top_rot_cw_deg=args.top_rot,
        wrist_rot_cw_deg=args.wrist_rot,
    )
    engine = PiperJEPAInference(cfg)
    robot = PiperSDKAdapter(can_name=args.can, dry_run=args.dry_run, speed_pct=args.speed_pct)

    web = None
    if args.port > 0:
        web = LiveWebPreview(port=args.port, title=f"PiPER-DINO-JEPA v5 ({args.can}, mode={args.mode}, dry={args.dry_run})")
        web.start()

    cap_top = open_camera(serial="" if args.top_cam >= 0 else args.top_serial, cv_idx=args.top_cam)
    cap_wr = open_camera(serial="" if args.wrist_cv_idx >= 0 else args.wrist_serial, cv_idx=args.wrist_cv_idx)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ep_id = 0

    try:
        while True:
            ep_id += 1
            print(f"\n=== Episode {ep_id} (can={args.can}, mode={args.mode}, dry_run={args.dry_run}) ===", flush=True)
            robot.move_smooth_to(engine.q_home_rad, grip_width_m=0.050, duration_s=2.5)
            engine.reset()
            if not args.auto_start:
                inp = input("Place bracket in right pickup zone, press [Enter] to start (or type 'q' to quit): ").strip().lower()
                if inp == "q":
                    break

            ep_log = []
            dt_target = 0.10  # 10 Hz exact training cadence
            print("[run] Running closed-loop 10 Hz control... Press Ctrl+C to emergency-stop.", flush=True)
            for step in range(args.max_steps):
                t_loop = time.perf_counter()
                top_bgr = read_cam(cap_top)
                wr_bgr = read_cam(cap_wr)
                q_cur, qd_cur, g_cur_m = robot.read_state()

                q_cmd, g_cmd_m, diag = engine.step_control(top_bgr, wr_bgr, q_cur, qd_cur, g_cur_m)
                robot.send_command(q_cmd, g_cmd_m)

                ep_log.append(
                    {
                        "step": step,
                        "q_cur": q_cur.tolist(),
                        "q_cmd": q_cmd.tolist(),
                        "g_cur_mm": g_cur_m * 1000.0,
                        "g_cmd_mm": g_cmd_m * 1000.0,
                        "cur_coated_up": diag["cur_coated_up"],
                        "cur_val": diag["cur_val"],
                        "cur_fail": diag["cur_fail"],
                        "best_score": diag.get("best_score", 0.0),
                        "step_ms": diag["step_ms"],
                        "replanned": diag["replanned"],
                    }
                )
                if step == 0 or diag["replanned"] or step == args.max_steps - 1:
                    print(
                        f"  [st={step:3d}] replan={int(diag['replanned'])} | P(up)={diag['cur_coated_up']:.2f} "
                        f"V={diag['cur_val']:.2f} fail={diag['cur_fail']:.2f} | "
                        f"g_cmd={g_cmd_m*1000:4.1f}mm | q_cmd={np.round(q_cmd, 3).tolist()} | {diag['step_ms']:.1f}ms",
                        flush=True,
                    )

                if web is not None or use_gui:
                    top_s = cv2.resize(top_bgr, (280, 280))
                    wr_s = cv2.resize(wr_bgr, (280, 280))
                    hud = np.concatenate([top_s, wr_s], axis=1)
                    cv2.rectangle(hud, (0, 0), (560, 28), (18, 20, 24), -1)
                    cv2.putText(
                        hud,
                        f"st={step:3d} P(up)={diag['cur_coated_up']:.2f} V={diag['cur_val']:.2f} fail={diag['cur_fail']:.2f} g={g_cmd_m*1000:2.0f}mm ({diag['step_ms']:.0f}ms)",
                        (6, 19),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (80, 255, 140),
                        1,
                    )
                    if web is not None:
                        web.update(hud)
                    if use_gui:
                        cv2.imshow("PiPER-DINO-JEPA v5 Live Control ([q] to stop episode)", hud)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            print("[run] Episode stopped by operator.", flush=True)
                            break

                remain = dt_target - (time.perf_counter() - t_loop)
                if remain > 0.0:
                    time.sleep(remain)

            out_log = log_dir / f"episode_{ep_id:03d}.json"
            out_log.write_text(json.dumps(ep_log, indent=2), encoding="utf-8")
            print(f"[run] Episode {ep_id} finished ({len(ep_log)} steps). Saved log -> {out_log}", flush=True)
            if args.auto_start:
                break
    except KeyboardInterrupt:
        print("\n[run] Interrupted by operator (Ctrl+C).", flush=True)
    finally:
        robot.safe_stop()
        if web is not None:
            web.stop()
        close_cam(cap_top)
        close_cam(cap_wr)
        if use_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
