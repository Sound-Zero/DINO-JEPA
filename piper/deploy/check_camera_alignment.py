"""Live Real-Camera Alignment & Perception Verifier (ZERO Robot Motion!).

Works BOTH on local desktop (OpenCV GUI) AND over SSH / headless terminals (auto-launches live
browser preview at http://<HOST_IP>:8765/ with rotation buttons + terminal readout!).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from inference import DeployConfig, PiperJEPAInference
from web_preview import LiveWebPreview


def open_camera(serial: str = "", cv_idx: int = -1, width: int = 640, height: int = 480):
    """Open either an Intel RealSense D435 (by serial) or an OpenCV VideoCapture camera."""
    if cv_idx >= 0 and not serial:
        import cv2

        cap = cv2.VideoCapture(cv_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return ("cv2", cap)

    import pyrealsense2 as rs

    pipe = rs.pipeline()
    last_err = None
    for fps in (30, 15):
        try:
            rs_cfg = rs.config()
            if serial:
                rs_cfg.enable_device(serial)
            rs_cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            pipe.start(rs_cfg)
            for _ in range(5):
                pipe.wait_for_frames(2000)
            return ("rs", pipe)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to open RealSense serial={serial!r}: {last_err}")


def open_wrist_d435(serial: str = "", fallback_index: int = -1):
    return open_camera(serial=serial, cv_idx=fallback_index)


def read_cam(cam_obj):
    kind, handle = cam_obj
    if kind == "cv2":
        ok, frame = handle.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from OpenCV camera")
        return frame
    frames = handle.wait_for_frames(2000)
    color = frames.get_color_frame()
    if not color:
        raise RuntimeError("Failed to read color frame from RealSense D435")
    return np.asanyarray(color.get_data())


def close_cam(cam_obj):
    kind, handle = cam_obj
    if kind == "cv2":
        handle.release()
    else:
        handle.stop()


def main():
    import cv2

    parser = argparse.ArgumentParser(description="Verify real Overhead + Wrist D435 camera alignment before robot motion.")
    parser.add_argument("--top-serial", type=str, default="", help="RealSense D435 serial for Overhead RGB")
    parser.add_argument("--top-cam", type=int, default=-1, help="Optional OpenCV index for Overhead if not RealSense")
    parser.add_argument("--wrist-serial", type=str, default="", help="RealSense D435 serial for Wrist RGB")
    parser.add_argument("--wrist-cv-idx", type=int, default=-1, help="Optional OpenCV index instead of pyrealsense2 for wrist")
    parser.add_argument("--top-rot", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--wrist-rot", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--port", type=int, default=8765, help="Live browser MJPEG preview port")
    parser.add_argument("--no-gui", action="store_true", help="Force browser/terminal mode without OpenCV X11 window")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    has_display = bool(os.environ.get("DISPLAY")) and (not args.no_gui)

    cfg = DeployConfig(
        device=args.device,
        input_is_bgr=True,
        top_rot_cw_deg=args.top_rot,
        wrist_rot_cw_deg=args.wrist_rot,
    )
    engine = PiperJEPAInference(cfg)
    q_home = engine.q_home_rad.copy()

    _ref_dir = PKG_ROOT.parents[1] / "docs" / "media" / "piper"
    ref_mZ = np.asarray(Image.open(_ref_dir / "ref_overhead_wrist_minusZ.png").convert("RGB"))[:, :, ::-1]
    ref_pZ = np.asarray(Image.open(_ref_dir / "ref_overhead_wrist_plusZ.png").convert("RGB"))[:, :, ::-1]
    state = {"show_plus": False}

    def on_web_action(act: str):
        if act == "top":
            cfg.top_rot_cw_deg = (cfg.top_rot_cw_deg + 90) % 360
            print(f"[align] top_rot_cw_deg = {cfg.top_rot_cw_deg}", flush=True)
        elif act == "wrist":
            cfg.wrist_rot_cw_deg = (cfg.wrist_rot_cw_deg + 90) % 360
            print(f"[align] wrist_rot_cw_deg = {cfg.wrist_rot_cw_deg}", flush=True)
        elif act == "ref":
            state["show_plus"] = not state["show_plus"]

    web = LiveWebPreview(port=args.port, title="PiPER-DINO-JEPA v5 Camera Alignment (NO ROBOT MOTION)", on_action=on_web_action)
    web.start()

    cap_top = open_camera(serial="" if args.top_cam >= 0 else args.top_serial, cv_idx=args.top_cam)
    cap_wr = open_camera(serial="" if args.wrist_cv_idx >= 0 else args.wrist_serial, cv_idx=args.wrist_cv_idx)

    print(f"[align] Opened top={args.top_serial or args.top_cam}, wrist={args.wrist_serial or args.wrist_cv_idx}", flush=True)
    if has_display:
        print("[align] OpenCV GUI + Web UI active. Press [t]=rot top, [w]=rot wrist, [r]=switch ref, [q]=quit.", flush=True)
    else:
        print(f"[align] Headless/SSH mode (no $DISPLAY): open http://<HOST_IP>:{args.port}/ in your browser! Press Ctrl+C to quit.", flush=True)

    last_print = 0.0
    try:
        while True:
            top_bgr = read_cam(cap_top)
            wr_bgr = read_cam(cap_wr)

            diag = engine.inspect_perception(top_bgr, wr_bgr, q_home, grip_width_m=0.050)
            top_192_bgr = diag["top_rgb_192"][:, :, ::-1]
            wr_192_bgr = diag["wrist_rgb_192"][:, :, ::-1]

            live = np.full((440, 410, 3), 24, dtype=np.uint8)
            live[24 : 24 + 192, 8 : 8 + 192] = top_192_bgr
            live[24 : 24 + 192, 210 : 210 + 192] = wr_192_bgr

            p_up = diag["cur_coated_up"]
            val = diag["cur_val"]
            b4w = diag.get("pred_b4_world_m", [0, 0, 0])
            b4wr = diag.get("pred_b4_wrist_mm", [0, 0, 0])
            mode_txt = "COATED +Z UP (Direct)" if p_up >= 0.5 else "UNCOATED -Z UP (180 Flip)"
            col_ori = (120, 240, 140) if p_up >= 0.5 else (110, 190, 255)

            cv2.putText(live, f"LIVE Overhead (rot={cfg.top_rot_cw_deg})", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1)
            cv2.putText(live, f"LIVE Wrist (rot={cfg.wrist_rot_cw_deg})", (210, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 255), 1)
            cv2.putText(live, f"P(Coated UP): {p_up:.3f} -> {mode_txt}", (10, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col_ori, 1)
            cv2.putText(live, f"Pred B4-R World (cm): X={b4w[0]*100:+5.1f}  Y={b4w[1]*100:+5.1f}  Z={b4w[2]*100:+4.1f}", (10, 278), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1)
            cv2.putText(live, f"Pred B4-R Wrist (mm): ({b4wr[0]:+5.1f}, {b4wr[1]:+5.1f}, {b4wr[2]:+5.1f})", (10, 304), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1)
            cv2.putText(live, f"Critic Value: {val:.2f} | Fail Risk: {diag['cur_fail']:.2f}", (10, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 220, 255), 1)

            ref = ref_pZ if state["show_plus"] else ref_mZ
            ref_res = cv2.resize(ref, (int(ref.shape[1] * 440 / ref.shape[0]), 440))
            vis = np.concatenate([live, ref_res], axis=1)
            web.update(vis)

            now = time.time()
            if now - last_print >= 1.0:
                last_print = now
                print(
                    f"[align] rot=({cfg.top_rot_cw_deg},{cfg.wrist_rot_cw_deg}) | P(Coated UP)={p_up:.3f} ({mode_txt}) | "
                    f"B4-R=({b4w[0]*100:+5.1f}, {b4w[1]*100:+5.1f})cm | V={val:.2f} fail={diag['cur_fail']:.2f}",
                    flush=True,
                )

            if has_display:
                cv2.imshow("PiPER-DINO-JEPA v5 Camera Alignment Check (NO ROBOT MOTION)", vis)
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("t"):
                    on_web_action("top")
                elif key == ord("w"):
                    on_web_action("wrist")
                elif key == ord("r"):
                    on_web_action("ref")
            else:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[align] Stopped by operator.", flush=True)
    finally:
        web.stop()
        close_cam(cap_top)
        close_cam(cap_wr)
        if has_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
