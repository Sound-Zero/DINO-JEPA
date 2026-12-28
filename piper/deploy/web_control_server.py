"""All-in-One Web Control Console for PiPER-DINO-JEPA v5 Real-Robot Testing.

Serves an interactive dashboard at http://<HOST_IP>:8765/ with:
- Live Overhead D435 + Wrist D435 + Reference Side-by-Side MJPEG video
- Live JEPA telemetry: P(Coated UP), Pred B4-R World (cm), Critic Value, Fail Risk, Joint Angles
- One-click controls: [Enable/Reconnect], [Go Home], [Start Live Episode], [Dry-Run], [STOP]
- Live controls for Mode (JEPA-MPC / Policy), Speed %, Max dq, and Top/Wrist 90-deg rotation
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from check_camera_alignment import close_cam, open_camera, read_cam
from inference import DeployConfig, PiperJEPAInference

RAD_TO_MDEG = 180.0 / math.pi * 1000.0
MDEG_TO_RAD = math.pi / 180.0 / 1000.0


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PiPER-DINO-JEPA v5 真机控制台</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 16px; background: #101318; color: #e8edf5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 1280px; margin: 0 auto; }
  h2 { margin: 0 0 12px 0; font-size: 20px; display: flex; align-items: center; gap: 12px; }
  .badge { font-size: 13px; padding: 4px 10px; border-radius: 999px; font-weight: 600; }
  .b-idle { background: #2d3748; color: #a0aec0; }
  .b-run  { background: #22543d; color: #68d391; }
  .b-dry  { background: #2a4365; color: #63b3ed; }
  .b-err  { background: #742a2a; color: #feb2b2; }
  .grid { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; align-items: start; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: #181d25; border: 1px solid #2a3240; border-radius: 10px; padding: 14px; }
  .stream { width: 100%; border-radius: 8px; border: 1px solid #2d3748; display: block; background: #000; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  button { cursor: pointer; border: none; border-radius: 8px; padding: 10px 14px; font-size: 14px; font-weight: 600; color: #fff; transition: opacity .15s; }
  button:hover { opacity: 0.88; }
  .btn-start { background: #2f855a; flex: 1; min-width: 150px; font-size: 15px; }
  .btn-stop  { background: #c53030; flex: 1; min-width: 120px; font-size: 15px; }
  .btn-home  { background: #2b6cb0; }
  .btn-dry   { background: #4a5568; }
  .btn-en    { background: #b7791f; }
  .btn-sm    { background: #2d3748; padding: 7px 11px; font-size: 13px; }
  .kv { display: grid; grid-template-columns: 145px 1fr; row-gap: 7px; font-size: 13.5px; margin-top: 8px; }
  .k { color: #8b99ad; }
  .v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #edf2f7; }
  .cfg-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 10px 0; font-size: 13px; color: #cbd5e0; }
  select, input[type=number] { background: #101318; color: #fff; border: 1px solid #3a4556; border-radius: 6px; padding: 5px 8px; font-size: 13px; }
  .logbox { margin-top: 10px; background: #0d1015; border: 1px solid #252d3a; border-radius: 6px; padding: 8px 10px; font-family: monospace; font-size: 12px; color: #a0aec0; max-height: 150px; overflow-y: auto; white-space: pre-wrap; }
</style>
</head>
<body>
<div class="wrap">
  <h2>
    PiPER-DINO-JEPA v5 真机控制台
    <span id="stateBadge" class="badge b-idle">IDLE</span>
    <span id="canBadge" class="badge b-idle">CAN: --</span>
  </h2>

  <div class="grid">
    <div class="card">
      <img class="stream" src="/stream.mjpg" alt="Live Cameras + Reference" />
      <div class="btn-row" style="margin-top:10px;margin-bottom:0;">
        <button class="btn-sm" onclick="act('rot_top')">旋转顶视 +90&deg;</button>
        <button class="btn-sm" onclick="act('rot_wrist')">旋转腕视 +90&deg;</button>
        <button class="btn-sm" onclick="act('toggle_ref')">切换参考图 (-Z/+Z)</button>
        <button class="btn-sm" onclick="act('save_snap')">保存当前截图</button>
      </div>
    </div>

    <div class="card">
      <div class="btn-row">
        <button class="btn-start" onclick="startRun(false)">&#9654; 一键开始抓取翻面</button>
        <button class="btn-stop" onclick="act('stop')">&#9632; 急停 / 停止</button>
      </div>
      <div class="btn-row">
        <button class="btn-home" onclick="act('home')">&#8962; 回到初始位 q_home</button>
        <button class="btn-dry" onclick="startRun(true)">&#128269; 空跑预览 (不动臂)</button>
        <button class="btn-en" onclick="act('enable')">&#128268; 使能 / 重连 CAN</button>
      </div>

      <div class="cfg-row">
        <label>模式:
          <select id="modeSel" onchange="pushCfg()">
            <option value="mpc">JEPA-MPC (K=20 推荐)</option>
            <option value="policy">Policy-Only (K=1)</option>
          </select>
        </label>
        <label>速度%:
          <input id="speedInp" type="number" min="10" max="80" step="5" value="35" style="width:62px" onchange="pushCfg()" />
        </label>
        <label>步幅(rad):
          <input id="dqInp" type="number" min="0.06" max="0.30" step="0.02" value="0.16" style="width:68px" onchange="pushCfg()" />
        </label>
        <label>最大步数:
          <input id="stepsInp" type="number" min="40" max="240" step="10" value="160" style="width:68px" onchange="pushCfg()" />
        </label>
      </div>

      <div class="kv">
        <div class="k">正反面判别:</div><div class="v" id="vOri">--</div>
        <div class="k">预测 B4-R 世界坐标:</div><div class="v" id="vB4W">--</div>
        <div class="k">预测 B4-R 腕视偏移:</div><div class="v" id="vB4Wr">--</div>
        <div class="k">Critic / FailRisk:</div><div class="v" id="vCrit">--</div>
        <div class="k">当前步数 / 耗时:</div><div class="v" id="vStep">--</div>
        <div class="k">当前关节角 (rad):</div><div class="v" id="vQ">--</div>
        <div class="k">夹爪开距 (当前/目标):</div><div class="v" id="vGrip">--</div>
        <div class="k">相机旋转 (顶/腕):</div><div class="v" id="vRot">--</div>
      </div>

      <div id="logBox" class="logbox">等待指令...</div>
    </div>
  </div>
</div>

<script>
async function act(name) {
  await fetch('/api/cmd?act=' + encodeURIComponent(name));
  poll();
}
async function pushCfg() {
  const m = document.getElementById('modeSel').value;
  const sp = document.getElementById('speedInp').value;
  const dq = document.getElementById('dqInp').value;
  const st = document.getElementById('stepsInp').value;
  await fetch(`/api/cfg?mode=${m}&speed=${sp}&max_dq=${dq}&max_steps=${st}`);
}
async function startRun(dry) {
  await pushCfg();
  await act(dry ? 'start_dry' : 'start_live');
}
async function poll() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const sb = document.getElementById('stateBadge');
    sb.textContent = s.state;
    sb.className = 'badge ' + (s.state === 'RUNNING_LIVE' ? 'b-run' : s.state === 'RUNNING_DRY' ? 'b-dry' : s.state === 'ERROR' ? 'b-err' : 'b-idle');
    const cb = document.getElementById('canBadge');
    cb.textContent = `CAN(${s.can}): ${s.can_enabled ? 'ENABLED' : 'READ-ONLY'}`;
    cb.className = 'badge ' + (s.can_enabled ? 'b-run' : 'b-idle');

    const up = s.p_coated_up;
    const oriTxt = up >= 0.5 ? `+Z 涂层朝上 (直接搬运)` : `-Z 朝上 (需 180° 翻面)`;
    document.getElementById('vOri').textContent = `P(up)=${up.toFixed(3)} -> ${oriTxt}`;
    document.getElementById('vB4W').textContent = `X=${s.b4_world_cm[0]}  Y=${s.b4_world_cm[1]}  Z=${s.b4_world_cm[2]} cm`;
    document.getElementById('vB4Wr').textContent = `(${s.b4_wrist_mm[0]}, ${s.b4_wrist_mm[1]}, ${s.b4_wrist_mm[2]}) mm`;
    document.getElementById('vCrit').textContent = `V=${s.cur_val.toFixed(2)} | Fail=${s.cur_fail.toFixed(2)} | Score=${s.best_score.toFixed(2)}`;
    document.getElementById('vStep').textContent = `${s.step}/${s.max_steps} | ${s.step_ms.toFixed(1)} ms`;
    document.getElementById('vQ').textContent = '[' + s.q_cur.map(x => x.toFixed(2)).join(', ') + ']';
    document.getElementById('vGrip').textContent = `${s.grip_cur_mm.toFixed(1)} mm -> ${s.grip_cmd_mm.toFixed(1)} mm`;
    document.getElementById('vRot').textContent = `Top=${s.top_rot}° / Wrist=${s.wrist_rot}°`;
    document.getElementById('logBox').textContent = s.logs.join('\n');
  } catch (e) {}
}
setInterval(poll, 350);
poll();
</script>
</body>
</html>
"""


class RobotWebController:
    def __init__(self, can_name: str, top_serial: str, wrist_serial: str, top_rot: int = 0, wrist_rot: int = 0):
        self.can_name = can_name
        self.top_serial = top_serial
        self.wrist_serial = wrist_serial

        self.cfg = DeployConfig(
            device="cuda",
            policy_only=False,
            exec_stride=8,
            max_dq_per_step_rad=0.16,
            input_is_bgr=True,
            top_rot_cw_deg=top_rot,
            wrist_rot_cw_deg=wrist_rot,
        )
        self.speed_pct = 35
        self.max_steps = 160
        self.show_plus_ref = False

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._cmd_lock = threading.Lock()
        self._jpg: bytes = b""
        self._logs: list[str] = []

        self.state = "IDLE"
        self.can_enabled = False
        self.piper = None
        self._last_q = np.array([0.0, 0.55, -0.95, 0.0, 0.85, 0.0], dtype=np.float64)
        self._last_t = time.perf_counter()

        self.telemetry: Dict[str, Any] = {
            "p_coated_up": 0.5,
            "b4_world_cm": ["0.0", "0.0", "0.0"],
            "b4_wrist_mm": ["0.0", "0.0", "0.0"],
            "cur_val": 0.0,
            "cur_fail": 0.0,
            "best_score": 0.0,
            "step": 0,
            "step_ms": 0.0,
            "q_cur": [0.0] * 6,
            "grip_cur_mm": 50.0,
            "grip_cmd_mm": 50.0,
        }

        self.log("Loading PiPER-DINO-JEPA v5 offline model on CUDA...")
        self.engine = PiperJEPAInference(self.cfg)
        self.log(f"Model ready on {self.engine.device} (44.95M params)")

        _ref_dir = PKG_ROOT.parents[1] / "docs" / "media" / "piper"
        self.ref_mZ = np.asarray(Image.open(_ref_dir / "ref_overhead_wrist_minusZ.png").convert("RGB"))[:, :, ::-1]
        self.ref_pZ = np.asarray(Image.open(_ref_dir / "ref_overhead_wrist_plusZ.png").convert("RGB"))[:, :, ::-1]

        self.log(f"Opening RealSense D435 top={top_serial}, wrist={wrist_serial}...")
        self.cap_top = open_camera(serial=top_serial)
        self.cap_wr = open_camera(serial=wrist_serial)
        self.log("Both D435 cameras streaming at 30 FPS.")

        self._connect_can(enable_motion=False)
        self._alive = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > 25:
                self._logs = self._logs[-25:]

    def _connect_can(self, enable_motion: bool = False) -> bool:
        from piper_sdk import C_PiperInterface_V2

        try:
            self.piper = C_PiperInterface_V2(self.can_name)
            self.piper.ConnectPort()
            time.sleep(0.25)
            if enable_motion:
                t0 = time.time()
                while not self.piper.EnablePiper():
                    time.sleep(0.02)
                    if time.time() - t0 > 4.0:
                        self.log(f"ERROR: EnablePiper() timeout on {self.can_name} (check E-Stop!)")
                        self.can_enabled = False
                        return False
                self.piper.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)
                self.piper.GripperCtrl(50000, 1000, 0x01, 0)
                self.can_enabled = True
                self.log(f"CAN {self.can_name} ENABLED (speed={self.speed_pct}%)")
            else:
                self.can_enabled = False
                self.log(f"CAN {self.can_name} connected (read-only until enabled)")
            return True
        except Exception as e:
            self.log(f"CAN error on {self.can_name}: {e}")
            self.can_enabled = False
            return False

    def _read_can(self):
        now = time.perf_counter()
        dt = max(now - self._last_t, 1e-3)
        if self.piper is None:
            return self._last_q.copy(), np.zeros(6, dtype=np.float64), 0.050
        try:
            jm = self.piper.GetArmJointMsgs().joint_state
            q = np.array([jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=np.float64) * MDEG_TO_RAD
            qd = (q - self._last_q) / dt
            self._last_q = q.copy()
            self._last_t = now
            gm = self.piper.GetArmGripperMsgs().gripper_state
            grip_m = float(np.clip(gm.grippers_angle * 1e-6, 0.0, 0.100))
            return q, qd, grip_m
        except Exception:
            return self._last_q.copy(), np.zeros(6, dtype=np.float64), 0.050

    def _send_can(self, q_rad: np.ndarray, grip_m: float, grip_effort: int = 1200):
        if not self.can_enabled or self.piper is None:
            return
        j_mdeg = [int(round(float(x) * RAD_TO_MDEG)) for x in q_rad]
        g_um = int(round(float(np.clip(grip_m, 0.0, 0.068)) * 1e6))
        self.piper.MotionCtrl_2(0x01, 0x01, self.speed_pct, 0x00)
        self.piper.JointCtrl(*j_mdeg)
        self.piper.GripperCtrl(g_um, int(grip_effort), 0x01, 0)

    def _safe_stop_can(self):
        if self.piper is not None:
            try:
                self.piper.MotionCtrl_1(0x01, 0, 0)
            except Exception:
                pass

    def _render_frame(self, top_192_rgb: np.ndarray, wr_192_rgb: np.ndarray, diag: Dict[str, Any]):
        top_b = top_192_rgb[:, :, ::-1]
        wr_b = wr_192_rgb[:, :, ::-1]
        panel = np.full((440, 412, 3), 20, dtype=np.uint8)
        panel[24 : 24 + 192, 8 : 8 + 192] = top_b
        panel[24 : 24 + 192, 212 : 212 + 192] = wr_b

        p_up = float(diag.get("cur_coated_up", 0.5))
        val = float(diag.get("cur_val", 0.0))
        fail = float(diag.get("cur_fail", 0.0))
        b4w = diag.get("pred_b4_world_m", [0.0, 0.0, 0.0])
        mode_txt = "+Z COATED UP (Direct)" if p_up >= 0.5 else "-Z UP (180 Flip)"
        col = (110, 240, 140) if p_up >= 0.5 else (110, 195, 255)

        cv2.putText(panel, f"LIVE Overhead (rot={self.cfg.top_rot_cw_deg})", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 255), 1)
        cv2.putText(panel, f"LIVE Wrist (rot={self.cfg.wrist_rot_cw_deg})", (212, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 240, 255), 1)
        cv2.putText(panel, f"STATE: {self.state}  Step={self.telemetry['step']}", (10, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 110), 1)
        cv2.putText(panel, f"P(Coated UP)={p_up:.3f} -> {mode_txt}", (10, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)
        cv2.putText(panel, f"Pred B4-R: X={b4w[0]*100:+5.1f}cm  Y={b4w[1]*100:+5.1f}cm", (10, 304), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
        cv2.putText(panel, f"Critic V={val:.2f} | Fail={fail:.2f} | Grip={self.telemetry['grip_cmd_mm']:.0f}mm", (10, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (195, 220, 255), 1)

        ref = self.ref_pZ if self.show_plus_ref else self.ref_mZ
        ref_res = cv2.resize(ref, (int(ref.shape[1] * 440 / ref.shape[0]), 440))
        vis = np.concatenate([panel, ref_res], axis=1)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._lock:
                self._jpg = buf.tobytes()

    def _update_telemetry(self, diag: Dict[str, Any], q_cur: np.ndarray, g_cur_m: float, g_cmd_m: float, step: int):
        b4w = diag.get("pred_b4_world_m", [0.0, 0.0, 0.0])
        b4wr = diag.get("pred_b4_wrist_mm", [0.0, 0.0, 0.0])
        with self._lock:
            self.telemetry.update(
                {
                    "p_coated_up": float(diag.get("cur_coated_up", 0.5)),
                    "b4_world_cm": [f"{b4w[0]*100:+5.1f}", f"{b4w[1]*100:+5.1f}", f"{b4w[2]*100:+4.1f}"],
                    "b4_wrist_mm": [f"{b4wr[0]:+5.1f}", f"{b4wr[1]:+5.1f}", f"{b4wr[2]:+5.1f}"],
                    "cur_val": float(diag.get("cur_val", 0.0)),
                    "cur_fail": float(diag.get("cur_fail", 0.0)),
                    "best_score": float(diag.get("best_score", 0.0)),
                    "step": int(step),
                    "step_ms": float(diag.get("step_ms", 0.0)),
                    "q_cur": [float(x) for x in q_cur],
                    "grip_cur_mm": float(g_cur_m * 1000.0),
                    "grip_cmd_mm": float(g_cmd_m * 1000.0),
                }
            )

    def _move_smooth_to(self, q_target: np.ndarray, grip_m: float = 0.050, duration_s: float = 2.2):
        if not self.can_enabled:
            if not self._connect_can(enable_motion=True):
                return False
        q0, _, _ = self._read_can()
        steps = max(1, int(round(duration_s * 20.0)))
        for k in range(1, steps + 1):
            if self._stop_evt.is_set():
                return False
            a = k / steps
            q_i = (1.0 - a) * q0 + a * q_target
            self._send_can(q_i, grip_m)
            time.sleep(0.05)
        return True

    def _loop(self):
        """Idle perception loop keeping browser stream & live telemetry fresh when not running an episode."""
        while self._alive:
            if self.state != "IDLE":
                time.sleep(0.05)
                continue
            try:
                top_bgr = read_cam(self.cap_top)
                wr_bgr = read_cam(self.cap_wr)
                q_cur, qd_cur, g_cur_m = self._read_can()
                diag = self.engine.inspect_perception(top_bgr, wr_bgr, q_cur, qd_cur, g_cur_m)
                self._update_telemetry(diag, q_cur, g_cur_m, g_cur_m, 0)
                self._render_frame(diag["top_rgb_192"], diag["wrist_rgb_192"], diag)
            except Exception as e:
                self.log(f"Idle loop warning: {e}")
            time.sleep(0.08)

    def _run_episode_thread(self, dry_run: bool):
        with self._cmd_lock:
            self._stop_evt.clear()
            self.state = "RUNNING_DRY" if dry_run else "RUNNING_LIVE"
            self.log(f"Starting episode (dry_run={dry_run}, mode={'policy' if self.cfg.policy_only else 'mpc'}, speed={self.speed_pct}%, max_dq={self.cfg.max_dq_per_step_rad})...")
            try:
                if not dry_run:
                    if not self.can_enabled:
                        if not self._connect_can(enable_motion=True):
                            self.state = "IDLE"
                            return
                    self.log("Moving smoothly to q_home...")
                    if not self._move_smooth_to(self.engine.q_home_rad, 0.050, 2.2):
                        self.log("Move to home stopped.")
                        self.state = "IDLE"
                        return
                    time.sleep(0.2)

                self.engine.controller.cfg.policy_only = self.cfg.policy_only
                self.engine.controller.cfg.num_candidates = 1 if self.cfg.policy_only else 20
                self.engine.reset()

                ep_log = []
                for step in range(self.max_steps):
                    if self._stop_evt.is_set():
                        self.log(f"Stopped by operator at step {step}.")
                        break
                    t0 = time.perf_counter()
                    top_bgr = read_cam(self.cap_top)
                    wr_bgr = read_cam(self.cap_wr)
                    q_cur, qd_cur, g_cur_m = self._read_can()

                    q_cmd, g_cmd_m, diag = self.engine.step_control(top_bgr, wr_bgr, q_cur, qd_cur, g_cur_m)
                    if not dry_run:
                        self._send_can(q_cmd, g_cmd_m)

                    self._update_telemetry(diag, q_cur, g_cur_m, g_cmd_m, step + 1)
                    from inference import preprocess_camera_frame

                    t192 = preprocess_camera_frame(top_bgr, 192, True, self.cfg.top_rot_cw_deg)
                    w192 = preprocess_camera_frame(wr_bgr, 192, True, self.cfg.wrist_rot_cw_deg)
                    self._render_frame(t192, w192, diag)

                    ep_log.append(
                        {
                            "step": step,
                            "q_cur": q_cur.tolist(),
                            "q_cmd": q_cmd.tolist(),
                            "g_cmd_mm": g_cmd_m * 1000.0,
                            "p_up": diag["cur_coated_up"],
                            "val": diag["cur_val"],
                            "fail": diag["cur_fail"],
                            "ms": diag["step_ms"],
                        }
                    )
                    if step == 0 or diag["replanned"]:
                        self.log(
                            f"st={step:3d} P(up)={diag['cur_coated_up']:.2f} V={diag['cur_val']:.2f} "
                            f"g={g_cmd_m*1000:2.0f}mm ({diag['step_ms']:.0f}ms)"
                        )
                    rem = 0.10 - (time.perf_counter() - t0)
                    if rem > 0:
                        time.sleep(rem)

                log_dir = PKG_ROOT / "real_logs"
                log_dir.mkdir(exist_ok=True)
                fn = log_dir / f"web_ep_{time.strftime('%Y%m%d_%H%M%S')}.json"
                fn.write_text(json.dumps(ep_log, indent=2), encoding="utf-8")
                self.log(f"Episode finished ({len(ep_log)} steps) -> {fn.name}")
            except Exception as e:
                self.log(f"Episode error: {e}")
            finally:
                if not dry_run:
                    self._safe_stop_can()
                self.state = "IDLE"

    def handle_cmd(self, act: str):
        if act == "rot_top":
            self.cfg.top_rot_cw_deg = (self.cfg.top_rot_cw_deg + 90) % 360
            self.log(f"top_rot_cw_deg -> {self.cfg.top_rot_cw_deg}")
        elif act == "rot_wrist":
            self.cfg.wrist_rot_cw_deg = (self.cfg.wrist_rot_cw_deg + 90) % 360
            self.log(f"wrist_rot_cw_deg -> {self.cfg.wrist_rot_cw_deg}")
        elif act == "toggle_ref":
            self.show_plus_ref = not self.show_plus_ref
        elif act == "save_snap":
            snap_dir = PKG_ROOT / "camera_snapshots"
            snap_dir.mkdir(exist_ok=True)
            with self._lock:
                jpg = self._jpg
            if jpg:
                p = snap_dir / f"web_snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                p.write_bytes(jpg)
                self.log(f"Saved snapshot -> {p.name}")
        elif act == "stop":
            self._stop_evt.set()
            self._safe_stop_can()
            self.log("STOP signal issued!")
        elif act == "enable":
            if self.state == "IDLE":
                threading.Thread(target=self._connect_can, args=(True,), daemon=True).start()
        elif act == "home":
            if self.state == "IDLE":
                def _go_home():
                    with self._cmd_lock:
                        self._stop_evt.clear()
                        self.state = "RUNNING_LIVE"
                        self.log("Moving smoothly to q_home...")
                        self._move_smooth_to(self.engine.q_home_rad, 0.050, 2.2)
                        self.log("Reached q_home.")
                        self.state = "IDLE"
                threading.Thread(target=_go_home, daemon=True).start()
        elif act == "start_live":
            if self.state == "IDLE":
                threading.Thread(target=self._run_episode_thread, args=(False,), daemon=True).start()
        elif act == "start_dry":
            if self.state == "IDLE":
                threading.Thread(target=self._run_episode_thread, args=(True,), daemon=True).start()

    def update_cfg(self, mode: str, speed: int, max_dq: float, max_steps: int):
        self.cfg.policy_only = (mode == "policy")
        self.speed_pct = int(np.clip(speed, 10, 80))
        self.cfg.max_dq_per_step_rad = float(np.clip(max_dq, 0.04, 0.35))
        self.max_steps = int(np.clip(max_steps, 40, 240))

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "can": self.can_name,
                "can_enabled": self.can_enabled,
                "top_rot": self.cfg.top_rot_cw_deg,
                "wrist_rot": self.cfg.wrist_rot_cw_deg,
                "max_steps": self.max_steps,
                "logs": list(self._logs),
                **self.telemetry,
            }

    def close(self):
        self._alive = False
        self._stop_evt.set()
        self._safe_stop_can()
        close_cam(self.cap_top)
        close_cam(self.cap_wr)


def main():
    parser = argparse.ArgumentParser(description="All-in-One Web Control Console for PiPER-DINO-JEPA v5")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--can", type=str, default="can0")
    parser.add_argument("--top-serial", type=str, default="")
    parser.add_argument("--wrist-serial", type=str, default="")
    parser.add_argument("--top-rot", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--wrist-rot", type=int, default=0, choices=[0, 90, 180, 270])
    args = parser.parse_args()

    ctrl = RobotWebController(args.can, args.top_serial, args.wrist_serial, args.top_rot, args.wrist_rot)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/status":
                body = json.dumps(ctrl.get_status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/cmd":
                qs = parse_qs(u.query)
                act = qs.get("act", [""])[0]
                ctrl.handle_cmd(act)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif u.path == "/api/cfg":
                qs = parse_qs(u.query)
                ctrl.update_cfg(
                    qs.get("mode", ["mpc"])[0],
                    int(qs.get("speed", ["35"])[0]),
                    float(qs.get("max_dq", ["0.16"])[0]),
                    int(qs.get("max_steps", ["160"])[0]),
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif u.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        with ctrl._lock:
                            jpg = ctrl._jpg
                        if jpg:
                            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg + b"\r\n")
                        time.sleep(0.06)
                except Exception:
                    return
            else:
                self.send_response(404)
                self.end_headers()

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"\n==============================================================", flush=True)
    print(f"  PiPER-DINO-JEPA v5 Web Console READY!", flush=True)
    print(f"  Open in browser: http://<HOST_IP>:{args.port}/", flush=True)
    print(f"==============================================================\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] Shutting down...", flush=True)
    finally:
        srv.server_close()
        ctrl.close()


if __name__ == "__main__":
    main()
