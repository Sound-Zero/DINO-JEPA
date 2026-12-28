"""Privileged Physics-Verified Expert Policy & Multi-Source Trajectory Generator for Isaac Sim 4.5.

Supports 3 trajectory modes matching the exact packed episode contract expected by `data/collect_dataset.py`:
1. `expert`: Clean pick (B4-R snap, zero coated-face contact) -> lift -> conditional 180-deg flip
             (when coated side is DOWN, via singularity-free j4=+90, j5=0, j6: -90 -> +90 roll)
             -> gentle lower onto target zone -> open & retract -> settle!
2. `recovery`: Deliberate mid-trajectory perturbations + closed-loop geometric recovery back to success.
3. `contrastive_fail`: Realistic physical failures (`grasp_miss`, `midair_drop`, `wrong_side_place`)
                       labeled `is_expert=0.0` for JEPA Predictor & Failure Critic training.

Special handling for `+Z` UP (coated side already UP):
- Selects the flattest IK-reachable pitch where both low pre-grasp and grasp have < 0.5 mm / < 0.2 deg error.
- Lowers vertically to `p_pre_low` outside the `-Y` plate edge at snap height, then slides horizontally
  cleanly underneath the overhanging plate onto the `B4-R` snap block without bumping the plate rim.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from env.isaac_tabletop_env import IsaacPiperBracketEnv
from env.piper_ik_numpy import compute_b4_grasp_pose, compute_place_orientation


class IsaacBracketExpert:
    """State-machine privileged controller executing at 10 Hz inside `IsaacPiperBracketEnv`."""

    def __init__(self, env: IsaacPiperBracketEnv):
        self.env = env

    def _plan_segment(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        grip_val: float,
        n_steps: int,
    ) -> List[Tuple[np.ndarray, float]]:
        out = []
        n = max(1, int(n_steps))
        for k in range(1, n + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * k / n))
            q = (1.0 - alpha) * q_start + alpha * q_end
            out.append((q, float(grip_val)))
        return out

    def _plan_cartesian(
        self,
        p_start: np.ndarray,
        R_start: np.ndarray,
        p_end: np.ndarray,
        R_end: np.ndarray,
        q_start: np.ndarray,
        grip_val: float,
        n_steps: int,
    ) -> Tuple[List[Tuple[np.ndarray, float]], np.ndarray]:
        rotvec = Rotation.from_matrix(R_start.T @ R_end).as_rotvec()
        q_prev = q_start.copy()
        cmds = []
        n = max(1, int(n_steps))
        for k in range(1, n + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * k / n))
            p_t = (1.0 - alpha) * p_start + alpha * p_end
            R_t = R_start @ Rotation.from_rotvec(alpha * rotvec).as_matrix()
            q_t, _, _ = self.env.ik.solve(p_t, R_t, q_cur=q_prev, fast=True)
            # Singularity safety guard: never command a single-step wrist-flip whip (> 25 deg)!
            dq = q_t - q_prev
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.42:
                q_t = q_prev + dq * (0.42 / max_dq)
            cmds.append((q_t, float(grip_val)))
            q_prev = q_t
        return cmds, q_prev

    def _compute_grasp_plan(
        self,
        orig: np.ndarray,
        R_b: np.ndarray,
        is_minus_z: bool,
        q_ref: np.ndarray,
        g_noise: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute verified IK-reachable (p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp)."""
        cfg = self.env.sim_cfg
        if is_minus_z:
            p_loc = cfg.grasp_b4r_minus_z
            pitch_cands = (cfg.pitch_pick_minus_z_deg, 30.0, 26.0, 32.0)
            pre_dists = (0.070, 0.058)
        else:
            # Slightly outward along -Y (-0.0465) and slightly raised (-0.0125) so 24 mm tip pads
            # clear both the table below (>= 4 mm) and the overhanging main plate above (>= 3 mm)!
            p_loc = (cfg.grasp_b4r_plus_z[0], -0.0465, -0.0125)
            pitch_cands = (15.0, 17.5, 20.0, 22.5, 25.0, 28.0)
            pre_dists = (0.065, 0.052)

        best = None  # (err_sum, p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp)
        for pitch_deg in pitch_cands:
            p_grasp, R_grasp = compute_b4_grasp_pose(orig + g_noise, R_b, p_loc, pitch_down_deg=pitch_deg)
            q_grasp, pe_g, re_g = self.env.ik.solve(p_grasp, R_grasp, q_cur=q_ref, fast=False)

            if is_minus_z:
                for d_pre in pre_dists:
                    p_pre = p_grasp - d_pre * R_grasp[:, 2]
                    q_pre, pe_p, re_p = self.env.ik.solve(p_pre, R_grasp, q_cur=q_grasp, fast=False)
                    err = (pe_g + pe_p) * 1000.0 + (re_g + re_p) * 0.5
                    p_high = p_pre + np.array([0.0, 0.0, 0.11])
                    if best is None or err < best[0]:
                        best = (err, p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp)
                    if pe_g < 0.0005 and re_g < 0.25 and pe_p < 0.0005 and re_p < 0.25:
                        return p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp
            else:
                # +Z UP: Pull back HORIZONTALLY outside the -Y plate edge at low snap height
                # so the fingers lower clear of the plate and slide straight under the overhang!
                z_h = R_grasp[:, 2].copy()
                z_h[2] = 0.0
                z_h /= max(float(np.linalg.norm(z_h)), 1e-8)
                for d_pre in pre_dists:
                    p_pre = p_grasp - d_pre * z_h + np.array([0.0, 0.0, 0.002])
                    q_pre, pe_p, re_p = self.env.ik.solve(p_pre, R_grasp, q_cur=q_grasp, fast=False)
                    err = (pe_g + pe_p) * 1000.0 + (re_g + re_p) * 0.5
                    p_high = p_pre + np.array([0.0, 0.0, 0.105])
                    if best is None or err < best[0]:
                        best = (err, p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp)
                    if pe_g < 0.0005 and re_g < 0.25 and pe_p < 0.0005 and re_p < 0.25:
                        return p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp

        _, p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp = best
        return p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp

    def _exec_cmds(
        self,
        cmds: List[Tuple[np.ndarray, float]],
        obs_cur: Dict[str, np.ndarray],
        info_cur: Dict[str, Any],
        records: List[Dict[str, Any]],
        add_noise: bool = True,
        stop_on_success: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], bool]:
        for q_cmd, g_cmd in cmds:
            q_meas = obs_cur["proprio"][:6].astype(np.float64)
            rec = {
                "top_rgb": obs_cur["top_rgb"],
                "wrist_rgb": obs_cur["wrist_rgb"],
                "proprio": obs_cur["proprio"],
                "q_cmd": q_cmd.astype(np.float32),
                "grip_cmd": np.float32(g_cmd),
                "q_meas": q_meas.astype(np.float32),
                "coated_up": np.float32(1.0 if info_cur["coated_up"] else 0.0),
                "progress": np.float32(info_cur["progress"]),
                "fail_now": np.float32(1.0 if info_cur["fail_now"] else 0.0),
            }
            obs_next, _, terminated, truncated, info_next = self.env.step(
                q_cmd, g_cmd, add_noise=add_noise
            )
            records.append(rec)
            obs_cur, info_cur = obs_next, info_next
            if (stop_on_success and terminated) or truncated:
                return obs_cur, info_cur, True
        return obs_cur, info_cur, False

    def collect_episode(
        self,
        mode: str = "expert",
        seed: Optional[int] = None,
        face_up: Optional[str] = None,
        pick_xy: Optional[Tuple[float, float]] = None,
        pick_yaw_deg: Optional[float] = None,
        dr_strength: Optional[float] = None,
        add_noise: bool = True,
    ) -> Dict[str, Any]:
        """Run one complete 10 Hz episode in Isaac Sim and return packed transitions + outcome."""
        obs, info = self.env.reset(
            seed=seed,
            face_up=face_up,
            pick_xy=pick_xy,
            pick_yaw_deg=pick_yaw_deg,
            dr_strength=dr_strength,
        )
        rng = self.env.rng
        cfg = self.env.sim_cfg
        records: List[Dict[str, Any]] = []

        is_minus_z = self.env.start_face == "-Z"
        do_flip = is_minus_z

        # Contrastive failure subtype
        fail_type = None
        if mode == "contrastive_fail":
            fail_type = str(rng.choice(["grasp_miss", "midair_drop", "wrong_side_place"]))
            if fail_type == "wrong_side_place" and not is_minus_z:
                do_flip = True
            elif fail_type == "wrong_side_place" and is_minus_z:
                do_flip = False

        # Read exact settled bracket pose for privileged planning
        orig0, R_b0, com0 = self.env.get_bracket_pose()
        pitch_place = cfg.pitch_place_flip_deg if do_flip else cfg.pitch_place_direct_deg

        # Minor grasp noise in expert mode for visual diversity
        g_noise = rng.uniform(-0.0012, 0.0012, size=3) if mode == "expert" else np.zeros(3)
        if not is_minus_z and mode == "expert":
            g_noise[2] = float(rng.uniform(0.0, 0.0010))  # Keep table clearance on +Z UP
        if fail_type == "grasp_miss":
            miss_sign = float(rng.choice([-1.0, 1.0]))
            g_noise = np.array(
                [miss_sign * rng.uniform(0.020, 0.030), rng.uniform(-0.012, 0.008), rng.uniform(0.002, 0.010)]
            )

        q_cur = self.env.get_arm_state()[0]
        p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp = self._compute_grasp_plan(
            orig0, R_b0, is_minus_z, q_cur, g_noise
        )
        # Keep q_high strictly on the SAME wrist branch as q_pre (prevents 160-deg wrist flips through table!)
        q_high_ik, pe_h, re_h = self.env.ik.solve(p_high, R_grasp, q_cur=q_pre, fast=True)
        if pe_h < 0.004 and re_h < 2.0 and float(np.max(np.abs(q_high_ik - q_pre))) < 0.85:
            q_high = q_high_ik
        else:
            # Pure shoulder-elevation lift above q_pre (zero wrist flip, guaranteed +11 cm table clearance!)
            q_high = q_pre.copy()
            q_high[1] = max(float(self.env.arm_ll[1]), q_pre[1] - 0.36)
            q_high[2] = max(float(self.env.arm_ll[2]), q_pre[2] - 0.14)

        # Phase 1: High transit -> Pre-grasp (with deliberate off-track recovery in recovery mode)
        cmds_hi = self._plan_segment(q_cur, q_high, 1.0, n_steps=8)
        obs, info, done = self._exec_cmds(cmds_hi, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        if mode == "recovery":
            if is_minus_z:
                p_pert = p_pre + rng.uniform([-0.024, -0.024, 0.015], [0.024, 0.024, 0.045])
            else:
                # Keep +Z UP recovery perturbation outside the -Y plate rim so it deviates laterally/vertically
                # without accidentally bumping the bracket before visual recovery!
                z_h = R_grasp[:, 2].copy()
                z_h[2] = 0.0
                z_h /= max(float(np.linalg.norm(z_h)), 1e-8)
                y_lat = R_grasp[:, 1].copy()
                y_lat[2] = 0.0
                y_lat /= max(float(np.linalg.norm(y_lat)), 1e-8)
                p_pert = (
                    p_pre
                    - float(rng.uniform(0.008, 0.028)) * z_h
                    + float(rng.uniform(-0.028, 0.028)) * y_lat
                    + np.array([0.0, 0.0, float(rng.uniform(0.018, 0.048))])
                )
            q_pert, pe_pt, _ = self.env.ik.solve(p_pert, R_grasp, q_cur=q_pre, fast=True)
            if pe_pt > 0.005 or float(np.max(np.abs(q_pert - q_pre))) > 0.9:
                q_pert = np.clip(
                    q_pre + rng.uniform([-0.08, -0.18, -0.08, -0.1, -0.1, -0.1], [0.08, -0.04, 0.06, 0.1, 0.1, 0.1]),
                    self.env.arm_ll,
                    self.env.arm_ul,
                )
            obs, info, done = self._exec_cmds(
                self._plan_segment(self.env.get_arm_state()[0], q_pert, 1.0, n_steps=7),
                obs,
                info,
                records,
                add_noise=add_noise,
            )
            if done:
                return self._pack(records, info, mode, fail_type)
            # Re-read live bracket pose & recover cleanly onto exact pre-grasp (preserving clean q_pre branch)
            orig0, R_b0, com0 = self.env.get_bracket_pose()
            p_high, p_pre, p_grasp, R_grasp, q_pre, q_grasp = self._compute_grasp_plan(
                orig0, R_b0, is_minus_z, q_pre, np.zeros(3)
            )

        # Lower from high transit (or recovery waypoint) to pre-grasp cleanly + finish grasp/lift/flip/place
        return self._finish_from_pregrasp(
            obs, info, records, q_pre, p_grasp, R_grasp, com0, do_flip, pitch_place, mode, fail_type, add_noise
        )

    def collect_dagger_handoff_episode(
        self,
        controller,
        seed: int,
        face_up: str,
        dr_strength: float,
        handoff_steps: int = 16,
        add_noise: bool = True,
    ) -> Dict[str, Any]:
        """True On-Policy HG-DAgger Handoff:
        1. Let the trained JEPA policy execute until `handoff_steps` (or earlier if it is about to
           close prematurely / collide while misaligned with B4-R), reaching its EXACT on-policy
           visual-servoing offset distribution!
        2. Keep the last 2 on-policy frames strictly as moving context prefix (`min_anchor = 2`,
           NEVER supervised in Flow-Matching!), then hand over seamlessly to the privileged expert
           from that EXACT physical arm & bracket state to smoothly visual-servo onto B4-R -> flip -> place!
        """
        obs, info = self.env.reset(seed=seed, face_up=face_up, dr_strength=dr_strength)
        controller.reset()
        stride = controller.cfg.exec_stride
        chunk = None
        cidx = stride
        q_anchor = obs["proprio"][:6].astype(np.float64)
        is_minus_z = self.env.start_face == "-Z"
        cfg = self.env.sim_cfg
        b4_loc = np.array(cfg.grasp_b4r_minus_z if is_minus_z else cfg.grasp_b4r_plus_z, dtype=np.float64)

        prefix_buf: List[Dict[str, Any]] = []
        for st in range(handoff_steps):
            controller.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
            if chunk is None or cidx >= stride:
                chunk, _ = controller.plan(
                    obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
                )
                cidx = 0
                q_anchor = obs["proprio"][:6].astype(np.float64)
            q_cmd = np.clip(q_anchor + chunk[cidx, :6].astype(np.float64), self.env.arm_ll, self.env.arm_ul)
            g_cmd = float(np.clip(chunk[cidx, 6], 0.0, 1.0))
            cidx += 1

            # Smart early handoff right before misaligned premature close or low graze
            if st >= 10:
                orig_now, R_now_b, _ = self.env.get_bracket_pose()
                tcp_now, _ = self.env.get_tcp_pose()
                b4_w = orig_now + R_now_b @ b4_loc
                d_b4 = float(np.linalg.norm(tcp_now - b4_w))
                if (g_cmd < 0.65 and d_b4 > 0.018) or (tcp_now[2] < b4_w[2] + 0.032 and d_b4 > 0.028):
                    break

            prefix_buf.append(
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
            obs, _, terminated, truncated, info = self.env.step(q_cmd, g_cmd, add_noise=add_noise)
            if terminated or truncated:
                return {"success": False, "top_rgb": np.empty((0,))}

        # Keep up to 2 context-only prefix frames (`min_anchor = len(records)`) so the first supervised
        # anchor sees the exact moving on-policy [Z_{t-2}, Z_{t-1}, Z_t] with 100% pure expert actions!
        records: List[Dict[str, Any]] = prefix_buf[-2:]
        min_anchor = len(records)
        do_flip = is_minus_z
        pitch_place = cfg.pitch_place_flip_deg if do_flip else cfg.pitch_place_direct_deg

        orig0, R_b0, com0 = self.env.get_bracket_pose()
        q_cur = self.env.get_arm_state()[0]
        p_high, p_pre, p_grasp, R_grasp, q_pre, _ = self._compute_grasp_plan(
            orig0, R_b0, is_minus_z, q_cur, np.zeros(3)
        )
        # If policy closed gripper or dipped low while off-center, safely reopen & retract upward slightly first
        tcp_cur, _ = self.env.get_tcp_pose()
        b4_w0 = orig0 + R_b0 @ b4_loc
        d_b4_0 = float(np.linalg.norm(tcp_cur - b4_w0))
        if self.env.get_arm_state()[2] < 0.7:
            obs, info, done = self._exec_cmds([(q_cur, 1.0)] * 3, obs, info, records, add_noise=add_noise)
            if done:
                out = self._pack(records, info, "recovery", None)
                out["min_anchor"] = min_anchor
                return out
        if tcp_cur[2] < p_pre[2] + 0.012 and d_b4_0 > 0.022:
            q_up = self.env.get_arm_state()[0].copy()
            q_up[1] = max(float(self.env.arm_ll[1]), q_up[1] - 0.16)
            obs, info, done = self._exec_cmds(
                self._plan_segment(self.env.get_arm_state()[0], q_up, 1.0, n_steps=4),
                obs,
                info,
                records,
                add_noise=add_noise,
            )
            if done:
                out = self._pack(records, info, "recovery", None)
                out["min_anchor"] = min_anchor
                return out
            orig0, R_b0, com0 = self.env.get_bracket_pose()
            p_high, p_pre, p_grasp, R_grasp, q_pre, _ = self._compute_grasp_plan(
                orig0, R_b0, is_minus_z, self.env.get_arm_state()[0], np.zeros(3)
            )

        out = self._finish_from_pregrasp(
            obs, info, records, q_pre, p_grasp, R_grasp, com0, do_flip, pitch_place, "recovery", None, add_noise
        )
        out["min_anchor"] = min_anchor
        return out

    def collect_postgrasp_flip_handoff(
        self,
        controller,
        seed: int,
        face_up: str,
        dr_strength: float,
        hold_steps_after_grasp: int = 8,
        add_noise: bool = True,
    ) -> Dict[str, Any]:
        """Post-Grasp Mid-Air Flip HG-DAgger:
        Lets the trained JEPA policy execute until it grasps the bracket (and runs `hold_steps_after_grasp`
        more steps to enter its exact mid-air hesitant/off-nominal flip state), then hands over seamlessly
        to the privileged expert to cleanly lift -> 180-deg flip -> place!
        """
        obs, info = self.env.reset(seed=seed, face_up=face_up, dr_strength=dr_strength)
        controller.reset()
        stride = controller.cfg.exec_stride
        chunk = None
        cidx = stride
        q_anchor = obs["proprio"][:6].astype(np.float64)
        is_minus_z = self.env.start_face == "-Z"
        do_flip = is_minus_z
        cfg = self.env.sim_cfg
        pitch_place = cfg.pitch_place_flip_deg if do_flip else cfg.pitch_place_direct_deg

        prefix_buf: List[Dict[str, Any]] = []
        grasped_count = 0
        for st in range(75):
            controller.observe(obs["top_rgb"], obs["wrist_rgb"], obs["proprio"])
            if chunk is None or cidx >= stride:
                chunk, _ = controller.plan(
                    obs["top_rgb"], obs["wrist_rgb"], obs["proprio"], already_observed=True
                )
                cidx = 0
                q_anchor = obs["proprio"][:6].astype(np.float64)
            q_cmd = np.clip(q_anchor + chunk[cidx, :6].astype(np.float64), self.env.arm_ll, self.env.arm_ul)
            g_cmd = float(np.clip(chunk[cidx, 6], 0.0, 1.0))
            cidx += 1

            if info["grasped"]:
                grasped_count += 1
                if grasped_count >= hold_steps_after_grasp:
                    break
            elif grasped_count > 0:
                # Dropped right after grasping — abort handoff
                return {"success": False, "top_rgb": np.empty((0,))}

            prefix_buf.append(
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
            obs, _, terminated, truncated, info = self.env.step(q_cmd, g_cmd, add_noise=add_noise)
            if terminated or truncated:
                return {"success": False, "top_rgb": np.empty((0,))}

        if not info["grasped"]:
            return {"success": False, "top_rgb": np.empty((0,))}

        records: List[Dict[str, Any]] = prefix_buf[-2:]
        min_anchor = len(records)
        _, _, com0 = self.env.get_bracket_pose()

        # Ensure safe clearance height before rolling 180 deg
        tcp_now, R_now = self.env.get_tcp_pose()
        if tcp_now[2] < 0.14:
            q_now = self.env.get_arm_state()[0]
            q_hi = q_now.copy()
            q_hi[1] = max(float(self.env.arm_ll[1]), q_now[1] - 0.34)
            q_hi[2] = max(float(self.env.arm_ll[2]), q_now[2] - 0.12)
            obs, info, done = self._exec_cmds(
                self._plan_segment(q_now, q_hi, 0.0, n_steps=7),
                obs,
                info,
                records,
                add_noise=add_noise,
            )
            if done or not info["grasped"]:
                out = self._pack(records, info, "recovery", None)
                out["min_anchor"] = min_anchor
                return out

        out = self._finish_flip_and_place(
            obs, info, records, com0, do_flip, pitch_place, "recovery", None, add_noise
        )
        out["min_anchor"] = min_anchor
        return out

    def _finish_from_pregrasp(
        self,
        obs: Dict[str, np.ndarray],
        info: Dict[str, Any],
        records: List[Dict[str, Any]],
        q_pre: np.ndarray,
        p_grasp: np.ndarray,
        R_grasp: np.ndarray,
        com0: np.ndarray,
        do_flip: bool,
        pitch_place: float,
        mode: str,
        fail_type: Optional[str],
        add_noise: bool,
    ) -> Dict[str, Any]:
        rng = self.env.rng
        cfg = self.env.sim_cfg

        # Move smoothly from current state to exact pre-grasp + 1 settle step for DR delay robustness
        cmds_pre = self._plan_segment(self.env.get_arm_state()[0], q_pre, 1.0, n_steps=8) + [(q_pre, 1.0)]
        obs, info, done = self._exec_cmds(cmds_pre, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        # Phase 2: Linear Cartesian slide into B4-R snap & smooth firm parallel clamp
        tcp_now, R_now = self.env.get_tcp_pose()
        cmds_app, _ = self._plan_cartesian(
            tcp_now, R_now, p_grasp, R_grasp, self.env.get_arm_state()[0], 1.0, n_steps=8
        )
        obs, info, done = self._exec_cmds(cmds_app, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        # Smooth 2-stage clamp + firm hold (6 steps = 0.6 s; zero impact shock!)
        q_hold = self.env.prev_q_cmd.copy()
        cmds_close = [(q_hold, 0.55), (q_hold, 0.0), (q_hold, 0.0), (q_hold, 0.0), (q_hold, 0.0), (q_hold, 0.0)]
        obs, info, done = self._exec_cmds(cmds_close, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        # Phase 3: Clean singularity-free vertical lift!
        # Step 3a: Short vertical Cartesian lift (+8.5 cm, strictly below the j5=0 wrist singularity!)
        tcp_now, R_now = self.env.get_tcp_pose()
        p_lift_clear = np.array([p_grasp[0], p_grasp[1], p_grasp[2] + 0.085], dtype=np.float64)
        cmds_lift1, q_lift1 = self._plan_cartesian(
            tcp_now, R_now, p_lift_clear, R_grasp, self.env.get_arm_state()[0], 0.0, n_steps=7
        )
        obs, info, done = self._exec_cmds(cmds_lift1, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        # Step 3b: Smooth joint-space shoulder elevation (+11 cm more -> Z ~ 0.22 m, ZERO wrist flip!)
        q_now = self.env.get_arm_state()[0]
        q_lift_hi = q_now.copy()
        q_lift_hi[1] = max(float(self.env.arm_ll[1]), q_now[1] - 0.32)
        q_lift_hi[2] = max(float(self.env.arm_ll[2]), q_now[2] - 0.12)
        obs, info, done = self._exec_cmds(
            self._plan_segment(q_now, q_lift_hi, 0.0, n_steps=6),
            obs,
            info,
            records,
            add_noise=add_noise,
        )
        if done:
            return self._pack(records, info, mode, fail_type)

        # Intentional mid-air drop failure
        if fail_type == "midair_drop":
            q_drop = self.env.prev_q_cmd.copy()
            obs, info, _ = self._exec_cmds([(q_drop, 1.0)] * 16, obs, info, records, add_noise=add_noise)
            return self._pack(records, info, mode, fail_type)

        return self._finish_flip_and_place(
            obs, info, records, com0, do_flip, pitch_place, mode, fail_type, add_noise
        )

    def _finish_flip_and_place(
        self,
        obs: Dict[str, np.ndarray],
        info: Dict[str, Any],
        records: List[Dict[str, Any]],
        com0: np.ndarray,
        do_flip: bool,
        pitch_place: float,
        mode: str,
        fail_type: Optional[str],
        add_noise: bool,
    ) -> Dict[str, Any]:
        rng = self.env.rng
        cfg = self.env.sim_cfg

        # Phase 4: Conditional 180-deg flip (verified singularity-free j4=+90, j5=0, j6: -90 -> +90 roll)
        # Always ending at (j4=+90, j6=+90) matches the placement IK branch (j4~+65, j6~+80) with <25 deg motion!
        place_xy = self.env.ep_place_center + rng.uniform(-cfg.place_xy_jitter, cfg.place_xy_jitter, size=2)
        if do_flip:
            j1_mid = float(math.atan2(0.5 * (com0[1] + place_xy[1]), 0.5 * (com0[0] + place_xy[0])))
            q_s0 = np.array(
                [j1_mid, math.radians(78.0), math.radians(-52.0), math.radians(90.0), 0.0, math.radians(-90.0)],
                dtype=np.float64,
            )
            q_s90 = q_s0.copy()
            q_s90[5] = 0.0
            q_s180 = q_s0.copy()
            q_s180[5] = math.radians(90.0)
            for q_wp, n_st in ((q_s0, 12), (q_s90, 9), (q_s180, 9)):
                obs, info, done = self._exec_cmds(
                    self._plan_segment(self.env.get_arm_state()[0], q_wp, 0.0, n_steps=n_st),
                    obs,
                    info,
                    records,
                    add_noise=add_noise,
                )
                if done:
                    return self._pack(records, info, mode, fail_type)

        # Phase 5: Move above target placement zone & compute exact low-clearance release height
        # Note: keep p_above at Z = 0.165 m so lowering to p_place stays strictly below the j5=0 singularity!
        radial_place_deg = math.degrees(math.atan2(float(place_xy[1]), float(place_xy[0])))
        approach_yaw_deg = radial_place_deg + (45.0 if do_flip else 0.0)
        R_place = compute_place_orientation(
            approach_yaw_deg=approach_yaw_deg,
            pitch_down_deg=pitch_place,
            roll_deg=180.0 if do_flip else 0.0,
        )

        # Compute exact TCP height so lowest bracket vertex sits ~10 mm above table on release
        tcp_now, R_tcp_now = self.env.get_tcp_pose()
        orig_now, R_b_now, _ = self.env.get_bracket_pose()
        p_rel = R_tcp_now.T @ (orig_now - tcp_now)
        R_rel = R_tcp_now.T @ R_b_now
        v_pred = ((R_place @ R_rel) @ self.env.hull_vertices.T).T + (R_place @ p_rel)
        min_z_rel = float(v_pred[:, 2].min())
        z_tcp_place = max(0.010 - min_z_rel, 0.034)

        com_rel_at_place = R_place @ (p_rel + R_rel @ self.env.com_local)
        tcp_xy_place = place_xy - com_rel_at_place[:2]
        tcp_xy_place[0] = float(np.clip(tcp_xy_place[0], 0.30, 0.54))
        tcp_xy_place[1] = float(np.clip(tcp_xy_place[1], 0.05, 0.30))

        p_place = np.array([tcp_xy_place[0], tcp_xy_place[1], z_tcp_place], dtype=np.float64)
        p_above = np.array([tcp_xy_place[0], tcp_xy_place[1], z_tcp_place + 0.115], dtype=np.float64)

        # Solve p_place FIRST, then warm-start p_above from q_place so descent has ZERO branch flip!
        q_pl_target, _, _ = self.env.ik.solve(p_place, R_place, q_cur=self.env.get_arm_state()[0], fast=False)
        q_ab_ik, pe_a, re_a = self.env.ik.solve(p_above, R_place, q_cur=q_pl_target, fast=True)
        if pe_a < 0.004 and re_a < 2.0 and float(np.max(np.abs(q_ab_ik - q_pl_target))) < 0.85:
            q_ab = q_ab_ik
        else:
            q_ab = q_pl_target.copy()
            q_ab[1] = max(float(self.env.arm_ll[1]), q_pl_target[1] - 0.34)
            q_ab[2] = max(float(self.env.arm_ll[2]), q_pl_target[2] - 0.10)

        obs, info, done = self._exec_cmds(
            self._plan_segment(self.env.get_arm_state()[0], q_ab, 0.0, n_steps=12),
            obs,
            info,
            records,
            add_noise=add_noise,
        )
        if done:
            return self._pack(records, info, mode, fail_type)

        if mode == "recovery" and rng.random() < 0.5:
            p_p_pert = p_above + rng.uniform([-0.025, -0.025, -0.015], [0.025, 0.025, 0.02])
            q_pp, pe_pp, _ = self.env.ik.solve(p_p_pert, R_place, q_cur=q_ab, fast=True)
            if pe_pp > 0.005 or float(np.max(np.abs(q_pp - q_ab))) > 0.7:
                q_pp = np.clip(
                    q_ab + rng.uniform([-0.08, -0.10, -0.08, -0.08, -0.08, -0.08], [0.08, 0.04, 0.08, 0.08, 0.08, 0.08]),
                    self.env.arm_ll,
                    self.env.arm_ul,
                )
            obs, info, done = self._exec_cmds(
                self._plan_segment(self.env.get_arm_state()[0], q_pp, 0.0, n_steps=6),
                obs,
                info,
                records,
                add_noise=add_noise,
            )
            if done:
                return self._pack(records, info, mode, fail_type)

        # Gently lower onto target mat (Cartesian if same branch, smooth joint-space if near singularity)
        tcp_now, R_now = self.env.get_tcp_pose()
        cmds_low, q_low_end = self._plan_cartesian(
            tcp_now, R_now, p_place, R_place, self.env.get_arm_state()[0], 0.0, n_steps=10
        )
        if float(np.linalg.norm(self.env.ik.fk_tcp(q_low_end)[0] - p_place)) > 0.015:
            cmds_low = self._plan_segment(self.env.get_arm_state()[0], q_pl_target, 0.0, n_steps=10)
        obs, info, done = self._exec_cmds(cmds_low, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        # Phase 6: Open gripper cleanly, retract upward/back, and let bracket settle on table
        q_pl = self.env.prev_q_cmd.copy()
        obs, info, done = self._exec_cmds([(q_pl, 1.0)] * 4, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        tcp_rel, R_rel_now = self.env.get_tcp_pose()
        p_ret = tcp_rel - 0.07 * R_rel_now[:, 2] + np.array([0.0, 0.0, 0.085], dtype=np.float64)
        cmds_ret, _ = self._plan_cartesian(
            tcp_rel, R_rel_now, p_ret, R_rel_now, self.env.get_arm_state()[0], 1.0, n_steps=8
        )
        obs, info, done = self._exec_cmds(cmds_ret, obs, info, records, add_noise=add_noise)
        if done:
            return self._pack(records, info, mode, fail_type)

        q_ret = self.env.prev_q_cmd.copy()
        obs, info, _ = self._exec_cmds([(q_ret, 1.0)] * 10, obs, info, records, add_noise=add_noise, stop_on_success=False)

        # Final terminal observation frame so every transition t -> t+1 has a valid next obs
        records.append(
            {
                "top_rgb": obs["top_rgb"],
                "wrist_rgb": obs["wrist_rgb"],
                "proprio": obs["proprio"],
                "q_cmd": q_ret.astype(np.float32),
                "grip_cmd": np.float32(1.0),
                "q_meas": obs["proprio"][:6].astype(np.float32),
                "coated_up": np.float32(1.0 if info["coated_up"] else 0.0),
                "progress": np.float32(info["progress"]),
                "fail_now": np.float32(1.0 if info["fail_now"] else 0.0),
            }
        )
        return self._pack(records, info, mode, fail_type)

    def _pack(
        self,
        records: List[Dict[str, Any]],
        final_info: Dict[str, Any],
        mode: str,
        fail_type: Optional[str],
    ) -> Dict[str, Any]:
        T = len(records)
        top_rgb = np.stack([r["top_rgb"] for r in records], axis=0)
        wrist_rgb = np.stack([r["wrist_rgb"] for r in records], axis=0)
        proprio = np.stack([r["proprio"] for r in records], axis=0)
        q_cmd = np.stack([r["q_cmd"] for r in records], axis=0)
        grip_cmd = np.array([r["grip_cmd"] for r in records], dtype=np.float32)
        coated_up = np.array([r["coated_up"] for r in records], dtype=np.float32)
        raw_fail = np.array([r["fail_now"] for r in records], dtype=np.float32)

        success = bool(final_info["success"])
        if success:
            t_prog = np.linspace(0.05, 1.0, T, dtype=np.float32)
            raw_prog = np.array([r["progress"] for r in records], dtype=np.float32)
            progress = np.maximum(raw_prog, 0.7 * t_prog)
            progress[-5:] = 1.0
        else:
            progress = np.array([r["progress"] for r in records], dtype=np.float32) * 0.35

        fail_horizon = np.zeros(T, dtype=np.float32)
        if not success:
            fail_idx = np.where(raw_fail > 0.5)[0]
            if len(fail_idx) > 0:
                first_f = int(fail_idx[0])
                fail_horizon[max(0, first_f - 16) :] = 1.0
            else:
                fail_horizon[max(0, T - 36) :] = 1.0

        return {
            "top_rgb": top_rgb,
            "wrist_rgb": wrist_rgb,
            "proprio": proprio,
            "q_cmd": q_cmd,
            "grip_cmd": grip_cmd,
            "coated_up": coated_up,
            "progress": progress,
            "fail_horizon": fail_horizon,
            "success": success,
            "is_expert": 1.0 if (success and mode in ("expert", "recovery")) else 0.0,
            "mode": mode,
            "fail_type": fail_type or "",
            "start_face": final_info["start_face"],
            "tilt_deg": float(final_info["tilt_deg"]),
            "dist_place": float(final_info["dist_place"]),
            "table_hits": int(self.env.table_hit_count),
        }
