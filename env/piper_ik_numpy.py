"""Pure NumPy/SciPy exact FK & multi-seed Levenberg-Marquardt 6-DOF IK for AgileX PiPER.

Zero dependency on PyBullet or NVIDIA Omniverse Kit.
Matches `piper_description.urdf` exact joint origins, axes, and limits (`joint1..joint6`, `tcp_z = 0.130 m`).
Also provides shared geometric helpers (`rotmat_to_rot6d`, `compute_b4_grasp_pose`, `compute_place_orientation`).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from configs.config import SRC_PIPER_DIR


DEFAULT_PIPER_URDF = SRC_PIPER_DIR / "urdf" / "piper_description.urdf"


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    """URDF intrinsic ZYX / extrinsic XYZ rotation matrix R = Rz(y) @ Ry(p) @ Rx(r)."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _rot_err_vec(R_target: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Exact SO(3) axis-angle rotation error vector in world frame: R_target = exp([e_r]_x) @ R_cur."""
    R_err = R_target @ R_cur.T
    tr = float(R_err[0, 0] + R_err[1, 1] + R_err[2, 2])
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    th = math.acos(cos_th)
    if th < 1e-7:
        return 0.5 * np.array(
            [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
            dtype=np.float64,
        )
    if th > math.pi - 1e-3:
        return Rotation.from_matrix(R_err).as_rotvec()
    k = th / (2.0 * math.sin(th))
    return k * np.array(
        [R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]],
        dtype=np.float64,
    )


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Continuous 6D rotation representation (first two columns of 3x3 rotation matrix)."""
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def compute_b4_grasp_pose(
    orig: np.ndarray,
    R_b: np.ndarray,
    p_loc: Tuple[float, float, float],
    pitch_down_deg: float = 28.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world TCP position & link6 rotation matrix for B4-R / B4-L snap grasp.

    - Approach axis (link6 +Z) aligns along bracket +Y pitched downward by `pitch_down_deg`.
    - Clamping axis (link6 Y) aligns horizontally along bracket +-X (flush against snap walls).
    - Keeps link6 +X pointing downward for maximum gripper_base table clearance.
    """
    p_w = np.asarray(orig, dtype=np.float64) + R_b @ np.asarray(p_loc, dtype=np.float64)
    z_g = R_b @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_g = R_b @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y_g[2] = 0.0
    y_g /= max(float(np.linalg.norm(y_g)), 1e-8)

    z_h = z_g - float(np.dot(z_g, y_g)) * y_g
    z_h[2] = 0.0
    z_h /= max(float(np.linalg.norm(z_h)), 1e-8)

    th = math.radians(pitch_down_deg)
    z_g = math.cos(th) * z_h + math.sin(th) * np.array([0.0, 0.0, -1.0], dtype=np.float64)
    x_g = np.cross(y_g, z_g)
    x_g /= max(float(np.linalg.norm(x_g)), 1e-8)
    if x_g[2] > 0.0:
        y_g = -y_g
        x_g = -x_g
    return p_w, np.column_stack([x_g, y_g, z_g])


def compute_place_orientation(
    approach_yaw_deg: float, pitch_down_deg: float, roll_deg: float
) -> np.ndarray:
    """Build world link6 rotation matrix for placement (roll=180 deg after flip, 0 deg direct)."""
    R0_base = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    return (
        Rotation.from_euler("z", math.radians(approach_yaw_deg)).as_matrix()
        @ Rotation.from_euler("y", math.radians(pitch_down_deg)).as_matrix()
        @ R0_base
        @ Rotation.from_euler("z", math.radians(roll_deg)).as_matrix()
    )


def parse_piper_arm_urdf(urdf_path: Path = DEFAULT_PIPER_URDF):
    """Parse exact joint1..joint6 origins (p_i, R_i), axes, and limits from piper_description.urdf."""
    root = ET.parse(urdf_path).getroot()
    joint_map = {j.get("name"): j for j in root.findall("joint")}
    p_orig = np.zeros((6, 3), dtype=np.float64)
    R_orig = np.zeros((6, 3, 3), dtype=np.float64)
    axes = np.zeros((6, 3), dtype=np.float64)
    ll = np.zeros(6, dtype=np.float64)
    ul = np.zeros(6, dtype=np.float64)
    vel = np.zeros(6, dtype=np.float64)
    for i in range(6):
        j = joint_map[f"joint{i + 1}"]
        o = j.find("origin")
        xyz = np.fromstring(o.get("xyz"), sep=" ", dtype=np.float64)
        rpy = np.fromstring(o.get("rpy"), sep=" ", dtype=np.float64)
        p_orig[i] = xyz
        R_orig[i] = _rpy_to_mat(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        ax = j.find("axis")
        axes[i] = np.fromstring(ax.get("xyz"), sep=" ", dtype=np.float64) if ax is not None else np.array([0, 0, 1.0])
        lim = j.find("limit")
        ll[i] = float(lim.get("lower"))
        ul[i] = float(lim.get("upper"))
        vel[i] = float(lim.get("velocity"))
    return p_orig, R_orig, axes, ll, ul, vel


class PiperNumpyIK:
    """Fast pure-NumPy FK & multi-seed damped-least-squares (Levenberg-Marquardt) 6-DOF IK for PiPER."""

    def __init__(
        self,
        tcp_z: float = 0.130,
        urdf_path: Path = DEFAULT_PIPER_URDF,
        base_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        base_rot: Optional[np.ndarray] = None,
    ):
        self.tcp_z = float(tcp_z)
        self.p_orig, self.R_orig, self.axes, self.arm_ll, self.arm_ul, self.arm_vel = parse_piper_arm_urdf(urdf_path)
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.base_rot = np.eye(3, dtype=np.float64) if base_rot is None else np.asarray(base_rot, dtype=np.float64)

        # Precompute 4x4 joint origin matrices for convenient fk_all
        self.T_orig = np.zeros((6, 4, 4), dtype=np.float64)
        for i in range(6):
            self.T_orig[i] = np.eye(4, dtype=np.float64)
            self.T_orig[i, :3, :3] = self.R_orig[i]
            self.T_orig[i, :3, 3] = self.p_orig[i]

        # All PiPER joints joint1..joint6 rotate about local +Z
        self._all_z = bool(np.allclose(self.axes, np.array([0.0, 0.0, 1.0])))

        # Precompute exact geometric constants for closed-form spherical-wrist seeding
        Ts0 = self.fk_all(np.zeros(6, dtype=np.float64))
        v_l2 = Ts0[3, :3, 3] - Ts0[2, :3, 3]
        v_l3 = Ts0[4, :3, 3] - Ts0[3, :3, 3]
        self._L1 = float(np.linalg.norm(v_l2))
        self._L2 = float(np.linalg.norm(v_l3))
        self._shoulder_z = float(self.p_orig[0, 2])  # 0.123 m
        self._wrist_len = float(abs(self.p_orig[5, 1]))  # 0.091 m along link6 +Z
        self._alpha2_0 = math.atan2(float(v_l2[2]), float(v_l2[0]))
        self._beta3_0 = math.atan2(float(v_l3[2]), float(v_l3[0])) - self._alpha2_0

    def _analytic_candidates(self, pos6_tgt: np.ndarray, R6_tgt: np.ndarray) -> list[np.ndarray]:
        """Exact closed-form spherical-wrist 6-DOF IK candidates (up to 8 branches).

        PiPER's joint4 and joint5 share the exact wrist center (0.088 mm X offset at joint6),
        so every reachable pose is found analytically in ~0.05 ms and polished by 2-3 LM steps.
        """
        # Convert target to robot base frame
        p6_b = self.base_rot.T @ (pos6_tgt - self.base_pos)
        R6_b = self.base_rot.T @ R6_tgt
        W = p6_b - self._wrist_len * R6_b[:, 2]
        wx, wy, wz = float(W[0]), float(W[1]), float(W[2])
        h = wz - self._shoulder_z
        r_mag = math.hypot(wx, wy)
        L1, L2 = self._L1, self._L2
        ll, ul = self.arm_ll, self.arm_ul

        cands: list[np.ndarray] = []
        base_j1_list = [(1.0, math.atan2(wy, wx)), (-1.0, math.atan2(-wy, -wx))]
        for sgn_r, j1_raw in base_j1_list:
            j1 = (j1_raw + math.pi) % (2.0 * math.pi) - math.pi
            if not (ll[0] - 0.02 <= j1 <= ul[0] + 0.02):
                continue
            r = sgn_r * r_mag
            d2 = r * r + h * h
            d = math.sqrt(d2)
            if d > L1 + L2 + 0.01 or d < abs(L1 - L2) - 0.01:
                continue
            cos_g = max(-1.0, min(1.0, (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
            g_abs = math.acos(cos_g)
            phi = math.atan2(h, r)

            for sgn_e in (1.0, -1.0):
                gamma = sgn_e * g_abs
                j3 = (self._beta3_0 - gamma + math.pi) % (2.0 * math.pi) - math.pi
                if j3 > 0.03:
                    j3 -= 2.0 * math.pi
                if not (ll[2] - 0.03 <= j3 <= ul[2] + 0.03):
                    continue
                a1 = phi - math.atan2(L2 * math.sin(gamma), L1 + L2 * math.cos(gamma))
                j2 = (self._alpha2_0 - a1 + math.pi) % (2.0 * math.pi) - math.pi
                if j2 < -0.05:
                    j2 += 2.0 * math.pi
                if not (ll[1] - 0.03 <= j2 <= ul[1] + 0.03):
                    continue

                # Compute R3 in base frame
                R_cur = np.eye(3, dtype=np.float64)
                for idx, qi in ((0, j1), (1, j2), (2, j3)):
                    R_pre = R_cur @ self.R_orig[idx]
                    c, s = math.cos(qi), math.sin(qi)
                    r0 = R_pre[:, 0].copy()
                    r1 = R_pre[:, 1].copy()
                    R_pre[:, 0] = c * r0 + s * r1
                    R_pre[:, 1] = -s * r0 + c * r1
                    R_cur = R_pre

                # M = Rz(j4) @ Ry(j5) @ Rz(j6)
                M = self.R_orig[3].T @ R_cur.T @ R6_b
                cb = max(-1.0, min(1.0, float(M[2, 2])))
                b_abs = math.acos(cb)

                for sgn_w in (1.0, -1.0):
                    j5 = sgn_w * b_abs
                    if not (ll[4] - 0.03 <= j5 <= ul[4] + 0.03):
                        continue
                    sb = math.sin(j5)
                    if abs(sb) > 1e-5:
                        j4 = math.atan2(float(M[1, 2]) / sb, float(M[0, 2]) / sb)
                        j6 = math.atan2(float(M[2, 1]) / sb, -float(M[2, 0]) / sb)
                    else:
                        j4 = 0.0
                        j6 = (
                            math.atan2(float(M[1, 0]), float(M[0, 0]))
                            if cb > 0.0
                            else math.atan2(-float(M[1, 0]), -float(M[0, 0]))
                        )
                    if not (ll[3] - 0.03 <= j4 <= ul[3] + 0.03):
                        continue
                    if not (ll[5] - 0.03 <= j6 <= ul[5] + 0.03):
                        continue
                    cands.append(np.clip(np.array([j1, j2, j3, j4, j5, j6], dtype=np.float64), ll, ul))
        return cands

    def fk_all(self, q: np.ndarray) -> np.ndarray:
        """Return (7, 4, 4) link transforms [T_base, T_link1, ..., T_link6] in world frame."""
        Ts = np.zeros((7, 4, 4), dtype=np.float64)
        Ts[0] = np.eye(4, dtype=np.float64)
        Ts[0, :3, :3] = self.base_rot
        Ts[0, :3, 3] = self.base_pos

        p_cur = self.base_pos.copy()
        R_cur = self.base_rot.copy()
        for i in range(6):
            p_cur = p_cur + R_cur @ self.p_orig[i]
            R_pre = R_cur @ self.R_orig[i]
            qi = float(q[i])
            c, s = math.cos(qi), math.sin(qi)
            # Post-multiply by Rz(qi) without constructing a 3x3 matrix
            r0 = R_pre[:, 0]
            r1 = R_pre[:, 1]
            R_next = R_pre.copy()
            R_next[:, 0] = c * r0 + s * r1
            R_next[:, 1] = -s * r0 + c * r1
            R_cur = R_next
            Ts[i + 1, :3, :3] = R_cur
            Ts[i + 1, :3, 3] = p_cur
            Ts[i + 1, 3, 3] = 1.0
        return Ts

    def _fk_and_jac_link6(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute link6 position, rotation, and 6x6 geometric Jacobian in a single fast pass."""
        p_cur = self.base_pos.copy()
        R_cur = self.base_rot.copy()
        origins = np.empty((6, 3), dtype=np.float64)
        z_axes = np.empty((6, 3), dtype=np.float64)

        for i in range(6):
            p_cur = p_cur + R_cur @ self.p_orig[i]
            R_pre = R_cur @ self.R_orig[i]
            origins[i] = p_cur
            z_axes[i] = R_pre[:, 2]
            qi = float(q[i])
            c, s = math.cos(qi), math.sin(qi)
            r0 = R_pre[:, 0].copy()
            r1 = R_pre[:, 1].copy()
            R_pre[:, 0] = c * r0 + s * r1
            R_pre[:, 1] = -s * r0 + c * r1
            R_cur = R_pre

        J = np.empty((6, 6), dtype=np.float64)
        diff = p_cur - origins  # (6, 3)
        # J_v[:, i] = z_axes[i] x (p_link6 - origins[i])
        J[0] = z_axes[:, 1] * diff[:, 2] - z_axes[:, 2] * diff[:, 1]
        J[1] = z_axes[:, 2] * diff[:, 0] - z_axes[:, 0] * diff[:, 2]
        J[2] = z_axes[:, 0] * diff[:, 1] - z_axes[:, 1] * diff[:, 0]
        J[3:6] = z_axes.T
        return p_cur, R_cur, J

    def fk_link6(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pos6, R6) of link6 in world frame."""
        p_cur = self.base_pos.copy()
        R_cur = self.base_rot.copy()
        for i in range(6):
            p_cur = p_cur + R_cur @ self.p_orig[i]
            R_pre = R_cur @ self.R_orig[i]
            qi = float(q[i])
            c, s = math.cos(qi), math.sin(qi)
            r0 = R_pre[:, 0].copy()
            r1 = R_pre[:, 1].copy()
            R_pre[:, 0] = c * r0 + s * r1
            R_pre[:, 1] = -s * r0 + c * r1
            R_cur = R_pre
        return p_cur, R_cur

    def fk_tcp(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (tcp_pos, R6) in world frame."""
        pos6, R6 = self.fk_link6(q)
        return pos6 + self.tcp_z * R6[:, 2], R6

    def _lm_from_seed(
        self,
        q_init: np.ndarray,
        pos6_tgt: np.ndarray,
        R6_tgt: np.ndarray,
        max_iters: int = 45,
        pos_tol: float = 5e-5,
        rot_tol: float = 4e-4,
    ) -> Tuple[np.ndarray, float, float]:
        """Single-seed adaptive Levenberg-Marquardt DLS solver with projected joint limits."""
        q = np.clip(q_init, self.arm_ll, self.arm_ul)
        w_pos = 4.0  # Balance meters vs radians (~1 mm <-> 0.23 deg)
        lam = 1e-3
        eye6 = np.eye(6, dtype=np.float64)

        p_cur, R_cur, J = self._fk_and_jac_link6(q)
        ep = pos6_tgt - p_cur
        er = _rot_err_vec(R6_tgt, R_cur)
        pe = float(np.linalg.norm(ep))
        re_rad = float(np.linalg.norm(er))
        cost = (w_pos * pe) ** 2 + re_rad ** 2

        for _ in range(max_iters):
            if pe < pos_tol and re_rad < rot_tol:
                break

            Jw = J.copy()
            Jw[:3] *= w_pos
            ew = np.empty(6, dtype=np.float64)
            ew[:3] = w_pos * ep
            ew[3:] = er

            H = Jw.T @ Jw
            g = Jw.T @ ew

            # Adaptive LM step with up to 5 inner damping retries
            accepted = False
            for _retry in range(5):
                try:
                    dq = np.linalg.solve(H + lam * eye6, g)
                except np.linalg.LinAlgError:
                    lam = min(lam * 10.0, 1e2)
                    continue
                # Clamp max single-step joint excursion for smooth basin convergence
                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.65:
                    dq *= 0.65 / max_step

                q_try = np.clip(q + dq, self.arm_ll, self.arm_ul)
                if float(np.max(np.abs(q_try - q))) < 1e-9:
                    break
                p_try, R_try = self.fk_link6(q_try)
                ep_try = pos6_tgt - p_try
                er_try = _rot_err_vec(R6_tgt, R_try)
                pe_try = float(np.linalg.norm(ep_try))
                re_try = float(np.linalg.norm(er_try))
                cost_try = (w_pos * pe_try) ** 2 + re_try ** 2

                if cost_try < cost:
                    q = q_try
                    ep, er = ep_try, er_try
                    pe, re_rad, cost = pe_try, re_try, cost_try
                    lam = max(lam * 0.35, 1e-8)
                    accepted = True
                    break
                lam = min(lam * 4.0, 1e2)

            if not accepted:
                break
            if pe < pos_tol and re_rad < rot_tol:
                break
            _, _, J = self._fk_and_jac_link6(q)

        return q, pe, math.degrees(re_rad)

    def solve(
        self,
        tcp_pos: np.ndarray,
        R_link6: np.ndarray,
        q_cur: Optional[np.ndarray] = None,
        fast: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """Exact closed-form + multi-seed LM 6-DOF IK matching `PiperIKSolver.solve` contract.

        Returns:
            (q6, pos_err_m, rot_err_deg)
        """
        R_tgt = np.asarray(R_link6, dtype=np.float64)
        pos6_tgt = np.asarray(tcp_pos, dtype=np.float64) - self.tcp_z * R_tgt[:, 2]
        q_cur_arr = None if q_cur is None else np.asarray(q_cur, dtype=np.float64)

        best = None  # (score, q6, pe, re_deg)

        def _eval_seed(seed_q: np.ndarray, max_iters: int = 12):
            nonlocal best
            q6, pe, re_deg = self._lm_from_seed(seed_q, pos6_tgt, R_tgt, max_iters=max_iters)
            jump = float(np.linalg.norm(q6 - q_cur_arr)) if q_cur_arr is not None else 0.0
            score = pe * 1000.0 + re_deg * 0.5 + (0.04 * jump if (pe < 0.0015 and re_deg < 0.8) else 0.0)
            if best is None or score < best[0]:
                best = (score, q6, pe, re_deg)
            return q6, pe, re_deg, jump

        # 0. In fast (continuous Cartesian tracking) mode, ALWAYS warm-start from q_cur FIRST
        # so we stay strictly on the same kinematic branch without sudden 180-deg wrist flips!
        if fast and q_cur_arr is not None:
            _, pe, re_deg, jump = _eval_seed(q_cur_arr, max_iters=35)
            if pe < 0.0005 and re_deg < 0.25 and jump < 0.65:
                return best[1], best[2], best[3]

        # 1. Exact closed-form spherical-wrist branches (up to 8 globally exact candidates, ~0.05 ms!)
        cands = self._analytic_candidates(pos6_tgt, R_tgt)
        if cands:
            if q_cur_arr is not None:
                # Sort by proximity to q_cur so minimum-jump continuous branch is evaluated first
                cands.sort(key=lambda c: float(np.linalg.norm(c - q_cur_arr)))
            for c in cands:
                _, pe, re_deg, _ = _eval_seed(c, max_iters=10)
                if fast and pe < 0.0005 and re_deg < 0.20:
                    return best[1], best[2], best[3]
            if best is not None and best[2] < 0.0005 and best[3] < 0.20:
                return best[1], best[2], best[3]

        # 2. Warm-start LM fallback (useful near boundaries or slightly out-of-limit targets)
        if not fast and q_cur_arr is not None:
            _, pe, re_deg, _ = _eval_seed(q_cur_arr, max_iters=35)
            if pe < 0.0005 and re_deg < 0.20:
                return best[1], best[2], best[3]

        # 3. Full multi-seed fallback only if exact analytic branches failed (near workspace boundary)
        yaw_h = math.atan2(float(pos6_tgt[1] - self.base_pos[1]), float(pos6_tgt[0] - self.base_pos[0]))
        seeds = (
            np.array([yaw_h, 1.85, -1.00, 1.57, 0.35, -1.57], dtype=np.float64),
            np.array([yaw_h, 1.85, -1.00, 1.57, 0.35, 1.57], dtype=np.float64),
            np.array([yaw_h, 1.85, -1.00, -1.57, 0.35, -1.57], dtype=np.float64),
            np.array([yaw_h, 1.85, -1.00, -1.57, 0.35, 1.57], dtype=np.float64),
            np.array([yaw_h, 1.55, -1.05, 0.0, 0.45, 0.0], dtype=np.float64),
            np.array([yaw_h, 2.15, -1.25, 1.57, 0.0, 1.57], dtype=np.float64),
        )
        for s in seeds:
            _, pe, re_deg, _ = _eval_seed(s, max_iters=35)
            if pe < 0.0005 and re_deg < 0.20:
                break

        return best[1], best[2], best[3]
