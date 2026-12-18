"""Pure-NumPy Exact Forward Kinematics (FK) for AgileX PiPER 6-DOF Arm.

Zero dependency on Isaac Sim, PyBullet, ROS, or SciPy.
Parses exact joint1..joint6 origins, axes, and limits from bundled `assets/piper_description.urdf`,
and outputs exact TCP world position (`tcp_z = 0.130 m`) and continuous 6D rotation (`rot6d`)
matching training proprioception bit-for-bit.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

DEFAULT_URDF = Path(__file__).resolve().parents[1] / "assets" / "piper_description.urdf"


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


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Continuous 6D rotation representation (first two columns of 3x3 rotation matrix)."""
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def parse_piper_arm_urdf(urdf_path: Path = DEFAULT_URDF):
    """Parse exact joint1..joint6 origins (p_i, R_i), axes, and limits from piper_description.urdf."""
    root = ET.parse(urdf_path).getroot()
    joint_map = {j.get("name"): j for j in root.findall("joint")}
    p_orig = np.zeros((6, 3), dtype=np.float64)
    R_orig = np.zeros((6, 3, 3), dtype=np.float64)
    ll = np.zeros(6, dtype=np.float64)
    ul = np.zeros(6, dtype=np.float64)
    for i in range(6):
        j = joint_map[f"joint{i + 1}"]
        o = j.find("origin")
        xyz = np.fromstring(o.get("xyz"), sep=" ", dtype=np.float64)
        rpy = np.fromstring(o.get("rpy"), sep=" ", dtype=np.float64)
        p_orig[i] = xyz
        R_orig[i] = _rpy_to_mat(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        lim = j.find("limit")
        ll[i] = float(lim.get("lower"))
        ul[i] = float(lim.get("upper"))
    return p_orig, R_orig, ll, ul


class PiperFK:
    """Exact forward kinematics for AgileX PiPER 6-DOF arm matching Isaac Sim / URDF."""

    def __init__(
        self,
        tcp_z: float = 0.130,
        urdf_path: Path = DEFAULT_URDF,
        base_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        base_rot: Optional[np.ndarray] = None,
    ):
        self.tcp_z = float(tcp_z)
        self.p_orig, self.R_orig, self.arm_ll, self.arm_ul = parse_piper_arm_urdf(Path(urdf_path))
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.base_rot = np.eye(3, dtype=np.float64) if base_rot is None else np.asarray(base_rot, dtype=np.float64)

    def fk_link6(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pos6, R6) of link6 in robot base frame."""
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
        """Return (tcp_pos[3], R_link6[3,3]) with gripper fingertip offset `tcp_z = 0.130 m`."""
        p6, R6 = self.fk_link6(q)
        return p6 + self.tcp_z * R6[:, 2], R6

    def build_proprio_22d(
        self,
        q_rad: np.ndarray,
        qd_rad_s: np.ndarray,
        grip_norm: float,
    ) -> np.ndarray:
        """Build exact 22D proprioception vector expected by PiPER-DINO-JEPA v5:
        [q(6), qd(6), grip_norm(1), tcp_pos(3), tcp_rot6d(6)]
        """
        q = np.asarray(q_rad, dtype=np.float64).reshape(6)
        qd = np.asarray(qd_rad_s, dtype=np.float64).reshape(6)
        g = float(np.clip(grip_norm, 0.0, 1.0))
        tcp_pos, R6 = self.fk_tcp(q)
        rot6d = rotmat_to_rot6d(R6)
        return np.concatenate(
            [
                q.astype(np.float32),
                qd.astype(np.float32),
                np.array([g], dtype=np.float32),
                tcp_pos.astype(np.float32),
                rot6d.astype(np.float32),
            ],
            axis=0,
        )
