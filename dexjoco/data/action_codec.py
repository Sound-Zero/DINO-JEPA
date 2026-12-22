"""Exact Local-TCP-Frame Relative 6D-Rotation Action Codec for DexJoCo v1.1.

Raw DexJoCo state/action layout (scalar-first quaternion `wxyz`):
- Single-arm (23D):
    [0:3]   TCP position p (xyz)
    [3:7]   TCP orientation q (qw, qx, qy, qz)
    [7:23]  16 right-hand finger joints in `(ff, mf, rf, th)` order
- Bimanual (46D):
    [0:23]  Right arm & hand: p_R(3), q_R(4), fingers_R(16) in `(ff, mf, rf, th)` order
    [23:46] Left arm & hand:  p_L(3), q_L(4), fingers_L(16) in `(rf, mf, ff, th)` order
            (see official `dexjoco/common.py:67-78`!)

Internal canonical layout (`25D` per arm -> `25D` single-arm / `50D` bimanual):
- State (`encode_state`):
    Per arm: `[p(3), R_6d(6), fingers_canon(16)]`
    where left-hand fingers are canonicalized `(rf, mf, ff, th) <-> (ff, mf, rf, th)`
    via the involution `LEFT_FINGER_CANON_IDX`.
- Relative Action Chunk (`encode_action_chunk` / `decode_action_chunk`):
    Anchored at current state `s_t = (p_t, R_t, f_t)` per arm:
      dp    = R_t^T @ (p_{t+k} - p_t)
      dR    = R_t^T @ R_{t+k}   -> 6D rotation = concat(dR[:, 0], dR[:, 1])
      df    = f_{t+k} - f_t     (in canonical finger order!)
    Decoded back to absolute MuJoCo action:
      p_{t+k} = p_t + R_t @ dp
      dR      = gram_schmidt(dR_6d)
      R_{t+k} = R_t @ dR
      q_{t+k} = hemisphere_align(mat_to_quat_wxyz(R_{t+k}), q_t)
      f_{t+k} = unswap_left(f_t + df)

Also provides:
- Exact $SE(3) \times \mathbb{R}^{16}$ weighted average (`se3_weighted_average`) using
  Markley (2007) quaternion averaging for temporal ensembling.
- Exact SLERP quaternion interpolation (`slerp_quat_wxyz`) for speed-warp augmentation.
- Pure PyTorch mirror helpers for differentiable batched transforms.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# Involution swapping left-hand recorded finger order (rf, mf, ff, th) <-> canonical (ff, mf, rf, th).
LEFT_FINGER_CANON_IDX = np.array(
    [8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15],
    dtype=np.int64,
)

RAW_ARM_DIM = 23
INTERNAL_ARM_DIM = 25


def _infer_bimanual_raw(arr: np.ndarray, bimanual: Optional[bool]) -> bool:
    d = arr.shape[-1]
    inferred = d == 2 * RAW_ARM_DIM
    if d not in (RAW_ARM_DIM, 2 * RAW_ARM_DIM):
        raise ValueError(f"Expected raw last dim 23 or 46, got {d}")
    if bimanual is not None and bool(bimanual) != inferred:
        raise ValueError(f"bimanual={bimanual} conflicts with raw dim {d}")
    return inferred


def _infer_bimanual_internal(arr: np.ndarray, bimanual: Optional[bool]) -> bool:
    d = arr.shape[-1]
    inferred = d == 2 * INTERNAL_ARM_DIM
    if d not in (INTERNAL_ARM_DIM, 2 * INTERNAL_ARM_DIM):
        raise ValueError(f"Expected internal last dim 25 or 50, got {d}")
    if bimanual is not None and bool(bimanual) != inferred:
        raise ValueError(f"bimanual={bimanual} conflicts with internal dim {d}")
    return inferred


def normalize_quat_wxyz(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize scalar-first quaternion(s) `(..., 4)` to unit length."""
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = norm > eps
    out = np.where(safe, q / np.where(safe, norm, 1.0), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    return out


def align_quat_hemisphere(q: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Flip sign of `q` wherever `dot(q, q_ref) < 0` so both lie in the same hemisphere."""
    q = np.asarray(q, dtype=np.float64)
    q_ref = np.asarray(q_ref, dtype=np.float64)
    dots = np.sum(q * q_ref, axis=-1, keepdims=True)
    return np.where(dots < 0.0, -q, q)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert scalar-first unit quaternion `(..., 4)` -> rotation matrix `(..., 3, 3)`."""
    q = normalize_quat_wxyz(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)

    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)

    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = np.stack((r00, r01, r02), axis=-1)
    row1 = np.stack((r10, r11, r12), axis=-1)
    row2 = np.stack((r20, r21, r22), axis=-1)
    return np.stack((row0, row1, row2), axis=-2)


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Exact vectorized Shepperd's method: rotation matrix `(..., 3, 3)` -> unit quat `(..., 4)` `wxyz`."""
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    n = R_flat.shape[0]
    q = np.empty((n, 4), dtype=np.float64)

    r00, r01, r02 = R_flat[:, 0, 0], R_flat[:, 0, 1], R_flat[:, 0, 2]
    r10, r11, r12 = R_flat[:, 1, 0], R_flat[:, 1, 1], R_flat[:, 1, 2]
    r20, r21, r22 = R_flat[:, 2, 0], R_flat[:, 2, 1], R_flat[:, 2, 2]

    trace = r00 + r11 + r22
    # Select numerically largest denominator branch per matrix
    choices = np.stack((trace, r00, r11, r22), axis=-1)
    branch = np.argmax(choices, axis=-1)

    m0 = branch == 0
    if np.any(m0):
        s = np.sqrt(np.maximum(1.0 + trace[m0], 1e-15)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (r21[m0] - r12[m0]) / s
        q[m0, 2] = (r02[m0] - r20[m0]) / s
        q[m0, 3] = (r10[m0] - r01[m0]) / s

    m1 = branch == 1
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + r00[m1] - r11[m1] - r22[m1], 1e-15)) * 2.0
        q[m1, 0] = (r21[m1] - r12[m1]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (r01[m1] + r10[m1]) / s
        q[m1, 3] = (r02[m1] + r20[m1]) / s

    m2 = branch == 2
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + r11[m2] - r00[m2] - r22[m2], 1e-15)) * 2.0
        q[m2, 0] = (r02[m2] - r20[m2]) / s
        q[m2, 1] = (r01[m2] + r10[m2]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (r12[m2] + r21[m2]) / s

    m3 = branch == 3
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + r22[m3] - r00[m3] - r11[m3], 1e-15)) * 2.0
        q[m3, 0] = (r10[m3] - r01[m3]) / s
        q[m3, 1] = (r02[m3] + r20[m3]) / s
        q[m3, 2] = (r12[m3] + r21[m3]) / s
        q[m3, 3] = 0.25 * s

    q = normalize_quat_wxyz(q)
    return q.reshape(*orig_shape, 4)


def mat_to_rot6d(R: np.ndarray) -> np.ndarray:
    """Extract Zhou et al. 6D rotation representation: first two columns of R `(..., 3, 3)` -> `(..., 6)`."""
    R = np.asarray(R, dtype=np.float64)
    return np.concatenate((R[..., :, 0], R[..., :, 1]), axis=-1)


def rot6d_to_mat(rot6d: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Gram-Schmidt orthogonalize 6D rotation `(..., 6)` -> valid SO(3) matrix `(..., 3, 3)`."""
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]

    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = np.where(n1 > eps, a1 / np.where(n1 > eps, n1, 1.0), np.array([1.0, 0.0, 0.0], dtype=np.float64))

    proj = np.sum(b1 * a2, axis=-1, keepdims=True)
    u2 = a2 - proj * b1
    n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    # Fallback vector guaranteed non-collinear with b1 if degenerate
    fallback = np.where(
        np.abs(b1[..., 0:1]) < 0.9,
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    fallback = fallback - np.sum(b1 * fallback, axis=-1, keepdims=True) * b1
    fallback = fallback / np.maximum(np.linalg.norm(fallback, axis=-1, keepdims=True), eps)
    b2 = np.where(n2 > eps, u2 / np.where(n2 > eps, n2, 1.0), fallback)

    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def rotvec_to_mat(rotvec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Rodrigues formula: axis-angle vector `(..., 3)` -> SO(3) matrix `(..., 3, 3)`."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    theta = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = rotvec / safe_theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zeros = np.zeros_like(kx)
    K = np.stack(
        (
            np.stack((zeros, -kz, ky), axis=-1),
            np.stack((kz, zeros, -kx), axis=-1),
            np.stack((-ky, kx, zeros), axis=-1),
        ),
        axis=-2,
    )
    th = theta[..., None]
    sin_t = np.where(small[..., None], th - (th**3) / 6.0, np.sin(th))
    one_minus_cos = np.where(small[..., None], 0.5 * th**2 - (th**4) / 24.0, 1.0 - np.cos(th))
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    return eye + sin_t * K + one_minus_cos * (K @ K)


def slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray | float) -> np.ndarray:
    """Exact spherical linear interpolation between scalar-first quaternions `q0`, `q1` at fraction `alpha`."""
    q0 = normalize_quat_wxyz(q0)
    q1 = normalize_quat_wxyz(q1)
    q1 = align_quat_hemisphere(q1, q0)

    alpha_arr = np.asarray(alpha, dtype=np.float64)
    if alpha_arr.ndim < q0.ndim:
        alpha_arr = alpha_arr[..., None]

    dot = np.clip(np.sum(q0 * q1, axis=-1, keepdims=True), -1.0, 1.0)
    nearly_linear = dot > 0.999995

    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta = np.sin(theta)
    safe_sin = np.where(nearly_linear, 1.0, sin_theta)
    w0 = np.sin((1.0 - alpha_arr) * theta) / safe_sin
    w1 = np.sin(alpha_arr * theta) / safe_sin

    q_slerp = w0 * q0 + w1 * q1
    q_lerp = (1.0 - alpha_arr) * q0 + alpha_arr * q1
    q_out = np.where(nearly_linear, q_lerp, q_slerp)
    return normalize_quat_wxyz(q_out)


def _swap_left_fingers(fingers: np.ndarray) -> np.ndarray:
    """Swap left-hand finger order `(rf, mf, ff, th) <-> (ff, mf, rf, th)`."""
    return fingers[..., LEFT_FINGER_CANON_IDX]


def encode_state(
    raw_state: np.ndarray,
    bimanual: Optional[bool] = None,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Encode raw DexJoCo state `(..., 23|46)` -> canonical internal proprio `(..., 25|50)`.

    Per arm: `[p(3), R_6d(6), fingers_canon(16)]`. Left-hand fingers are canonicalized.
    """
    raw = np.asarray(raw_state, dtype=np.float64)
    is_bi = _infer_bimanual_raw(raw, bimanual)
    n_arms = 2 if is_bi else 1

    blocks = []
    for arm_idx in range(n_arms):
        off = arm_idx * RAW_ARM_DIM
        p = raw[..., off : off + 3]
        q = raw[..., off + 3 : off + 7]
        f = raw[..., off + 7 : off + 23]
        if is_bi and arm_idx == 1:
            f = _swap_left_fingers(f)
        R = quat_wxyz_to_mat(q)
        r6 = mat_to_rot6d(R)
        blocks.append(np.concatenate((p, r6, f), axis=-1))
    out = np.concatenate(blocks, axis=-1)
    return out.astype(dtype, copy=False)


def decode_state(
    prop_state: np.ndarray,
    bimanual: Optional[bool] = None,
    q_ref: Optional[np.ndarray] = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Inverse of `encode_state`: canonical `(..., 25|50)` -> raw DexJoCo `(..., 23|46)`."""
    prop = np.asarray(prop_state, dtype=np.float64)
    is_bi = _infer_bimanual_internal(prop, bimanual)
    n_arms = 2 if is_bi else 1

    blocks = []
    for arm_idx in range(n_arms):
        off = arm_idx * INTERNAL_ARM_DIM
        p = prop[..., off : off + 3]
        r6 = prop[..., off + 3 : off + 9]
        f = prop[..., off + 9 : off + 25]
        if is_bi and arm_idx == 1:
            f = _swap_left_fingers(f)
        q = mat_to_quat_wxyz(rot6d_to_mat(r6))
        if q_ref is not None:
            raw_off = arm_idx * RAW_ARM_DIM
            q = align_quat_hemisphere(q, np.asarray(q_ref, dtype=np.float64)[..., raw_off + 3 : raw_off + 7])
        blocks.append(np.concatenate((p, q, f), axis=-1))
    out = np.concatenate(blocks, axis=-1)
    return out.astype(dtype, copy=False)


def encode_action_chunk(
    raw_state_t: np.ndarray,
    raw_actions_chunk: np.ndarray,
    bimanual: Optional[bool] = None,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Encode absolute raw action chunk `(..., H, 23|46)` relative to TCP frame at `raw_state_t` `(..., 23|46)`.

    Per arm:
      dp = R_t^T @ (p_{t+k} - p_t)
      dR = R_t^T @ R_{t+k} -> first 2 cols (6D)
      df = f_{t+k} - f_t   (canonical finger order)
    Returns `(..., H, 25|50)`.
    """
    state = np.asarray(raw_state_t, dtype=np.float64)
    actions = np.asarray(raw_actions_chunk, dtype=np.float64)
    is_bi = _infer_bimanual_raw(state, bimanual)
    _infer_bimanual_raw(actions, is_bi)
    if actions.ndim != state.ndim + 1:
        raise ValueError(
            f"Expected raw_actions_chunk.ndim == raw_state_t.ndim + 1, "
            f"got state {state.shape} and actions {actions.shape}"
        )

    n_arms = 2 if is_bi else 1
    blocks = []
    for arm_idx in range(n_arms):
        off = arm_idx * RAW_ARM_DIM
        p_t = state[..., None, off : off + 3]          # (..., 1, 3)
        q_t = state[..., None, off + 3 : off + 7]      # (..., 1, 4)
        f_t = state[..., None, off + 7 : off + 23]     # (..., 1, 16)

        p_k = actions[..., off : off + 3]              # (..., H, 3)
        q_k = actions[..., off + 3 : off + 7]          # (..., H, 4)
        f_k = actions[..., off + 7 : off + 23]         # (..., H, 16)

        if is_bi and arm_idx == 1:
            f_t = _swap_left_fingers(f_t)
            f_k = _swap_left_fingers(f_k)

        R_t = quat_wxyz_to_mat(q_t)                    # (..., 1, 3, 3)
        R_k = quat_wxyz_to_mat(q_k)                    # (..., H, 3, 3)

        # Row-vector form of R_t^T @ (p_k - p_t): (p_k - p_t) @ R_t
        dp = np.einsum("...hi,...hij->...hj", p_k - p_t, R_t)
        # Relative rotation in local TCP frame: R_t^T @ R_k
        R_t_T = np.swapaxes(R_t, -1, -2)
        dR = np.matmul(R_t_T, R_k)
        dR_6d = mat_to_rot6d(dR)
        df = f_k - f_t

        blocks.append(np.concatenate((dp, dR_6d, df), axis=-1))

    out = np.concatenate(blocks, axis=-1)
    return out.astype(dtype, copy=False)


def decode_action_chunk(
    raw_state_t: np.ndarray,
    rel_chunk: np.ndarray,
    bimanual: Optional[bool] = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Decode local-TCP relative 6D-rot chunk `(..., H, 25|50)` back to absolute MuJoCo actions `(..., H, 23|46)`.

    Reconstructs:
      p_{t+k} = p_t + R_t @ dp
      dR      = Gram-Schmidt(dR_6d)
      R_{t+k} = R_t @ dR
      q_{t+k} = hemisphere-aligned `quat_wxyz` aligned with `q_t`
      f_{t+k} = unswap_left(f_t + df)
    """
    state = np.asarray(raw_state_t, dtype=np.float64)
    rel = np.asarray(rel_chunk, dtype=np.float64)
    is_bi = _infer_bimanual_raw(state, bimanual)
    _infer_bimanual_internal(rel, is_bi)
    if rel.ndim != state.ndim + 1:
        raise ValueError(
            f"Expected rel_chunk.ndim == raw_state_t.ndim + 1, "
            f"got state {state.shape} and rel_chunk {rel.shape}"
        )

    n_arms = 2 if is_bi else 1
    blocks = []
    for arm_idx in range(n_arms):
        raw_off = arm_idx * RAW_ARM_DIM
        int_off = arm_idx * INTERNAL_ARM_DIM

        p_t = state[..., None, raw_off : raw_off + 3]          # (..., 1, 3)
        q_t = normalize_quat_wxyz(state[..., None, raw_off + 3 : raw_off + 7])
        f_t = state[..., None, raw_off + 7 : raw_off + 23]
        if is_bi and arm_idx == 1:
            f_t = _swap_left_fingers(f_t)

        R_t = quat_wxyz_to_mat(q_t)                            # (..., 1, 3, 3)

        dp = rel[..., int_off : int_off + 3]
        dR_6d = rel[..., int_off + 3 : int_off + 9]
        df = rel[..., int_off + 9 : int_off + 25]

        # p_k = p_t + R_t @ dp
        p_k = p_t + np.einsum("...hij,...hj->...hi", R_t, dp)
        dR = rot6d_to_mat(dR_6d)
        R_k = np.matmul(R_t, dR)
        q_k = mat_to_quat_wxyz(R_k)
        q_k = align_quat_hemisphere(q_k, q_t)

        f_k = f_t + df
        if is_bi and arm_idx == 1:
            f_k = _swap_left_fingers(f_k)

        blocks.append(np.concatenate((p_k, q_k, f_k), axis=-1))

    out = np.concatenate(blocks, axis=-1)
    return out.astype(dtype, copy=False)


def perturb_raw_state(
    raw_state: np.ndarray,
    rng: np.random.Generator,
    pos_std: float = 0.003,
    rot_std_deg: float = 1.5,
    finger_std: float = 0.02,
    bimanual: Optional[bool] = None,
) -> np.ndarray:
    """Apply smooth SE(3) x R^16 co-jitter to raw state `(23|46,)` for state-action co-jitter augmentation.

    Perturbs each arm with:
      delta_p ~ N(0, pos_std^2 I_3)
      delta_R = exp([delta_theta]_x), delta_theta ~ N(0, (rot_std_rad)^2 I_3)
      delta_f ~ N(0, finger_std^2 I_16)
    Hemisphere-aligned with the input quaternion.
    """
    raw = np.asarray(raw_state, dtype=np.float64).copy()
    is_bi = _infer_bimanual_raw(raw, bimanual)
    n_arms = 2 if is_bi else 1
    rot_std_rad = float(np.deg2rad(rot_std_deg))

    for arm_idx in range(n_arms):
        off = arm_idx * RAW_ARM_DIM
        if pos_std > 0.0:
            raw[..., off : off + 3] += rng.normal(0.0, pos_std, size=raw[..., off : off + 3].shape)
        if rot_std_rad > 0.0:
            q_orig = normalize_quat_wxyz(raw[..., off + 3 : off + 7])
            R_orig = quat_wxyz_to_mat(q_orig)
            dtheta = rng.normal(0.0, rot_std_rad, size=(*raw.shape[:-1], 3))
            R_new = np.matmul(R_orig, rotvec_to_mat(dtheta))
            q_new = align_quat_hemisphere(mat_to_quat_wxyz(R_new), q_orig)
            raw[..., off + 3 : off + 7] = q_new
        if finger_std > 0.0:
            raw[..., off + 7 : off + 23] += rng.normal(
                0.0, finger_std, size=raw[..., off + 7 : off + 23].shape
            )
    return raw


def interpolate_raw_actions(
    ep_actions: np.ndarray,
    frac_indices: np.ndarray,
    bimanual: Optional[bool] = None,
) -> np.ndarray:
    """SE(3) x R^16 interpolation along an episode action trajectory `(L, 23|46)` at fractional indices `(H,)`.

    Uses linear interpolation on positions & fingers and exact SLERP on quaternions.
    """
    actions = np.asarray(ep_actions, dtype=np.float64)
    is_bi = _infer_bimanual_raw(actions, bimanual)
    L = actions.shape[0]
    idx = np.clip(np.asarray(frac_indices, dtype=np.float64), 0.0, float(L - 1))
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, L - 1)
    alpha = (idx - i0).astype(np.float64)  # (H,)

    a0 = actions[i0]  # (H, D)
    a1 = actions[i1]  # (H, D)
    n_arms = 2 if is_bi else 1
    blocks = []
    for arm_idx in range(n_arms):
        off = arm_idx * RAW_ARM_DIM
        p = (1.0 - alpha[:, None]) * a0[:, off : off + 3] + alpha[:, None] * a1[:, off : off + 3]
        q = slerp_quat_wxyz(a0[:, off + 3 : off + 7], a1[:, off + 3 : off + 7], alpha)
        f = (1.0 - alpha[:, None]) * a0[:, off + 7 : off + 23] + alpha[:, None] * a1[:, off + 7 : off + 23]
        blocks.append(np.concatenate((p, q, f), axis=-1))
    return np.concatenate(blocks, axis=-1)


def _markley_quat_average(quats: np.ndarray, weights: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """Weighted Markley (2007) quaternion average on SO(3), hemisphere-aligned to `q_ref`.

    quats:   (N, ..., 4) scalar-first unit quaternions
    weights: (N,) non-negative weights summing to 1
    q_ref:   (..., 4) reference quaternion for sign disambiguation
    """
    quats = normalize_quat_wxyz(quats)
    w = np.asarray(weights, dtype=np.float64)
    # Build weighted outer-product scatter matrix M = sum_n w_n q_n q_n^T of shape (..., 4, 4)
    # Using einsum over leading axis N
    M = np.einsum("n,n...i,n...j->...ij", w, quats, quats)
    # eigh returns eigenvalues in ascending order; principal eigenvector is index -1
    _, evecs = np.linalg.eigh(M)
    q_avg = normalize_quat_wxyz(evecs[..., :, -1])
    return align_quat_hemisphere(q_avg, normalize_quat_wxyz(q_ref))


def se3_weighted_average(
    abs_actions_list: Sequence[np.ndarray],
    weights: Sequence[float],
    bimanual: Optional[bool] = None,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Exact $SE(3) \\times \\mathbb{R}^{16}$ weighted average for temporal ensembling.

    - Euclidean weighted average on TCP positions `p` and finger joints `f`.
    - Exact Markley (2007) chordal-mean quaternion average on $SO(3)$, hemisphere-aligned
      with the highest-weight (or latest) action quaternion.
    Supports both single-step `(23|46,)` and chunk `(H, 23|46)` arrays.
    """
    if len(abs_actions_list) == 0:
        raise ValueError("abs_actions_list must be non-empty")
    if len(abs_actions_list) != len(weights):
        raise ValueError(
            f"Length mismatch: {len(abs_actions_list)} actions vs {len(weights)} weights"
        )

    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError(f"weights must be non-negative with positive sum, got {weights}")
    w = w / float(np.sum(w))

    stacked = np.stack([np.asarray(a, dtype=np.float64) for a in abs_actions_list], axis=0)
    is_bi = _infer_bimanual_raw(stacked, bimanual)
    n_arms = 2 if is_bi else 1
    ref_idx = int(np.argmax(w))

    w_broadcast = w.reshape((len(w),) + (1,) * (stacked.ndim - 1))
    blocks = []
    for arm_idx in range(n_arms):
        off = arm_idx * RAW_ARM_DIM
        p_avg = np.sum(w_broadcast * stacked[..., off : off + 3], axis=0)
        q_avg = _markley_quat_average(
            stacked[..., off + 3 : off + 7],
            w,
            q_ref=stacked[ref_idx, ..., off + 3 : off + 7],
        )
        f_avg = np.sum(w_broadcast * stacked[..., off + 7 : off + 23], axis=0)
        blocks.append(np.concatenate((p_avg, q_avg, f_avg), axis=-1))

    out = np.concatenate(blocks, axis=-1)
    return out.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# PyTorch-compatible mirror helpers (optional convenience for models/eval)
# ---------------------------------------------------------------------------
def rot6d_to_mat_torch(rot6d: "torch.Tensor", eps: float = 1e-8) -> "torch.Tensor":
    """Differentiable Gram-Schmidt 6D rotation `(..., 6)` -> SO(3) `(..., 3, 3)` in PyTorch."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(eps)
    u2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = u2 / u2.norm(dim=-1, keepdim=True).clamp_min(eps)
    b3 = torch.linalg.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def quat_wxyz_to_mat_torch(q: "torch.Tensor", eps: float = 1e-8) -> "torch.Tensor":
    """Differentiable scalar-first quaternion `(..., 4)` -> SO(3) `(..., 3, 3)` in PyTorch."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(eps)
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def get_arm_loss_weight_mask(
    bimanual: bool,
    w_pos: float = 3.0,
    w_rot6d: float = 2.0,
    w_finger: float = 1.0,
) -> np.ndarray:
    """Return per-dimension loss weights `(25,)` or `(50,)` matching `[dp(3), dR_6d(6), df(16)]` per arm."""
    arm = np.concatenate(
        (
            np.full(3, float(w_pos), dtype=np.float32),
            np.full(6, float(w_rot6d), dtype=np.float32),
            np.full(16, float(w_finger), dtype=np.float32),
        )
    )
    return np.concatenate((arm, arm), axis=0) if bimanual else arm


def split_internal_dims(bimanual: bool) -> Tuple[Tuple[slice, ...], Tuple[slice, ...], Tuple[slice, ...]]:
    """Return `(pos_slices, rot6d_slices, finger_slices)` for 25D single-arm or 50D bimanual vectors."""
    n_arms = 2 if bimanual else 1
    pos_s = tuple(slice(i * INTERNAL_ARM_DIM, i * INTERNAL_ARM_DIM + 3) for i in range(n_arms))
    rot_s = tuple(slice(i * INTERNAL_ARM_DIM + 3, i * INTERNAL_ARM_DIM + 9) for i in range(n_arms))
    fin_s = tuple(slice(i * INTERNAL_ARM_DIM + 9, i * INTERNAL_ARM_DIM + 25) for i in range(n_arms))
    return pos_s, rot_s, fin_s
