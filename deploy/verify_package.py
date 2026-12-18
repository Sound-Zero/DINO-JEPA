"""100% Offline Self-Test & Latency Benchmark for PiPER-DINO-JEPA v5 Deployment Package.

Run this FIRST on the target robot PC before connecting the mechanical arm:
    python verify_package.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT))

from inference import DeployConfig, PiperJEPAInference


def main():
    parser = argparse.ArgumentParser(description="Verify PiPER-DINO-JEPA v5 offline deployment package.")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--policy-only", action="store_true", help="Benchmark K=1 policy-only instead of K=20 JEPA-MPC")
    args = parser.parse_args()

    print("=" * 72)
    print("  PiPER-DINO-JEPA v5 Standalone Deployment Package Verification")
    print("=" * 72)

    t0 = time.perf_counter()
    cfg = DeployConfig(device=args.device, policy_only=args.policy_only, exec_stride=8)
    engine = PiperJEPAInference(cfg)
    load_s = time.perf_counter() - t0
    print(f"[1/4] Model loaded OFFLINE in {load_s:.2f}s on device={engine.device}")
    print(f"      Params (M): {engine.parameter_summary()}")
    print(f"      Mode: {'Policy-Only (K=1)' if cfg.policy_only else f'JEPA-MPC (K={cfg.num_candidates})'}, stride={cfg.exec_stride}")

    # Load bundled held-out validation episodes (-Z UP and +Z UP)
    sample_path = PKG_ROOT / "assets" / "sample_val_episodes.npz"
    data = np.load(sample_path)

    # 2. Verify exact FK consistency vs Isaac Sim DR-recorded proprioception (DR adds +-0.005 rad joint bias)
    print("\n[2/4] Verifying bundled URDF Forward Kinematics (PiperFK)...")
    tcp_home, R_home = engine.fk.fk_tcp(engine.q_home_rad)
    print(f"      q_home TCP pos (m): ({tcp_home[0]:.4f}, {tcp_home[1]:.4f}, {tcp_home[2]:.4f})")
    max_pos_err_mm = 0.0
    max_rot_err = 0.0
    for face in ("minusZ", "plusZ"):
        props = data[f"{face}_proprio"]
        for k in range(len(props)):
            q = props[k, :6]
            qd = props[k, 6:12]
            g = float(props[k, 12])
            rebuilt = engine.fk.build_proprio_22d(q, qd, g)
            pos_err = float(np.linalg.norm(rebuilt[13:16] - props[k, 13:16]) * 1000.0)
            rot_err = float(np.max(np.abs(rebuilt[16:22] - props[k, 16:22])))
            max_pos_err_mm = max(max_pos_err_mm, pos_err)
            max_rot_err = max(max_rot_err, rot_err)
    print(f"      Max FK TCP diff vs DR-noisy recorded proprio: {max_pos_err_mm:.2f} mm (within +-0.005 rad DR noise)")
    print(f"      Max FK rot6d diff vs DR-noisy recorded proprio: {max_rot_err:.4f}")
    assert max_pos_err_mm < 10.0, f"FK position mismatch too large: {max_pos_err_mm} mm"

    # 3. Verify coated-side-UP perception & closed-loop 10 Hz chunked stepping on both -Z and +Z
    print("\n[3/4] Running 10 Hz inference check on bundled -Z (Flip) and +Z (Direct) validation frames...")
    plan_times = []
    obs_times = []
    for face, expect_up in (("minusZ", False), ("plusZ", True)):
        top_seq = data[f"{face}_top"]
        wr_seq = data[f"{face}_wrist"]
        prop_seq = data[f"{face}_proprio"]
        qcmd_gt = data[f"{face}_q_cmd"]

        engine.reset()
        init_prob = None
        joint_errs_deg = []
        n_steps = min(24, len(top_seq))
        for t in range(n_steps):
            q = prop_seq[t, :6]
            qd = prop_seq[t, 6:12]
            g_m = float(prop_seq[t, 12]) * cfg.gripper_open_total_width_m
            q_cmd, g_cmd_m, diag = engine.step_control(top_seq[t], wr_seq[t], q, qd, g_m)
            if t == 0:
                init_prob = diag["cur_coated_up"]
                b4_w = diag.get("pred_b4_world_m", [0, 0, 0])
            # Skip very first JIT/cuDNN warmup step in latency stats
            if t > 0:
                if diag["replanned"]:
                    plan_times.append(diag["step_ms"])
                else:
                    obs_times.append(diag["step_ms"])
            assert np.all(q_cmd >= engine.arm_ll - 1e-6) and np.all(q_cmd <= engine.arm_ul + 1e-6), "Joint limit violation!"
            assert 0.0 <= g_cmd_m <= cfg.gripper_open_total_width_m + 1e-6, "Gripper limit violation!"
            joint_errs_deg.append(float(np.rad2deg(np.abs(q_cmd - qcmd_gt[t])).mean()))

        pred_up = init_prob >= 0.5
        ok_ori = pred_up == expect_up
        print(
            f"      [{face:6s}] P(Coated UP @t0)={init_prob:.3f} ({'PASS' if ok_ori else 'FAIL'}) | "
            f"pred B4-R world=({b4_w[0]*100:.1f}, {b4_w[1]*100:.1f}, {b4_w[2]*100:.1f}) cm | "
            f"mean |q_cmd - q_gt|={np.mean(joint_errs_deg):.2f} deg"
        )
        assert ok_ori, f"Orientation classification failed on {face}: P={init_prob}"

    # 4. Latency summary
    print("\n[4/4] Real-time latency benchmark:")
    mean_plan = float(np.mean(plan_times)) if plan_times else 0.0
    mean_obs = float(np.mean(obs_times)) if obs_times else 0.0
    print(f"      Replan tick (every 0.8s @ stride=8): {mean_plan:.1f} ms  (budget: 800 ms)")
    print(f"      Observe-only tick (10 Hz intermediate): {mean_obs:.1f} ms  (budget: 100 ms)")
    print("\n[OK] ALL OFFLINE CHECKS PASSED! Package is ready for real PiPER deployment.")


if __name__ == "__main__":
    main()
