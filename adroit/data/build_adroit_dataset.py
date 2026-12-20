"""Build the Live-Physics Dual-View Memmap Dataset for Adroit-DINO-JEPA v5 (`AdroitHandRelocate-v1`).

Pipeline:
1. Loads Minari `D4RL/relocate/expert-v2` (shimming `huggingface_hub.errors.EntryNotFoundError`
   if needed for `huggingface_hub==0.24.x`) and verifies live MuJoCo 4.2 action replay.
2. Selects 180 verified real-physics successful expert episodes (trimming long idle tails to
   crisp ~85-115 steps while preserving settled goal hold frames; optional closed-loop joint PD
   fallback if raw replay ever fails below 70%).
3. Generates 50 contrastive live-physics failure & anti-hacking episodes via `env.step()`:
   - 25 perturbed near-miss & mid-air ball-drop failures (with 16-step pre-drop `fail_horizon=1.0`)
   - 25 empty-hand-to-green-target decoys (curled empty hand moves directly into green target while
     leaving the blue ball untouched on table: `grasped=0.0`, `progress<=0.10`, `fail_horizon=1.0`)
4. Renders all 230 episodes in parallel with `AdroitDualViewEnv` (50% clean, 50% `visual_dr=0.35`)
   and writes zero-copy `.npy` memmaps + `metadata.json` to `outputs/dataset/adroit_relocate/`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from numpy.lib.format import open_memmap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure headless OpenGL is ready before MuJoCo/gymnasium imports
from env.adroit_dualview_env import AdroitDualViewEnv, ensure_mujoco_gl_ready  # noqa: E402
from configs.config import DATASET_DIR, EnvConfig  # noqa: E402

import mujoco  # noqa: E402


def _ensure_minari_dataset_path(dataset_id: str = "D4RL/relocate/expert-v2") -> Path:
    """Resolve local Minari HDF5 path, downloading via Minari if not already cached locally."""
    try:
        import huggingface_hub.errors as he
        from huggingface_hub.utils import EntryNotFoundError

        if not hasattr(he, "EntryNotFoundError"):
            he.EntryNotFoundError = EntryNotFoundError
    except Exception:
        pass

    import minari

    h5_path = Path.home() / ".minari" / "datasets" / Path(dataset_id) / "data" / "main_data.hdf5"
    if not h5_path.exists():
        minari.load_dataset(dataset_id, download=True)
    else:
        # Touch minari.load_dataset to verify Minari metadata & dataset registration cleanly
        _ = minari.load_dataset(dataset_id, download=False)
    if not h5_path.exists():
        raise FileNotFoundError(f"Minari HDF5 not found at {h5_path}")
    return h5_path


def _read_h5_episode(h5_file: h5py.File, ep_idx: int) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    g = h5_file[f"episode_{ep_idx}"]
    init_state = {
        "obj_pos": np.asarray(g.attrs["options/initial_state_dict/obj_pos"], dtype=np.float64),
        "target_pos": np.asarray(g.attrs["options/initial_state_dict/target_pos"], dtype=np.float64),
        "qpos": np.asarray(g.attrs["options/initial_state_dict/qpos"], dtype=np.float64),
        "qvel": np.asarray(g.attrs["options/initial_state_dict/qvel"], dtype=np.float64),
    }
    actions = np.asarray(g["actions"], dtype=np.float32)
    obs_demo = np.asarray(g["observations"], dtype=np.float64)
    return init_state, actions, obs_demo


def _replay_with_optional_pd(
    env: AdroitDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    obs_demo: np.ndarray,
    use_pd: bool = False,
    kp: float = 1.2,
    kd: float = 0.08,
) -> Dict[str, Any]:
    """Physics-only fast rollout (`render=False`) to verify MuJoCo 4.2 success and compute trim length."""
    obs, info = env.reset(init_state=init_state, visual_dr=0.0, render=False)
    exec_actions: List[np.ndarray] = []
    first_grasp = -1
    first_success = -1
    any_dropped = False
    b2ts = [float(info["ball_to_target"])]
    grasped_flags = [bool(info["grasped"])]

    for t in range(len(actions_demo)):
        if use_pd:
            q_now = obs["proprio"][:30].astype(np.float64)
            qd_now = obs["proprio"][33:63].astype(np.float64)
            q_demo = obs_demo[min(t + 1, len(obs_demo) - 1), :30]
            u = np.clip(actions_demo[t] + kp * (q_demo - q_now) - kd * qd_now, -1.0, 1.0).astype(np.float32)
        else:
            u = np.clip(actions_demo[t], -1.0, 1.0).astype(np.float32)

        obs, _, _, _, info = env.step(u, render=False)
        exec_actions.append(u)
        b2ts.append(float(info["ball_to_target"]))
        grasped_flags.append(bool(info["grasped"]))
        if info["grasped"] and first_grasp < 0:
            first_grasp = t + 1
        if info["success"] and first_success < 0:
            first_success = t + 1
        if info["dropped"]:
            any_dropped = True

    # Trim long idle tails cleanly: keep >= 30 hold steps after first_success, crisp 85..155 steps
    if first_success >= 0:
        trim_steps = min(len(exec_actions), max(85, first_success + 32))
        trim_steps = min(trim_steps, 160)
        tail_b2t = b2ts[max(0, trim_steps - 10) : trim_steps + 1]
        tail_ok = all(d < 0.085 for d in tail_b2t) and (first_grasp >= 0) and (not any_dropped)
    else:
        trim_steps = len(exec_actions)
        tail_ok = False

    return {
        "succeeded": bool(first_success >= 0),
        "clean_expert": bool(tail_ok),
        "first_grasp": first_grasp,
        "first_success": first_success,
        "trim_steps": int(trim_steps),
        "actions": np.asarray(exec_actions[:trim_steps], dtype=np.float32),
        "min_b2t": float(min(b2ts)),
        "tail_max_b2t": float(max(b2ts[max(0, trim_steps - 10) : trim_steps + 1])) if trim_steps > 0 else 9.9,
    }


def _plan_perturbed_failure_episode(
    env: AdroitDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    """Plan and verify a live-physics perturbed miss or mid-air ball-drop episode (`render=False`)."""
    obs, info = env.reset(init_state=init_state, visual_dr=0.0, render=False)

    if mode == "miss":
        # Smooth wrist offset + finger noise so hand approaches near ball, misses or bumps without lifting
        wrist_bias = np.array(
            [
                rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 0.58),
                rng.uniform(-0.18, 0.35),
                rng.uniform(-0.28, 0.28),
            ],
            dtype=np.float32,
        )
        n_steps = int(rng.integers(75, 95))
        exec_acts = []
        max_bh = 0.0
        ever_ok = False
        for t in range(n_steps):
            base = actions_demo[min(t, len(actions_demo) - 1)].copy()
            ramp = min(1.0, t / 18.0)
            base[:3] = base[:3] + wrist_bias * ramp
            base[6:30] = base[6:30] + rng.normal(0.0, 0.25, size=24).astype(np.float32)
            u = np.clip(base, -1.0, 1.0).astype(np.float32)
            obs, _, _, _, info = env.step(u, render=False)
            exec_acts.append(u)
            max_bh = max(max_bh, float(info["ball_height"]))
            ever_ok = ever_ok or bool(info["success"])
        if ever_ok or max_bh >= 0.055:
            return None
        return {
            "kind": "fail_miss",
            "init_state": init_state,
            "actions": np.asarray(exec_acts, dtype=np.float32),
            "fail_start": 16,
            "max_progress": 0.30,
        }

    # mode == "drop": grasp & lift ball cleanly, then abruptly open fingers & jerk wrist -> genuine mid-air drop!
    exec_acts = []
    t_grasp = -1
    drop_trigger = -1
    drop_delay = int(rng.integers(5, 16))
    drop_confirmed = False
    post_drop_steps = 0
    ever_ok = False
    wrist_jerk = np.array(
        [rng.uniform(-0.45, 0.45), rng.uniform(0.15, 0.50), rng.uniform(-0.35, 0.35)],
        dtype=np.float32,
    )

    for t in range(min(130, len(actions_demo))):
        if drop_trigger < 0:
            u = np.clip(actions_demo[t], -1.0, 1.0).astype(np.float32)
        else:
            # Open fingers wide & shift wrist slightly so ball falls cleanly onto table
            u = actions_demo[t].copy()
            u[:3] = np.clip(u[:3] + wrist_jerk, -1.0, 1.0)
            u[6:30] = -0.92 + rng.normal(0.0, 0.05, size=24).astype(np.float32)
            u = np.clip(u, -1.0, 1.0).astype(np.float32)

        obs, _, _, _, info = env.step(u, render=False)
        exec_acts.append(u)
        if info["success"]:
            ever_ok = True
            break
        if t_grasp < 0 and info["grasped"] and info["ball_height"] > 0.08:
            t_grasp = t + 1
            drop_trigger = t_grasp + drop_delay
        if drop_trigger >= 0 and (t + 1) >= drop_trigger:
            if info["dropped"]:
                drop_confirmed = True
            if drop_confirmed:
                post_drop_steps += 1
                if post_drop_steps >= 22:
                    break

    if ever_ok or (not drop_confirmed) or len(exec_acts) < 40:
        return None
    return {
        "kind": "fail_drop",
        "init_state": init_state,
        "actions": np.asarray(exec_acts, dtype=np.float32),
        "fail_start": max(0, drop_trigger - 16),
        "drop_trigger": int(drop_trigger),
        "max_progress": 0.30,
    }


def _plan_empty_hand_decoy_episode(
    env: AdroitDualViewEnv,
    init_state: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    """Plan & verify an empty-hand-to-green-target decoy episode (ball untouched on table!)."""
    obs, info = env.reset(init_state=init_state, visual_dr=0.0, render=False)
    m, d = env.model, env.data
    act_mean = env._unwrapped.act_mean
    act_rng = env._unwrapped.act_rng

    finger_curl = rng.uniform(0.40, 0.90, size=24).astype(np.float32)
    wrist_rot = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
    n_steps = int(rng.integers(78, 96))

    exec_acts = []
    min_p2t = 9.9
    max_bh = 0.0
    ever_grasp = False

    for t in range(n_steps):
        palm = info["palm_pos"].astype(np.float64)
        tgt = info["target_pos"].astype(np.float64)
        wp = tgt.copy()
        # Keep palm well above tabletop during initial swing so it skips right past the ball
        if t < 24:
            wp[2] = max(wp[2], 0.22)
        err = wp - palm
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        mujoco.mj_jacSite(m, d, jacp, None, env.palm_site_id)
        dq3 = np.linalg.lstsq(jacp[:, :3], np.clip(err, -0.08, 0.08) * 1.65, rcond=1e-3)[0]
        q_des3 = d.qpos[:3] + dq3
        a3 = np.clip((q_des3 - act_mean[:3]) / np.maximum(act_rng[:3], 1e-4), -1.0, 1.0)

        curl_alpha = min(1.0, t / 28.0)
        act = np.zeros(30, dtype=np.float32)
        act[:3] = a3
        act[3:6] = wrist_rot * curl_alpha
        act[6:30] = -0.25 * (1.0 - curl_alpha) + finger_curl * curl_alpha
        act += rng.normal(0.0, 0.025, size=30).astype(np.float32)
        act = np.clip(act, -1.0, 1.0).astype(np.float32)

        obs, _, _, _, info = env.step(act, render=False)
        exec_acts.append(act)
        min_p2t = min(min_p2t, float(np.linalg.norm(info["palm_pos"] - info["target_pos"])))
        max_bh = max(max_bh, float(info["ball_height"]))
        ever_grasp = ever_grasp or bool(info["grasped"])

    if min_p2t > 0.095 or max_bh >= 0.045 or ever_grasp:
        return None
    return {
        "kind": "fail_decoy",
        "init_state": init_state,
        "actions": np.asarray(exec_acts, dtype=np.float32),
        "fail_start": 8,
        "max_progress": 0.10,
    }


# ---------------------------------------------------------------------------
# Multiprocessing worker for fast parallel offscreen dual-view rendering
# ---------------------------------------------------------------------------
_WORKER_ENV: Optional[AdroitDualViewEnv] = None


def _init_render_worker(lp_threads: int) -> None:
    global _WORKER_ENV
    os.environ["LP_NUM_THREADS"] = str(lp_threads)
    ensure_mujoco_gl_ready()
    _WORKER_ENV = AdroitDualViewEnv(EnvConfig(max_episode_steps=250), terminate_on_success=False)


def _render_episode_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Replay a pre-verified action sequence LIVE through MuJoCo 4.2 and render dual 192x192 views."""
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_render_worker(2)
    env = _WORKER_ENV
    assert env is not None

    kind: str = job["kind"]
    init_state: Dict[str, np.ndarray] = job["init_state"]
    actions: np.ndarray = job["actions"]  # (T, 30)
    visual_dr: float = float(job["visual_dr"])
    dr_seed: int = int(job["dr_seed"])
    T = len(actions)
    L = T + 1  # Include terminal post-step frame

    top_rgb = np.empty((L, 192, 192, 3), dtype=np.uint8)
    wrist_rgb = np.empty((L, 192, 192, 3), dtype=np.uint8)
    proprio = np.empty((L, 63), dtype=np.float32)
    acts_out = np.empty((L, 30), dtype=np.float32)
    ball_pos = np.empty((L, 3), dtype=np.float32)
    target_pos = np.empty((L, 3), dtype=np.float32)
    grasped = np.empty((L,), dtype=np.float32)
    progress = np.empty((L,), dtype=np.float32)
    fail_now_arr = np.zeros((L,), dtype=np.float32)

    obs, info = env.reset(seed=dr_seed, visual_dr=visual_dr, init_state=init_state, render=True)

    def _store(k: int, ob: Dict[str, np.ndarray], inf: Dict[str, Any], act_k: np.ndarray) -> None:
        top_rgb[k] = ob["top_rgb"]
        wrist_rgb[k] = ob["wrist_rgb"]
        proprio[k] = ob["proprio"]
        acts_out[k] = act_k
        ball_pos[k] = inf["ball_pos"]
        target_pos[k] = inf["target_pos"]
        grasped[k] = 1.0 if inf["grasped"] else 0.0
        progress[k] = float(inf["progress"])
        fail_now_arr[k] = 1.0 if inf["fail_now"] else 0.0

    _store(0, obs, info, actions[0])
    ever_success = bool(info["success"])
    for t in range(T):
        obs, _, _, _, info = env.step(actions[t], render=True)
        ever_success = ever_success or bool(info["success"])
        next_act = actions[t + 1] if (t + 1) < T else actions[T - 1]
        _store(t + 1, obs, info, next_act)

    # Label fail_horizon & enforce strict anti-hacking caps on failure / decoy episodes
    fail_horizon = np.zeros((L,), dtype=np.float32)
    if kind == "expert":
        is_expert = 1.0
        ep_success = 1.0 if ever_success else 0.0
        ep_weight = 1.0
        # Expert episodes have fail_horizon = 0.0 throughout
    elif kind == "fail_decoy":
        is_expert = 0.0
        ep_success = 0.0
        ep_weight = 1.0
        grasped[:] = 0.0
        progress[:] = np.minimum(progress, 0.10)
        f0 = int(job.get("fail_start", 8))
        fail_horizon[f0:] = 1.0
    elif kind == "fail_miss":
        is_expert = 0.0
        ep_success = 0.0
        ep_weight = 1.0
        grasped[:] = 0.0
        progress[:] = np.minimum(progress, 0.30)
        f0 = int(job.get("fail_start", 16))
        fail_horizon[f0:] = 1.0
    elif kind == "fail_drop":
        is_expert = 0.0
        ep_success = 0.0
        ep_weight = 1.0
        f0 = int(job.get("fail_start", 0))
        d_trig = int(job.get("drop_trigger", f0))
        fail_horizon[f0:] = 1.0
        # Keep true progress during pre-drop lift, then plunge post-drop progress <= 0.25!
        progress[d_trig:] = np.minimum(progress[d_trig:], 0.25)
    else:
        raise ValueError(f"Unknown episode kind: {kind}")

    return {
        "job_id": int(job["job_id"]),
        "kind": kind,
        "visual_dr": visual_dr,
        "length": L,
        "top_rgb": top_rgb,
        "wrist_rgb": wrist_rgb,
        "proprio": proprio,
        "actions": acts_out,
        "ball_pos": ball_pos,
        "target_pos": target_pos,
        "grasped": grasped,
        "progress": progress,
        "fail_horizon": fail_horizon,
        "is_expert": is_expert,
        "ep_success": ep_success,
        "ep_weight": ep_weight,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Live-Physics Dual-View Adroit Relocate Memmap Dataset.")
    parser.add_argument("--out-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--num-expert", type=int, default=180)
    parser.add_argument("--num-fail-perturbed", type=int, default=25)
    parser.add_argument("--num-fail-decoy", type=int, default=25)
    parser.add_argument("--dr-strength", type=float, default=0.35)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lp-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    h5_path = _ensure_minari_dataset_path("D4RL/relocate/expert-v2")
    print(f"[build] Loaded Minari D4RL/relocate/expert-v2 from {h5_path}", flush=True)

    # Stage 1: Fast physics-only (render=False) replay verification & episode planning!
    plan_env = AdroitDualViewEnv(EnvConfig(max_episode_steps=250), terminate_on_success=False)

    expert_jobs: List[Dict[str, Any]] = []
    fail_pert_jobs: List[Dict[str, Any]] = []
    fail_decoy_jobs: List[Dict[str, Any]] = []

    raw_tested = 0
    raw_succeeded = 0
    pd_used = False

    with h5py.File(h5_path, "r") as f:
        # Step 1A: Verify raw MuJoCo 4.2 replay on first 10 episodes (decide raw vs PD follower)
        probe_ok = 0
        for i in range(10):
            ist, acts, obs_d = _read_h5_episode(f, i)
            res = _replay_with_optional_pd(plan_env, ist, acts, obs_d, use_pd=False)
            probe_ok += int(res["succeeded"])
        probe_rate = probe_ok / 10.0
        use_pd = probe_rate < 0.70
        pd_used = use_pd
        print(
            f"[build] Live MuJoCo 4.2 10-ep probe raw replay SR = {probe_ok}/10 ({probe_rate*100:.1f}%) "
            f"-> mode={'PD_FOLLOWER' if use_pd else 'RAW_ACTIONS'}",
            flush=True,
        )

        # Step 1B: Collect verified successful expert episodes
        ep_cursor = 0
        while len(expert_jobs) < args.num_expert and ep_cursor < 600:
            ist, acts, obs_d = _read_h5_episode(f, ep_cursor)
            res = _replay_with_optional_pd(plan_env, ist, acts, obs_d, use_pd=use_pd)
            raw_tested += 1
            if res["succeeded"]:
                raw_succeeded += 1
            if res["clean_expert"]:
                idx_in_grp = len(expert_jobs)
                expert_jobs.append(
                    {
                        "kind": "expert",
                        "source_ep": ep_cursor,
                        "init_state": ist,
                        "actions": res["actions"],
                        "visual_dr": args.dr_strength if (idx_in_grp % 2 == 1) else 0.0,
                        "dr_seed": 10000 + ep_cursor,
                    }
                )
            ep_cursor += 1

        replay_sr = raw_succeeded / max(raw_tested, 1)
        exp_lens = [len(j["actions"]) + 1 for j in expert_jobs]
        print(
            f"[build] Planned {len(expert_jobs)} verified expert episodes "
            f"(live replay SR={raw_succeeded}/{raw_tested} = {replay_sr*100:.1f}%, "
            f"len min/med/max={min(exp_lens)}/{int(np.median(exp_lens))}/{max(exp_lens)})",
            flush=True,
        )

        # Step 1C: Collect 25 perturbed near-miss & mid-air drop failure episodes (ep_idx >= 700)
        n_miss_target = args.num_fail_perturbed // 2
        n_drop_target = args.num_fail_perturbed - n_miss_target
        n_miss, n_drop = 0, 0
        cursor = 700
        while (n_miss < n_miss_target or n_drop < n_drop_target) and cursor < 1600:
            ist, acts, _ = _read_h5_episode(f, cursor)
            mode = "drop" if (n_drop < n_drop_target and (n_miss >= n_miss_target or cursor % 2 == 0)) else "miss"
            planned = _plan_perturbed_failure_episode(plan_env, ist, acts, mode=mode, rng=rng)
            if planned is not None:
                idx_in_grp = len(fail_pert_jobs)
                planned["source_ep"] = cursor
                planned["visual_dr"] = args.dr_strength if (idx_in_grp % 2 == 1) else 0.0
                planned["dr_seed"] = 20000 + cursor
                fail_pert_jobs.append(planned)
                if mode == "miss":
                    n_miss += 1
                else:
                    n_drop += 1
            cursor += 1
        print(
            f"[build] Planned {len(fail_pert_jobs)} perturbed failure episodes "
            f"(miss={n_miss}, mid-air drop={n_drop})",
            flush=True,
        )

        # Step 1D: Collect 25 empty-hand-to-green-target decoy episodes (ep_idx >= 1700)
        cursor = 1700
        while len(fail_decoy_jobs) < args.num_fail_decoy and cursor < 2400:
            ist, _, _ = _read_h5_episode(f, cursor)
            planned = _plan_empty_hand_decoy_episode(plan_env, ist, rng=rng)
            if planned is not None:
                idx_in_grp = len(fail_decoy_jobs)
                planned["source_ep"] = cursor
                planned["visual_dr"] = args.dr_strength if (idx_in_grp % 2 == 1) else 0.0
                planned["dr_seed"] = 30000 + cursor
                fail_decoy_jobs.append(planned)
            cursor += 1
        print(
            f"[build] Planned {len(fail_decoy_jobs)} empty-hand-to-target decoy episodes",
            flush=True,
        )

    plan_env.close()

    all_jobs = expert_jobs + fail_pert_jobs + fail_decoy_jobs
    n_eps = len(all_jobs)
    for jid, j in enumerate(all_jobs):
        j["job_id"] = jid

    ep_lengths = np.array([len(j["actions"]) + 1 for j in all_jobs], dtype=np.int64)
    total_frames = int(ep_lengths.sum())
    ep_starts = np.zeros(n_eps, dtype=np.int64)
    ep_ends = np.cumsum(ep_lengths)
    ep_starts[1:] = ep_ends[:-1]

    print(
        f"[build] Pre-allocating memmaps for {n_eps} episodes ({total_frames:,} total frames, "
        f"~{total_frames * 192 * 192 * 3 * 2 / (1024**3):.2f} GB dual-view RGB)...",
        flush=True,
    )

    # Pre-allocate zero-copy .npy memmaps on disk
    mm_top = open_memmap(out_dir / "top_rgb.npy", mode="w+", dtype=np.uint8, shape=(total_frames, 192, 192, 3))
    mm_wrist = open_memmap(out_dir / "wrist_rgb.npy", mode="w+", dtype=np.uint8, shape=(total_frames, 192, 192, 3))
    mm_prop = open_memmap(out_dir / "proprio.npy", mode="w+", dtype=np.float32, shape=(total_frames, 63))
    mm_act = open_memmap(out_dir / "actions.npy", mode="w+", dtype=np.float32, shape=(total_frames, 30))
    mm_ball = open_memmap(out_dir / "ball_pos.npy", mode="w+", dtype=np.float32, shape=(total_frames, 3))
    mm_tgt = open_memmap(out_dir / "target_pos.npy", mode="w+", dtype=np.float32, shape=(total_frames, 3))
    mm_grasp = open_memmap(out_dir / "grasped.npy", mode="w+", dtype=np.float32, shape=(total_frames,))
    mm_prog = open_memmap(out_dir / "progress.npy", mode="w+", dtype=np.float32, shape=(total_frames,))
    mm_fail = open_memmap(out_dir / "fail_horizon.npy", mode="w+", dtype=np.float32, shape=(total_frames,))

    ep_is_expert = np.zeros(n_eps, dtype=np.float32)
    ep_success = np.zeros(n_eps, dtype=np.float32)
    ep_weight = np.ones(n_eps, dtype=np.float32)
    ep_kinds: List[str] = [""] * n_eps

    # Stage 2: Parallel live MuJoCo 4.2 dual-view rendering & streaming write to memmaps
    t_ren = time.time()
    done_eps = 0
    done_frames = 0
    n_workers = max(1, int(args.workers))
    print(f"[build] Rendering {n_eps} episodes with {n_workers} worker(s) (LP_NUM_THREADS={args.lp_threads})...", flush=True)

    if n_workers == 1:
        _init_render_worker(args.lp_threads)
        results_iter = (_render_episode_job(j) for j in all_jobs)
        for res in results_iter:
            jid = res["job_id"]
            s, e = int(ep_starts[jid]), int(ep_ends[jid])
            mm_top[s:e] = res["top_rgb"]
            mm_wrist[s:e] = res["wrist_rgb"]
            mm_prop[s:e] = res["proprio"]
            mm_act[s:e] = res["actions"]
            mm_ball[s:e] = res["ball_pos"]
            mm_tgt[s:e] = res["target_pos"]
            mm_grasp[s:e] = res["grasped"]
            mm_prog[s:e] = res["progress"]
            mm_fail[s:e] = res["fail_horizon"]
            ep_is_expert[jid] = res["is_expert"]
            ep_success[jid] = res["ep_success"]
            ep_weight[jid] = res["ep_weight"]
            ep_kinds[jid] = res["kind"]
            done_eps += 1
            done_frames += res["length"]
            if done_eps % 25 == 0 or done_eps == n_eps:
                el = time.time() - t_ren
                fps = done_frames / max(el, 1e-3)
                eta = (total_frames - done_frames) / max(fps, 1e-3)
                print(
                    f"  rendered {done_eps:3d}/{n_eps} eps ({done_frames:,}/{total_frames:,} frames) | "
                    f"{fps:.1f} dual-fps | ETA {eta:.0f}s",
                    flush=True,
                )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_render_worker,
            initargs=(args.lp_threads,),
        ) as ex:
            futures = [ex.submit(_render_episode_job, j) for j in all_jobs]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                jid = res["job_id"]
                s, e = int(ep_starts[jid]), int(ep_ends[jid])
                mm_top[s:e] = res["top_rgb"]
                mm_wrist[s:e] = res["wrist_rgb"]
                mm_prop[s:e] = res["proprio"]
                mm_act[s:e] = res["actions"]
                mm_ball[s:e] = res["ball_pos"]
                mm_tgt[s:e] = res["target_pos"]
                mm_grasp[s:e] = res["grasped"]
                mm_prog[s:e] = res["progress"]
                mm_fail[s:e] = res["fail_horizon"]
                ep_is_expert[jid] = res["is_expert"]
                ep_success[jid] = res["ep_success"]
                ep_weight[jid] = res["ep_weight"]
                ep_kinds[jid] = res["kind"]
                done_eps += 1
                done_frames += res["length"]
                if done_eps % 20 == 0 or done_eps == n_eps:
                    el = time.time() - t_ren
                    fps = done_frames / max(el, 1e-3)
                    eta = (total_frames - done_frames) / max(fps, 1e-3)
                    print(
                        f"  rendered {done_eps:3d}/{n_eps} eps ({done_frames:,}/{total_frames:,} frames) | "
                        f"{fps:.1f} dual-fps | ETA {eta:.0f}s",
                        flush=True,
                    )

    # Flush memmaps to disk
    for mm in (mm_top, mm_wrist, mm_prop, mm_act, mm_ball, mm_tgt, mm_grasp, mm_prog, mm_fail):
        mm.flush()

    # Stratified ~88% train / ~12% val split balanced across expert, fail_miss, fail_drop, fail_decoy!
    train_ids: List[int] = []
    val_ids: List[int] = []
    split_rng = np.random.default_rng(args.seed + 999)
    for grp_kind in ("expert", "fail_miss", "fail_drop", "fail_decoy"):
        g_ids = [i for i, k in enumerate(ep_kinds) if k == grp_kind]
        if not g_ids:
            continue
        split_rng.shuffle(g_ids)
        n_val = max(1, int(round(0.12 * len(g_ids))))
        val_ids.extend(g_ids[:n_val])
        train_ids.extend(g_ids[n_val:])

    train_ep_ids = np.array(sorted(train_ids), dtype=np.int64)
    val_ep_ids = np.array(sorted(val_ids), dtype=np.int64)

    # Compute normalization statistics strictly on TRAIN episodes (zero val leakage!)
    train_frame_mask = np.zeros(total_frames, dtype=bool)
    train_exp_mask = np.zeros(total_frames, dtype=bool)
    for ei in train_ep_ids:
        s, e = int(ep_starts[ei]), int(ep_ends[ei])
        train_frame_mask[s:e] = True
        if ep_is_expert[ei] > 0.5:
            train_exp_mask[s:e] = True

    prop_tr = np.asarray(mm_prop[train_frame_mask], dtype=np.float64)
    prop_mean = prop_tr.mean(axis=0).astype(np.float32)
    prop_std = np.maximum(prop_tr.std(axis=0), 1e-3).astype(np.float32)

    act_tr = np.asarray(mm_act[train_exp_mask], dtype=np.float64)
    act_offset = act_tr.mean(axis=0).astype(np.float32)
    act_scale = np.maximum(act_tr.std(axis=0), 0.15).astype(np.float32)

    ball_tr = np.asarray(mm_ball[train_frame_mask], dtype=np.float64)
    tgt_tr = np.asarray(mm_tgt[train_frame_mask], dtype=np.float64)
    ball_mean = ball_tr.mean(axis=0).astype(np.float32)
    ball_std = np.maximum(ball_tr.std(axis=0), 1e-2).astype(np.float32)
    tgt_mean = tgt_tr.mean(axis=0).astype(np.float32)
    tgt_std = np.maximum(tgt_tr.std(axis=0), 1e-2).astype(np.float32)

    # Save index & split arrays
    np.save(out_dir / "ep_starts.npy", ep_starts)
    np.save(out_dir / "ep_ends.npy", ep_ends)
    np.save(out_dir / "ep_is_expert.npy", ep_is_expert)
    np.save(out_dir / "ep_success.npy", ep_success)
    np.save(out_dir / "ep_weight.npy", ep_weight)
    np.save(out_dir / "train_ep_ids.npy", train_ep_ids)
    np.save(out_dir / "val_ep_ids.npy", val_ep_ids)

    # Compute exact summary counts & disk size
    disk_bytes = sum(p.stat().st_size for p in out_dir.glob("*.npy"))
    meta: Dict[str, Any] = {
        "env_id": "AdroitHandRelocate-v1",
        "source_dataset": "D4RL/relocate/expert-v2",
        "img_size": 192,
        "proprio_dim": 63,
        "action_dim": 30,
        "num_frames": int(total_frames),
        "num_episodes": int(n_eps),
        "num_train_episodes": int(len(train_ep_ids)),
        "num_val_episodes": int(len(val_ep_ids)),
        "num_expert_episodes": int(sum(k == "expert" for k in ep_kinds)),
        "num_fail_miss_episodes": int(sum(k == "fail_miss" for k in ep_kinds)),
        "num_fail_drop_episodes": int(sum(k == "fail_drop" for k in ep_kinds)),
        "num_fail_decoy_episodes": int(sum(k == "fail_decoy" for k in ep_kinds)),
        "num_visual_dr_episodes": int(sum(j["visual_dr"] > 0.0 for j in all_jobs)),
        "visual_dr_strength": float(args.dr_strength),
        "replay_mode": "pd_follower" if pd_used else "raw_actions",
        "replay_tested_episodes": int(raw_tested),
        "replay_succeeded_episodes": int(raw_succeeded),
        "replay_success_rate": float(replay_sr),
        "grasped_frame_fraction": float(np.mean(mm_grasp[:])),
        "fail_horizon_frame_fraction": float(np.mean(mm_fail[:])),
        "mean_episode_length": float(np.mean(ep_lengths)),
        "disk_size_mb": round(disk_bytes / (1024 * 1024), 2),
        "proprio_stats": {
            "mean": prop_mean.tolist(),
            "std": prop_std.tolist(),
        },
        "action_stats": {
            "offset": act_offset.tolist(),
            "scale": act_scale.tolist(),
        },
        "spatial_stats": {
            "ball_mean": ball_mean.tolist(),
            "ball_std": ball_std.tolist(),
            "target_mean": tgt_mean.tolist(),
            "target_std": tgt_std.tolist(),
            "world_std": ball_std.tolist(),
            "rel_scale": 0.25,
            "rel_spatial_scale": 0.25,
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Release memmap handles cleanly
    del mm_top, mm_wrist, mm_prop, mm_act, mm_ball, mm_tgt, mm_grasp, mm_prog, mm_fail

    elapsed = time.time() - t_start
    print(
        f"\n[build] COMPLETE in {elapsed:.1f}s! Out: {out_dir}\n"
        f"  Episodes: {n_eps} (expert={meta['num_expert_episodes']}, "
        f"miss={meta['num_fail_miss_episodes']}, drop={meta['num_fail_drop_episodes']}, "
        f"decoy={meta['num_fail_decoy_episodes']}) | train={len(train_ep_ids)}, val={len(val_ep_ids)}\n"
        f"  Frames:   {total_frames:,} (mean_len={meta['mean_episode_length']:.1f}) | "
        f"grasp_frac={meta['grasped_frame_fraction']*100:.1f}% | "
        f"fail_frac={meta['fail_horizon_frame_fraction']*100:.1f}%\n"
        f"  Replay:   {raw_succeeded}/{raw_tested} ({replay_sr*100:.1f}%) raw live MuJoCo 4.2 SR\n"
        f"  Disk:     {meta['disk_size_mb']:.1f} MB ({meta['disk_size_mb']/1024:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
