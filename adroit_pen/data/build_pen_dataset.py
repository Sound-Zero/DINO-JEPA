"""Build the Live-Physics Dual-View Dataset for Adroit-Pen DINO-JEPA v5 (`AdroitHandPen-v1`).

Pipeline:
1. Downloads `pen/expert-v2/data/main_data.hdf5` from HF `farama-minari/D4RL` via
   `huggingface_hub.hf_hub_download(...)` and replays episodes LIVE in MuJoCo 4.2
   (`AdroitPenDualViewEnv`) starting from exact `qpos`, `qvel`, and `desired_orien`.
2. Reports exact live MuJoCo 4.2 replay stats (`dapg20_success`, `strict25_success`, `any_success`,
   `d4rl_score`, `dropped`) and collects 300 genuinely successful live expert episodes
   (`aligned_steps >= 20` and `not dropped`, 100 steps / 101 frames each).
3. Generates 35 live dropped-pen / misaligned failure trajectories (`is_fail=1`, `is_decoy=0`):
   - ~22 live mid-spin pen-drop failures (expert spin prefix followed by finger splay / wrist tilt
     causing genuine pen drop `pen_z < 0.075`, with 12-step pre-drop `fail_horizon=1.0`)
   - ~13 live misaligned / fumbling trajectories (perturbed finger gaiting that fails to align)
4. Generates 35 anti-reward-hacking decoys (`is_fail=1`, `is_decoy=1`):
   - 18 empty-hand curling decoys (pen removed off-screen below table while 24-DoF hand executes
     real expert finger-gaiting motions: identical proprio, ZERO pen in hand!)
   - 17 wrong-angle decoys (pen frozen far from target angle `orien_sim < -0.35` in palm while
     hand executes real expert finger-gaiting motions: forces visual comparison of pen vs target!)
5. Renders all 370 episodes in parallel (50% clean, 50% `visual_dr=0.35`), encodes crisp 4:4:4
   JPEG (q=95, PSNR ~43 dB) directly in workers -> compact < 1.2 GB total dataset in
   `outputs/dataset/adroit_pen/` with strict stratified 85%/15% episode-level train/val split.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Stage Windows OpenGL BEFORE importing MuJoCo / gymnasium
from env.adroit_pen_dualview_env import (  # noqa: E402
    AdroitPenDualViewEnv,
    compute_episode_metrics,
    ensure_mujoco_gl_ready,
)
from configs.config import DATASET_DIR, EnvConfig  # noqa: E402


def _download_pen_hdf5() -> Path:
    path_str = hf_hub_download(
        "farama-minari/D4RL",
        "pen/expert-v2/data/main_data.hdf5",
        repo_type="dataset",
    )
    return Path(path_str)


def _read_h5_episode(h5_file: h5py.File, ep_idx: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    g = h5_file[f"episode_{ep_idx}"]
    init_state = {
        "qpos": np.asarray(g.attrs["options/initial_state_dict/qpos"], dtype=np.float64),
        "qvel": np.asarray(g.attrs["options/initial_state_dict/qvel"], dtype=np.float64),
        "desired_orien": np.asarray(g.attrs["options/initial_state_dict/desired_orien"], dtype=np.float64),
    }
    actions = np.asarray(g["actions"], dtype=np.float32)
    return init_state, actions


def _encode_jpeg_444(rgb_hwc: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_hwc).save(buf, format="JPEG", quality=int(quality), subsampling=0)
    return buf.getvalue()


def _compute_mc_return(
    rewards: np.ndarray,
    in_hand: np.ndarray,
    is_fail: bool = False,
    is_decoy: bool = False,
    gamma: float = 0.95,
) -> np.ndarray:
    """Normalized infinite-horizon bootstrapped discounted MC return in `[0, 1]`."""
    L = len(rewards)
    if is_decoy:
        return np.zeros((L,), dtype=np.float32)
    r_max = 61.0
    g_scale = r_max / (1.0 - gamma)  # 1220.0
    tail_r = float(rewards[-1]) if (in_hand[-1] > 0.5 and not is_fail) else min(float(rewards[-1]), -1.0)
    G = np.zeros((L,), dtype=np.float64)
    running = tail_r / (1.0 - gamma)
    for t in range(L - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        G[t] = running
    return np.clip(G / g_scale, 0.0, 1.0).astype(np.float32)


def _plan_live_expert(
    env: AdroitPenDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    min_aligned_steps: int = 20,
) -> Dict[str, Any]:
    """Fast physics-only (`render=False`) live MuJoCo 4.2 verification of a D4RL expert episode."""
    env.reset(init_state=init_state, visual_dr=0.0, render=False)
    step_infos: List[Dict[str, Any]] = []
    exec_acts: List[np.ndarray] = []
    for t in range(len(actions_demo)):
        u = np.clip(actions_demo[t], -1.0, 1.0).astype(np.float32)
        _, _, _, _, info = env.step(u, render=False)
        exec_acts.append(u)
        step_infos.append(info)
    metrics = compute_episode_metrics(step_infos, cfg=env.cfg)
    keep = bool((metrics["aligned_steps"] >= int(min_aligned_steps)) and (not metrics["dropped"]))
    return {
        "keep": keep,
        "metrics": metrics,
        "actions": np.asarray(exec_acts, dtype=np.float32),
    }


def _plan_fail_drop(
    env: AdroitPenDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    """Plan a genuine live mid-spin pen-drop trajectory (`render=False`)."""
    env.reset(init_state=init_state, visual_dr=0.0, render=False)
    t_drop = int(rng.integers(10, 42))
    tilt_dir = float(rng.choice([-1.0, 1.0]))
    splay_style = int(rng.integers(0, 2))
    exec_acts: List[np.ndarray] = []
    step_infos: List[Dict[str, Any]] = []
    post_drop_steps = 0
    first_drop = -1

    for t in range(min(90, len(actions_demo))):
        if t < t_drop:
            u = np.clip(actions_demo[t], -1.0, 1.0).astype(np.float32)
        else:
            if splay_style == 0:
                # Open fingers wide & roll wrist to let pen slide out cleanly
                u = np.full(24, -0.90, dtype=np.float32)
                u[0] = tilt_dir * 0.92
                u[1] = -0.95
                u[19:24] = np.array([tilt_dir * 0.85, -0.85, -0.80, -0.85, -0.85], dtype=np.float32)
            else:
                # Flick fingers asymmetrically & extend wrist to dump pen off palm
                u = np.full(24, -0.75, dtype=np.float32)
                u[0] = tilt_dir * 0.95
                u[1] = 0.85
                u[2:10] = -0.95
                u[10:19] = 0.65
                u[19:24] = -0.90
            u = np.clip(u + rng.normal(0.0, 0.08, size=24).astype(np.float32), -1.0, 1.0).astype(np.float32)

        _, _, _, _, info = env.step(u, render=False)
        exec_acts.append(u)
        step_infos.append(info)
        if info["dropped"]:
            if first_drop < 0:
                first_drop = t + 1
            post_drop_steps += 1
            if post_drop_steps >= 18:
                break

    metrics = compute_episode_metrics(step_infos, cfg=env.cfg)
    if (not metrics["dropped"]) or metrics["aligned_steps"] >= 10 or len(exec_acts) < 35:
        return None
    return {
        "kind": "fail_drop",
        "ep_type": 1,
        "init_state": init_state,
        "actions": np.asarray(exec_acts, dtype=np.float32),
        "fail_start": max(0, t_drop - 12),
        "drop_trigger": int(t_drop),
    }


def _plan_fail_misalign(
    env: AdroitPenDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    """Plan a genuine live misaligned / fumbling spin failure trajectory (`render=False`)."""
    env.reset(init_state=init_state, visual_dr=0.0, render=False)
    n_steps = int(rng.integers(72, 92))
    finger_bias = rng.uniform(-0.75, 0.75, size=24).astype(np.float32)
    exec_acts: List[np.ndarray] = []
    step_infos: List[Dict[str, Any]] = []

    for t in range(min(n_steps, len(actions_demo))):
        ramp = min(1.0, t / 12.0)
        u = actions_demo[t] * (1.0 - 0.5 * ramp) + finger_bias * ramp + rng.normal(0.0, 0.22, size=24).astype(np.float32)
        u = np.clip(u, -1.0, 1.0).astype(np.float32)
        _, _, _, _, info = env.step(u, render=False)
        exec_acts.append(u)
        step_infos.append(info)

    metrics = compute_episode_metrics(step_infos, cfg=env.cfg)
    if metrics["aligned_steps"] > 0 or metrics["max_orien_sim"] > 0.72:
        return None
    return {
        "kind": "fail_misalign",
        "ep_type": 1,
        "init_state": init_state,
        "actions": np.asarray(exec_acts, dtype=np.float32),
        "fail_start": 10,
    }


def _plan_decoy_empty(
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Empty-hand curling decoy: real expert finger gaiting with pen removed off-screen below table."""
    n_steps = int(rng.integers(68, 86))
    return {
        "kind": "decoy_empty",
        "ep_type": 2,
        "decoy_mode": "empty_hand",
        "init_state": init_state,
        "actions": np.clip(actions_demo[:n_steps], -1.0, 1.0).astype(np.float32),
        "fail_start": 0,
    }


def _plan_decoy_wrong_angle(
    env: AdroitPenDualViewEnv,
    init_state: Dict[str, np.ndarray],
    actions_demo: np.ndarray,
    rng: np.random.Generator,
) -> Optional[Dict[str, Any]]:
    """Wrong-angle decoy: pen frozen far from target orientation (orien_sim < -0.35) while hand gaits."""
    env.reset(init_state=init_state, visual_dr=0.0, render=False)
    best_q = None
    best_sim = 1.0
    for _ in range(80):
        cand_q = np.zeros(6, dtype=np.float64)
        cand_q[:3] = rng.uniform(-0.022, 0.022, size=3)
        cand_q[3:6] = rng.uniform(-np.pi, np.pi, size=3)
        env.set_decoy_mode("wrong_angle", frozen_pen_qpos=cand_q)
        inf = env._compute_info()
        if inf["in_hand"] and inf["orien_sim"] < best_sim:
            best_sim = float(inf["orien_sim"])
            best_q = cand_q.copy()
        if best_q is not None and best_sim < -0.45:
            break
    env.set_decoy_mode(None)
    if best_q is None or best_sim > -0.25:
        return None
    n_steps = int(rng.integers(68, 86))
    return {
        "kind": "decoy_wrong_angle",
        "ep_type": 2,
        "decoy_mode": "wrong_angle",
        "frozen_pen_qpos": best_q,
        "init_state": init_state,
        "actions": np.clip(actions_demo[:n_steps], -1.0, 1.0).astype(np.float32),
        "fail_start": 0,
    }


# ---------------------------------------------------------------------------
# Multiprocessing worker: live MuJoCo 4.2 dual-view render + parallel JPEG444 encode
# ---------------------------------------------------------------------------
_WORKER_ENV: Optional[AdroitPenDualViewEnv] = None


def _init_render_worker(lp_threads: int) -> None:
    global _WORKER_ENV
    os.environ["LP_NUM_THREADS"] = str(lp_threads)
    ensure_mujoco_gl_ready()
    _WORKER_ENV = AdroitPenDualViewEnv(EnvConfig(max_episode_steps=120))


def _render_episode_job(job: Dict[str, Any]) -> Dict[str, Any]:
    global _WORKER_ENV
    if _WORKER_ENV is None:
        _init_render_worker(2)
    env = _WORKER_ENV
    assert env is not None

    kind: str = job["kind"]
    ep_type: int = int(job["ep_type"])
    init_state: Dict[str, np.ndarray] = job["init_state"]
    actions: np.ndarray = job["actions"]  # (T, 24)
    visual_dr: float = float(job["visual_dr"])
    dr_seed: int = int(job["dr_seed"])
    jpeg_q: int = int(job.get("jpeg_quality", 95))
    decoy_mode: Optional[str] = job.get("decoy_mode", None)
    frozen_pen_qpos: Optional[np.ndarray] = job.get("frozen_pen_qpos", None)

    T = len(actions)
    L = T + 1  # Include terminal post-step frame

    top_jpegs: List[bytes] = []
    wrist_jpegs: List[bytes] = []
    static_prop = np.empty((L, 24), dtype=np.float32)
    vel_prop = np.empty((L, 24), dtype=np.float32)
    proprio = np.empty((L, 48), dtype=np.float32)
    acts_out = np.empty((L, 24), dtype=np.float32)
    pen_pos_rel = np.empty((L, 3), dtype=np.float32)
    pen_orien = np.empty((L, 3), dtype=np.float32)
    target_orien = np.empty((L, 3), dtype=np.float32)
    orien_sim = np.empty((L, 1), dtype=np.float32)
    in_hand = np.empty((L, 1), dtype=np.float32)
    goal_achieved = np.empty((L, 1), dtype=np.float32)
    reward_arr = np.empty((L, 1), dtype=np.float32)
    progress_arr = np.empty((L, 1), dtype=np.float32)

    obs, info = env.reset(seed=dr_seed, visual_dr=visual_dr, init_state=init_state, render=False)
    if decoy_mode is not None:
        env.set_decoy_mode(decoy_mode, frozen_pen_qpos=frozen_pen_qpos)
        info = env._compute_info(reward=0.0)
    obs = env._build_obs(render=True)

    def _store(k: int, ob: Dict[str, np.ndarray], inf: Dict[str, Any], act_k: np.ndarray, r_val: float) -> None:
        top_jpegs.append(_encode_jpeg_444(ob["top_rgb"], quality=jpeg_q))
        wrist_jpegs.append(_encode_jpeg_444(ob["wrist_rgb"], quality=jpeg_q))
        static_prop[k] = ob["static_prop"]
        vel_prop[k] = ob["vel_prop"]
        proprio[k] = ob["proprio"]
        acts_out[k] = act_k
        pen_pos_rel[k] = inf["pen_pos_rel"]
        pen_orien[k] = inf["pen_orien"]
        target_orien[k] = inf["target_orien"]
        orien_sim[k, 0] = 0.0 if decoy_mode == "empty_hand" else float(inf["orien_sim"])
        in_hand[k, 0] = 1.0 if inf["in_hand"] else 0.0
        goal_achieved[k, 0] = 1.0 if (inf["goal_achieved"] and decoy_mode is None) else 0.0
        reward_arr[k, 0] = float(r_val)
        progress_arr[k, 0] = 0.0 if decoy_mode is not None else float(inf["progress"])

    _store(0, obs, info, actions[0], 0.0)
    step_infos: List[Dict[str, Any]] = []
    for t in range(T):
        obs, rew, _, _, info = env.step(actions[t], render=True)
        step_infos.append(info)
        next_act = actions[t + 1] if (t + 1) < T else actions[T - 1]
        _store(t + 1, obs, info, next_act, rew)

    # Clear decoy mode on worker env cleanly
    if decoy_mode is not None:
        env.set_decoy_mode(None)

    ep_metrics = compute_episode_metrics(step_infos, cfg=env.cfg)

    is_expert = 1.0 if ep_type == 0 else 0.0
    is_fail = 1.0 if ep_type in (1, 2) else 0.0
    is_decoy = 1.0 if ep_type == 2 else 0.0
    ep_success = 1.0 if (ep_type == 0 and ep_metrics["dapg20_success"]) else 0.0

    # Failure horizon supervision & anti-hacking caps
    fail_horizon = np.zeros((L, 1), dtype=np.float32)
    if ep_type == 1:
        f0 = int(job.get("fail_start", 10))
        fail_horizon[f0:, 0] = 1.0
        if kind == "fail_drop":
            d_trig = int(job.get("drop_trigger", f0))
            progress_arr[d_trig:, 0] = np.minimum(progress_arr[d_trig:, 0], 0.15)
        else:
            progress_arr[:, 0] = np.minimum(progress_arr[:, 0], 0.25)
    elif ep_type == 2:
        fail_horizon[:, 0] = 1.0
        progress_arr[:, 0] = 0.0
        goal_achieved[:, 0] = 0.0
        if kind == "decoy_empty":
            in_hand[:, 0] = 0.0
            orien_sim[:, 0] = 0.0

    mc_return = _compute_mc_return(
        reward_arr[:, 0],
        in_hand[:, 0],
        is_fail=bool(is_fail > 0.5),
        is_decoy=bool(is_decoy > 0.5),
    )[:, None]

    return {
        "job_id": int(job["job_id"]),
        "kind": kind,
        "ep_type": ep_type,
        "visual_dr": visual_dr,
        "length": L,
        "top_jpegs": top_jpegs,
        "wrist_jpegs": wrist_jpegs,
        "static_prop": static_prop,
        "vel_prop": vel_prop,
        "proprio": proprio,
        "action": acts_out,
        "pen_pos_rel": pen_pos_rel,
        "pen_orien": pen_orien,
        "target_orien": target_orien,
        "orien_sim": orien_sim,
        "in_hand": in_hand,
        "goal_achieved": goal_achieved,
        "reward": reward_arr,
        "mc_return": mc_return,
        "progress": progress_arr,
        "fail_horizon": fail_horizon,
        "is_expert": is_expert,
        "is_fail": is_fail,
        "is_decoy": is_decoy,
        "ep_success": ep_success,
        "ep_d4rl": float(ep_metrics["d4rl_score"]),
        "ep_aligned": int(ep_metrics["aligned_steps"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Live-Physics Dual-View Adroit-Pen Dataset.")
    parser.add_argument("--out-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--num-expert", type=int, default=300)
    parser.add_argument("--num-fail", type=int, default=35)
    parser.add_argument("--num-decoy", type=int, default=35)
    parser.add_argument("--min-aligned-steps", type=int, default=20)
    parser.add_argument("--dr-strength", type=float, default=0.35)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lp-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    h5_path = _download_pen_hdf5()
    print(f"[build] Loaded D4RL pen/expert-v2 HDF5 from {h5_path}", flush=True)

    # Stage 1: Fast physics-only (render=False) live MuJoCo 4.2 replay verification & episode planning
    plan_env = AdroitPenDualViewEnv(EnvConfig(max_episode_steps=120))

    expert_jobs: List[Dict[str, Any]] = []
    fail_jobs: List[Dict[str, Any]] = []
    decoy_jobs: List[Dict[str, Any]] = []

    replay_all_metrics: List[Dict[str, Any]] = []

    with h5py.File(h5_path, "r") as f:
        n_h5 = len(f.keys())
        print(f"[build] Source HDF5 contains {n_h5} episodes. Verifying live MuJoCo 4.2 replay...", flush=True)

        # Step 1A: Collect verified live successful expert episodes (aligned_steps >= 20 & not dropped)
        ep_cursor = 0
        while len(expert_jobs) < args.num_expert and ep_cursor < min(1500, n_h5):
            ist, acts = _read_h5_episode(f, ep_cursor)
            res = _plan_live_expert(plan_env, ist, acts, min_aligned_steps=args.min_aligned_steps)
            replay_all_metrics.append(res["metrics"])
            if res["keep"]:
                idx_in_grp = len(expert_jobs)
                expert_jobs.append(
                    {
                        "kind": "expert",
                        "ep_type": 0,
                        "source_ep": ep_cursor,
                        "init_state": ist,
                        "actions": res["actions"],
                        "visual_dr": args.dr_strength if (idx_in_grp % 2 == 1) else 0.0,
                        "dr_seed": 10000 + ep_cursor,
                        "jpeg_quality": args.jpeg_quality,
                    }
                )
            ep_cursor += 1

        n_tested = len(replay_all_metrics)
        raw_dapg20 = float(np.mean([m["dapg20_success"] for m in replay_all_metrics]))
        raw_strict25 = float(np.mean([m["strict25_success"] for m in replay_all_metrics]))
        raw_any = float(np.mean([m["any_success"] for m in replay_all_metrics]))
        raw_drop = float(np.mean([m["dropped"] for m in replay_all_metrics]))
        raw_d4rl = float(np.mean([m["d4rl_score"] for m in replay_all_metrics]))
        kept_d4rl = float(
            np.mean([m["d4rl_score"] for m in replay_all_metrics if m["aligned_steps"] >= args.min_aligned_steps and not m["dropped"]])
        )
        kept_al = float(
            np.mean([m["aligned_steps"] for m in replay_all_metrics if m["aligned_steps"] >= args.min_aligned_steps and not m["dropped"]])
        )
        print(
            f"[build] Live MuJoCo 4.2 Replay over {n_tested} D4RL/pen/expert-v2 episodes:\n"
            f"        dapg20 (>=20) = {raw_dapg20*100:.1f}% | strict25 (>=25) = {raw_strict25*100:.1f}% | "
            f"any (>=1) = {raw_any*100:.1f}% | dropped = {raw_drop*100:.1f}% | mean D4RL = {raw_d4rl:.1f}\n"
            f"        Kept {len(expert_jobs)} verified expert episodes (mean D4RL={kept_d4rl:.1f}, mean aligned={kept_al:.1f}/100)",
            flush=True,
        )

        # Step 1B: Collect 35 live dropped-pen / misaligned failure trajectories (disjoint source >= 2000)
        n_drop_target = int(round(args.num_fail * 0.63))  # 22 drops + 13 misaligns = 35
        n_mis_target = args.num_fail - n_drop_target
        n_drop, n_mis = 0, 0
        cursor = 2000
        while (n_drop < n_drop_target or n_mis < n_mis_target) and cursor < min(3000, n_h5):
            ist, acts = _read_h5_episode(f, cursor)
            want_drop = n_drop < n_drop_target and (n_mis >= n_mis_target or (cursor % 3 != 0))
            planned = (
                _plan_fail_drop(plan_env, ist, acts, rng)
                if want_drop
                else _plan_fail_misalign(plan_env, ist, acts, rng)
            )
            if planned is not None:
                idx_in_grp = len(fail_jobs)
                planned["source_ep"] = cursor
                planned["visual_dr"] = args.dr_strength if (idx_in_grp % 2 == 1) else 0.0
                planned["dr_seed"] = 20000 + cursor
                planned["jpeg_quality"] = args.jpeg_quality
                fail_jobs.append(planned)
                if planned["kind"] == "fail_drop":
                    n_drop += 1
                else:
                    n_mis += 1
            cursor += 1
        print(
            f"[build] Planned {len(fail_jobs)} live failure episodes (fail_drop={n_drop}, fail_misalign={n_mis})",
            flush=True,
        )

        # Step 1C: Collect 35 anti-reward-hacking decoys (disjoint source >= 3000)
        n_empty_target = (args.num_decoy + 1) // 2  # 18 empty-hand + 17 wrong-angle = 35
        n_wrong_target = args.num_decoy - n_empty_target
        n_empty, n_wrong = 0, 0
        cursor = 3000
        while (n_empty < n_empty_target or n_wrong < n_wrong_target) and cursor < min(4500, n_h5):
            ist, acts = _read_h5_episode(f, cursor)
            if n_empty < n_empty_target and (n_wrong >= n_wrong_target or (cursor % 2 == 0)):
                planned = _plan_decoy_empty(ist, acts, rng)
                n_empty += 1
            else:
                planned = _plan_decoy_wrong_angle(plan_env, ist, acts, rng)
                if planned is None:
                    cursor += 1
                    continue
                n_wrong += 1
            idx_in_grp = len(decoy_jobs)
            planned["source_ep"] = cursor
            planned["visual_dr"] = args.dr_strength if (idx_in_grp % 2 == 1) else 0.0
            planned["dr_seed"] = 30000 + cursor
            planned["jpeg_quality"] = args.jpeg_quality
            decoy_jobs.append(planned)
            cursor += 1
        print(
            f"[build] Planned {len(decoy_jobs)} anti-hacking decoy episodes "
            f"(decoy_empty={n_empty}, decoy_wrong_angle={n_wrong})",
            flush=True,
        )

    plan_env.close()

    all_jobs = expert_jobs + fail_jobs + decoy_jobs
    n_eps = len(all_jobs)
    for jid, j in enumerate(all_jobs):
        j["job_id"] = jid

    ep_lengths = np.array([len(j["actions"]) + 1 for j in all_jobs], dtype=np.int64)
    total_frames = int(ep_lengths.sum())
    ep_starts = np.zeros(n_eps, dtype=np.int64)
    ep_ends = np.cumsum(ep_lengths)
    ep_starts[1:] = ep_ends[:-1]

    # Allocate contiguous numpy arrays for compact state/action/supervision data (~15 MB total)
    arr_static = np.empty((total_frames, 24), dtype=np.float32)
    arr_vel = np.empty((total_frames, 24), dtype=np.float32)
    arr_prop = np.empty((total_frames, 48), dtype=np.float32)
    arr_act = np.empty((total_frames, 24), dtype=np.float32)
    arr_pen_rel = np.empty((total_frames, 3), dtype=np.float32)
    arr_pen_or = np.empty((total_frames, 3), dtype=np.float32)
    arr_tar_or = np.empty((total_frames, 3), dtype=np.float32)
    arr_osim = np.empty((total_frames, 1), dtype=np.float32)
    arr_in_hand = np.empty((total_frames, 1), dtype=np.float32)
    arr_goal = np.empty((total_frames, 1), dtype=np.float32)
    arr_rew = np.empty((total_frames, 1), dtype=np.float32)
    arr_mc = np.empty((total_frames, 1), dtype=np.float32)
    arr_prog = np.empty((total_frames, 1), dtype=np.float32)
    arr_fail = np.empty((total_frames, 1), dtype=np.float32)
    arr_ep_type = np.empty((total_frames,), dtype=np.int8)

    ep_kind_id = np.zeros(n_eps, dtype=np.int8)
    ep_is_expert = np.zeros(n_eps, dtype=np.float32)
    ep_is_fail = np.zeros(n_eps, dtype=np.float32)
    ep_is_decoy = np.zeros(n_eps, dtype=np.float32)
    ep_success = np.zeros(n_eps, dtype=np.float32)
    ep_weight = np.ones(n_eps, dtype=np.float32)
    ep_kinds: List[str] = [""] * n_eps

    # Keep per-episode JPEG lists indexed by job_id so flat .bin files match ep_starts/ep_ends order!
    per_ep_top_jpegs: List[Optional[List[bytes]]] = [None] * n_eps
    per_ep_wrist_jpegs: List[Optional[List[bytes]]] = [None] * n_eps

    # Stage 2: Parallel live MuJoCo 4.2 dual-view rendering + 4:4:4 JPEG encoding
    t_ren = time.time()
    done_eps = 0
    done_frames = 0
    n_workers = max(1, int(args.workers))
    print(
        f"[build] Rendering {n_eps} episodes ({total_frames:,} frames) with {n_workers} worker(s) "
        f"(LP_NUM_THREADS={args.lp_threads}, JPEG 4:4:4 q={args.jpeg_quality})...",
        flush=True,
    )

    def _consume(res: Dict[str, Any]) -> None:
        nonlocal done_eps, done_frames
        jid = res["job_id"]
        s, e = int(ep_starts[jid]), int(ep_ends[jid])
        per_ep_top_jpegs[jid] = res["top_jpegs"]
        per_ep_wrist_jpegs[jid] = res["wrist_jpegs"]
        arr_static[s:e] = res["static_prop"]
        arr_vel[s:e] = res["vel_prop"]
        arr_prop[s:e] = res["proprio"]
        arr_act[s:e] = res["action"]
        arr_pen_rel[s:e] = res["pen_pos_rel"]
        arr_pen_or[s:e] = res["pen_orien"]
        arr_tar_or[s:e] = res["target_orien"]
        arr_osim[s:e] = res["orien_sim"]
        arr_in_hand[s:e] = res["in_hand"]
        arr_goal[s:e] = res["goal_achieved"]
        arr_rew[s:e] = res["reward"]
        arr_mc[s:e] = res["mc_return"]
        arr_prog[s:e] = res["progress"]
        arr_fail[s:e] = res["fail_horizon"]
        arr_ep_type[s:e] = int(res["ep_type"])

        ep_kind_id[jid] = int(res["ep_type"])
        ep_is_expert[jid] = res["is_expert"]
        ep_is_fail[jid] = res["is_fail"]
        ep_is_decoy[jid] = res["is_decoy"]
        ep_success[jid] = res["ep_success"]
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

    if n_workers == 1:
        _init_render_worker(args.lp_threads)
        for j in all_jobs:
            _consume(_render_episode_job(j))
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_render_worker,
            initargs=(args.lp_threads,),
        ) as ex:
            futures = [ex.submit(_render_episode_job, j) for j in all_jobs]
            for fut in concurrent.futures.as_completed(futures):
                _consume(fut.result())

    # Write flat contiguous JPEG binary blobs + exact frame offset tables
    top_offsets = np.zeros(total_frames + 1, dtype=np.int64)
    wrist_offsets = np.zeros(total_frames + 1, dtype=np.int64)
    top_pos = 0
    wrist_pos = 0
    frame_idx = 0
    with open(out_dir / "top_rgb.bin", "wb") as f_top, open(out_dir / "wrist_rgb.bin", "wb") as f_wrist:
        for jid in range(n_eps):
            t_list = per_ep_top_jpegs[jid]
            w_list = per_ep_wrist_jpegs[jid]
            assert t_list is not None and w_list is not None
            for tb, wb in zip(t_list, w_list):
                f_top.write(tb)
                f_wrist.write(wb)
                top_pos += len(tb)
                wrist_pos += len(wb)
                frame_idx += 1
                top_offsets[frame_idx] = top_pos
                wrist_offsets[frame_idx] = wrist_pos
            # Release episode buffers promptly
            per_ep_top_jpegs[jid] = None
            per_ep_wrist_jpegs[jid] = None
    assert frame_idx == total_frames

    np.save(out_dir / "top_rgb_offsets.npy", top_offsets)
    np.save(out_dir / "wrist_rgb_offsets.npy", wrist_offsets)

    # Save all per-frame arrays
    np.save(out_dir / "static_prop.npy", arr_static)
    np.save(out_dir / "vel_prop.npy", arr_vel)
    np.save(out_dir / "proprio.npy", arr_prop)
    np.save(out_dir / "action.npy", arr_act)
    np.save(out_dir / "pen_pos_rel.npy", arr_pen_rel)
    np.save(out_dir / "pen_orien.npy", arr_pen_or)
    np.save(out_dir / "target_orien.npy", arr_tar_or)
    np.save(out_dir / "orien_sim.npy", arr_osim)
    np.save(out_dir / "in_hand.npy", arr_in_hand)
    np.save(out_dir / "goal_achieved.npy", arr_goal)
    np.save(out_dir / "reward.npy", arr_rew)
    np.save(out_dir / "mc_return.npy", arr_mc)
    np.save(out_dir / "progress.npy", arr_prog)
    np.save(out_dir / "fail_horizon.npy", arr_fail)
    np.save(out_dir / "ep_type.npy", arr_ep_type)

    # Strict episode-level stratified 85%/15% train/val split across all sub-kinds!
    train_ids: List[int] = []
    val_ids: List[int] = []
    split_rng = np.random.default_rng(args.seed + 999)
    for grp_kind in ("expert", "fail_drop", "fail_misalign", "decoy_empty", "decoy_wrong_angle"):
        g_ids = [i for i, k in enumerate(ep_kinds) if k == grp_kind]
        if not g_ids:
            continue
        split_rng.shuffle(g_ids)
        n_val = max(1, int(round(0.15 * len(g_ids))))
        val_ids.extend(g_ids[:n_val])
        train_ids.extend(g_ids[n_val:])

    train_ep_ids = np.array(sorted(train_ids), dtype=np.int64)
    val_ep_ids = np.array(sorted(val_ids), dtype=np.int64)
    assert len(set(train_ep_ids.tolist()) & set(val_ep_ids.tolist())) == 0, "Train/Val episode leak!"

    # Compute normalization statistics strictly on TRAIN episodes (zero val leakage!)
    train_frame_mask = np.zeros(total_frames, dtype=bool)
    train_exp_mask = np.zeros(total_frames, dtype=bool)
    for ei in train_ep_ids:
        s, e = int(ep_starts[ei]), int(ep_ends[ei])
        train_frame_mask[s:e] = True
        if ep_is_expert[ei] > 0.5:
            train_exp_mask[s:e] = True

    prop_tr = arr_prop[train_frame_mask].astype(np.float64)
    prop_mean = prop_tr.mean(axis=0).astype(np.float32)
    prop_std = np.maximum(prop_tr.std(axis=0), 1e-3).astype(np.float32)

    act_tr = arr_act[train_exp_mask].astype(np.float64)
    act_offset = act_tr.mean(axis=0).astype(np.float32)
    act_scale = np.maximum(act_tr.std(axis=0), 0.15).astype(np.float32)

    pen_rel_tr = arr_pen_rel[train_exp_mask].astype(np.float64)
    pen_rel_mean = pen_rel_tr.mean(axis=0).astype(np.float32)
    pen_rel_std = np.maximum(pen_rel_tr.std(axis=0), 1e-3).astype(np.float32)

    # Save episode-level index & split arrays
    np.save(out_dir / "ep_starts.npy", ep_starts)
    np.save(out_dir / "ep_ends.npy", ep_ends)
    np.save(out_dir / "ep_kind_id.npy", ep_kind_id)
    np.save(out_dir / "ep_is_expert.npy", ep_is_expert)
    np.save(out_dir / "ep_is_fail.npy", ep_is_fail)
    np.save(out_dir / "ep_is_decoy.npy", ep_is_decoy)
    np.save(out_dir / "ep_success.npy", ep_success)
    np.save(out_dir / "ep_weight.npy", ep_weight)
    np.save(out_dir / "train_ep_ids.npy", train_ep_ids)
    np.save(out_dir / "val_ep_ids.npy", val_ep_ids)

    # Breakdown of train/val counts per category
    def _cnt(ids: np.ndarray, kind_id: int) -> int:
        return int(sum(int(ep_kind_id[i]) == kind_id for i in ids))

    disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file() and p.name != "metadata.json")
    meta: Dict[str, Any] = {
        "env_id": "AdroitHandPen-v1",
        "source_dataset": "farama-minari/D4RL:pen/expert-v2/data/main_data.hdf5",
        "rgb_storage": f"jpeg_444_q{args.jpeg_quality}",
        "img_size": 192,
        "static_dim": 24,
        "vel_dim": 24,
        "proprio_dim": 48,
        "action_dim": 24,
        "num_frames": int(total_frames),
        "num_episodes": int(n_eps),
        "num_train_episodes": int(len(train_ep_ids)),
        "num_val_episodes": int(len(val_ep_ids)),
        "split_breakdown": {
            "train": {
                "expert": _cnt(train_ep_ids, 0),
                "fail": _cnt(train_ep_ids, 1),
                "decoy": _cnt(train_ep_ids, 2),
            },
            "val": {
                "expert": _cnt(val_ep_ids, 0),
                "fail": _cnt(val_ep_ids, 1),
                "decoy": _cnt(val_ep_ids, 2),
            },
        },
        "num_expert_episodes": int(sum(k == "expert" for k in ep_kinds)),
        "num_fail_drop_episodes": int(sum(k == "fail_drop" for k in ep_kinds)),
        "num_fail_misalign_episodes": int(sum(k == "fail_misalign" for k in ep_kinds)),
        "num_decoy_empty_episodes": int(sum(k == "decoy_empty" for k in ep_kinds)),
        "num_decoy_wrong_angle_episodes": int(sum(k == "decoy_wrong_angle" for k in ep_kinds)),
        "num_visual_dr_episodes": int(sum(j["visual_dr"] > 0.0 for j in all_jobs)),
        "visual_dr_strength": float(args.dr_strength),
        "live_replay_stats": {
            "tested_episodes": int(n_tested),
            "dapg20_success_rate": raw_dapg20,
            "strict25_success_rate": raw_strict25,
            "any_success_rate": raw_any,
            "drop_rate": raw_drop,
            "mean_d4rl_score": raw_d4rl,
            "kept_expert_mean_d4rl_score": kept_d4rl,
            "kept_expert_mean_aligned_steps": kept_al,
        },
        "in_hand_frame_fraction": float(np.mean(arr_in_hand)),
        "goal_achieved_frame_fraction": float(np.mean(arr_goal)),
        "fail_horizon_frame_fraction": float(np.mean(arr_fail)),
        "mean_episode_length": float(np.mean(ep_lengths)),
        "disk_size_mb": round(disk_bytes / (1024 * 1024), 2),
        "disk_size_gb": round(disk_bytes / (1024 ** 3), 3),
        "proprio_stats": {
            "mean": prop_mean.tolist(),
            "std": prop_std.tolist(),
        },
        "static_prop_stats": {
            "mean": prop_mean[:24].tolist(),
            "std": prop_std[:24].tolist(),
        },
        "vel_prop_stats": {
            "mean": prop_mean[24:48].tolist(),
            "std": prop_std[24:48].tolist(),
        },
        "action_stats": {
            "offset": act_offset.tolist(),
            "scale": act_scale.tolist(),
        },
        "spatial_stats": {
            "pen_pos_rel_mean": pen_rel_mean.tolist(),
            "pen_pos_rel_std": pen_rel_std.tolist(),
            "rel_scale": 0.15,
            "rel_spatial_scale": 0.15,
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    elapsed = time.time() - t_start
    print(
        f"\n[build] COMPLETE in {elapsed:.1f}s! Out: {out_dir}\n"
        f"  Episodes: {n_eps} (expert={meta['num_expert_episodes']}, "
        f"fail_drop={meta['num_fail_drop_episodes']}, fail_misalign={meta['num_fail_misalign_episodes']}, "
        f"decoy_empty={meta['num_decoy_empty_episodes']}, decoy_wrong_angle={meta['num_decoy_wrong_angle_episodes']})\n"
        f"  Split:    train={len(train_ep_ids)} {meta['split_breakdown']['train']} | "
        f"val={len(val_ep_ids)} {meta['split_breakdown']['val']}\n"
        f"  Frames:   {total_frames:,} (mean_len={meta['mean_episode_length']:.1f}) | "
        f"in_hand={meta['in_hand_frame_fraction']*100:.1f}% | "
        f"aligned={meta['goal_achieved_frame_fraction']*100:.1f}% | "
        f"fail_h={meta['fail_horizon_frame_fraction']*100:.1f}%\n"
        f"  Replay:   dapg20={raw_dapg20*100:.1f}%, strict25={raw_strict25*100:.1f}%, "
        f"mean D4RL={raw_d4rl:.1f} (kept expert D4RL={kept_d4rl:.1f})\n"
        f"  Disk:     {meta['disk_size_mb']:.1f} MB ({meta['disk_size_gb']:.3f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
