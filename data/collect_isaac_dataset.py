"""Streaming Isaac Sim 4.5 RTX PBR Dataset Collector for PiPER-LeWAM.

Collects high-fidelity RTX dual-camera (192x192 Overhead + Wrist) + 22D proprioception + 7D actions
under strong Visual & Physical Domain Randomization (240 Hz PhysX TGS, zero welding/constraints).

Features:
- Reuses a single Isaac Sim stage (`reset()` via `omni.physics.tensors`) at ~18.6 FPS (~5.7 s/episode).
- Crash-safe resumable episode sharding (`shards/ep_XXXX.npz`) -> packs cleanly into zero-overhead
  memmap `.npy` files (`top_rgb.npy`, `wrist_rgb.npy`, ..., `metadata.json`) compatible with
  `data/dataset.py` and Windows PyTorch multiprocessing DataLoader!
- Zero `cv2` imports inside the Isaac Sim Kit process.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import DATASET_DIR, DRConfig, SimConfig


def build_task_schedule(
    num_episodes: int,
    seed: int = 42,
    expert_frac: float = 0.65,
    recovery_frac: float = 0.20,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n_expert = int(round(num_episodes * expert_frac))
    n_recovery = int(round(num_episodes * recovery_frac))
    n_fail = max(0, num_episodes - n_expert - n_recovery)

    tasks: List[Dict[str, Any]] = []
    for i in range(n_expert):
        dr_s = 0.4 if (i % 4 == 0) else 1.0
        tasks.append({"mode": "expert", "face_up": "-Z" if i % 2 == 0 else "+Z", "dr_strength": dr_s})
    for i in range(n_recovery):
        tasks.append({"mode": "recovery", "face_up": "-Z" if i % 2 == 0 else "+Z", "dr_strength": 1.0})
    for i in range(n_fail):
        tasks.append({"mode": "contrastive_fail", "face_up": "-Z" if i % 2 == 0 else "+Z", "dr_strength": 1.0})

    rng.shuffle(tasks)
    for idx, t in enumerate(tasks):
        t["ep_idx"] = idx
        t["seed"] = seed * 10000 + idx * 37 + 13
    return tasks


def pack_shards_to_memmap(
    shard_paths: List[Path],
    out_dir: Path,
    img_size: int,
    chunk_len: int = 16,
    val_ratio: float = 0.10,
):
    n_ep = len(shard_paths)
    lengths = np.zeros(n_ep, dtype=np.int64)
    ep_is_expert = np.zeros(n_ep, dtype=np.float32)
    ep_success = np.zeros(n_ep, dtype=np.bool_)
    ep_face_minus_z = np.zeros(n_ep, dtype=np.bool_)

    # Pass 1: gather exact episode lengths & flags
    for i, sp in enumerate(shard_paths):
        with np.load(sp, allow_pickle=False) as d:
            lengths[i] = int(d["top_rgb"].shape[0])
            ep_is_expert[i] = float(d["is_expert"])
            ep_success[i] = bool(d["success"])
            ep_face_minus_z[i] = bool(d["face_minus_z"])

    total_frames = int(lengths.sum())
    print(f"[pack] Packing {n_ep} RTX episodes ({total_frames:,} frames) into memmap arrays at {out_dir}...", flush=True)

    top_mm = np.lib.format.open_memmap(
        out_dir / "top_rgb.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_size, img_size, 3)
    )
    wrist_mm = np.lib.format.open_memmap(
        out_dir / "wrist_rgb.npy", mode="w+", dtype=np.uint8, shape=(total_frames, img_size, img_size, 3)
    )
    proprio_mm = np.lib.format.open_memmap(
        out_dir / "proprio.npy", mode="w+", dtype=np.float32, shape=(total_frames, 22)
    )
    q_cmd_mm = np.lib.format.open_memmap(
        out_dir / "q_cmd.npy", mode="w+", dtype=np.float32, shape=(total_frames, 6)
    )
    grip_cmd_mm = np.lib.format.open_memmap(
        out_dir / "grip_cmd.npy", mode="w+", dtype=np.float32, shape=(total_frames,)
    )
    coated_up_mm = np.lib.format.open_memmap(
        out_dir / "coated_up.npy", mode="w+", dtype=np.float32, shape=(total_frames,)
    )
    progress_mm = np.lib.format.open_memmap(
        out_dir / "progress.npy", mode="w+", dtype=np.float32, shape=(total_frames,)
    )
    fail_h_mm = np.lib.format.open_memmap(
        out_dir / "fail_horizon.npy", mode="w+", dtype=np.float32, shape=(total_frames,)
    )

    ep_starts = np.zeros(n_ep, dtype=np.int64)
    ep_ends = np.zeros(n_ep, dtype=np.int64)
    cursor = 0
    for i, sp in enumerate(shard_paths):
        with np.load(sp, allow_pickle=False) as d:
            L = int(d["top_rgb"].shape[0])
            ep_starts[i] = cursor
            ep_ends[i] = cursor + L
            top_mm[cursor : cursor + L] = d["top_rgb"]
            wrist_mm[cursor : cursor + L] = d["wrist_rgb"]
            proprio_mm[cursor : cursor + L] = d["proprio"]
            q_cmd_mm[cursor : cursor + L] = d["q_cmd"]
            grip_cmd_mm[cursor : cursor + L] = d["grip_cmd"]
            coated_up_mm[cursor : cursor + L] = d["coated_up"]
            progress_mm[cursor : cursor + L] = d["progress"]
            fail_h_mm[cursor : cursor + L] = d["fail_horizon"]
            cursor += L

    for mm in (top_mm, wrist_mm, proprio_mm, q_cmd_mm, grip_cmd_mm, coated_up_mm, progress_mm, fail_h_mm):
        mm.flush()

    np.save(out_dir / "ep_starts.npy", ep_starts)
    np.save(out_dir / "ep_ends.npy", ep_ends)
    np.save(out_dir / "ep_is_expert.npy", ep_is_expert)
    np.save(out_dir / "ep_success.npy", ep_success)
    np.save(out_dir / "ep_face_minus_z.npy", ep_face_minus_z)

    n_val = max(4, int(round(n_ep * val_ratio)))
    val_ep_ids = np.arange(n_ep - n_val, n_ep, dtype=np.int64)
    train_ep_ids = np.arange(0, n_ep - n_val, dtype=np.int64)
    np.save(out_dir / "train_ep_ids.npy", train_ep_ids)
    np.save(out_dir / "val_ep_ids.npy", val_ep_ids)

    # Normalization stats strictly on training split
    train_end_frame = int(ep_ends[train_ep_ids[-1]])
    prop_train = np.asarray(proprio_mm[:train_end_frame])
    prop_mean = prop_train.mean(axis=0).astype(np.float32)
    prop_std = np.maximum(prop_train.std(axis=0), 1e-3).astype(np.float32)

    sample_deltas = []
    for ei in train_ep_ids:
        s, e = int(ep_starts[ei]), int(ep_ends[ei])
        q_m = np.asarray(proprio_mm[s:e, :6])
        q_c = np.asarray(q_cmd_mm[s:e])
        for k in (0, 3, 7, 11, chunk_len - 1):
            idx_k = np.minimum(np.arange(e - s) + k, e - s - 1)
            sample_deltas.append(q_c[idx_k] - q_m)
    all_dq = np.concatenate(sample_deltas, axis=0)
    dq_scale = np.maximum(np.percentile(np.abs(all_dq), 99.0, axis=0), 0.15).astype(np.float32)
    act_scale = np.concatenate([dq_scale, np.array([0.5], dtype=np.float32)])
    act_offset = np.concatenate([np.zeros(6, dtype=np.float32), np.array([0.5], dtype=np.float32)])

    summary = {
        "simulator": "Isaac Sim 4.5 RTX PBR + PhysX TGS 240Hz",
        "num_episodes": int(n_ep),
        "num_train_episodes": int(len(train_ep_ids)),
        "num_val_episodes": int(len(val_ep_ids)),
        "total_frames": int(total_frames),
        "img_size": int(img_size),
        "chunk_len": int(chunk_len),
        "expert_episodes": int((ep_is_expert > 0.5).sum()),
        "failure_episodes": int((ep_is_expert <= 0.5).sum()),
        "success_episodes": int(ep_success.sum()),
        "minus_z_episodes": int(ep_face_minus_z.sum()),
        "plus_z_episodes": int((~ep_face_minus_z).sum()),
        "proprio_stats": {"mean": prop_mean.tolist(), "std": prop_std.tolist()},
        "action_stats": {"scale": act_scale.tolist(), "offset": act_offset.tolist()},
    }
    (out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[pack] Metadata saved: { {k: v for k, v in summary.items() if 'stats' not in k} }", flush=True)
    print(f"[pack] Action scale (dq99 + grip): {np.round(act_scale, 3).tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=320, help="Total Isaac Sim RTX episodes to collect")
    parser.add_argument("--img-size", type=int, default=192)
    parser.add_argument("--render-ticks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(DATASET_DIR / "isaac_rtx"))
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    tasks = build_task_schedule(args.episodes, seed=args.seed)
    pending = [t for t in tasks if not (shards_dir / f"ep_{t['ep_idx']:04d}.npz").exists()]
    print(
        f"[collect_isaac] Target={args.episodes} RTX episodes ({len(tasks)-len(pending)} cached, "
        f"{len(pending)} remaining) -> {out_dir}",
        flush=True,
    )

    t0 = time.time()
    if pending:
        # Import Isaac env lazily so `--episodes` packing works even without launching Kit when all shards exist
        from env.isaac_expert import IsaacBracketExpert
        from env.isaac_tabletop_env import IsaacPiperBracketEnv

        env = IsaacPiperBracketEnv(
            sim_cfg=SimConfig(img_size=args.img_size),
            dr_cfg=DRConfig(enabled=True, strength=1.0),
            seed=args.seed,
            enable_overview=False,
            render_ticks=args.render_ticks,
        )
        expert = IsaacBracketExpert(env)

        n_done = 0
        n_exp_ok = 0
        n_fail_ok = 0
        n_frames_new = 0
        t_loop = time.time()

        try:
            for t in pending:
                idx = t["ep_idx"]
                mode = t["mode"]
                face = t["face_up"]
                dr_s = t["dr_strength"]
                ep_seed = t["seed"]

                ep = None
                max_tries = 3 if mode in ("expert", "recovery") else 2
                for attempt in range(max_tries):
                    cand = expert.collect_episode(
                        mode=mode,
                        seed=ep_seed + attempt * 7919,
                        face_up=face,
                        dr_strength=dr_s,
                        add_noise=True,
                    )
                    if mode in ("expert", "recovery") and cand["success"]:
                        ep = cand
                        break
                    if mode == "contrastive_fail" and not cand["success"]:
                        ep = cand
                        break
                    ep = cand

                np.savez(
                    shards_dir / f"ep_{idx:04d}.npz",
                    top_rgb=ep["top_rgb"],
                    wrist_rgb=ep["wrist_rgb"],
                    proprio=ep["proprio"],
                    q_cmd=ep["q_cmd"],
                    grip_cmd=ep["grip_cmd"],
                    coated_up=ep["coated_up"],
                    progress=ep["progress"],
                    fail_horizon=ep["fail_horizon"],
                    is_expert=np.float32(ep["is_expert"]),
                    success=np.bool_(ep["success"]),
                    face_minus_z=np.bool_(ep["start_face"] == "-Z"),
                )

                n_done += 1
                n_frames_new += len(ep["top_rgb"])
                if ep["is_expert"] > 0.5:
                    n_exp_ok += 1
                else:
                    n_fail_ok += 1

                if n_done % 10 == 0 or n_done == len(pending):
                    elapsed = time.time() - t_loop
                    s_per_ep = elapsed / max(n_done, 1)
                    fps = n_frames_new / max(elapsed, 1e-3)
                    eta_min = (len(pending) - n_done) * s_per_ep / 60.0
                    print(
                        f"  [{n_done:3d}/{len(pending):3d}] exp_ok={n_exp_ok} fail={n_fail_ok} | "
                        f"{s_per_ep:.2f} s/ep ({fps:.1f} FPS) | elapsed={elapsed/60:.1f}m | ETA={eta_min:.1f}m",
                        flush=True,
                    )
                    gc.collect()
        finally:
            env.close()

    shard_paths = [shards_dir / f"ep_{i:04d}.npz" for i in range(args.episodes)]
    missing = [p for p in shard_paths if not p.exists()]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} shards, aborting pack.")

    pack_shards_to_memmap(shard_paths, out_dir=out_dir, img_size=args.img_size)
    if not args.keep_shards:
        shutil.rmtree(shards_dir, ignore_errors=True)
        print(f"[collect_isaac] Cleaned up temporary shards dir.", flush=True)
    print(f"[collect_isaac] Total elapsed: {(time.time()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
