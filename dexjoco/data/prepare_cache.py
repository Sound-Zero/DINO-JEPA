"""Build RAM-cacheable compact binary JPEG + state/action cache from raw DexJoCo v1.1 HF datasets.

Reads LeRobot v3 parquet + AV1 mp4 files via PyAV (`av.open`, ZERO `cv2` dependency),
resizes allowed camera views to `224x224` (PIL BILINEAR), encodes to packed binary JPEG
stores (`{cam}.bin` + `{cam}.idx.npy`, Q=92), saves `episodes.npz` + `frames.npz` + `meta.json`
with strictly train-only normalization stats (`std >= 0.02`, 90 train / 10 val episode split).

Usage:
    python -m data.prepare_cache --task water_plant --regime rand_full
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import ALL_TASKS, CACHE_DIR, RAW_HF_DIR, get_task_spec
from data.action_codec import encode_action_chunk, encode_state


def _read_all_parquet_sorted(pattern_dir: Path) -> List[Path]:
    files = sorted(pattern_dir.glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {pattern_dir}")
    return files


def _load_episodes_meta(raw_task_dir: Path, cameras: Tuple[str, ...]) -> List[Dict[str, Any]]:
    ep_files = _read_all_parquet_sorted(raw_task_dir / "meta" / "episodes")
    records: List[Dict[str, Any]] = []
    for pf in ep_files:
        tbl = pq.read_table(pf)
        cols = set(tbl.column_names)
        n = tbl.num_rows
        ep_idx = tbl["episode_index"].to_numpy()
        lengths = tbl["length"].to_numpy()
        ds_from = tbl["dataset_from_index"].to_numpy()
        ds_to = tbl["dataset_to_index"].to_numpy()

        cam_cols: Dict[str, Dict[str, np.ndarray]] = {}
        for cam in cameras:
            prefix = f"videos/observation.images.{cam}"
            required = (
                f"{prefix}/chunk_index",
                f"{prefix}/file_index",
                f"{prefix}/from_timestamp",
                f"{prefix}/to_timestamp",
            )
            for req in required:
                if req not in cols:
                    raise KeyError(f"Missing column {req!r} in {pf}; available: {sorted(cols)}")
            cam_cols[cam] = {
                "chunk_index": tbl[f"{prefix}/chunk_index"].to_numpy(),
                "file_index": tbl[f"{prefix}/file_index"].to_numpy(),
                "from_timestamp": tbl[f"{prefix}/from_timestamp"].to_numpy(),
                "to_timestamp": tbl[f"{prefix}/to_timestamp"].to_numpy(),
            }

        for i in range(n):
            rec: Dict[str, Any] = {
                "episode_index": int(ep_idx[i]),
                "length": int(lengths[i]),
                "dataset_from_index": int(ds_from[i]),
                "dataset_to_index": int(ds_to[i]),
                "videos": {},
            }
            for cam in cameras:
                rec["videos"][cam] = {
                    "chunk_index": int(cam_cols[cam]["chunk_index"][i]),
                    "file_index": int(cam_cols[cam]["file_index"][i]),
                    "from_timestamp": float(cam_cols[cam]["from_timestamp"][i]),
                    "to_timestamp": float(cam_cols[cam]["to_timestamp"][i]),
                }
            records.append(rec)

    records.sort(key=lambda r: r["episode_index"])
    expected_ids = list(range(len(records)))
    actual_ids = [r["episode_index"] for r in records]
    if actual_ids != expected_ids:
        raise ValueError(f"Episode indices not contiguous 0..{len(records)-1}: got {actual_ids[:10]}")
    return records


def _load_frame_arrays(
    raw_task_dir: Path,
    expected_state_dim: int,
    expected_action_dim: int,
) -> Dict[str, np.ndarray]:
    data_files = _read_all_parquet_sorted(raw_task_dir / "data")
    states_list, actions_list, ep_idx_list, frame_idx_list, global_idx_list = [], [], [], [], []
    for pf in data_files:
        tbl = pq.read_table(
            pf,
            columns=["observation.state", "action", "episode_index", "frame_index", "index"],
        )
        st = np.stack(tbl["observation.state"].to_numpy()).astype(np.float64)
        ac = np.stack(tbl["action"].to_numpy()).astype(np.float64)
        if st.shape[1] != expected_state_dim or ac.shape[1] != expected_action_dim:
            raise ValueError(
                f"Dim mismatch in {pf}: state={st.shape}, action={ac.shape}, "
                f"expected ({expected_state_dim}, {expected_action_dim})"
            )
        states_list.append(st)
        actions_list.append(ac)
        ep_idx_list.append(tbl["episode_index"].to_numpy().astype(np.int64))
        frame_idx_list.append(tbl["frame_index"].to_numpy().astype(np.int64))
        global_idx_list.append(tbl["index"].to_numpy().astype(np.int64))

    raw_state = np.concatenate(states_list, axis=0)
    raw_action = np.concatenate(actions_list, axis=0)
    episode_index = np.concatenate(ep_idx_list, axis=0)
    frame_index = np.concatenate(frame_idx_list, axis=0)
    global_index = np.concatenate(global_idx_list, axis=0)

    # Sort strictly by global index if needed
    if not np.array_equal(global_index, np.arange(len(global_index), dtype=np.int64)):
        order = np.argsort(global_index)
        raw_state = raw_state[order]
        raw_action = raw_action[order]
        episode_index = episode_index[order]
        frame_index = frame_index[order]
        global_index = global_index[order]
        if not np.array_equal(global_index, np.arange(len(global_index), dtype=np.int64)):
            raise ValueError("Global frame indices are not contiguous 0..N-1")

    return {
        "raw_state": raw_state,
        "raw_action": raw_action,
        "episode_index": episode_index,
        "frame_index": frame_index,
    }


def _build_camera_jpeg_store(
    cam: str,
    raw_task_dir: Path,
    out_dir: Path,
    episodes_meta: List[Dict[str, Any]],
    total_frames: int,
    video_fps: float,
    img_size: int,
    jpeg_quality: int,
) -> Tuple[str, int, float]:
    """Decode all AV1 mp4 chunks for one camera and pack resized 224x224 JPEGs into `{cam}.bin`."""
    t0 = time.time()
    # Group episodes by (chunk_index, file_index)
    file_groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for ep in episodes_meta:
        v = ep["videos"][cam]
        key = (v["chunk_index"], v["file_index"])
        file_groups.setdefault(key, []).append(ep)

    # Store JPEG bytes per global frame index before writing sequentially in global order
    jpeg_blobs: List[bytes | None] = [None] * total_frames

    for (chunk_idx, file_idx), ep_list in sorted(file_groups.items()):
        ep_list.sort(key=lambda e: e["videos"][cam]["from_timestamp"])
        mp4_path = (
            raw_task_dir
            / "videos"
            / f"observation.images.{cam}"
            / f"chunk-{chunk_idx:03d}"
            / f"file-{file_idx:03d}.mp4"
        )
        if not mp4_path.exists():
            raise FileNotFoundError(f"Missing video file: {mp4_path}")

        # Build frame-index lookup for this video file: local_frame_idx -> global_frame_idx
        local_to_global: Dict[int, int] = {}
        max_needed = 0
        for ep in ep_list:
            v = ep["videos"][cam]
            start_f = int(round(v["from_timestamp"] * video_fps))
            length = int(ep["length"])
            ds_from = int(ep["dataset_from_index"])
            for k in range(length):
                lf = start_f + k
                if lf in local_to_global:
                    raise RuntimeError(
                        f"Overlapping video frame {lf} in {mp4_path} for ep {ep['episode_index']}"
                    )
                local_to_global[lf] = ds_from + k
            max_needed = max(max_needed, start_f + length)

        decoded_count = 0
        matched_count = 0
        with av.open(str(mp4_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame_idx, frame in enumerate(container.decode(stream)):
                decoded_count = frame_idx + 1
                g_idx = local_to_global.get(frame_idx)
                if g_idx is not None:
                    rgb = frame.to_ndarray(format="rgb24")
                    pil = Image.fromarray(rgb, mode="RGB")
                    if pil.size != (img_size, img_size):
                        pil = pil.resize((img_size, img_size), Image.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    pil.save(buf, format="JPEG", quality=jpeg_quality)
                    jpeg_blobs[g_idx] = buf.getvalue()
                    matched_count += 1
                if frame_idx + 1 >= max_needed and matched_count == len(local_to_global):
                    break

        if matched_count != len(local_to_global):
            raise RuntimeError(
                f"Video frame mismatch in {mp4_path}: matched {matched_count}/{len(local_to_global)} "
                f"(decoded {decoded_count}, max_needed {max_needed})"
            )

    missing = [i for i, b in enumerate(jpeg_blobs) if b is None]
    if missing:
        raise RuntimeError(f"Camera {cam}: {len(missing)} global frames missing! First: {missing[:5]}")

    # Write packed binary store + cumulative int64 offsets (length total_frames + 1)
    bin_path = out_dir / f"{cam}.bin"
    idx_path = out_dir / f"{cam}.idx.npy"
    offsets = np.empty(total_frames + 1, dtype=np.int64)
    cursor = 0
    with open(bin_path, "wb") as f:
        for i, blob in enumerate(jpeg_blobs):
            assert blob is not None
            offsets[i] = cursor
            f.write(blob)
            cursor += len(blob)
        offsets[total_frames] = cursor
    np.save(idx_path, offsets)

    elapsed = time.time() - t0
    return cam, cursor, elapsed


def _compute_train_only_stats(
    raw_state: np.ndarray,
    raw_action: np.ndarray,
    encoded_state: np.ndarray,
    encoded_vel: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
    train_ep_ids: np.ndarray,
    bimanual: bool,
    chunk_len: int,
    std_floor: float = 0.02,
) -> Dict[str, List[float]]:
    """Compute strictly train-only normalization stats (`prop_mean/std`, `vel_mean/std`, `act_mean/std`)."""
    train_frame_mask = np.zeros(len(raw_state), dtype=bool)
    for ei in train_ep_ids:
        s = int(ep_starts[ei])
        L = int(ep_lengths[ei])
        train_frame_mask[s : s + L] = True

    train_prop = encoded_state[train_frame_mask].astype(np.float64)
    prop_mean = np.mean(train_prop, axis=0)
    prop_std = np.maximum(np.std(train_prop, axis=0), std_floor)

    train_vel = encoded_vel[train_frame_mask].astype(np.float64)
    vel_mean = np.mean(train_vel, axis=0)
    vel_std = np.maximum(np.std(train_vel, axis=0), std_floor)

    # Exact train-only relative 6D-rot action chunk stats across all unpadded (t, k) pairs
    d_act = encoded_state.shape[1]
    act_sum = np.zeros(d_act, dtype=np.float64)
    act_sq_sum = np.zeros(d_act, dtype=np.float64)
    act_count = 0

    k_offsets = np.arange(chunk_len, dtype=np.int64)[None, :]  # (1, H)
    for ei in train_ep_ids:
        s = int(ep_starts[ei])
        L = int(ep_lengths[ei])
        ep_s = raw_state[s : s + L]   # (L, 23|46)
        ep_a = raw_action[s : s + L]  # (L, 23|46)

        t_grid = np.arange(L, dtype=np.int64)[:, None] + k_offsets  # (L, H)
        valid_mask = t_grid < L                                      # (L, H)
        clamped_idx = np.minimum(t_grid, L - 1)
        chunks_raw = ep_a[clamped_idx]                               # (L, H, 23|46)
        rel_chunks = encode_action_chunk(ep_s, chunks_raw, bimanual=bimanual, dtype=np.float64)
        valid_rel = rel_chunks[valid_mask]                           # (N_valid, 25|50)
        act_sum += valid_rel.sum(axis=0)
        act_sq_sum += (valid_rel * valid_rel).sum(axis=0)
        act_count += int(valid_rel.shape[0])

    if act_count == 0:
        raise RuntimeError("Zero valid train action steps encountered when computing stats!")
    act_mean = act_sum / act_count
    act_var = np.maximum(act_sq_sum / act_count - act_mean * act_mean, 0.0)
    act_std = np.maximum(np.sqrt(act_var), std_floor)

    for name, arr in [
        ("prop_mean", prop_mean),
        ("prop_std", prop_std),
        ("vel_mean", vel_mean),
        ("vel_std", vel_std),
        ("act_mean", act_mean),
        ("act_std", act_std),
    ]:
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite values detected in {name}!")

    return {
        "prop_mean": prop_mean.tolist(),
        "prop_std": prop_std.tolist(),
        "vel_mean": vel_mean.tolist(),
        "vel_std": vel_std.tolist(),
        "act_mean": act_mean.tolist(),
        "act_std": act_std.tolist(),
    }


def prepare_task_cache(
    task: str,
    regime: str = "rand_full",
    raw_dir: Path = RAW_HF_DIR,
    cache_dir: Path = CACHE_DIR,
    img_size: int = 224,
    jpeg_quality: int = 92,
    chunk_len: int = 32,
    val_episodes: int = 10,
    split_seed: int = 42,
    std_floor: float = 0.02,
    overwrite: bool = False,
) -> Path:
    """Convert downloaded raw HF v1.1 dataset into compact RAM-cacheable training cache."""
    if regime not in ("rand_obj", "rand_full"):
        raise ValueError(f"Invalid regime {regime!r}")
    spec = get_task_spec(task)
    raw_task_dir = Path(raw_dir) / regime / task
    out_dir = Path(cache_dir) / regime / task

    if (out_dir / "meta.json").exists() and not overwrite:
        print(f"[prepare_cache] Already cached at {out_dir} (use --overwrite to rebuild)", flush=True)
        return out_dir

    if not (raw_task_dir / "meta" / "info.json").exists():
        raise FileNotFoundError(
            f"Raw HF dataset missing at {raw_task_dir}. Run `python -m data.download_v11 --tasks {task} --regime {regime}` first."
        )

    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(raw_task_dir / "meta" / "info.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    video_fps = float(info.get("fps", 30))
    total_episodes = int(info["total_episodes"])
    total_frames = int(info["total_frames"])

    print(
        f"[prepare_cache] {regime}/{task} | bimanual={spec.bimanual} | cameras={spec.cameras} "
        f"| eps={total_episodes}, frames={total_frames} -> {out_dir}",
        flush=True,
    )

    episodes_meta = _load_episodes_meta(raw_task_dir, spec.cameras)
    if len(episodes_meta) != total_episodes:
        raise ValueError(f"Episode count mismatch: meta={len(episodes_meta)}, info={total_episodes}")

    frames = _load_frame_arrays(raw_task_dir, spec.raw_state_dim, spec.raw_action_dim)
    raw_state = frames["raw_state"]
    raw_action = frames["raw_action"]
    episode_index = frames["episode_index"]
    frame_index = frames["frame_index"]
    if len(raw_state) != total_frames:
        raise ValueError(f"Frame count mismatch: parquet={len(raw_state)}, info={total_frames}")

    ep_starts = np.array([e["dataset_from_index"] for e in episodes_meta], dtype=np.int64)
    ep_lengths = np.array([e["length"] for e in episodes_meta], dtype=np.int64)

    # Verify episode boundaries match parquet episode_index & frame_index
    for ei in range(total_episodes):
        s, L = int(ep_starts[ei]), int(ep_lengths[ei])
        if not np.all(episode_index[s : s + L] == ei):
            raise ValueError(f"Parquet episode_index mismatch at episode {ei}")
        if not np.array_equal(frame_index[s : s + L], np.arange(L, dtype=np.int64)):
            raise ValueError(f"Parquet frame_index mismatch at episode {ei}")

    # Deterministic strict episode-level train/val split (90 train / 10 val on 100-demo tasks)
    n_val = min(max(1, int(val_episodes)), max(1, total_episodes // 5)) if total_episodes >= 2 else 0
    rng = np.random.default_rng(int(split_seed))
    perm = rng.permutation(total_episodes)
    val_ep_ids = np.sort(perm[:n_val]).astype(np.int64)
    train_ep_ids = np.sort(perm[n_val:]).astype(np.int64)
    ep_split = np.zeros(total_episodes, dtype=np.int8)
    ep_split[val_ep_ids] = 1

    # Precompute encoded static proprio (25D/50D), finite-diff velocity (audit ONLY), and progress
    encoded_state = encode_state(raw_state, bimanual=spec.bimanual, dtype=np.float32)
    encoded_vel = np.zeros_like(encoded_state, dtype=np.float32)
    episode_progress = np.zeros(total_frames, dtype=np.float32)
    for ei in range(total_episodes):
        s, L = int(ep_starts[ei]), int(ep_lengths[ei])
        if L > 1:
            episode_progress[s : s + L] = np.linspace(0.0, 1.0, L, dtype=np.float32)
            diff = encoded_state[s + 1 : s + L] - encoded_state[s : s + L - 1]
            encoded_vel[s + 1 : s + L] = diff
            encoded_vel[s] = diff[0]
        else:
            episode_progress[s] = 1.0

    stats = _compute_train_only_stats(
        raw_state=raw_state,
        raw_action=raw_action,
        encoded_state=encoded_state,
        encoded_vel=encoded_vel,
        ep_starts=ep_starts,
        ep_lengths=ep_lengths,
        train_ep_ids=train_ep_ids,
        bimanual=spec.bimanual,
        chunk_len=chunk_len,
        std_floor=std_floor,
    )

    # Decode & pack JPEG frame stores concurrently across cameras
    cam_sizes: Dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=len(spec.cameras)) as ex:
        futs = [
            ex.submit(
                _build_camera_jpeg_store,
                cam,
                raw_task_dir,
                out_dir,
                episodes_meta,
                total_frames,
                video_fps,
                img_size,
                jpeg_quality,
            )
            for cam in spec.cameras
        ]
        for fut in futs:
            cam, n_bytes, dt_cam = fut.result()
            cam_sizes[cam] = n_bytes
            print(
                f"  [camera {cam:12s}] {total_frames} frames -> "
                f"{n_bytes / (1024**2):.1f} MB ({n_bytes / total_frames / 1024:.1f} KB/frame, {dt_cam:.1f}s)",
                flush=True,
            )

    np.savez(
        out_dir / "episodes.npz",
        ep_starts=ep_starts,
        ep_lengths=ep_lengths,
        ep_split=ep_split,
        train_ep_ids=train_ep_ids,
        val_ep_ids=val_ep_ids,
    )
    np.savez(
        out_dir / "frames.npz",
        raw_state=raw_state,
        raw_action=raw_action,
        encoded_state=encoded_state,
        encoded_vel=encoded_vel,
        episode_index=episode_index,
        frame_index=frame_index,
        episode_progress=episode_progress,
    )

    # Copy replay_initial_values.jsonl if present so cache dir is self-contained for replay tests
    replay_src = raw_task_dir / "replay_initial_values.jsonl"
    if replay_src.exists():
        shutil.copy2(replay_src, out_dir / "replay_initial_values.jsonl")

    meta: Dict[str, Any] = {
        "task": task,
        "regime": regime,
        "bimanual": bool(spec.bimanual),
        "cameras": list(spec.cameras),
        "img_size": int(img_size),
        "jpeg_quality": int(jpeg_quality),
        "fps_control": 50,
        "fps_video": video_fps,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "num_train_episodes": int(len(train_ep_ids)),
        "num_val_episodes": int(len(val_ep_ids)),
        "train_ep_ids": train_ep_ids.tolist(),
        "val_ep_ids": val_ep_ids.tolist(),
        "split_seed": int(split_seed),
        "raw_state_dim": int(spec.raw_state_dim),
        "raw_action_dim": int(spec.raw_action_dim),
        "prop_dim": int(spec.internal_prop_dim),
        "action_dim": int(spec.internal_action_dim),
        "chunk_len": int(chunk_len),
        "std_floor": float(std_floor),
        "camera_bin_bytes": cam_sizes,
        **stats,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    total_disk_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(
        f"[prepare_cache] DONE {regime}/{task} in {time.time() - t_start:.1f}s | "
        f"train={len(train_ep_ids)} eps, val={len(val_ep_ids)} eps | "
        f"cache disk={total_disk_bytes / (1024**2):.1f} MB",
        flush=True,
    )
    return out_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build compact RAM-cacheable DexJoCo v1.1 training cache.")
    p.add_argument("--task", type=str, required=True, choices=list(ALL_TASKS))
    p.add_argument("--regime", type=str, default="rand_full", choices=("rand_obj", "rand_full"))
    p.add_argument("--raw-dir", type=Path, default=RAW_HF_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--chunk-len", type=int, default=32)
    p.add_argument("--val-episodes", type=int, default=10)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--std-floor", type=float, default=0.02)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    prepare_task_cache(
        task=args.task,
        regime=args.regime,
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        img_size=args.img_size,
        jpeg_quality=args.jpeg_quality,
        chunk_len=args.chunk_len,
        val_episodes=args.val_episodes,
        split_seed=args.split_seed,
        std_floor=args.std_floor,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
