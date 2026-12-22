"""Resumable, parallel-safe HuggingFace downloader for `DexJoCo/DexJoCo-Datasets-v1.1`.

Compliance & Bandwidth Efficiency:
- Downloads ONLY:
    * `meta/**`
    * `data/**`
    * `replay_initial_values.jsonl`
    * Allowed camera videos under `videos/observation.images.{cam}/**`
      (strictly skips unrandomized `ego_left` / `ego_right`!).
- Uses `requests` + `certifi` with HTTP Range resume, atomic `.part` -> target rename,
  and exact byte-size verification so re-runs skip already-valid files instantaneously.

Usage:
    python -m data.download_v11 --tasks water_plant bimanual_unlock_ipad pinch_tongs --regime rand_full
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from urllib.parse import quote

import certifi
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import ALL_TASKS, CANARY_TASKS, HF_DATASET_REPO, RAW_HF_DIR, get_task_spec


def _hf_base_url() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _auth_headers() -> Dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"User-Agent": "dexjoco-dino-jepa-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def list_allowed_task_files(
    task: str,
    regime: str,
    repo_id: str = HF_DATASET_REPO,
    timeout: float = 30.0,
) -> List[Tuple[str, int]]:
    """Query HF tree API and return `[(repo_rel_path, size_bytes), ...]` for allowed files only."""
    spec = get_task_spec(task)
    allowed_cam_prefixes = tuple(
        f"videos/observation.images.{cam}/" for cam in spec.cameras
    )
    prefix = f"{regime}/{task}"
    url = f"{_hf_base_url()}/api/datasets/{repo_id}/tree/main/{quote(prefix)}?recursive=true"

    last_err: Exception | None = None
    items = None
    for attempt in range(5):
        try:
            resp = requests.get(
                url,
                headers=_auth_headers(),
                verify=certifi.where(),
                timeout=timeout,
            )
            resp.raise_for_status()
            items = resp.json()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0**attempt, 16.0))
    if items is None:
        raise RuntimeError(f"Failed to list HF tree for {prefix}: {last_err}")

    selected: List[Tuple[str, int]] = []
    prefix_slash = prefix + "/"
    for item in items:
        if item.get("type") != "file":
            continue
        path = str(item["path"])
        if not path.startswith(prefix_slash):
            continue
        rel = path[len(prefix_slash) :]
        size = int(item.get("size", 0))
        keep = (
            rel.startswith("meta/")
            or rel.startswith("data/")
            or rel == "replay_initial_values.jsonl"
            or rel.startswith(allowed_cam_prefixes)
        )
        if keep:
            selected.append((path, size))

    selected.sort(key=lambda x: x[0])
    return selected


def download_one_file(
    repo_rel_path: str,
    expected_size: int,
    dst_path: Path,
    repo_id: str = HF_DATASET_REPO,
    max_retries: int = 6,
    chunk_size: int = 1024 * 1024,
) -> Tuple[str, int, str]:
    """Download a single HF file with HTTP Range resume and atomic rename.

    Returns `(repo_rel_path, size_bytes, status)` where status is `'skipped'` or `'downloaded'`.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() and (expected_size <= 0 or dst_path.stat().st_size == expected_size):
        return repo_rel_path, dst_path.stat().st_size, "skipped"

    part_path = dst_path.with_name(dst_path.name + ".part")
    url = f"{_hf_base_url()}/datasets/{repo_id}/resolve/main/{quote(repo_rel_path)}"

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if expected_size > 0 and existing > expected_size:
                part_path.unlink(missing_ok=True)
                existing = 0

            headers = _auth_headers()
            mode = "wb"
            if existing > 0 and (expected_size <= 0 or existing < expected_size):
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"

            with requests.get(
                url,
                headers=headers,
                stream=True,
                verify=certifi.where(),
                timeout=(20.0, 120.0),
                allow_redirects=True,
            ) as resp:
                if resp.status_code == 416 and expected_size > 0 and existing == expected_size:
                    os.replace(part_path, dst_path)
                    return repo_rel_path, expected_size, "downloaded"
                resp.raise_for_status()

                # If server ignored Range header and sent full 200 response, rewrite from 0
                if mode == "ab" and resp.status_code != 206:
                    mode = "wb"
                    existing = 0

                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)

            final_size = part_path.stat().st_size
            if expected_size > 0 and final_size != expected_size:
                raise IOError(
                    f"Incomplete download for {repo_rel_path}: got {final_size} / {expected_size} bytes"
                )
            os.replace(part_path, dst_path)
            return repo_rel_path, final_size, "downloaded"
        except Exception as exc:
            last_err = exc
            wait_s = min(2.0**attempt, 20.0)
            print(
                f"[download_v11] retry {attempt + 1}/{max_retries} for {repo_rel_path} "
                f"after error: {exc!r} (sleep {wait_s:.0f}s)",
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed downloading {repo_rel_path} after {max_retries} attempts: {last_err}")


def download_task(
    task: str,
    regime: str = "rand_full",
    raw_dir: Path = RAW_HF_DIR,
    workers: int = 4,
    repo_id: str = HF_DATASET_REPO,
) -> Path:
    """Download all allowed files for `(task, regime)` into `raw_dir / regime / task`."""
    if regime not in ("rand_obj", "rand_full"):
        raise ValueError(f"Invalid regime {regime!r}")
    spec = get_task_spec(task)
    files = list_allowed_task_files(task=task, regime=regime, repo_id=repo_id)
    total_bytes = sum(sz for _, sz in files)
    task_root = Path(raw_dir) / regime / task
    task_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[download_v11] {regime}/{task} (cameras={spec.cameras}): "
        f"{len(files)} files, {total_bytes / (1024**2):.1f} MB -> {task_root}",
        flush=True,
    )
    t0 = time.time()
    n_skipped = 0
    n_downloaded = 0
    bytes_downloaded = 0

    def _job(item: Tuple[str, int]) -> Tuple[str, int, str]:
        repo_path, expected_size = item
        rel = repo_path[len(f"{regime}/{task}/") :]
        dst = task_root / Path(rel)
        return download_one_file(repo_path, expected_size, dst, repo_id=repo_id)

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_job, item) for item in files]
        for fut in as_completed(futs):
            rel_path, sz, status = fut.result()
            if status == "skipped":
                n_skipped += 1
            else:
                n_downloaded += 1
                bytes_downloaded += sz
            print(
                f"  [{status:10s}] {rel_path} ({sz / (1024**2):.2f} MB) "
                f"[{n_skipped + n_downloaded}/{len(files)}]",
                flush=True,
            )

    dt = max(time.time() - t0, 1e-6)
    mb_s = (bytes_downloaded / (1024**2)) / dt
    print(
        f"[download_v11] DONE {regime}/{task}: downloaded={n_downloaded} "
        f"({bytes_downloaded / (1024**2):.1f} MB at {mb_s:.2f} MB/s), "
        f"skipped={n_skipped}, elapsed={dt:.1f}s",
        flush=True,
    )
    return task_root


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download DexJoCo v1.1 datasets from HuggingFace.")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=list(CANARY_TASKS),
        help=f"Tasks to download (or 'all' / 'canary'). Valid: {list(ALL_TASKS)}",
    )
    p.add_argument(
        "--regime",
        type=str,
        default="rand_full",
        choices=("rand_obj", "rand_full"),
        help="Randomization regime.",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_HF_DIR,
        help="Root directory for downloaded HF files.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent file download threads.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    tasks: List[str] = []
    for t in args.tasks:
        if t == "all":
            tasks.extend(ALL_TASKS)
        elif t == "canary":
            tasks.extend(CANARY_TASKS)
        else:
            tasks.append(t)
    # Deduplicate preserving order
    seen = set()
    unique_tasks = [t for t in tasks if not (t in seen or seen.add(t))]

    for task in unique_tasks:
        download_task(
            task=task,
            regime=args.regime,
            raw_dir=args.raw_dir,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
