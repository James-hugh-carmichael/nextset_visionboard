"""Experiment runners. Tracking part: ByteTrack vs OC-SORT vs Deep OC-SORT on cached poses."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nextset.config import AppConfig
from nextset.eval.ground_truth import load_target_gt
from nextset.eval.tracking_metrics import compute_tracking_metrics
from nextset.pose import load_pose_cache
from nextset.sources import VideoFileSource
from nextset.tracking.target import TargetSelector
from nextset.tracking.trackers import make_tracker

log = logging.getLogger(__name__)


def _resolve(base_dir: Path, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else Path(base_dir) / path


def _unique(path: Path) -> Path:
    """Never overwrite earlier results."""
    if not path.exists():
        return path
    i = 1
    while True:
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
        i += 1


def _run_one(name, cfg, poses, gt, video: Path | None):
    tracker = make_tracker(cfg.tracker.model_copy(update={"name": name}))
    selector = TargetSelector.from_config(cfg.target)
    first = next((f for f in sorted(gt) if gt[f] is not None), None)
    if first is not None:
        selector.initialise(gt[first])

    frames = iter(VideoFileSource(video)) if video is not None else None
    selected, all_tracks, timestamps, update_ms = {}, {}, {}, []
    for fp in poses:
        image = None
        if frames is not None:
            try:
                idx, _, image = next(frames)
            except StopIteration:
                raise ValueError(
                    f"video {video} has fewer frames than the pose cache ({len(poses)})"
                ) from None
            if idx != fp.frame_idx:
                raise ValueError(f"video frame {idx} != cache frame {fp.frame_idx} in {video}")
        t0 = time.perf_counter()
        tracks = tracker.update(fp, image)
        update_ms.append((time.perf_counter() - t0) * 1000.0)
        all_tracks[fp.frame_idx] = tracks
        selected[fp.frame_idx] = selector.select(tracks, fp.timestamp)
        timestamps[fp.frame_idx] = fp.timestamp
    return compute_tracking_metrics(gt, selected, all_tracks, timestamps, update_ms)


def run_tracking_experiment(
    manifest: pd.DataFrame,
    trackers: list[str],
    cfg: AppConfig,
    base_dir: Path = Path("."),
    cache_dir: Path = Path("data/cache"),
    results_dir: Path = Path("data/results"),
) -> pd.DataFrame:
    rows = []
    for _, row in manifest.iterrows():
        gt_track = row.get("gt_track")
        if pd.isna(gt_track) or not str(gt_track).strip():
            log.warning("skipping %s: no gt_track", row["clip"])
            continue
        tid = row.get("gt_target_id", 1)
        tid = 1 if pd.isna(tid) or str(tid).strip() == "" else int(tid)
        gt = load_target_gt(_resolve(base_dir, str(gt_track)), tid)
        poses = load_pose_cache(Path(cache_dir) / f"{row['clip']}.poses.npz")
        for name in trackers:
            video = _resolve(base_dir, str(row["video"])) if name == "deepocsort" else None
            res = _run_one(name, cfg, poses, gt, video)
            rows.append(
                {
                    "clip": row["clip"],
                    "tracker": name,
                    "sensor": row["sensor"],
                    "condition": row["condition"],
                    **asdict(res),
                }
            )
    df = pd.DataFrame(rows)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = _unique(results_dir / f"tracking_{stamp}.csv")
    stem = base.stem
    df.to_csv(base, index=False)
    summarise(df).to_csv(results_dir / f"{stem}_summary.csv", index=False)
    (results_dir / f"{stem}_config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(), sort_keys=False), encoding="utf-8"
    )
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.groupby(["tracker", "sensor", "condition"]).mean(numeric_only=True).reset_index()
