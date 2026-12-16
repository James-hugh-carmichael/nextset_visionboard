"""Experiment runners. Tracking part: ByteTrack vs OC-SORT vs Deep OC-SORT on cached poses."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from nextset.config import AppConfig
from nextset.fusion.uwb import make_hint_fn
from nextset.eval.gesture_metrics import compute_gesture_metrics, match_latencies
from nextset.eval.ground_truth import load_gesture_gt, load_target_gt
from nextset.eval.tracking_metrics import compute_tracking_metrics
from nextset.pose import load_pose_cache
from nextset.recognition.base import make_recogniser
from nextset.sources import VideoFileSource
from nextset.tracking.target import TargetSelector
from nextset.tracking.trackers import make_tracker
from nextset.types import TrackedPose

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


def _track_clip(name, cfg, poses, init_bbox, video: Path | None, hint_fn: Callable | None = None):
    """Run tracker + target selector over a pose cache.

    Returns per-frame dicts ``(selected, all_tracks, timestamps)`` keyed by frame_idx,
    plus the list of per-frame tracker update times in ms.
    """
    tracker = make_tracker(cfg.tracker.model_copy(update={"name": name}))
    selector = TargetSelector.from_config(cfg.target)
    if init_bbox is not None:
        selector.initialise(init_bbox)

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
        selected[fp.frame_idx] = selector.select(
            tracks, fp.timestamp, None if hint_fn is None else hint_fn(fp.timestamp)
        )
        timestamps[fp.frame_idx] = fp.timestamp
    return selected, all_tracks, timestamps, update_ms


def _row_hint_fn(row: pd.Series, cfg: AppConfig, base_dir: Path) -> Callable | None:
    """UWB hint for one manifest row (columns ``uwb_csv``/``uwb_calibration``), else None."""
    vals = []
    for col in ("uwb_csv", "uwb_calibration"):
        v = row.get(col)
        vals.append("" if v is None or pd.isna(v) else str(v).strip())
    if not any(vals):
        return None
    if not all(vals):
        raise ValueError(f"clip {row['clip']}: uwb_csv and uwb_calibration must both be set")
    return make_hint_fn(
        _resolve(base_dir, vals[0]), _resolve(base_dir, vals[1]), cfg.uwb.offset_s, cfg.uwb.max_age_s
    )


def _run_one(name, cfg, poses, gt, video: Path | None, hint_fn: Callable | None = None):
    first = next((f for f in sorted(gt) if gt[f] is not None), None)
    init = gt[first] if first is not None else None
    selected, all_tracks, timestamps, update_ms = _track_clip(name, cfg, poses, init, video, hint_fn)
    return compute_tracking_metrics(gt, selected, all_tracks, timestamps, update_ms)


def targets_for_clip(
    row: pd.Series, cfg: AppConfig, base_dir: Path, cache_dir: Path
) -> tuple[list[TrackedPose | None], np.ndarray]:
    """Per-frame selected target (or None) and timestamps for one manifest row.

    Uses ``cfg.tracker`` over the cached poses. The selector is initialised from the first
    visible ``gt_track`` bbox, else the largest-area detection in the first frame with any.
    """
    poses = load_pose_cache(Path(cache_dir) / f"{row['clip']}.poses.npz", cfg.pose)
    init = None
    gt_track = row.get("gt_track")
    if gt_track is not None and not pd.isna(gt_track) and str(gt_track).strip():
        tid = row.get("gt_target_id", 1)
        tid = 1 if pd.isna(tid) or str(tid).strip() == "" else int(tid)
        gt = load_target_gt(_resolve(base_dir, str(gt_track)), tid)
        first = next((f for f in sorted(gt) if gt[f] is not None), None)
        init = gt[first] if first is not None else None
    if init is None:
        for fp in poses:
            if fp.detections:
                best = max(
                    fp.detections,
                    key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]),
                )
                init = best.bbox
                break
    name = cfg.tracker.name
    video = _resolve(base_dir, str(row["video"])) if name == "deepocsort" else None
    selected, _, timestamps, _ = _track_clip(name, cfg, poses, init, video)
    frames = [fp.frame_idx for fp in poses]
    return [selected[f] for f in frames], np.array([timestamps[f] for f in frames], dtype=float)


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
        poses = load_pose_cache(Path(cache_dir) / f"{row['clip']}.poses.npz", cfg.pose)
        hint_fn = _row_hint_fn(row, cfg, base_dir)
        for name in trackers:
            video = _resolve(base_dir, str(row["video"])) if name == "deepocsort" else None
            res = _run_one(name, cfg, poses, gt, video, hint_fn)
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
    out = df.groupby(["tracker", "sensor", "condition"]).mean(numeric_only=True).reset_index()
    # Means/p95s here are averages of per-clip values, not pooled over frames: say so.
    return out.rename(
        columns={c: f"{c}_clip_mean" for c in ("ms_per_frame_mean", "ms_per_frame_p95") if c in out}
    )


def summarise_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Stage 3 hardware comparison: mean metrics per sensor (rgb / thermal / thermal+uwb)
    x lighting condition (x tracker, so differing trackers are not mixed)."""
    if df.empty:
        return df
    out = summarise(df)
    lead = ["sensor", "condition", "tracker"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    return out.sort_values(lead).reset_index(drop=True)


def validate_session_split(manifest: pd.DataFrame) -> None:
    """Raise if any recording session appears under more than one split (leakage).

    Session and split are whitespace-stripped and NaN-filled first, so ``"gig1 "`` and
    ``"gig1"`` are the same session. A blank session in train/val/test cannot be checked
    and is an error.
    """
    sess = manifest["session"].fillna("").astype(str).str.strip()
    split = manifest["split"].fillna("").astype(str).str.strip()
    blank = (sess == "") & split.isin(["train", "val", "test"])
    if blank.any():
        rows = ", ".join(str(i) for i in manifest.index[blank])
        raise ValueError(f"blank session for rows (index): {rows}; cannot verify the split")
    n = split[sess != ""].groupby(sess[sess != ""]).nunique()
    bad = sorted(str(s) for s in n[n > 1].index)
    if bad:
        raise ValueError(f"sessions span more than one split (leakage): {', '.join(bad)}")


def _pooled_summary(
    df: pd.DataFrame, durations: dict, latencies: dict, frame_ms: dict
) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby("recogniser", sort=False):
        tp, fp, fn = int(g["tp"].sum()), int(g["fp"].sum()), int(g["fn"].sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        lat = np.array(latencies[name], dtype=float)
        ms = np.array(frame_ms[name], dtype=float)  # every frame of every clip
        rows.append(
            {
                "recogniser": name,
                "tracker": g["tracker"].iloc[0],
                "clips": len(g),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": p,
                "recall": r,
                "f1": 2 * p * r / (p + r) if p + r else 0.0,
                "false_activations_per_min": fp / (durations[name] / 60.0),
                "missed": fn,
                "latency_mean_s": float(lat.mean()) if lat.size else 0.0,
                "latency_p95_s": float(np.percentile(lat, 95)) if lat.size else 0.0,
                "ms_per_frame_mean": float(ms.mean()) if ms.size else 0.0,
                "ms_per_frame_p95": float(np.percentile(ms, 95)) if ms.size else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_recognition_experiment(
    manifest: pd.DataFrame,
    recognisers: list[str],
    tracker: str,
    cfg: AppConfig,
    base_dir: Path = Path("."),
    cache_dir: Path = Path("data/cache"),
    results_dir: Path = Path("data/results"),
) -> pd.DataFrame:
    """Compare recognisers on test clips. Tracking runs once per clip; all recognisers
    consume the identical target sequence."""
    validate_session_split(manifest)
    base_cfg = cfg.model_copy(update={"tracker": cfg.tracker.model_copy(update={"name": tracker})})
    tol = cfg.eval.match_tolerance_s
    rows = []
    durations = {n: 0.0 for n in recognisers}
    latencies: dict[str, list[float]] = {n: [] for n in recognisers}
    frame_ms: dict[str, list[float]] = {n: [] for n in recognisers}
    for _, row in manifest.iterrows():
        gt_path = str(row.get("gt_gestures", "")).strip()
        if str(row["split"]).strip() != "test" or not gt_path or gt_path == "nan":
            continue
        gt = load_gesture_gt(_resolve(base_dir, gt_path))
        targets, ts = targets_for_clip(row, base_cfg, base_dir, cache_dir)
        if len(ts) == 0:
            log.warning("skipping %s: no frames", row["clip"])
            continue
        interval = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
        duration = float(ts[-1] - ts[0]) + interval
        if duration <= 0:
            log.warning("skipping %s: zero duration", row["clip"])
            continue
        for name in recognisers:
            rec = make_recogniser(
                base_cfg.model_copy(
                    update={"recogniser": base_cfg.recogniser.model_copy(update={"name": name})}
                )
            )
            pred, ms = [], []
            for target, t in zip(targets, ts):
                t0 = time.perf_counter()
                events = rec.update(target, float(t))
                ms.append((time.perf_counter() - t0) * 1000.0)
                pred.extend(events)
            res = compute_gesture_metrics(gt, pred, duration, tol)
            durations[name] += duration
            latencies[name].extend(match_latencies(gt, pred, tol))
            frame_ms[name].extend(ms)
            rows.append(
                {
                    "clip": row["clip"],
                    "recogniser": name,
                    "tracker": tracker,
                    "sensor": row["sensor"],
                    "condition": row["condition"],
                    **asdict(res),
                    "ms_per_frame_mean": float(np.mean(ms)),
                    "ms_per_frame_p95": float(np.percentile(ms, 95)),
                }
            )
    df = pd.DataFrame(rows)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = _unique(results_dir / f"recognition_{stamp}.csv")
    stem = out.stem
    df.to_csv(out, index=False)
    summary = _pooled_summary(df, durations, latencies, frame_ms) if not df.empty else df
    summary.to_csv(results_dir / f"{stem}_summary.csv", index=False)
    (results_dir / f"{stem}_config.yaml").write_text(
        yaml.safe_dump(base_cfg.model_dump(), sort_keys=False), encoding="utf-8"
    )
    return df
