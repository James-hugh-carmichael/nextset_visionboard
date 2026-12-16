"""Run the full pipeline on your own recordings: annotated video + per-clip summary.

No ground truth is needed. ``expected_gestures`` in the index CSV is optional: a count, or
``label@seconds;label@seconds`` which is scored with ``compute_gesture_metrics``.
The per-frame loop is ``Pipeline.step``; this module only drives it and collects results.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from nextset.config import AppConfig
from nextset.provenance import dump_config_yaml
from nextset.eval.experiments import _unique
from nextset.eval.gesture_metrics import compute_gesture_metrics
from nextset.pipeline import LATENCY_BUDGET_MS, build_pipeline, draw_overlay
from nextset.sources import VideoFileSource
from nextset.types import GestureEvent

INDEX_COLUMNS = ("clip", "video", "notes", "expected_gestures")
INDEX_FORMAT_HELP = (
    "index CSV columns: clip,video,notes,expected_gestures. expected_gestures is optional: "
    "blank, a count (e.g. 4), or label@seconds;label@seconds (e.g. stomp_right@12.4;stomp_left@30.1). "
    "video paths are relative to the CSV's folder."
)


@dataclass
class FootageSummary:
    clip: str
    frames: int
    duration_s: float
    fps: float
    person_frames_pct: float
    target_frames_pct: float
    target_id_changes: int
    longest_target_loss_s: float
    events: list[GestureEvent] = field(default_factory=list)
    midi_messages: int = 0
    ms_per_frame_mean: float = float("nan")
    ms_per_frame_p95: float = float("nan")
    pct_frames_under_100ms: float = float("nan")


class CollectingMidi:
    """MIDI sink that only records messages; no device needed."""

    def __init__(self) -> None:
        self.messages: list = []

    def send(self, msgs) -> None:
        self.messages.extend(msgs)


def parse_expected(s: str | None) -> int | list[GestureEvent] | None:
    """blank -> None; "4" -> 4; "label@secs;label@secs" -> events. Raises ValueError if invalid."""
    s = (s or "").strip()
    if not s:
        return None
    if s.lstrip("-").isdigit():
        n = int(s)
        if n < 0:
            raise ValueError(f"expected_gestures count must be >= 0: {s!r}")
        return n
    events: list[GestureEvent] = []
    for part in s.split(";"):
        label, sep, ts = part.strip().partition("@")
        label = label.strip()
        try:
            t = float(ts)
        except ValueError:
            t = float("nan")
        if not sep or not label or not np.isfinite(t) or t < 0:
            raise ValueError(f"bad expected_gestures item {part!r}; use label@seconds")
        events.append(GestureEvent(label, t, 1.0))
    return events


def resolve_video(video: str, base_dir: Path) -> Path:
    p = Path(video)
    if p.is_absolute():
        return p
    return base_dir / p if (base_dir / p).exists() or not p.exists() else p


@lru_cache(maxsize=2)
def _shared_pose(weights, device, conf, imgsz):
    from nextset.pose import PoseEstimator

    return PoseEstimator(weights, device, conf, imgsz)


def _default_build(cfg: AppConfig, source, midi=None, **kw):
    pc = cfg.pose
    kw.setdefault("pose", _shared_pose(pc.weights, pc.device, pc.conf, pc.imgsz))
    return build_pipeline(cfg, source, midi, **kw)


def _target_metrics(results, duration_s: float) -> tuple[int, float]:
    """(target_id_changes, longest_target_loss_s), measured on timestamps.

    A loss runs from the last frame that had a target (or the first frame) to the next
    frame that has one (or the end of the clip).
    """
    end = results[0].timestamp + duration_s
    changes, longest = 0, 0.0
    last_id = None
    prev_ts = results[0].timestamp  # last time the target was seen
    loss_start: float | None = None
    for r in results:
        if r.target is None:
            if loss_start is None:
                loss_start = prev_ts
            continue
        if loss_start is not None:
            longest = max(longest, r.timestamp - loss_start)
            loss_start = None
        if last_id is not None and r.target.track_id != last_id:
            changes += 1
        last_id = r.target.track_id
        prev_ts = r.timestamp
    if loss_start is not None:
        longest = max(longest, end - loss_start)
    return changes, longest


def review_clip(
    video: Path,
    cfg: AppConfig,
    out_dir: Path,
    tracker: str | None = None,
    recogniser: str | None = None,
    render: bool = True,
    *,
    clip: str | None = None,
    build: Callable = _default_build,
) -> FootageSummary:
    video = Path(video)
    clip = clip or video.stem
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = VideoFileSource(video)  # FileNotFoundError for a missing path
    sink = CollectingMidi()
    pipe = build(cfg, source, sink, tracker=tracker, recogniser=recogniser)

    src_fps = 0.0
    cap = cv2.VideoCapture(str(video))
    if cap.isOpened():
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    fps_out = src_fps if src_fps > 1 else 30.0

    results, events = [], []
    writer = None
    last_gesture = None
    out_video = out_dir / f"{clip}_annotated.mp4"
    try:
        for idx, ts, image in source:
            r = pipe.step(idx, ts, image)
            sink.send(r.messages)
            results.append(r)
            events.extend(r.events)
            if r.events:
                last_gesture = (r.events[-1].label, ts)
            if render:
                if writer is None:
                    h, w = image.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h)
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open video writer for {out_video}")
                writer.write(draw_overlay(image, r, last_gesture, pipe.min_kp_conf))
        sink.send(pipe.engine.flush())
    finally:
        if writer is not None:
            writer.release()
    if not results:
        raise RuntimeError(f"no frames could be read from {video}")

    ts = np.array([r.timestamp for r in results])
    interval = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    duration = float(ts[-1] - ts[0]) + interval
    n = len(results)
    changes, longest = _target_metrics(results, duration)
    totals = np.array([r.timings_ms.get("total", 0.0) for r in results])
    summary = FootageSummary(
        clip=clip,
        frames=n,
        duration_s=duration,
        fps=n / duration if duration > 0 else float("nan"),
        person_frames_pct=100.0 * sum(bool(r.poses.detections) for r in results) / n,
        target_frames_pct=100.0 * sum(r.target is not None for r in results) / n,
        target_id_changes=changes,
        longest_target_loss_s=longest,
        events=events,
        midi_messages=len(sink.messages),
        ms_per_frame_mean=float(totals.mean()),
        ms_per_frame_p95=float(np.percentile(totals, 95)),
        pct_frames_under_100ms=float((totals < LATENCY_BUDGET_MS).mean() * 100.0),
    )
    with (out_dir / f"{clip}_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "timestamp", "confidence"])
        for e in events:
            w.writerow([e.label, f"{e.timestamp:.4f}", f"{e.confidence:.4f}"])
    (out_dir / f"{clip}_summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )
    return summary


def _row_dict(s: FootageSummary) -> dict:
    d = asdict(s)
    d["n_events"] = len(d.pop("events"))
    return d


def review_rows(
    rows: list[dict],
    cfg: AppConfig,
    out_root: Path,
    trackers: list[str],
    recognisers: list[str],
    base_dir: Path = Path("."),
    render: bool = True,
    build: Callable = _default_build,
) -> pd.DataFrame:
    """Run every clip x tracker x recogniser; a bad clip becomes an ``error`` row, never a raise."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = _unique(Path(out_root) / f"footage_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        dump_config_yaml(cfg), encoding="utf-8"
    )
    tol = cfg.eval.match_tolerance_s
    out_rows: list[dict] = []
    for row in rows:
        name = str(row.get("clip", "")).strip()
        for trk in trackers:
            for rec in recognisers:
                label = f"{name}__{trk}__{rec}" if len(trackers) * len(recognisers) > 1 else name
                base = {"clip": name, "tracker": trk, "recogniser": rec,
                        "notes": row.get("notes", ""), "error": ""}
                try:
                    expected = parse_expected(row.get("expected_gestures", ""))
                    s = review_clip(
                        resolve_video(str(row.get("video", "")), base_dir), cfg, run_dir,
                        tracker=trk, recogniser=rec, render=render, clip=label, build=build,
                    )
                    d = {**base, **_row_dict(s), "clip": name}
                    if isinstance(expected, int):
                        d["expected_count"] = expected
                        d["count_error"] = len(s.events) - expected
                    elif expected is not None:
                        m = compute_gesture_metrics(expected, s.events, s.duration_s, tol)
                        d.update(tp=m.tp, fp=m.fp, fn=m.fn, precision=m.precision,
                                 recall=m.recall, f1=m.f1)
                except Exception as e:  # noqa: BLE001 - one bad clip must not stop the batch
                    d = {**base, "error": f"{type(e).__name__}: {e}"}
                out_rows.append(d)
    df = pd.DataFrame(out_rows)
    if "error" not in df.columns:
        df["error"] = ""
    df.to_csv(run_dir / "summary.csv", index=False)
    return df


def review_footage(
    index_csv: Path,
    cfg: AppConfig,
    out_root: Path,
    trackers: list[str],
    recognisers: list[str],
    render: bool = True,
    build: Callable = _default_build,
) -> pd.DataFrame:
    index_csv = Path(index_csv)
    rows = pd.read_csv(index_csv, dtype=str, keep_default_na=False).to_dict("records")
    return review_rows(rows, cfg, out_root, trackers, recognisers, index_csv.parent, render, build)
