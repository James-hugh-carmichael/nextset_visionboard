"""Live pipeline: source -> pose -> tracker -> target -> recogniser -> control -> MIDI.

``Pipeline.step`` processes one frame and does no I/O of its own (no display, no
logging), so other drivers (e.g. footage review) can call it from their own loop.
``Pipeline.run`` is the live driver: timing CSV, optional display, guaranteed cleanup.

Timing covers *processing* latency only. Physical motion-to-sound latency needs an
external measurement (e.g. a 240 fps phone recording of the stomp plus the audio click).
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from nextset.types import FramePoses, GestureEvent, TrackedPose

TIMING_COLUMNS = (
    "frame_idx", "t_capture", "ms_pose", "ms_track", "ms_select",
    "ms_recognise", "ms_control", "ms_total", "n_events",
)
GESTURE_DISPLAY_S = 0.5
CSV_FLUSH_EVERY = 30  # rows; a hard kill loses at most about a second
LATENCY_BUDGET_MS = 100.0
_perf = time.perf_counter


@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    poses: FramePoses
    tracks: list[TrackedPose]
    target: TrackedPose | None
    events: list[GestureEvent]
    messages: list = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _area(bbox: np.ndarray) -> float:
    return float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))


def largest_track(tracks: list[TrackedPose]) -> TrackedPose | None:
    return max(tracks, key=lambda t: _area(t.bbox), default=None)


class Pipeline:
    def __init__(
        self,
        source,
        pose,
        tracker,
        selector,
        recogniser,
        engine,
        midi: Any | None = None,
        timing_log: Path | None = None,
        show: bool = False,
        position_hint_fn: Callable[[float], np.ndarray | None] | None = None,
        min_kp_conf: float = 0.3,
    ) -> None:
        self.source = source
        self.pose = pose
        self.tracker = tracker
        self.selector = selector
        self.recogniser = recogniser
        self.engine = engine
        self.midi = midi
        self.timing_log = Path(timing_log) if timing_log else None
        self.show = show
        self.position_hint_fn = position_hint_fn
        self.min_kp_conf = min_kp_conf
        self._target_initialised = False
        self._last_result: FrameResult | None = None

    def set_target_bbox(self, bbox: np.ndarray) -> None:
        self.selector.initialise(np.asarray(bbox, dtype=float))
        self._target_initialised = True

    def _total_ms(self, t_start: float, timestamp: float) -> float:
        now = _perf()
        if getattr(self.source, "timestamps_are_perf_counter", False):
            return (now - timestamp) * 1000.0
        return (now - t_start) * 1000.0

    def step(self, frame_idx: int, timestamp: float, image: np.ndarray) -> FrameResult:
        t0 = _perf()
        poses = self.pose.estimate(frame_idx, timestamp, image)
        t1 = _perf()
        tracks = self.tracker.update(poses, image)
        t2 = _perf()
        if not self._target_initialised and tracks:
            self.set_target_bbox(largest_track(tracks).bbox)
        target = self.selector.select(
            tracks, timestamp, None if self.position_hint_fn is None else self.position_hint_fn(timestamp)
        )
        t3 = _perf()
        events = self.recogniser.update(target, timestamp)
        t4 = _perf()
        messages = self.engine.handle(events, target, poses.image_size, timestamp)
        t5 = _perf()
        result = FrameResult(
            frame_idx, timestamp, poses, tracks, target, events, messages,
            {
                "pose": (t1 - t0) * 1000.0,
                "track": (t2 - t1) * 1000.0,
                "select": (t3 - t2) * 1000.0,
                "recognise": (t4 - t3) * 1000.0,
                "control": (t5 - t4) * 1000.0,
                "total": self._total_ms(t0, timestamp),
            },
        )
        self._last_result = result
        return result

    def run(self, max_frames: int | None = None) -> dict[str, float]:
        f = writer = None
        totals: list[float] = []
        last_gesture: tuple[str, float] | None = None
        it = iter(self.source)
        try:
            if self.timing_log:
                self.timing_log.parent.mkdir(parents=True, exist_ok=True)
                f = self.timing_log.open("w", newline="", encoding="utf-8")
                writer = csv.writer(f)
                writer.writerow(TIMING_COLUMNS)
            n = 0
            for frame_idx, timestamp, image in it:
                if max_frames is not None and n >= max_frames:
                    break
                n += 1
                t0 = _perf()
                r = self.step(frame_idx, timestamp, image)
                if self.midi is not None:
                    self.midi.send(r.messages)
                r.timings_ms["total"] = self._total_ms(t0, timestamp)
                tm = r.timings_ms
                totals.append(tm["total"])
                if writer:
                    if n % CSV_FLUSH_EVERY == 0:
                        f.flush()
                    writer.writerow([
                        frame_idx, f"{timestamp:.6f}", f"{tm['pose']:.3f}", f"{tm['track']:.3f}",
                        f"{tm['select']:.3f}", f"{tm['recognise']:.3f}", f"{tm['control']:.3f}",
                        f"{tm['total']:.3f}", len(r.events),
                    ])
                if r.events:
                    last_gesture = (r.events[-1].label, timestamp)
                if self.show and self._show(image, r, last_gesture):
                    break
        finally:
            self._cleanup(it, f)
            summary = summarise_latency(totals)
            if hasattr(self.source, "dropped_frames"):
                summary["dropped_frames"] = int(self.source.dropped_frames)
            try:
                print(format_summary(summary), flush=True)
            except Exception:  # noqa: BLE001 - never mask the original exception
                pass
        return summary

    def _show(self, image: np.ndarray, r: FrameResult, last_gesture) -> bool:
        cv2.imshow("nextset", draw_overlay(image, r, last_gesture, self.min_kp_conf))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("t"):
            big = largest_track(r.tracks)
            if big is not None:
                self.set_target_bbox(big.bbox)
        return key == ord("q")

    def _cleanup(self, it, csv_file) -> None:
        errors: list[Exception] = []

        def attempt(fn) -> None:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - keep cleaning up; report below
                errors.append(e)

        if self.midi is not None:
            attempt(lambda: self.midi.send(self.engine.flush()))
            if hasattr(self.midi, "close"):
                attempt(self.midi.close)
        if hasattr(it, "close"):
            attempt(it.close)
        if self.show:
            attempt(cv2.destroyAllWindows)
        if csv_file is not None:
            attempt(csv_file.close)
        if errors:
            print(f"warning: cleanup errors: {errors}")


def summarise_latency(totals_ms: list[float]) -> dict[str, float]:
    if not totals_ms:
        return {"n_frames": 0, "mean_ms": float("nan"), "p95_ms": float("nan"),
                "pct_under_100ms": float("nan")}
    a = np.asarray(totals_ms, dtype=float)
    return {
        "n_frames": int(a.size),
        "mean_ms": float(a.mean()),
        "p95_ms": float(np.percentile(a, 95)),
        "pct_under_100ms": float((a < LATENCY_BUDGET_MS).mean() * 100.0),
    }


def format_summary(s: dict[str, float]) -> str:
    if not s["n_frames"]:
        return "latency summary: no frames processed"
    text = (
        f"latency summary over {s['n_frames']} frames: mean {s['mean_ms']:.1f} ms, "
        f"p95 {s['p95_ms']:.1f} ms, {s['pct_under_100ms']:.1f}% under {LATENCY_BUDGET_MS:.0f} ms"
    )
    if "dropped_frames" in s:
        text += f", dropped {s['dropped_frames']} camera frames"
    return text


def draw_overlay(
    image: np.ndarray,
    result: FrameResult,
    last_gesture: tuple[str, float] | None = None,
    min_kp_conf: float = 0.3,
) -> np.ndarray:
    """Return a copy of ``image`` with tracks, target, ankles, gesture label and ms/frame."""
    out = image.copy()
    target_id = result.target.track_id if result.target is not None else None
    for t in result.tracks:
        if t.track_id == target_id:
            continue
        x0, y0, x1, y1 = (int(v) for v in t.bbox)
        cv2.rectangle(out, (x0, y0), (x1, y1), (180, 180, 180), 1)
        cv2.putText(out, str(t.track_id), (x0, max(y0 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    tgt = result.target
    if tgt is not None:
        x0, y0, x1, y1 = (int(v) for v in tgt.bbox)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 3)
        cv2.putText(out, f"TARGET {tgt.track_id}", (x0, max(y0 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for k in (15, 16):  # ankles
            x, y, c = tgt.keypoints[k]
            if c > min_kp_conf:
                cv2.circle(out, (int(x), int(y)), 5, (0, 0, 255), -1)
    if last_gesture is not None and result.timestamp - last_gesture[1] <= GESTURE_DISPLAY_S:
        cv2.putText(out, last_gesture[0], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.putText(out, f"{result.timings_ms.get('total', 0.0):.0f} ms/frame", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def build_pipeline(
    cfg,
    source,
    midi: Any | None = None,
    tracker=None,
    recogniser=None,
    *,
    pose=None,
    engine=None,
    timing_log: Path | None = None,
    show: bool = False,
    position_hint_fn: Callable[[float], np.ndarray | None] | None = None,
) -> Pipeline:
    """Construct a Pipeline from config. Shared by ``nextset run`` and footage review.

    ``tracker`` / ``recogniser`` may be a name (overrides the config) or a ready object
    (used as is, e.g. a stub in tests). ``pose`` and ``engine`` may be injected too.
    """
    from nextset.control.engine import ControlEngine
    from nextset.control.mapping import load_mapping
    from nextset.pose import PoseEstimator
    from nextset.recognition.base import make_recogniser
    from nextset.tracking.target import TargetSelector
    from nextset.tracking.trackers import make_tracker

    if isinstance(tracker, str):
        cfg = cfg.model_copy(update={"tracker": cfg.tracker.model_copy(update={"name": tracker})})
    if isinstance(recogniser, str):
        cfg = cfg.model_copy(
            update={"recogniser": cfg.recogniser.model_copy(update={"name": recogniser})}
        )
    if engine is None:
        engine = ControlEngine(load_mapping(cfg.mapping_path), cfg.features.min_kp_conf)
    if pose is None:
        pc = cfg.pose
        pose = PoseEstimator(pc.weights, pc.device, pc.conf, pc.imgsz)
    if tracker is None or isinstance(tracker, str):
        tracker = make_tracker(cfg.tracker)
    if recogniser is None or isinstance(recogniser, str):
        recogniser = make_recogniser(cfg)
    return Pipeline(
        source=source,
        pose=pose,
        tracker=tracker,
        selector=TargetSelector.from_config(cfg.target),
        recogniser=recogniser,
        engine=engine,
        midi=midi,
        timing_log=timing_log,
        show=show,
        position_hint_fn=position_hint_fn,
        min_kp_conf=cfg.features.min_kp_conf,
    )
