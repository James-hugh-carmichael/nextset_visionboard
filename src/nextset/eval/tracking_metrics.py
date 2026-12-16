"""Tracking metrics for the tracker comparison (ByteTrack vs OC-SORT vs Deep OC-SORT).

All matching uses IoU >= ``IOU_MATCH``. Times come from ``timestamps`` (seconds).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nextset.types import TrackedPose

IOU_MATCH = 0.5


@dataclass
class TrackingResult:
    availability: float  # 0.0 when GT is never visible
    id_switches: int
    mean_recovery_s: float  # 0.0 when there are no recovery runs
    mean_centre_error_px: float
    jitter_px: float  # 0.0 when no three consecutive matched frames
    ms_per_frame_mean: float
    ms_per_frame_p95: float


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two xyxy boxes."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _centre(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def compute_tracking_metrics(
    gt: dict[int, np.ndarray | None],
    selected: dict[int, TrackedPose | None],
    all_tracks: dict[int, list[TrackedPose]],
    timestamps: dict[int, float],
    update_ms: list[float],
) -> TrackingResult:
    frames = sorted(gt)
    visible = [f for f in frames if gt[f] is not None]

    def sel_matches(f: int) -> bool:
        s, g = selected.get(f), gt.get(f)
        return s is not None and g is not None and iou(s.bbox, g) >= IOU_MATCH

    matched = [f for f in visible if sel_matches(f)]
    matched_set = set(matched)
    availability = len(matched) / len(visible) if visible else 0.0

    # ID switches: best-IoU track over GT, compared with the last matched id.
    id_switches = 0
    last_id: int | None = None
    for f in visible:
        best_id, best = None, IOU_MATCH
        for t in all_tracks.get(f, []):
            v = iou(t.bbox, gt[f])
            if v >= best:
                best_id, best = t.track_id, v
        if best_id is None:
            continue
        if last_id is not None and best_id != last_id:
            id_switches += 1
        last_id = best_id

    # Recovery: each GT-invisible run that follows a visible frame and precedes one.
    recoveries: list[float] = []
    seen_visible = False
    in_run = False
    for f in frames:
        if gt[f] is not None:
            if in_run:  # f is the reappearance frame r
                m = next((k for k in frames if k >= f and sel_matches(k)), frames[-1])
                recoveries.append(timestamps[m] - timestamps[f])
                in_run = False
            seen_visible = True
        elif seen_visible:
            in_run = True
    mean_recovery = float(np.mean(recoveries)) if recoveries else 0.0

    centres = {f: _centre(selected[f].bbox) for f in matched}
    errors = [float(np.linalg.norm(centres[f] - _centre(gt[f]))) for f in matched]
    mean_err = float(np.mean(errors)) if errors else 0.0

    second_diffs = [
        float(np.linalg.norm(centres[f + 1] - 2 * centres[f] + centres[f - 1]))
        for f in matched
        if (f - 1) in matched_set and (f + 1) in matched_set
    ]
    jitter = float(np.mean(second_diffs)) if second_diffs else 0.0

    ms = np.asarray(update_ms, dtype=float)
    return TrackingResult(
        availability=float(availability),
        id_switches=int(id_switches),
        mean_recovery_s=mean_recovery,
        mean_centre_error_px=mean_err,
        jitter_px=jitter,
        ms_per_frame_mean=float(ms.mean()) if ms.size else 0.0,
        ms_per_frame_p95=float(np.percentile(ms, 95)) if ms.size else 0.0,
    )
