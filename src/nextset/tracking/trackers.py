"""Tracker adapters around boxmot (the only module that imports boxmot).

boxmot 26.0.0 API: ``boxmot.trackers.create_tracker(name, reid=...)``;
``update(dets (N,6) [x1,y1,x2,y2,conf,cls], img)`` returns an (M,8) array
``[x1,y1,x2,y2,track_id,conf,cls,det_ind]``; ``det_ind`` is the row index of
the matched input detection, or -1 for a track with no detection this frame.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from nextset.config import TrackerConfig
from nextset.types import FramePoses, TrackedPose

_DET_IND_COL = 7


class Tracker(Protocol):
    def update(self, poses: FramePoses, image: np.ndarray | None) -> list[TrackedPose]: ...


class BoxmotTracker:
    def __init__(self, impl: Any, needs_image: bool = False) -> None:
        self._impl = impl
        self._needs_image = needs_image

    def update(self, poses: FramePoses, image: np.ndarray | None) -> list[TrackedPose]:
        if image is None:
            if self._needs_image:
                raise ValueError(
                    "This tracker (Deep OC-SORT) needs the real image for ReID/CMC; "
                    "image=None was given."
                )
            w, h = poses.image_size
            image = np.zeros((h, w, 3), dtype=np.uint8)
        dets = poses.detections
        if dets:
            arr = np.array(
                [[*d.bbox, d.score, 0.0] for d in dets], dtype=np.float32
            ).reshape(-1, 6)
        else:
            arr = np.zeros((0, 6), dtype=np.float32)
        out = np.asarray(self._impl.update(arr, image))
        tracks: list[TrackedPose] = []
        if out.size == 0:
            return []
        for row in out.reshape(-1, out.shape[-1]):
            idx = int(row[_DET_IND_COL])
            if not 0 <= idx < len(dets):
                continue  # predicted/lost track: no detection this frame
            tracks.append(
                TrackedPose(
                    track_id=int(row[4]),
                    bbox=np.asarray(row[:4], dtype=np.float32),
                    score=float(row[5]),
                    keypoints=dets[idx].keypoints,
                )
            )
        return tracks


def make_tracker(cfg: TrackerConfig) -> Tracker:
    from boxmot.trackers import create_tracker

    if cfg.name == "deepocsort":
        from boxmot.reid.specs import ReIDConfig

        reid = ReIDConfig(
            cfg.reid_weights, device=cfg.device, precision="fp16" if cfg.half else "fp32"
        )
        return BoxmotTracker(
            create_tracker("deepocsort", reid=reid, det_thresh=cfg.det_thresh), needs_image=True
        )
    if cfg.name == "bytetrack":  # ByteTrack names its detection threshold track_thresh
        return BoxmotTracker(create_tracker("bytetrack", track_thresh=cfg.det_thresh))
    return BoxmotTracker(create_tracker(cfg.name, det_thresh=cfg.det_thresh))
