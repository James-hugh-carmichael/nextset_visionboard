from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseDetection:
    bbox: np.ndarray  # (4,) xyxy px
    score: float
    keypoints: np.ndarray  # (17,3) x,y,conf


@dataclass(frozen=True)
class FramePoses:
    frame_idx: int
    timestamp: float
    image_size: tuple[int, int]  # (w,h)
    detections: list[PoseDetection]


@dataclass(frozen=True)
class TrackedPose:
    track_id: int
    bbox: np.ndarray
    score: float
    keypoints: np.ndarray


@dataclass(frozen=True)
class GestureEvent:
    label: str
    timestamp: float
    confidence: float
