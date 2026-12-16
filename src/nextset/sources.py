"""Frame sources: yield (frame_idx, timestamp_s, bgr_image)."""
from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]: ...


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Return a 3-channel image; 2D or (h, w, 1) frames are expanded."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img


class VideoFileSource:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"could not open video: {self.path}")
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                yield idx, ts, to_bgr(frame)
                idx += 1
        finally:
            cap.release()


class CameraSource:
    def __init__(self, index: int, width: int, height: int, mono_to_bgr: bool = False):
        self.index = index
        self.width = width
        self.height = height
        self.mono_to_bgr = mono_to_bgr

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"could not open camera index {self.index}")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            idx = 0
            while True:
                ok = cap.grab()
                ts = time.perf_counter()
                if not ok:
                    break
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if self.mono_to_bgr:
                    frame = to_bgr(frame)
                yield idx, ts, frame
                idx += 1
        finally:
            cap.release()
