"""Frame sources: yield (frame_idx, timestamp_s, bgr_image)."""
from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


log = logging.getLogger(__name__)

_BACKENDS = {"auto": None, "dshow": "CAP_DSHOW", "msmf": "CAP_MSMF"}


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
    timestamps_are_perf_counter = False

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
    timestamps_are_perf_counter = True  # lets the pipeline measure capture-to-send latency

    def __init__(
        self, index: int, width: int, height: int, mono_to_bgr: bool = False, backend: str = "auto"
    ):
        if backend not in _BACKENDS:
            raise ValueError(f"unknown camera backend {backend!r}; use one of {sorted(_BACKENDS)}")
        self.backend = backend
        self.index = index
        self.width = width
        self.height = height
        self.mono_to_bgr = mono_to_bgr

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        api = _BACKENDS[self.backend]
        cap = (
            cv2.VideoCapture(self.index)
            if api is None
            else cv2.VideoCapture(self.index, getattr(cv2, api))
        )
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"could not open camera index {self.index} (backend {self.backend})")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if (aw, ah) != (self.width, self.height):
                log.warning(
                    "camera %d did not honour %dx%d; actual size %dx%d",
                    self.index, self.width, self.height, aw, ah,
                )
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
