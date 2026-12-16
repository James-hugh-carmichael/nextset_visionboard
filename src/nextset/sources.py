"""Frame sources: yield (frame_idx, timestamp_s, bgr_image)."""
from __future__ import annotations

import logging
import threading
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
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            idx = 0
            prev_ts: float | None = None
            fallback = False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not fallback and prev_ts is not None and ts <= prev_ts:
                    fallback = True
                    log.warning(
                        "%s: video timestamps are not increasing (e.g. all zero); "
                        "using frame_idx / fps (%s) instead", self.path, fps or 30.0,
                    )
                prev_ts = ts
                if fallback:
                    ts = idx / (fps if fps > 1 else 30.0)
                yield idx, ts, to_bgr(frame)
                idx += 1
        finally:
            cap.release()


class _LatestFrameGrabber:
    """Daemon thread that drains a capture continuously and keeps only the newest frame.

    Driver-side buffering otherwise makes a slow consumer read stale frames, hiding latency.
    Each frame is timestamped (``clock``) right after ``grab``. A frame overwritten before
    the consumer took it counts in ``dropped``.
    """

    def __init__(self, cap, clock=time.perf_counter) -> None:
        self._cap = cap
        self._clock = clock
        self._cond = threading.Condition()
        self._frame: tuple[float, np.ndarray] | None = None
        self._ended = False
        self._stop = threading.Event()
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="camera-grabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok = self._cap.grab()
                ts = self._clock()
                if not ok:
                    break
                ok, frame = self._cap.retrieve()
                if not ok:
                    break
                with self._cond:
                    if self._frame is not None:
                        self.dropped += 1
                    self._frame = (ts, frame)
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()

    def get(self) -> tuple[float, np.ndarray] | None:
        """Block for the next unconsumed frame; None once capture has ended and drained."""
        with self._cond:
            while self._frame is None and not self._ended:
                self._cond.wait(timeout=0.5)
            if self._frame is None:
                return None
            out, self._frame = self._frame, None
            return out

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop the thread; True if it exited (so the capture is safe to release)."""
        self._stop.set()
        self._thread.join(timeout)
        return not self._thread.is_alive()


class CameraSource:
    timestamps_are_perf_counter = True  # lets the pipeline measure capture-to-send latency

    def __init__(
        self,
        index: int,
        width: int,
        height: int,
        mono_to_bgr: bool = False,
        backend: str = "auto",
        latest_only: bool = True,
    ):
        if backend not in _BACKENDS:
            raise ValueError(f"unknown camera backend {backend!r}; use one of {sorted(_BACKENDS)}")
        self.backend = backend
        self.index = index
        self.width = width
        self.height = height
        self.mono_to_bgr = mono_to_bgr
        self.latest_only = latest_only
        self.dropped_frames = 0  # frames overwritten before consumption (latest_only only)

    def _open(self):
        api = _BACKENDS[self.backend]
        cap = (
            cv2.VideoCapture(self.index)
            if api is None
            else cv2.VideoCapture(self.index, getattr(cv2, api))
        )
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"could not open camera index {self.index} (backend {self.backend})")
        return cap

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        cap = self._open()
        grabber: _LatestFrameGrabber | None = None
        stopped = True
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            if self.latest_only:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort; not all backends honour it
            aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if (aw, ah) != (self.width, self.height):
                log.warning(
                    "camera %d did not honour %dx%d; actual size %dx%d",
                    self.index, self.width, self.height, aw, ah,
                )
            self.dropped_frames = 0
            idx = 0
            if self.latest_only:
                grabber = _LatestFrameGrabber(cap)
                stopped = False
                grabber.start()
                while True:
                    got = grabber.get()
                    self.dropped_frames = grabber.dropped
                    if got is None:
                        break
                    ts, frame = got
                    if self.mono_to_bgr:
                        frame = to_bgr(frame)
                    yield idx, ts, frame
                    idx += 1
            else:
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
            if grabber is not None:
                stopped = grabber.stop()
                self.dropped_frames = grabber.dropped
            if stopped:
                cap.release()
            else:
                log.warning("camera grabber did not stop in time; capture not released")
