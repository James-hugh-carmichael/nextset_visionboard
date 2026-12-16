from pathlib import Path

import cv2
import numpy as np
import pytest

import threading

from nextset import sources
from nextset.sources import CameraSource, VideoFileSource, _LatestFrameGrabber, to_bgr


def _write_video(path: Path, n: int = 10, fps: int = 30, w: int = 64, h: int = 48) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((h, w, 3), i * 20, dtype=np.uint8))
    writer.release()


def test_video_file_source_yields_increasing_timestamps(tmp_path):
    path = tmp_path / "clip.avi"
    _write_video(path)
    frames = list(VideoFileSource(path))
    assert [f[0] for f in frames] == list(range(10))
    ts = [f[1] for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert ts[1] - ts[0] == pytest.approx(1 / 30, abs=1e-3)
    assert frames[0][2].shape == (48, 64, 3)


def test_video_file_source_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "nope.avi")


def test_mono_frames_converted():
    out = to_bgr(np.zeros((48, 64), dtype=np.uint8))
    assert out.shape == (48, 64, 3)


def test_to_bgr_passthrough_and_single_channel():
    img = np.zeros((4, 5, 3), dtype=np.uint8)
    assert to_bgr(img) is img
    assert to_bgr(np.zeros((4, 5, 1), dtype=np.uint8)).shape == (4, 5, 3)


class FakeCap:
    """Scripted capture: yields n frames (value = index) then fails; records calls."""

    def __init__(self, n, gate=None):
        self.n, self.i, self.released, self.gate = n, 0, False, gate
        self.sets = []

    def isOpened(self):
        return True

    def set(self, prop, val):
        self.sets.append((prop, val))
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48}.get(prop, 0)

    def grab(self):
        if self.gate is not None:
            self.gate.wait(2)
        if self.i >= self.n:
            return False
        self.i += 1
        return True

    def retrieve(self):
        return True, np.full((2, 2, 3), self.i % 250, dtype=np.uint8)

    def release(self):
        self.released = True


def test_latest_grabber_keeps_only_newest_and_counts_dropped():
    cap = FakeCap(5)
    g = _LatestFrameGrabber(cap)
    g.start()
    g._thread.join(2)  # capture finished before the consumer looked
    ts, frame = g.get()
    assert frame[0, 0, 0] == 5  # newest of 5
    assert g.dropped == 4
    assert g.get() is None  # ended and drained


def test_camera_source_latest_only_releases_and_stops_thread(monkeypatch):
    cap = FakeCap(4)
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a, **k: cap)
    src = CameraSource(0, 64, 48)
    frames = list(src)
    assert frames and frames[-1][2][0, 0, 0] == 4
    assert src.dropped_frames == 4 - len(frames)
    assert cap.released
    assert (cv2.CAP_PROP_BUFFERSIZE, 1) in cap.sets
    assert not any(t.name == "camera-grabber" and t.is_alive() for t in threading.enumerate())


def test_camera_source_early_close_stops_thread(monkeypatch):
    cap = FakeCap(10**9)
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a, **k: cap)
    it = iter(CameraSource(0, 64, 48))
    next(it)
    it.close()
    assert cap.released
    assert not any(t.name == "camera-grabber" and t.is_alive() for t in threading.enumerate())


def test_camera_source_legacy_mode_has_no_thread(monkeypatch):
    cap = FakeCap(3)
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a, **k: cap)
    frames = list(CameraSource(0, 64, 48, latest_only=False))
    assert [f[0] for f in frames] == [0, 1, 2]
    assert (cv2.CAP_PROP_BUFFERSIZE, 1) not in cap.sets and cap.released


@pytest.mark.hardware
def test_camera_smoke():
    src = CameraSource(0, 640, 480)
    idx, ts, img = next(iter(src))
    assert idx == 0 and img.ndim == 3


class ZeroTsCap:
    def __init__(self, n=4, fps=25.0):
        self.n, self.i, self.fps = n, 0, fps

    def isOpened(self):
        return True

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.zeros((2, 2, 3), dtype=np.uint8)

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def release(self):
        pass


def test_video_file_source_falls_back_when_timestamps_do_not_increase(tmp_path, monkeypatch, caplog):
    p = tmp_path / "v.mp4"
    p.write_bytes(b"x")
    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda *a, **k: ZeroTsCap())
    with caplog.at_level("WARNING"):
        ts = [f[1] for f in VideoFileSource(p)]
    assert ts == pytest.approx([0.0, 1 / 25, 2 / 25, 3 / 25])
    assert caplog.text.count("not increasing") == 1
