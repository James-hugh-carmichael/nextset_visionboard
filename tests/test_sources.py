from pathlib import Path

import cv2
import numpy as np
import pytest

from nextset.sources import CameraSource, VideoFileSource, to_bgr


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


@pytest.mark.hardware
def test_camera_smoke():
    src = CameraSource(0, 640, 480)
    idx, ts, img = next(iter(src))
    assert idx == 0 and img.ndim == 3
