from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from nextset.config import AppConfig
from nextset.eval.footage import parse_expected, review_clip, review_footage
from nextset.pipeline import build_pipeline
from nextset.types import FramePoses, GestureEvent, PoseDetection, TrackedPose

W, H, FPS, N = 320, 240, 30.0, 60


def _write_video(path, n=N):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        img = np.full((H, W, 3), 40, dtype=np.uint8)
        cv2.circle(img, (20 + i, 100), 10, (255, 255, 255), -1)
        w.write(img)
    w.release()


class StubPose:
    def __init__(self, missing=range(0)):
        self.missing = set(missing)

    def estimate(self, frame_idx, timestamp, image):
        dets = []
        if frame_idx not in self.missing:
            x = 100 + frame_idx  # moving person
            kp = np.zeros((17, 3), dtype=np.float32)
            kp[:, 0] = x + 40
            kp[:, 1] = np.linspace(40, 220, 17)
            kp[:, 2] = 0.9
            dets.append(PoseDetection(np.array([x, 40, x + 80, 220], dtype=np.float32), 0.9, kp))
        return FramePoses(frame_idx, timestamp, (image.shape[1], image.shape[0]), dets)


class StubRecogniser:
    def __init__(self, label="stomp_right", at=30):
        self.label, self.at, self.n = label, at, -1

    def update(self, target, timestamp):
        self.n += 1
        return [GestureEvent(self.label, timestamp, 0.9)] if self.n == self.at else []

    def reset(self):
        pass


class PassthroughTracker:
    """Id 0 for the first detection; no confirmation lag (real ocsort needs a few frames)."""

    def update(self, poses, image):
        return [TrackedPose(0, d.bbox, d.score, d.keypoints) for d in poses.detections[:1]]


def factory(missing=range(0), label="stomp_right", tracker=None):
    def build(cfg, source, midi=None, **kw):
        kw.pop("recogniser", None)
        if tracker is not None:
            kw["tracker"] = tracker
        return build_pipeline(
            cfg, source, midi, pose=StubPose(missing), recogniser=StubRecogniser(label), **kw
        )

    return build


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "clip.mp4"
    _write_video(p)
    return p


def test_review_clip_outputs(video, tmp_path):
    out = tmp_path / "out"
    s = review_clip(video, AppConfig(), out, build=factory())
    assert (out / "clip_events.csv").exists() and (out / "clip_summary.json").exists()
    cap = cv2.VideoCapture(str(out / "clip_annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    cap.release()
    assert len(pd.read_csv(out / "clip_events.csv")) == 1
    assert json.loads((out / "clip_summary.json").read_text())["clip"] == "clip"
    assert s.person_frames_pct == 100.0 and len(s.events) == 1
    assert s.frames == N and s.midi_messages >= 2  # note-on plus flushed/timed note-off


def test_no_render_skips_video(video, tmp_path):
    review_clip(video, AppConfig(), tmp_path / "o", render=False, build=factory())
    assert not (tmp_path / "o" / "clip_annotated.mp4").exists()
    assert (tmp_path / "o" / "clip_summary.json").exists()


def test_target_loss_measured(video, tmp_path):
    s = review_clip(video, AppConfig(), tmp_path / "o", render=False,
                    build=factory(missing=range(20, 35), tracker=PassthroughTracker()))
    assert s.longest_target_loss_s == pytest.approx(0.5, abs=0.05)
    assert s.target_frames_pct == 75.0
    assert s.person_frames_pct == 75.0


def _index(tmp_path, rows):
    p = tmp_path / "footage.csv"
    pd.DataFrame(rows, columns=["clip", "video", "notes", "expected_gestures"]).to_csv(p, index=False)
    return p


def test_expected_gestures_scored(video, tmp_path):
    idx = _index(tmp_path, [["c1", str(video), "", "stomp_right@1.0"]])
    df = review_footage(idx, AppConfig(), tmp_path / "res", ["ocsort"], ["rules"],
                        render=False, build=factory())
    row = df.iloc[0]
    assert row["tp"] == 1 and row["fp"] == 0 and row["fn"] == 0
    assert (tmp_path / "res").is_dir() and (df["error"].fillna("") == "").all()


def test_expected_count_error(video, tmp_path):
    idx = _index(tmp_path, [["c1", str(video), "", "3"]])
    df = review_footage(idx, AppConfig(), tmp_path / "res", ["ocsort"], ["rules"],
                        render=False, build=factory())
    assert df.iloc[0]["expected_count"] == 3 and df.iloc[0]["count_error"] == -2


def test_corrupt_or_missing_video_reported(video, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    idx = _index(tmp_path, [
        ["missing", str(tmp_path / "nope.mp4"), "", ""],
        ["bad", str(bad), "", ""],
        ["badfmt", str(video), "", "garbage"],
        ["ok", str(video), "", ""],
    ])
    df = review_footage(idx, AppConfig(), tmp_path / "res", ["ocsort"], ["rules"],
                        render=False, build=factory())
    by = df.set_index("clip")
    assert by.loc["missing", "error"] and by.loc["bad", "error"] and by.loc["badfmt", "error"]
    assert not by.loc["ok", "error"] and by.loc["ok", "frames"] == N


def test_run_directory_never_overwritten(video, tmp_path):
    idx = _index(tmp_path, [["c1", str(video), "", ""]])
    for _ in range(2):
        review_footage(idx, AppConfig(), tmp_path / "res", ["ocsort"], ["rules"],
                       render=False, build=factory())
    runs = sorted(p for p in (tmp_path / "res").iterdir() if p.name.startswith("footage_"))
    assert len(runs) == 2 and all((r / "summary.csv").exists() for r in runs)


def test_parse_expected():
    assert parse_expected("") is None and parse_expected("  ") is None
    assert parse_expected(None) is None
    assert parse_expected("5") == 5 and parse_expected(" 0 ") == 0
    ev = parse_expected("stomp_right@12.4; stomp_left@30.1")
    assert [(e.label, e.timestamp) for e in ev] == [("stomp_right", 12.4), ("stomp_left", 30.1)]
    for bad in ["stomp_right", "stomp@x", "@3", "-2", "a@1;;b"]:
        with pytest.raises(ValueError):
            parse_expected(bad)


def test_unopenable_video_writer_raises(video, tmp_path, monkeypatch):
    class DeadWriter:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return False

        def write(self, img):
            raise AssertionError("should not write")

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", DeadWriter)
    with pytest.raises(RuntimeError, match="video writer"):
        review_clip(video, AppConfig(), tmp_path / "out", clip="c", build=factory())


def test_annotator_label_convention_documented():
    from nextset.eval.annotate import LABEL_CONVENTION

    assert "performer's LEFT foot" in LABEL_CONVENTION and "image right" in LABEL_CONVENTION
