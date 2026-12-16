from __future__ import annotations

import csv

import numpy as np
import pytest

from nextset.config import AppConfig, TrackerConfig
from nextset.control.engine import ControlEngine
from nextset.control.mapping import MappingConfig
from nextset.pipeline import TIMING_COLUMNS, FrameResult, Pipeline, draw_overlay
from nextset.tracking.target import TargetSelector
from nextset.tracking.trackers import make_tracker
from nextset.types import FramePoses, GestureEvent, PoseDetection

W, H = 320, 240


class StubSource:
    timestamps_are_perf_counter = False

    def __init__(self, n: int = 20, fps: float = 30.0):
        self.n, self.fps = n, fps

    def __iter__(self):
        for i in range(self.n):
            yield i, i / self.fps, np.zeros((H, W, 3), dtype=np.uint8)


def _det(x0: float, y0: float, x1: float, y1: float) -> PoseDetection:
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 0] = (x0 + x1) / 2
    kp[:, 1] = np.linspace(y0, y1, 17)
    kp[:, 2] = 0.9
    return PoseDetection(np.array([x0, y0, x1, y1], dtype=np.float32), 0.9, kp)


class StubPose:
    def __init__(self, boxes: list[tuple[float, float, float, float]]):
        self.boxes = boxes

    def estimate(self, frame_idx, timestamp, image):
        dets = [_det(*b) for b in self.boxes]
        return FramePoses(frame_idx, timestamp, (image.shape[1], image.shape[0]), dets)


class StubRecogniser:
    def __init__(self, emit_at: int | None = None, raise_at: int | None = None):
        self.emit_at, self.raise_at, self.n = emit_at, raise_at, -1

    def update(self, target, timestamp):
        self.n += 1
        if self.raise_at is not None and self.n == self.raise_at:
            raise RuntimeError("boom")
        if self.n == self.emit_at:
            return [GestureEvent("stomp_right", timestamp, 0.9)]
        return []

    def reset(self):
        pass


class FakeSink:
    def __init__(self):
        self.msgs = []
        self.closed = False

    def send(self, msgs):
        self.msgs.extend(msgs)

    def close(self):
        self.closed = True


def mapping(duration_s: float = 0.05) -> MappingConfig:
    return MappingConfig.model_validate(
        {
            "channel": 0,
            "gestures": {
                "stomp_right": {"type": "note", "note": 60, "velocity": 100, "duration_s": duration_s}
            },
            "cooldown_s": 0.3,
        }
    )


def build(
    sink,
    recogniser,
    boxes=((100, 40, 180, 220),),
    timing_log=None,
    duration_s=0.05,
    n=20,
) -> Pipeline:
    return Pipeline(
        source=StubSource(n),
        pose=StubPose(list(boxes)),
        tracker=make_tracker(TrackerConfig(name="ocsort", det_thresh=0.5)),
        selector=TargetSelector.from_config(AppConfig().target),
        recogniser=recogniser,
        engine=ControlEngine(mapping(duration_s)),
        midi=sink,
        timing_log=timing_log,
    )


def test_pipeline_end_to_end_with_stubs(tmp_path):
    sink = FakeSink()
    log = tmp_path / "timing.csv"
    pipe = build(sink, StubRecogniser(emit_at=10), timing_log=log)
    summary = pipe.run()
    note_ons = [m for m in sink.msgs if m.type == "note_on"]
    note_offs = [m for m in sink.msgs if m.type == "note_off"]
    assert len(note_ons) == 1 and note_ons[0].note == 60
    assert len(note_offs) == 1  # via later frames or the final flush
    assert sink.closed
    with log.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == [
            "frame_idx", "t_capture", "ms_pose", "ms_track", "ms_select",
            "ms_recognise", "ms_control", "ms_total", "n_events",
        ]
    assert list(TIMING_COLUMNS) == reader.fieldnames
    assert len(rows) == 20
    assert sum(int(r["n_events"]) for r in rows) == 1
    assert summary["n_frames"] == 20
    assert set(summary) >= {"mean_ms", "p95_ms", "pct_under_100ms"}


def test_auto_initialise_picks_largest_person():
    pipe = build(None, StubRecogniser(), boxes=((10, 100, 50, 160), (150, 20, 280, 230)))
    sizes = []
    for i, ts, img in StubSource(10):
        r = pipe.step(i, ts, img)
        if r.target is not None:
            sizes.append((r.target.bbox[2] - r.target.bbox[0]) * (r.target.bbox[3] - r.target.bbox[1]))
    assert sizes, "target never selected"
    assert min(sizes) > 100 * 100  # the big person (130x210), not the small one (40x60)


def test_step_returns_frame_result_with_timings():
    pipe = build(None, StubRecogniser())
    r = pipe.step(0, 0.0, np.zeros((H, W, 3), dtype=np.uint8))
    assert isinstance(r, FrameResult)
    assert set(r.timings_ms) >= {"pose", "track", "select", "recognise", "control", "total"}


def test_flush_on_exception(tmp_path):
    sink = FakeSink()
    log = tmp_path / "t.csv"
    pipe = build(
        sink, StubRecogniser(emit_at=3, raise_at=5), duration_s=5.0, timing_log=log
    )
    with pytest.raises(RuntimeError, match="boom"):
        pipe.run()
    assert [m.type for m in sink.msgs if m.type == "note_on"] == ["note_on"]
    assert any(m.type == "note_off" for m in sink.msgs)
    assert sink.closed
    assert log.exists()


def test_max_frames():
    pipe = build(None, StubRecogniser())
    assert pipe.run(max_frames=5)["n_frames"] == 5


def test_draw_overlay_same_shape():
    pipe = build(None, StubRecogniser())
    r = None
    for i, ts, img in StubSource(8):
        r = pipe.step(i, ts, img)
    out = draw_overlay(np.zeros((H, W, 3), dtype=np.uint8), r, last_gesture=("stomp_right", r.timestamp))
    assert out.shape == (H, W, 3)
    assert out.any()


def test_cli_run_missing_midi_port_returns_2(monkeypatch, capsys):
    from nextset import cli
    from nextset.control.midi_out import MidiPortNotFound

    def boom(port):
        raise MidiPortNotFound("MIDI output port 'x' not found")

    monkeypatch.setattr(cli, "MidiOutput", boom)
    rc = cli.main(["run", "--source", "video:nonexistent.mp4"])
    assert rc == 2
    assert "not found" in capsys.readouterr().err


def test_cli_run_bad_source_returns_2(capsys):
    from nextset import cli

    assert cli.main(["run", "--source", "bogus", "--no-midi"]) == 2


@pytest.mark.hardware
def test_camera_smoke(tmp_path):
    from nextset.sources import CameraSource

    pipe = build(None, StubRecogniser(), timing_log=tmp_path / "t.csv")
    pipe.source = CameraSource(0, 640, 480)
    assert pipe.run(max_frames=10)["n_frames"] == 10


class InterruptingSource(StubSource):
    def __iter__(self):
        for i, ts, img in super().__iter__():
            if i == 8:
                raise KeyboardInterrupt
            yield i, ts, img


def test_summary_printed_and_cleanup_on_keyboard_interrupt(tmp_path, capsys):
    sink = FakeSink()
    log = tmp_path / "t.csv"
    pipe = build(sink, StubRecogniser(emit_at=3), duration_s=5.0, timing_log=log)
    pipe.source = InterruptingSource(20)
    with pytest.raises(KeyboardInterrupt):
        pipe.run()
    assert any(m.type == "note_off" for m in sink.msgs)
    assert sink.closed
    assert "latency summary over 8 frames" in capsys.readouterr().out
    with log.open(newline="") as f:  # file closed and complete
        assert len(list(csv.DictReader(f))) == 8


def test_cli_run_keyboard_interrupt_returns_130(monkeypatch, tmp_path):
    from nextset import cli
    from nextset import pipeline as pl

    def fake_run(self, max_frames=None):
        raise KeyboardInterrupt

    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(pl.Pipeline, "run", fake_run)
    monkeypatch.setattr(cli, "PoseEstimator", lambda *a, **k: object())
    assert cli.main(["run", "--source", f"video:{video}", "--no-midi"]) == 130


def test_cli_run_setup_failure_closes_midi(monkeypatch, tmp_path):
    from nextset import cli
    from nextset.recognition import base

    class FakeMidi:
        closed = False

        def close(self):
            FakeMidi.closed = True

    def boom(cfg):
        raise RuntimeError("no recogniser")

    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(cli, "MidiOutput", lambda port: FakeMidi())
    monkeypatch.setattr(cli, "PoseEstimator", lambda *a, **k: object())
    monkeypatch.setattr(base, "make_recogniser", boom)
    with pytest.raises(RuntimeError, match="no recogniser"):
        cli.main(["run", "--source", f"video:{video}"])
    assert FakeMidi.closed


def test_person_leaves_frame_mid_run(tmp_path):
    class GappyPose(StubPose):
        def estimate(self, frame_idx, timestamp, image):
            if 5 <= frame_idx <= 15:
                return FramePoses(frame_idx, timestamp, (image.shape[1], image.shape[0]), [])
            return super().estimate(frame_idx, timestamp, image)

    class Recording(StubRecogniser):
        def __init__(self):
            super().__init__()
            self.targets = []

        def update(self, target, timestamp):
            self.targets.append(target)
            return []

    sink = FakeSink()
    rec = Recording()
    log = tmp_path / "t.csv"
    pipe = build(sink, rec, timing_log=log, n=25)
    pipe.pose = GappyPose([(100, 40, 180, 220)])
    assert pipe.run()["n_frames"] == 25
    assert len(rec.targets) == 25
    # ocsort may keep predicting briefly, but detection-less frames yield no tracks
    assert all(t is None for t in rec.targets[5:16])
    assert not [m for m in sink.msgs if m.type != "note_off"]
    with log.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 25


def test_summary_includes_dropped_frames_when_source_exposes_it(capsys):
    class DroppySource(StubSource):
        dropped_frames = 7

    pipe = build(FakeSink(), StubRecogniser())
    pipe.source = DroppySource(5)
    summary = pipe.run()
    assert summary["dropped_frames"] == 7
    assert "dropped 7" in capsys.readouterr().out


def test_summary_has_no_dropped_frames_for_plain_source():
    assert "dropped_frames" not in build(FakeSink(), StubRecogniser()).run()
