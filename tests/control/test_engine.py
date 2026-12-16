from __future__ import annotations

import glob
from pathlib import Path

import mido
import numpy as np
import pytest
from pydantic import ValidationError

from nextset.control.engine import ControlEngine
from nextset.control.mapping import MappingConfig, load_mapping
from nextset.control.midi_out import MidiOutput, MidiPortNotFound
from nextset.types import GestureEvent, TrackedPose

SIZE = (1000, 500)


def mapping(**kw) -> MappingConfig:
    base = {
        "channel": 0,
        "gestures": {
            "stomp_right": {"type": "note", "note": 60, "velocity": 100, "duration_s": 0.05},
            "stomp_left": {"type": "cc", "control": 80, "value": 127},
            "next": {"type": "program", "program": 3},
        },
        "position": {"x_cc": {"control": 1, "min_delta": 2}},
        "cooldown_s": 0.3,
    }
    base.update(kw)
    return MappingConfig.model_validate(base)


def target(hip_x: float = 500.0, hip_conf: float = 0.9, bbox_cx: float = 100.0) -> TrackedPose:
    kp = np.zeros((17, 3))
    kp[11] = (hip_x - 10, 300, hip_conf)
    kp[12] = (hip_x + 10, 300, hip_conf)
    bbox = np.array([bbox_cx - 20, 100, bbox_cx + 20, 400], dtype=float)
    return TrackedPose(track_id=1, bbox=bbox, score=0.9, keypoints=kp)


def ev(label: str, t: float) -> GestureEvent:
    return GestureEvent(label=label, timestamp=t, confidence=0.9)


def test_stomp_maps_to_note_on_then_off():
    eng = ControlEngine(mapping(position=None))
    out = eng.handle([ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    assert [(m.type, m.note, m.velocity, m.channel) for m in out] == [("note_on", 60, 100, 0)]
    assert eng.handle([], target(), SIZE, 1.02) == []
    off = eng.handle([], target(), SIZE, 1.06)
    assert [(m.type, m.note) for m in off] == [("note_off", 60)]
    assert eng.handle([], target(), SIZE, 1.5) == []


def test_note_off_flushed_without_target():
    eng = ControlEngine(mapping(position=None))
    eng.handle([ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    off = eng.handle([], None, SIZE, 1.1)
    assert [m.type for m in off] == ["note_off"]


def test_cc_and_program_actions():
    eng = ControlEngine(mapping(position=None, channel=5))
    out = eng.handle([ev("stomp_left", 1.0)], target(), SIZE, 1.0)
    assert (out[0].type, out[0].control, out[0].value) == ("control_change", 80, 127)
    out = eng.handle([ev("next", 1.0)], target(), SIZE, 1.0)
    assert (out[0].type, out[0].program) == ("program_change", 3)


def test_channel_applied():
    eng = ControlEngine(mapping(channel=9))
    out = eng.handle([ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    assert out and all(m.channel == 9 for m in out)
    out += eng.handle([], target(), SIZE, 2.0)
    assert all(m.channel == 9 for m in out)


def test_cooldown_suppresses_repeat():
    eng = ControlEngine(mapping(position=None))
    assert len(eng.handle([ev("stomp_left", 1.0)], target(), SIZE, 1.0)) == 1
    assert eng.handle([ev("stomp_left", 1.1)], target(), SIZE, 1.1) == []
    # cooldown measured from last SENT, so 1.1 did not extend it
    assert len(eng.handle([ev("stomp_left", 1.31)], target(), SIZE, 1.31)) == 1


def test_cooldown_is_per_label():
    eng = ControlEngine(mapping(position=None))
    out = eng.handle([ev("stomp_left", 1.0), ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    assert len(out) == 2


def test_unmapped_gesture_ignored(caplog):
    eng = ControlEngine(mapping(position=None))
    assert eng.handle([ev("wave", 1.0)], target(), SIZE, 1.0) == []
    assert eng.handle([ev("wave", 2.0)], target(), SIZE, 2.0) == []
    assert sum("wave" in r.message for r in caplog.records) <= 1


def test_nothing_sent_without_target():
    eng = ControlEngine(mapping())
    assert eng.handle([ev("stomp_left", 1.0)], None, SIZE, 1.0) == []


def test_position_cc_scaled_and_deadbanded():
    eng = ControlEngine(mapping())
    out = eng.handle([], target(hip_x=500.0), SIZE, 0.0)
    assert len(out) == 1 and out[0].control == 1 and out[0].value in (63, 64)
    first = out[0].value
    # 1 CC step (~7.9 px) -> below min_delta=2 -> nothing
    assert eng.handle([], target(hip_x=508.0), SIZE, 0.1) == []
    # 3 steps -> sent
    out = eng.handle([], target(hip_x=500.0 + 3 * 1000 / 127), SIZE, 0.2)
    assert len(out) == 1 and out[0].value - first >= 2


def test_position_clamped():
    eng = ControlEngine(mapping())
    assert eng.handle([], target(hip_x=5000.0), SIZE, 0.0)[0].value == 127


def test_hip_low_confidence_falls_back_to_bbox_centre():
    eng = ControlEngine(mapping())
    out = eng.handle([], target(hip_x=900.0, hip_conf=0.1, bbox_cx=250.0), SIZE, 0.0)
    assert out[0].value == round(0.25 * 127)


def test_flush_returns_pending_note_offs():
    eng = ControlEngine(mapping(position=None))
    eng.handle([ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    off = eng.flush()
    assert [(m.type, m.note) for m in off] == [("note_off", 60)]
    assert eng.flush() == []


def test_missing_port_error_lists_ports(monkeypatch):
    monkeypatch.setattr(mido, "get_output_names", lambda: ["Other Port", "Second"])

    def boom(name):
        raise AssertionError("should not open")

    monkeypatch.setattr(mido, "open_output", boom)
    with pytest.raises(MidiPortNotFound) as ei:
        MidiOutput("loopMIDI Port")
    msg = str(ei.value)
    assert "Other Port" in msg and "Second" in msg and "loopMIDI" in msg
    assert isinstance(ei.value, RuntimeError)


def test_midi_output_sends_and_closes(monkeypatch):
    sent = []

    class FakePort:
        closed = False

        def send(self, m):
            sent.append(m)

        def close(self):
            self.closed = True

    port = FakePort()
    monkeypatch.setattr(mido, "get_output_names", lambda: ["loopMIDI Port"])
    monkeypatch.setattr(mido, "open_output", lambda name: port)
    with MidiOutput("loopMIDI Port") as out:
        out.send([mido.Message("note_on", note=60)])
    assert len(sent) == 1 and port.closed


def test_mapping_validation_error_names_file(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("channel: 99\ngestures: {}\n")
    with pytest.raises(ValueError, match="bad.yaml"):
        load_mapping(p)


def test_mapping_rejects_out_of_range():
    with pytest.raises(ValidationError):
        mapping(gestures={"x": {"type": "note", "note": 200, "velocity": 100, "duration_s": 0.1}})


ROOT = Path(__file__).resolve().parents[2]


def test_all_mapping_files_load():
    files = glob.glob(str(ROOT / "configs" / "mapping*.yaml"))
    assert len(files) >= 2
    for f in files:
        assert load_mapping(f).gestures


def test_note_retrigger_before_off_emits_off_first_and_keeps_second_note():
    m = mapping(
        position=None,
        cooldown_s=0.1,
        gestures={"stomp_right": {"type": "note", "note": 60, "velocity": 100, "duration_s": 0.5}},
    )
    eng = ControlEngine(m)
    a = eng.handle([ev("stomp_right", 1.0)], target(), SIZE, 1.0)
    b = eng.handle([ev("stomp_right", 1.2)], target(), SIZE, 1.2)
    assert [x.type for x in a] == ["note_on"]
    assert [x.type for x in b] == ["note_off", "note_on"]
    assert eng.handle([], target(), SIZE, 1.6) == []
    off = eng.handle([], target(), SIZE, 1.7)
    assert [x.type for x in off] == ["note_off"]
    assert eng.flush() == []


def test_cc_toggle_alternates_value():
    m = mapping(
        position=None,
        cooldown_s=0.0,
        gestures={"stomp_left": {"type": "cc", "control": 80, "value": 127, "toggle": True}},
    )
    eng = ControlEngine(m)
    vals = [eng.handle([ev("stomp_left", t)], target(), SIZE, t)[0].value for t in (1.0, 2.0, 3.0)]
    assert vals == [127, 0, 127]


def test_cc_momentary_default_always_value():
    eng = ControlEngine(mapping(position=None, cooldown_s=0.0))
    vals = [eng.handle([ev("stomp_left", t)], target(), SIZE, t)[0].value for t in (1.0, 2.0)]
    assert vals == [127, 127]


def test_hip_conf_threshold_from_constructor():
    eng = ControlEngine(mapping(), min_kp_conf=0.8)
    out = eng.handle([], target(hip_x=500.0, hip_conf=0.5, bbox_cx=100.0), SIZE, 1.0)
    assert out[0].value == round(100 / 1000 * 127)
