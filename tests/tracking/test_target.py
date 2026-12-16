import numpy as np

from nextset.config import TargetConfig
from nextset.tracking.target import TargetSelector
from nextset.types import TrackedPose


def tp(tid, cx, cy=500.0, h=200.0, w=80.0):
    bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=float)
    return TrackedPose(tid, bbox, 0.9, np.zeros((17, 3)))


def make():
    s = TargetSelector(reacquire_gate=0.75, lost_timeout_s=3.0)
    s.initialise(tp(0, 300).bbox)
    return s


def test_keeps_target_while_present():
    s = make()
    assert s.select([tp(0, 300), tp(1, 900)], 0.0).track_id == 0
    assert s.target_id == 0
    assert s.select([tp(0, 310), tp(1, 880)], 0.1).track_id == 0


def test_none_before_initial_match():
    s = make()
    assert s.select([tp(1, 900)], 0.0) is None
    assert s.target_id is None


def test_does_not_jump_to_crossing_person():
    s = make()
    s.select([tp(0, 300), tp(1, 700)], 0.0)
    # target lost at t=1.0; person 1 (existing) is 400 px = 2x height away
    assert s.select([tp(1, 700)], 1.0) is None
    assert s.select([tp(1, 320)], 1.5) is None  # even when close: not new


def test_reacquires_new_track_near_last_position():
    s = make()
    s.select([tp(0, 300), tp(1, 700)], 0.0)
    assert s.select([tp(1, 700)], 1.0) is None
    r = s.select([tp(1, 700), tp(5, 380), tp(6, 900)], 1.2)
    assert r.track_id == 5 and s.target_id == 5


def test_new_track_outside_gate_rejected():
    s = make()
    s.select([tp(0, 300)], 0.0)
    assert s.select([tp(7, 300 + 0.75 * 200 + 50)], 1.0) is None


def test_timeout_widens_gate_to_new_tracks_only():
    s = make()
    s.select([tp(0, 300), tp(1, 700)], 0.0)
    assert s.select([tp(1, 700)], 1.0) is None
    # after the timeout an old coexisting track is never adopted ...
    assert s.select([tp(1, 700)], 4.5) is None
    # ... but a NEW track anywhere is
    r = s.select([tp(1, 700), tp(2, 1500)], 4.6)
    assert r.track_id == 2 and s.target_id == 2


def test_new_track_first_seen_outside_gate_then_walking_in_is_adopted():
    s = make()
    s.select([tp(0, 300)], 0.0)
    assert s.select([tp(9, 900)], 1.0) is None  # born after the loss, outside gate
    assert s.select([tp(9, 600)], 1.2) is None
    r = s.select([tp(9, 380)], 1.4)
    assert r.track_id == 9


def test_coexisting_track_never_adopted_even_after_timeout_inside_gate():
    s = make()
    s.select([tp(0, 300), tp(1, 700)], 0.0)
    assert s.select([tp(1, 320)], 1.0) is None
    assert s.select([tp(1, 320)], 9.0) is None


def test_position_hint_overrides():
    s = make()
    s.select([tp(0, 300), tp(1, 700)], 0.0)
    hint = np.array([700.0, 600.0])  # feet of track 1
    r = s.select([tp(0, 300), tp(1, 700)], 0.1, position_hint=hint)
    assert r.track_id == 1 and s.target_id == 1


def test_position_hint_empty_tracks():
    s = make()
    assert s.select([], 0.0, position_hint=np.array([1.0, 2.0])) is None


def test_from_config_defaults():
    s = TargetSelector.from_config(TargetConfig())
    assert (s.reacquire_gate, s.lost_timeout_s, s.init_iou) == (0.75, 3.0, 0.3)
