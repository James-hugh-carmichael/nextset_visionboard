from __future__ import annotations

import numpy as np

from nextset.config import AppConfig, RulesConfig
from nextset.recognition.base import make_recogniser
from nextset.recognition.rules import RuleBasedStompRecogniser
from nextset.types import TrackedPose

FPS = 30.0
GROUND = 500.0  # ankle y px; hips y=300, torso=100px -> normalised 2.0
L_ANKLE, R_ANKLE = 15, 16


def pose(left_y=GROUND, right_y=GROUND, track_id=1, masked=()):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5], k[6] = (140, 200, 0.9), (160, 200, 0.9)
    k[11], k[12] = (140, 300, 0.9), (160, 300, 0.9)
    k[13], k[14] = (140, 400, 0.9), (160, 400, 0.9)
    k[L_ANKLE, :2] = (140, left_y)
    k[R_ANKLE, :2] = (160, right_y)
    for j in masked:
        k[j, 2] = 0.0
    return TrackedPose(track_id, np.array([100, 150, 200, 520.0]), 0.9, k)


def stomp_ys(rise, hold, fall, height=40.0):
    """Ankle y values: rise (frames), hold, fall back to GROUND (last value == GROUND)."""
    up = [GROUND - height * (i + 1) / rise for i in range(rise)]
    down = [GROUND - height * (1 - (i + 1) / fall) for i in range(fall)]
    return up + [GROUND - height] * hold + down


def run(rec, ys_by_frame, side="right", lost=(), masked_frames=(), t0=0.0):
    """ys_by_frame: list of ankle y for `side`. Returns list of (frame, event)."""
    out = []
    for i, y in enumerate(ys_by_frame):
        t = t0 + i / FPS
        if i in lost:
            evs = rec.update(None, t)
        else:
            kw = {"right_y": y} if side == "right" else {"left_y": y}
            m = (R_ANKLE if side == "right" else L_ANKLE,) if i in masked_frames else ()
            evs = rec.update(pose(masked=m, **kw), t)
        out += [(i, e) for e in evs]
    return out


def make():
    return RuleBasedStompRecogniser(RulesConfig())


def test_detects_right_stomp():
    pre = [GROUND] * 20
    seq = pre + stomp_ys(2, 2, 4) + [GROUND] * 10
    landing = len(pre) + 2 + 2 + 4 - 1
    evs = run(make(), seq)
    assert len(evs) == 1
    frame, e = evs[0]
    assert e.label == "stomp_right"
    assert abs(frame - landing) <= 1
    assert abs(e.timestamp - landing / FPS) <= 1 / FPS
    assert e.confidence == 1.0


def test_left_stomp_only_left():
    seq = [GROUND] * 20 + stomp_ys(2, 2, 4) + [GROUND] * 5
    evs = run(make(), seq, side="left")
    assert [e.label for _, e in evs] == ["stomp_left"]


def _lift_fall(fall_px_per_frame, height=20.0):
    """Quick 2-frame lift of `height` px, hold 2, then linear descent at the given px/frame.
    Whole lift-to-landing time stays well under max_stomp_s (0.6 s)."""
    up = [GROUND - height / 2, GROUND - height]
    hold = [GROUND - height] * 2
    down, y = [], GROUND - height
    while y < GROUND - 1e-9:
        y = min(GROUND, y + fall_px_per_frame)
        down.append(y)
    return up + hold + down


def test_slow_foot_lift_ignored():
    # descent 1.0 torso/s (< min_down_speed 1.5), lift->landing ~0.3 s (< max_stomp_s)
    seq = [GROUND] * 20 + _lift_fall(100 / 30) + [GROUND] * 10
    assert run(make(), seq) == []


def test_fast_descent_control_fires():
    # identical lift height/timing structure but descent 3.0 torso/s
    seq = [GROUND] * 20 + _lift_fall(10.0) + [GROUND] * 10
    assert len(run(make(), seq)) == 1


def test_landing_overshoot_fires_once():
    # fast fall steps from base-0.1 straight to base+0.08, skipping the tolerance band
    seq = [GROUND] * 20 + [GROUND - 20, GROUND - 20, GROUND - 20, GROUND - 10, GROUND + 8] + [GROUND + 8] * 10
    evs = run(make(), seq)
    assert len(evs) == 1 and evs[0][1].label == "stomp_right"


def run_ts(rec, frames):
    """frames: (t, right_y, track_id); returns events as (t, event)."""
    out = []
    for t, y, tid in frames:
        out += [(t, e) for e in rec.update(pose(right_y=y, track_id=tid), t)]
    return out


def _timed(ys, t0=0.0, tid=1):
    return [(t0 + i / FPS, y, tid) for i, y in enumerate(ys)]


def test_gap_mid_stomp_no_event_and_baseline_rebuilds():
    rec = make()
    pre = _timed([GROUND] * 20)
    # stomp interrupted by a 0.5 s gap after the 2nd hold frame
    first = _timed([460.0, 460.0], t0=20 / FPS)
    rest_ys = [GROUND, 460.0, 460.0, 480.0, GROUND]
    rest = _timed(rest_ys, t0=22 / FPS + 0.5)
    assert run_ts(rec, pre + first + rest) == []
    # the lift began pre-gap and the baseline was cleared: fewer than 3 samples since
    # the gap, so the post-gap lift/landing cannot fire (asserted above: no events)
    t = rest[-1][0] + 1 / FPS
    quick = _timed([GROUND] * 2, t0=t)
    # after >2 s of grounded frames (old, contaminated samples expired) it fires again
    t = quick[-1][0] + 1 / FPS
    grounded = _timed([GROUND] * 75, t0=t)
    t2 = grounded[-1][0] + 1 / FPS
    again = _timed(stomp_ys(2, 2, 4) + [GROUND] * 3, t0=t2)
    assert len(run_ts(rec, grounded + again)) == 1


def test_track_change_mid_stomp_no_event():
    rec = make()
    ys = [GROUND] * 20 + stomp_ys(2, 2, 4) + [GROUND] * 10
    frames = _timed(ys)
    # switch to a different track during the hold (frame 23 onward)
    frames = [(t, y, 1 if i < 23 else 2) for i, (t, y, _) in enumerate(frames)]
    assert run_ts(rec, frames) == []


def test_dropped_frame_fast_stomp_still_fires():
    ys = [GROUND] * 20 + _lift_fall(10.0) + [GROUND] * 10
    frames = _timed(ys)
    # drop the middle descent frame (index 25: GROUND-10); gap 2/30 s < max_gap_s
    del frames[25]
    assert len(run_ts(make(), frames)) == 1


def test_dropped_frame_slow_descent_uses_timestamp_delta():
    # 1.0 torso/s descent with a frame dropped: per-sample dy doubles but dt doubles too
    ys = [GROUND] * 20 + _lift_fall(100 / 30) + [GROUND] * 10
    frames = _timed(ys)
    del frames[26]
    assert run_ts(make(), frames) == []


def test_weight_shift_ignored():
    seq = [GROUND] * 20 + stomp_ys(2, 2, 4, height=5.0) + [GROUND] * 10
    assert run(make(), seq) == []


def test_target_lost_mid_stomp_no_event():
    seq = [GROUND] * 20 + stomp_ys(2, 2, 4) + [GROUND] * 10
    lost = {23, 24}  # during hold
    assert run(make(), seq, lost=lost) == []


def test_masked_ankle_mid_stomp_no_event():
    seq = [GROUND] * 20 + stomp_ys(2, 2, 4) + [GROUND] * 10
    assert run(make(), seq, masked_frames={23, 24}) == []


def test_cooldown():
    one = stomp_ys(2, 0, 2)  # ~0.13 s each
    seq = [GROUND] * 20 + one + [GROUND] * 2 + one + [GROUND] * 10
    evs = run(make(), seq)
    assert len(evs) == 1


def test_second_stomp_after_cooldown_detected():
    one = stomp_ys(2, 2, 4)
    seq = [GROUND] * 20 + one + [GROUND] * 20 + one + [GROUND] * 5
    assert len(run(make(), seq)) == 2


def test_no_baseline_no_event():
    seq = stomp_ys(2, 2, 4) + [GROUND] * 5
    assert run(make(), seq) == []


def test_timeout_without_landing():
    seq = [GROUND] * 20 + stomp_ys(2, 30, 3) + [GROUND] * 10
    assert run(make(), seq) == []


def test_make_recogniser_rules_and_tcn():
    cfg = AppConfig()
    assert isinstance(make_recogniser(cfg), RuleBasedStompRecogniser)
    cfg.recogniser.name = "tcn"
    try:
        make_recogniser(cfg)
    except NotImplementedError:
        pass
    else:
        raise AssertionError
