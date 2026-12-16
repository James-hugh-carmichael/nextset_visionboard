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


def test_slow_foot_lift_ignored():
    # descent at 0.5 torso/s (~1.7 px/frame)
    height = 40.0
    up = [GROUND - height * (i + 1) / 3 for i in range(3)]
    down = list(np.arange(GROUND - height, GROUND, 50 / FPS)) + [GROUND]
    seq = [GROUND] * 20 + up + down + [GROUND] * 10
    assert run(make(), seq) == []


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
