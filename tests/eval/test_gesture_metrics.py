import pytest

from nextset.eval.annotate import Annotator
from nextset.eval.ground_truth import load_gesture_gt, save_gesture_gt
from nextset.eval.gesture_metrics import compute_gesture_metrics
from nextset.types import GestureEvent


def ev(label, t):
    return GestureEvent(label, t, 1.0)


def test_exact_match():
    r = compute_gesture_metrics([ev("stomp_left", 1.0)], [ev("stomp_left", 1.0)], 60.0)
    assert (r.tp, r.fp, r.fn, r.f1) == (1, 0, 0, 1.0)
    assert r.latency_mean_s == 0.0


def test_wrong_label():
    r = compute_gesture_metrics([ev("stomp_left", 1.0)], [ev("stomp_right", 1.0)], 60.0)
    assert (r.tp, r.fp, r.fn, r.missed) == (0, 1, 1, 1)
    assert r.f1 == 0.0


def test_late_prediction_unmatched_and_boundary_inclusive():
    r = compute_gesture_metrics([ev("a", 1.0)], [ev("a", 1.6)], 60.0)
    assert (r.tp, r.fp, r.fn) == (0, 1, 1)
    r = compute_gesture_metrics([ev("a", 1.0)], [ev("a", 1.5)], 60.0)
    assert r.tp == 1 and r.latency_mean_s == pytest.approx(0.5)


def test_two_preds_one_gt():
    r = compute_gesture_metrics([ev("a", 1.0)], [ev("a", 1.1), ev("a", 1.2)], 60.0)
    assert (r.tp, r.fp, r.fn) == (1, 1, 0)
    assert r.precision == 0.5 and r.recall == 1.0


def test_fa_per_min():
    pred = [ev("a", 10.0), ev("a", 20.0), ev("a", 30.0)]
    r = compute_gesture_metrics([], pred, 120.0)
    assert r.fp == 3 and r.false_activations_per_min == pytest.approx(1.5)
    assert r.precision == 0.0 and r.recall == 0.0


def test_latency_stats_and_bad_duration():
    gt = [ev("a", 1.0), ev("a", 5.0)]
    pred = [ev("a", 1.1), ev("a", 5.3)]
    r = compute_gesture_metrics(gt, pred, 10.0)
    assert r.latency_mean_s == pytest.approx(0.2)
    assert r.latency_p95_s == pytest.approx(0.29)
    with pytest.raises(ValueError):
        compute_gesture_metrics(gt, pred, 0.0)


def test_gt_roundtrip_sorted(tmp_path):
    p = tmp_path / "x.gestures.csv"
    save_gesture_gt([ev("stomp_right", 2.0), ev("stomp_left", 1.0)], p)
    assert load_gesture_gt(p) == [ev("stomp_left", 1.0), ev("stomp_right", 2.0)]


def test_annotator_keys():
    a = Annotator()
    assert a.handle_key("l", 1.0) == "add"
    assert a.handle_key("r", 2.0) == "add"
    assert a.events == [ev("stomp_left", 1.0), ev("stomp_right", 2.0)]
    assert a.last_label == "stomp_right"
    assert a.handle_key("u", 2.0) == "undo"
    assert a.events == [ev("stomp_left", 1.0)]
    assert a.handle_key(",", 0.0) == "prev"
    assert a.handle_key(".", 0.0) == "next"
    assert a.handle_key("q", 0.0) == "save"
    assert a.handle_key("z", 0.0) == "noop"
    a.handle_key("u", 0.0)
    assert a.handle_key("u", 0.0) == "undo"  # empty undo is safe
    assert a.events == []


def _write_video(path, n=40):
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 6, np.uint8))
    w.release()


def test_frame_seeker_random_access_and_timestamps(tmp_path):
    from nextset.eval.annotate import FrameSeeker
    from nextset.sources import VideoFileSource

    v = tmp_path / "v.avi"
    _write_video(v)
    ref = [(t, img) for _, t, img in VideoFileSource(v)]
    s = FrameSeeker(v, cache_size=4)
    assert s.count == len(ref) == 40
    for i in (30, 5, 5, 39, 0, 17, 18):
        t, img = s.get(i)
        assert t == pytest.approx(ref[i][0])
        assert abs(int(img[0, 0, 0]) - int(ref[i][1][0, 0, 0])) <= 3
    s.close()


def test_frame_seeker_cache_bounded(tmp_path):
    from nextset.eval.annotate import FrameSeeker

    v = tmp_path / "v.avi"
    _write_video(v)
    s = FrameSeeker(v, cache_size=4)
    for i in range(40):
        s.get(i)
        assert len(s._cache) <= 4
    s.close()


def test_save_on_exit(tmp_path):
    from nextset.eval.annotate import save_on_exit

    out = tmp_path / "o.gestures.csv"
    a = Annotator()
    assert save_on_exit(a, out) is False and not out.exists()
    a.handle_key("l", 1.0)
    assert save_on_exit(a, out) is True
    assert load_gesture_gt(out) == [ev("stomp_left", 1.0)]


def test_save_on_exit_preserves_existing_and_backs_up(tmp_path):
    from nextset.eval.annotate import save_on_exit

    out = tmp_path / "o.gestures.csv"
    save_gesture_gt([ev("stomp_left", 1.0)], out)
    old = out.read_text()
    a = Annotator(load_gesture_gt(out))
    assert a.events == [ev("stomp_left", 1.0)] and not a.dirty
    a.handle_key("r", 2.0)
    assert save_on_exit(a, out) is True
    assert load_gesture_gt(out) == [ev("stomp_left", 1.0), ev("stomp_right", 2.0)]
    assert (tmp_path / "o.gestures.csv.bak").read_text() == old


def test_undo_all_writes_header_only(tmp_path):
    from nextset.eval.annotate import save_on_exit

    out = tmp_path / "o.gestures.csv"
    save_gesture_gt([ev("stomp_left", 1.0)], out)
    a = Annotator(load_gesture_gt(out))
    a.handle_key("u", 0.0)
    assert save_on_exit(a, out) is True
    assert load_gesture_gt(out) == []
    assert out.read_text().strip() == "label,timestamp"


def test_no_change_no_write(tmp_path):
    from nextset.eval.annotate import save_on_exit

    out = tmp_path / "o.gestures.csv"
    save_gesture_gt([ev("stomp_left", 1.0)], out)
    assert save_on_exit(Annotator(load_gesture_gt(out)), out) is False
    assert not (tmp_path / "o.gestures.csv.bak").exists()
