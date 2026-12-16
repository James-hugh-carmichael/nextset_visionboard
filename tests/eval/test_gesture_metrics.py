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
