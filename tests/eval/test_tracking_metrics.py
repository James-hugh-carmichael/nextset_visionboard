import numpy as np
import pytest

from nextset.eval.ground_truth import load_target_gt
from nextset.eval.tracking_metrics import (
    TrackingResult,
    compute_tracking_metrics,
    iou,
)
from nextset.types import TrackedPose

FPS = 30.0
N = 10


def box(x: float, y: float = 100.0, w: float = 50.0, h: float = 100.0) -> np.ndarray:
    return np.array([x, y, x + w, y + h], dtype=float)


def pose(tid: int, b: np.ndarray) -> TrackedPose:
    return TrackedPose(tid, b, 0.9, np.zeros((17, 3)))


def ts(n: int = N) -> dict[int, float]:
    return {i: i / FPS for i in range(n)}


def run(gt, selected, all_tracks, update_ms=None):
    return compute_tracking_metrics(
        gt, selected, all_tracks, ts(len(gt)), [1.0] if update_ms is None else update_ms
    )


def perfect(n: int = N):
    gt = {i: box(10.0 + 2 * i) for i in range(n)}
    sel = {i: pose(1, gt[i].copy()) for i in range(n)}
    tracks = {i: [sel[i]] for i in range(n)}
    return gt, sel, tracks


def test_iou():
    assert iou(box(0), box(0)) == pytest.approx(1.0)
    assert iou(box(0), box(500)) == 0.0
    assert iou(box(0), box(25)) == pytest.approx(1 / 3)


def test_perfect_tracking():
    r = run(*perfect())
    assert isinstance(r, TrackingResult)
    assert r.availability == 1.0
    assert r.id_switches == 0
    assert r.mean_recovery_s == 0.0
    assert r.mean_centre_error_px == pytest.approx(0.0)


def test_id_switch_at_frame_5():
    gt, sel, tracks = perfect()
    for i in range(5, N):
        sel[i] = pose(2, gt[i].copy())
        tracks[i] = [sel[i]]
    r = run(gt, sel, tracks)
    assert r.id_switches == 1
    assert r.availability == 1.0


def test_id_switch_skips_unmatched_gap():
    gt, sel, tracks = perfect()
    sel[4] = None
    tracks[4] = []
    r = run(gt, sel, tracks)
    assert r.id_switches == 0
    assert r.availability == pytest.approx(0.9)


def test_recovery_time():
    gt, sel, tracks = perfect()
    gt[3] = None
    gt[4] = None
    for i in (3, 4, 5):  # selected lost until frame 6
        sel[i] = None
    r = run(gt, sel, tracks)
    # visible frames: 8; matched: 0,1,2,6..9 = 7
    assert r.availability == pytest.approx(7 / 8)
    assert r.mean_recovery_s == pytest.approx(1 / FPS)


def test_unrecovered_run_counts_to_end():
    gt, sel, tracks = perfect()
    gt[3] = None
    for i in range(5, N):
        sel[i] = None
    r = run(gt, sel, tracks)
    # reappears at 4 (matched immediately) -> 0 recovery
    assert r.mean_recovery_s == 0.0
    gt, sel, tracks = perfect()
    gt[3] = None
    for i in range(4, N):
        sel[i] = None
    r = run(gt, sel, tracks)
    assert r.mean_recovery_s == pytest.approx((N - 1 - 4) / FPS)


def test_leading_invisible_run_ignored_and_no_trailing_run():
    gt, sel, tracks = perfect()
    gt[0] = gt[1] = None
    sel[0] = sel[1] = None
    gt[9] = None
    sel[9] = None
    r = run(gt, sel, tracks)
    assert r.mean_recovery_s == 0.0
    assert r.availability == 1.0


def test_constant_velocity_has_zero_jitter():
    r = run(*perfect())
    assert r.jitter_px == pytest.approx(0.0, abs=1e-9)


def test_jitter_nonzero_for_zigzag():
    gt, sel, tracks = perfect()
    for i in range(N):
        sel[i] = pose(1, gt[i] + np.array([4.0 * (i % 2), 0, 4.0 * (i % 2), 0]))
        tracks[i] = [sel[i]]
    r = run(gt, sel, tracks)
    assert r.jitter_px == pytest.approx(8.0)
    assert r.mean_centre_error_px == pytest.approx(2.0)


def test_jitter_requires_consecutive_frames():
    gt, sel, tracks = perfect()
    sel[2] = None  # triples touching frame 2 are excluded; gaps are not bridged
    r = run(gt, sel, tracks)
    assert r.jitter_px == pytest.approx(0.0, abs=1e-9)


def test_no_visible_frames():
    gt = {i: None for i in range(N)}
    sel = {i: None for i in range(N)}
    r = run(gt, sel, {i: [] for i in range(N)}, [])
    assert r.availability == 0.0
    assert r.id_switches == 0
    assert r.ms_per_frame_mean == 0.0
    assert r.ms_per_frame_p95 == 0.0


def test_timing_stats():
    gt, sel, tracks = perfect()
    r = run(gt, sel, tracks, [float(i) for i in range(1, 101)])
    assert r.ms_per_frame_mean == pytest.approx(50.5)
    assert r.ms_per_frame_p95 == pytest.approx(np.percentile(range(1, 101), 95))


def test_result_is_plain_python():
    import dataclasses

    d = dataclasses.asdict(run(*perfect()))
    assert all(type(v) in (int, float) for v in d.values())


def test_load_target_gt(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(
        "\n".join(
            [
                "1,1,10,20,30,40,1,1,1",
                "1,2,0,0,5,5,1,1,1",
                "2,1,12,22,30,40,1,1,1",
                # frame 3: no row for target 1
                "3,2,0,0,5,5,1,1,1",
                "4,1,14,24,30,40,0,1,1",  # inactive
                "5,1,15,25,30,40,1,1,0",  # visibility 0
                "6,1,16,26,30,40,1,1,0.5",
            ]
        )
        + "\n"
    )
    gt = load_target_gt(p, target_id=1)
    assert sorted(gt) == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(gt[0], [10, 20, 40, 60])
    np.testing.assert_allclose(gt[1], [12, 22, 42, 62])
    assert gt[2] is None
    assert gt[3] is None
    assert gt[4] is None
    np.testing.assert_allclose(gt[5], [16, 26, 46, 66])
