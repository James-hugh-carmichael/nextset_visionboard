import numpy as np
import pandas as pd
import pytest

from nextset.config import AppConfig, UwbConfig
from nextset.eval.experiments import run_tracking_experiment, summarise_by_condition
from nextset.fusion.uwb import FloorHomography, UwbCsvSource, make_position_hint
from nextset.tracking.target import TargetSelector
from nextset.types import TrackedPose

IMG = np.array([[100, 400], [500, 400], [450, 200], [150, 200]], dtype=float)
FLOOR = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=float)


def _csv(tmp_path, rows="0.0,0.0,0.0\n0.2,2.0,4.0\n1.0,2.0,4.0\n"):
    p = tmp_path / "uwb.csv"
    p.write_text("timestamp,x_m,y_m\n" + rows)
    return p


def test_interpolates_linearly(tmp_path):
    s = UwbCsvSource(_csv(tmp_path))
    np.testing.assert_allclose(s.at(0.1), [1.0, 2.0])
    np.testing.assert_allclose(s.at(0.2), [2.0, 4.0])


def test_none_when_nearest_sample_too_far(tmp_path):
    s = UwbCsvSource(_csv(tmp_path))
    assert s.at(0.6) is None  # between 0.2 and 1.0: nearest sample is 0.4 s away
    assert s.at(0.35) is not None


def test_gap_and_range(tmp_path):
    s = UwbCsvSource(_csv(tmp_path))
    assert s.at(-0.1) is not None
    assert s.at(-0.3) is None
    assert s.at(1.1) is not None
    assert s.at(1.3) is None


def test_offset_shifts_uwb_timestamps(tmp_path):
    s = UwbCsvSource(_csv(tmp_path), offset_s=10.0)
    np.testing.assert_allclose(s.at(10.1), [1.0, 2.0])
    assert s.at(0.1) is None


def test_unsorted_csv_is_sorted(tmp_path):
    s = UwbCsvSource(_csv(tmp_path, "0.2,2.0,4.0\n0.0,0.0,0.0\n"))
    np.testing.assert_allclose(s.at(0.1), [1.0, 2.0])


def test_homography_round_trip():
    h = FloorHomography.from_points(IMG, FLOOR)
    for i in range(4):
        assert np.linalg.norm(h.floor_to_image(FLOOR[i]) - IMG[i]) < 1.0
    assert h.floor_to_image(FLOOR[0]).shape == (2,)


def test_degenerate_points_raise():
    with pytest.raises(ValueError):
        FloorHomography.from_points(IMG, np.zeros((4, 2)))
    with pytest.raises(ValueError):
        FloorHomography.from_points(IMG[:3], FLOOR[:3])


def test_save_load_round_trip(tmp_path):
    h = FloorHomography.from_points(IMG, FLOOR)
    h.save(tmp_path / "cal.yaml")
    h2 = FloorHomography.load(tmp_path / "cal.yaml")
    np.testing.assert_allclose(h2.floor_to_image([2, 1.5]), h.floor_to_image([2, 1.5]))


def _tp(tid, feet_x, feet_y=400.0):
    bbox = np.array([feet_x - 40, feet_y - 200, feet_x + 40, feet_y], dtype=float)
    return TrackedPose(tid, bbox, 0.9, np.zeros((17, 3)))


def test_selector_with_projected_hint_picks_nearest_feet():
    h = FloorHomography.from_points(IMG, FLOOR)
    s = TargetSelector(reacquire_gate=0.75, lost_timeout_s=3.0)
    tracks = [_tp(1, 150), _tp(2, 480)]
    hint = h.floor_to_image([3.9, 0.0])  # near image (500, 400)
    assert s.select(tracks, 0.0, position_hint=hint).track_id == 2
    hint = h.floor_to_image([0.1, 0.0])
    assert s.select(tracks, 0.1, position_hint=hint).track_id == 1


def test_make_position_hint_none_when_disabled(tmp_path):
    assert make_position_hint(AppConfig(), tmp_path) is None
    assert AppConfig().uwb == UwbConfig()


def test_make_position_hint_enabled(tmp_path):
    _csv(tmp_path)
    FloorHomography.from_points(IMG, FLOOR).save(tmp_path / "cal.yaml")
    cfg = AppConfig(uwb=UwbConfig(enabled=True, csv="uwb.csv", calibration="cal.yaml"))
    fn = make_position_hint(cfg, tmp_path)
    assert fn(0.0).shape == (2,)
    assert fn(50.0) is None


def test_make_position_hint_enabled_requires_paths(tmp_path):
    with pytest.raises(ValueError):
        make_position_hint(AppConfig(uwb=UwbConfig(enabled=True)), tmp_path)


def test_summarise_by_condition():
    df = pd.DataFrame(
        [
            dict(tracker="ocsort", sensor="rgb", condition="dim", availability=0.4),
            dict(tracker="ocsort", sensor="rgb", condition="dim", availability=0.6),
            dict(tracker="ocsort", sensor="thermal+uwb", condition="dim", availability=0.9),
        ]
    )
    out = summarise_by_condition(df)
    assert list(out.columns[:3]) == ["sensor", "condition", "tracker"]
    assert len(out) == 2
    assert out.loc[out.sensor == "rgb", "availability"].iloc[0] == pytest.approx(0.5)
    assert summarise_by_condition(df.iloc[0:0]).empty


# ---- run_tracking_experiment wiring ----
from nextset.pose import save_pose_cache  # noqa: E402
from nextset.types import FramePoses, PoseDetection  # noqa: E402

N = 30


def _box(i):
    return np.array([100 + 3 * i, 100, 200 + 3 * i, 300], dtype=np.float32)


def _frames():
    out = []
    for i in range(N):
        kps = np.zeros((17, 3), dtype=np.float32)
        kps[:, 2] = 0.9
        det = PoseDetection(bbox=_box(i), score=0.9, keypoints=kps)
        out.append(FramePoses(frame_idx=i, timestamp=i / 30.0, image_size=(640, 480), detections=[det]))
    return out


def test_runner_passes_hints_only_for_uwb_rows(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    save_pose_cache(_frames(), cache / "a.poses.npz")
    save_pose_cache(_frames(), cache / "b.poses.npz")
    lines = [
        f"{i + 1},1,{_box(i)[0]},{_box(i)[1]},{_box(i)[2] - _box(i)[0]},{_box(i)[3] - _box(i)[1]},1,1,1"
        for i in range(N)
    ]
    (tmp_path / "gt.txt").write_text("\n".join(lines))
    rows = "".join(f"{i / 30.0},1.0,1.0\n" for i in range(N))
    (tmp_path / "u.csv").write_text("timestamp,x_m,y_m\n" + rows)
    FloorHomography.from_points(IMG, FLOOR).save(tmp_path / "cal.yaml")
    base = dict(session="s", sensor="thermal", condition="dim", split="test",
                video="v.mp4", gt_track="gt.txt", gt_gestures="")
    manifest = pd.DataFrame(
        [
            dict(clip="a", uwb_csv="u.csv", uwb_calibration="cal.yaml", **base),
            dict(clip="b", uwb_csv="", uwb_calibration="", **base),
        ]
    )
    seen = []
    orig = TargetSelector.select

    def spy(self, tracks, timestamp, position_hint=None):
        seen.append(position_hint)
        return orig(self, tracks, timestamp, position_hint)

    monkeypatch.setattr(TargetSelector, "select", spy)
    run_tracking_experiment(manifest, ["ocsort"], AppConfig(), tmp_path, cache, tmp_path / "r")
    assert len(seen) == 2 * N
    assert all(h is not None for h in seen[:N])
    assert all(h is None for h in seen[N:])


def test_tracking_summary_labels_ms_as_clip_means():
    from nextset.eval.experiments import summarise

    df = pd.DataFrame(
        [dict(tracker="ocsort", sensor="rgb", condition="d", availability=0.5,
              ms_per_frame_mean=1.0, ms_per_frame_p95=2.0)] * 2
    )
    out = summarise(df)
    assert {"ms_per_frame_mean_clip_mean", "ms_per_frame_p95_clip_mean"} <= set(out.columns)
    assert "ms_per_frame_p95" not in out.columns
