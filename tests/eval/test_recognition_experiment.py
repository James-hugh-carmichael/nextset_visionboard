import numpy as np
import pandas as pd
import pytest

from nextset.config import AppConfig
from nextset.eval import experiments
from nextset.eval.experiments import run_recognition_experiment, validate_session_split
from nextset.eval.ground_truth import save_gesture_gt
from nextset.types import GestureEvent, TrackedPose

N = 60  # 2 s at 30 fps


def _targets():
    kps = np.zeros((17, 3), dtype=np.float32)
    box = np.array([0, 0, 10, 10], dtype=np.float32)
    return [
        TrackedPose(track_id=i % 3 + 1, bbox=box, keypoints=kps, score=0.9) if i % 7 else None
        for i in range(N)
    ]


def _ids(targets):
    return [None if t is None else t.track_id for t in targets]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    # clip a: GT at 0.5, 1.0. clip b: GT at 0.5.
    save_gesture_gt([GestureEvent("stomp", 0.5, 1.0), GestureEvent("stomp", 1.0, 1.0)],
                    tmp_path / "a.csv")
    save_gesture_gt([GestureEvent("stomp", 0.5, 1.0)], tmp_path / "b.csv")
    rows = [
        dict(clip="a", session="s2", sensor="rgb", condition="bright", split="test",
             video="a.mp4", gt_track="", gt_gestures="a.csv"),
        dict(clip="b", session="s2", sensor="rgb", condition="bright", split="test",
             video="b.mp4", gt_track="", gt_gestures="b.csv"),
        dict(clip="t", session="s1", sensor="rgb", condition="bright", split="train",
             video="t.mp4", gt_track="", gt_gestures="a.csv"),
    ]
    manifest = pd.DataFrame(rows)

    calls = []
    targets = _targets()
    ts = np.arange(N) / 30.0

    def fake_targets(row, cfg, base_dir, cache_dir):
        calls.append((row["clip"], cfg.tracker.name))
        return targets, ts

    monkeypatch.setattr(experiments, "targets_for_clip", fake_targets)

    seen = {}  # (recogniser name, clip index) -> [(id, ts)]
    instances = []

    class Stub:
        def __init__(self, name):
            self.name = name
            self.idx = len(instances)
            self.log = []
            instances.append(self)

        def update(self, target, timestamp):
            self.log.append((None if target is None else target.track_id, timestamp))
            # "good" finds both gestures on clip a and misses on b; "noisy" adds a false positive
            n = len(self.log)
            if self.name == "good":
                # emit at frame 15 (0.5 s) and 30 (1.0 s) of every clip
                if n in (16, 31):
                    return [GestureEvent("stomp", timestamp, 1.0)]
                return []
            if n == 16:  # noisy: hits first GT, plus 3 spurious later
                return [GestureEvent("stomp", timestamp, 1.0)]
            if self.idx % 2 == 0 and n in (50, 55, 58):  # spurious only on first clip
                return [GestureEvent("stomp", timestamp, 1.0)]
            return []

        def reset(self):
            self.log = []

    def fake_make(cfg):
        return Stub(cfg.recogniser.name)

    monkeypatch.setattr(experiments, "make_recogniser", fake_make)
    return tmp_path, manifest, calls, instances, targets, ts


def test_identical_inputs_and_single_tracking(setup):
    tmp, manifest, calls, instances, targets, ts = setup
    cfg = AppConfig()
    df = run_recognition_experiment(
        manifest, ["good", "noisy"], "ocsort", cfg,
        base_dir=tmp, cache_dir=tmp, results_dir=tmp / "res",
    )
    assert sorted(c[0] for c in calls) == ["a", "b"]  # once per clip, test split only
    assert all(c[1] == "ocsort" for c in calls)
    assert cfg.tracker.name != "x"  # caller cfg untouched
    expected = list(zip(_ids(targets), ts.tolist()))
    assert len(instances) == 4  # fresh instance per clip per recogniser
    for inst in instances:
        assert inst.log == expected
    assert set(df["clip"]) == {"a", "b"}
    assert set(df["recogniser"]) == {"good", "noisy"}
    assert (df["tracker"] == "ocsort").all()
    assert (df["ms_per_frame_mean"] >= 0).all() and "ms_per_frame_p95" in df


def test_pooled_f1_from_summed_counts_and_files(setup):
    tmp, manifest, *_ = setup
    run_recognition_experiment(
        manifest, ["noisy"], "ocsort", AppConfig(),
        base_dir=tmp, cache_dir=tmp, results_dir=tmp / "res",
    )
    files = sorted((tmp / "res").iterdir())
    names = [f.name for f in files]
    assert any(n.startswith("recognition_") and n.endswith("_summary.csv") for n in names)
    assert any(n.endswith("_config.yaml") for n in names)
    per = [f for f in files if f.suffix == ".csv" and "_summary" not in f.name][0]
    detail = pd.read_csv(per)
    summ = pd.read_csv([f for f in files if f.name.endswith("_summary.csv")][0])
    # noisy: clip a -> tp1 fp3 fn1 (F1 1/3); clip b -> tp1 fp0 fn0 (F1 1); mean .667
    assert detail["tp"].tolist() == [1, 1] and detail["fp"].tolist() == [3, 0]
    mean_f1 = detail["f1"].mean()
    row = summ.iloc[0]
    assert (row["tp"], row["fp"], row["fn"]) == (2, 3, 1)
    p, r = 2 / 5, 2 / 3
    assert row["f1"] == pytest.approx(2 * p * r / (p + r))
    assert abs(row["f1"] - mean_f1) > 0.01
    dur = 2 * (N / 30.0 - 1 / 30.0 + 1 / 30.0)
    assert row["false_activations_per_min"] == pytest.approx(3 / (dur / 60))
    assert row["missed"] == 1


def test_validate_session_split():
    clean = pd.DataFrame({"session": ["a", "a", "b"], "split": ["train", "train", "test"]})
    validate_session_split(clean)
    leaked = pd.DataFrame({"session": ["a", "a", "b"], "split": ["train", "test", "test"]})
    with pytest.raises(ValueError, match="a"):
        validate_session_split(leaked)


def test_runner_rejects_leaked_manifest(setup):
    tmp, manifest, *_ = setup
    manifest.loc[0, "session"] = "s1"  # s1 is also train
    with pytest.raises(ValueError, match="s1"):
        run_recognition_experiment(manifest, ["good"], "ocsort", AppConfig(),
                                   base_dir=tmp, cache_dir=tmp, results_dir=tmp / "res")


def test_validate_session_split_whitespace_and_nan():
    leaked = pd.DataFrame({"session": ["gig1", "gig1 "], "split": ["train", "test"]})
    with pytest.raises(ValueError, match="gig1"):
        validate_session_split(leaked)
    spaced_split = pd.DataFrame({"session": ["a", "a"], "split": ["train", "train "]})
    validate_session_split(spaced_split)
    blank = pd.DataFrame({"session": ["a", np.nan, "  "], "split": ["train", "test", "val"]})
    with pytest.raises(ValueError, match="blank session"):
        validate_session_split(blank)


def test_pooled_summary_ms_is_pooled_over_all_frames():
    from nextset.eval.experiments import _pooled_summary

    df = pd.DataFrame(
        [
            dict(clip="a", recogniser="r", tracker="t", tp=1, fp=0, fn=0,
                 ms_per_frame_mean=1.0, ms_per_frame_p95=1.0),
            dict(clip="b", recogniser="r", tracker="t", tp=1, fp=0, fn=0,
                 ms_per_frame_mean=10.0, ms_per_frame_p95=10.0),
        ]
    )
    ms = [1.0] * 3 + [10.0] * 97  # clip a has 3 frames, clip b has 97
    row = _pooled_summary(df, {"r": 60.0}, {"r": []}, {"r": ms}).iloc[0]
    assert row["ms_per_frame_mean"] == pytest.approx(np.mean(ms))
    assert row["ms_per_frame_mean"] != pytest.approx(5.5)  # mean of clip means
    assert row["ms_per_frame_p95"] == pytest.approx(np.percentile(ms, 95))


def test_results_config_records_package_versions(setup):
    tmp, manifest, *_ = setup
    run_recognition_experiment(
        manifest, ["noisy"], "ocsort", AppConfig(),
        base_dir=tmp, cache_dir=tmp, results_dir=tmp / "res",
    )
    cfg_file = next((tmp / "res").glob("*_config.yaml"))
    assert "# numpy:" in cfg_file.read_text(encoding="utf-8")
