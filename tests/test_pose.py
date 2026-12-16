import numpy as np
import pytest

from nextset.pose import PoseEstimator, load_pose_cache, save_pose_cache
from nextset.types import FramePoses, PoseDetection


def _det(seed: int) -> PoseDetection:
    rng = np.random.default_rng(seed)
    return PoseDetection(
        bbox=rng.random(4).astype(np.float32),
        score=float(np.float32(rng.random())),
        keypoints=rng.random((17, 3)).astype(np.float32),
    )


def test_cache_roundtrip(tmp_path):
    frames = [
        FramePoses(0, 0.0, (640, 480), []),
        FramePoses(1, 0.033, (640, 480), [_det(1)]),
        FramePoses(5, 0.2, (640, 480), [_det(2), _det(3)]),
    ]
    path = tmp_path / "c.poses.npz"
    save_pose_cache(frames, path)
    out = load_pose_cache(path)
    assert len(out) == 3
    for a, b in zip(frames, out):
        assert a.frame_idx == b.frame_idx
        assert a.timestamp == pytest.approx(b.timestamp)
        assert tuple(a.image_size) == tuple(b.image_size)
        assert len(a.detections) == len(b.detections)
        for da, db in zip(a.detections, b.detections):
            assert np.allclose(da.bbox, db.bbox)
            assert da.score == pytest.approx(db.score)
            assert np.allclose(da.keypoints, db.keypoints)


def test_cache_all_empty(tmp_path):
    path = tmp_path / "e.npz"
    save_pose_cache([FramePoses(0, 0.0, (4, 3), [])], path)
    out = load_pose_cache(path)
    assert out[0].detections == [] and out[0].image_size == (4, 3)


def test_cache_poses_cli_skips_existing(tmp_path, monkeypatch):
    from nextset import cli

    (tmp_path / "v.mp4").write_bytes(b"x")
    (tmp_path / "m.csv").write_text(
        "clip,session,sensor,condition,split,video,gt_track,gt_gestures\n"
        "c1,s,rgb,a,train,v.mp4,,\n"
    )
    out_dir = tmp_path / "cache"
    out_dir.mkdir()
    (out_dir / "c1.poses.npz").write_bytes(b"x")
    called = []
    monkeypatch.setattr(cli, "cache_clip", lambda *a, **k: called.append(1))
    rc = cli.main(["cache-poses", "--manifest", str(tmp_path / "m.csv"),
                   "--out-dir", str(out_dir)])
    assert rc == 0 and called == []


@pytest.mark.slow
def test_estimator_on_blank_image():
    est = PoseEstimator("yolo26n-pose.pt", device="cpu", conf=0.25, imgsz=640)
    fp = est.estimate(3, 0.5, np.zeros((480, 640, 3), np.uint8))
    assert fp.detections == []
    assert fp.image_size == (640, 480) and fp.frame_idx == 3


def _meta(**kw):
    m = {"weights": "yolo26n-pose.pt", "conf": 0.25, "imgsz": 640, "ultralytics": "8.4.0"}
    m.update(kw)
    return m


def test_cache_provenance_roundtrip_and_match(tmp_path):
    from nextset.config import PoseConfig

    path = tmp_path / "m.npz"
    save_pose_cache([FramePoses(0, 0.0, (4, 3), [])], path, _meta())
    assert load_pose_cache(path, PoseConfig())[0].frame_idx == 0


@pytest.mark.parametrize("field,value", [("weights", "other.pt"), ("conf", 0.5), ("imgsz", 960)])
def test_cache_provenance_mismatch_raises(tmp_path, field, value):
    from nextset.config import PoseConfig

    path = tmp_path / "m.npz"
    save_pose_cache([FramePoses(0, 0.0, (4, 3), [])], path, _meta(**{field: value}))
    with pytest.raises(ValueError, match="cache-poses --force"):
        load_pose_cache(path, PoseConfig())


def test_cache_without_metadata_warns_not_fails(tmp_path, caplog):
    from nextset.config import PoseConfig

    path = tmp_path / "old.npz"
    save_pose_cache([FramePoses(0, 0.0, (4, 3), [])], path)
    with caplog.at_level("WARNING"):
        assert len(load_pose_cache(path, PoseConfig())) == 1
    assert "no provenance" in caplog.text


def test_cache_clip_stores_estimator_meta(tmp_path, monkeypatch):
    from nextset import cli

    class Est:
        weights, conf, imgsz = "w.pt", 0.3, 320

    monkeypatch.setattr(cli, "VideoFileSource", lambda v: iter([]))
    out = tmp_path / "c.npz"
    cli.cache_clip(Est(), tmp_path / "v.mp4", out)
    with np.load(out) as z:
        assert str(z["meta_weights"]) == "w.pt" and int(z["meta_imgsz"]) == 320
