import numpy as np
import pytest

from nextset.config import TrackerConfig
from nextset.tracking.trackers import make_tracker
from nextset.types import FramePoses, PoseDetection

W, H = 640, 480


def _det(x1, y1, x2, y2, score=0.9, seed=0):
    rng = np.random.default_rng(seed)
    kps = rng.uniform(0, 1, (17, 3)).astype(np.float32)
    kps[:, 0] += x1
    kps[:, 1] += y1
    return PoseDetection(
        bbox=np.array([x1, y1, x2, y2], dtype=np.float32), score=score, keypoints=kps
    )


def _frame(i, dets):
    return FramePoses(frame_idx=i, timestamp=i / 30.0, image_size=(W, H), detections=dets)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua


@pytest.mark.parametrize("name", ["bytetrack", "ocsort"])
def test_single_person_keeps_id(name):
    tr = make_tracker(TrackerConfig(name=name))
    ids = []
    for i in range(30):
        out = tr.update(_frame(i, [_det(100 + 5 * i, 100, 200 + 5 * i, 300)]), None)
        if i >= 5:
            assert len(out) == 1
            ids.append(out[0].track_id)
    assert len(set(ids)) == 1
    assert isinstance(ids[0], int)


@pytest.mark.parametrize("name", ["bytetrack", "ocsort"])
def test_keypoints_follow_detection(name):
    tr = make_tracker(TrackerConfig(name=name))
    for i in range(15):
        dets = [
            _det(50 + 3 * i, 100, 150 + 3 * i, 300, seed=1),
            _det(450 - 3 * i, 100, 550 - 3 * i, 300, seed=2),
        ]
        out = tr.update(_frame(i, dets), None)
        if i >= 5:
            assert len(out) == 2
            for t in out:
                match = [d for d in dets if _iou(t.bbox, d.bbox) > 0.9]
                assert len(match) == 1
                assert np.array_equal(t.keypoints, match[0].keypoints)


@pytest.mark.parametrize("name", ["bytetrack", "ocsort"])
def test_empty_frame_returns_list(name):
    tr = make_tracker(TrackerConfig(name=name))
    assert tr.update(_frame(0, []), None) == []


def test_deepocsort_requires_image():
    tr = make_tracker(TrackerConfig(name="deepocsort"))
    with pytest.raises(ValueError, match="image"):
        tr.update(_frame(0, [_det(100, 100, 200, 300)]), None)


@pytest.mark.slow
def test_deepocsort_runs_with_image():
    tr = make_tracker(TrackerConfig(name="deepocsort"))
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)
    ids = []
    for i in range(12):
        out = tr.update(_frame(i, [_det(100 + 5 * i, 100, 200 + 5 * i, 300)]), img)
        if i >= 5:
            assert len(out) == 1
            ids.append(out[0].track_id)
    assert len(set(ids)) == 1
    assert tr.update(_frame(12, []), img) == []


def test_det_thresh_uniform_fast_trackers():
    cfg = dict(det_thresh=0.45)
    for name in ["bytetrack", "ocsort"]:
        tr = make_tracker(TrackerConfig(name=name, **cfg))
        assert tr._impl.det_thresh == 0.45


def test_default_det_thresh_is_half():
    assert TrackerConfig().det_thresh == 0.5


@pytest.mark.slow
def test_det_thresh_uniform_all_three():
    vals = {
        n: make_tracker(TrackerConfig(name=n))._impl.det_thresh
        for n in ["bytetrack", "ocsort", "deepocsort"]
    }
    assert set(vals.values()) == {0.5}, vals


@pytest.mark.parametrize("name", ["bytetrack", "ocsort"])
def test_low_conf_detection_never_tracked(name):
    tr = make_tracker(TrackerConfig(name=name))
    for i in range(15):
        out = tr.update(_frame(i, [_det(100 + 5 * i, 100, 200 + 5 * i, 300, score=0.4)]), None)
        assert out == []
