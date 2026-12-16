import numpy as np
import pytest

from nextset.config import FeaturesConfig
from nextset.features import FEATURE_DIM, FeatureBuffer, extract_features
from nextset.types import TrackedPose


def make_kps(conf=0.9):
    kps = np.zeros((17, 3), dtype=np.float64)
    kps[:, 2] = conf
    kps[5] = (90, 100, conf)
    kps[6] = (110, 100, conf)
    kps[11] = (90, 140, conf)
    kps[12] = (110, 140, conf)
    kps[13] = (90, 170, conf)
    kps[14] = (110, 170, conf)
    kps[15] = (90, 200, conf)
    kps[16] = (110, 200, conf)
    return kps


def pose(kps, tid=1):
    return TrackedPose(track_id=tid, bbox=np.array([0, 0, 1, 1], dtype=float), score=0.9, keypoints=kps)


def test_shape_dtype_and_layout():
    f = extract_features(make_kps(), None, 0.0, 0.3)
    assert f.shape == (FEATURE_DIM,) and f.dtype == np.float32
    assert np.all(f[22:30] == 1)
    # torso length = 40; hip centre (100,140); left shoulder (90,100) -> (-0.25,-1)
    np.testing.assert_allclose(f[0:2], [-0.25, -1.0], atol=1e-6)
    np.testing.assert_allclose(f[16:18], [np.pi, np.pi], atol=1e-5)  # straight legs


def test_translation_and_scale_invariant():
    k = make_kps()
    k2 = k.copy()
    k2[:, :2] = k2[:, :2] * 2 + np.array([50, -30])
    np.testing.assert_allclose(
        extract_features(k, None, 0.0, 0.3), extract_features(k2, None, 0.0, 0.3), atol=1e-5
    )


def test_low_conf_ankle_masked():
    prev = make_kps()
    k = make_kps()
    k[15] = (90, 230, 0.1)
    f = extract_features(k, (prev, 0.0), 1 / 30, 0.3)
    assert np.all(np.isfinite(f))
    assert f[12:14].tolist() == [0.0, 0.0]  # left ankle coords
    assert f[18:20].tolist() == [0.0, 0.0]  # left ankle velocity
    assert f[28] == 0 and f[29] == 1
    assert f[16] == 0  # left knee angle needs the ankle
    assert f[17] > 0


def test_velocity_uses_timestamps():
    prev = make_kps()
    k = make_kps()
    k[15, 1] += 4  # 0.1 torso lengths down
    v1 = extract_features(k, (prev, 0.0), 1 / 30, 0.3)[18:20]
    v2 = extract_features(k, (prev, 0.0), 2 / 30, 0.3)[18:20]
    np.testing.assert_allclose(v1, [0.0, 0.1 * 30], atol=1e-4)
    np.testing.assert_allclose(v2, v1 / 2, atol=1e-4)


def test_velocity_zero_without_prev_or_bad_dt():
    k = make_kps()
    assert np.all(extract_features(k, None, 1.0, 0.3)[18:22] == 0)
    assert np.all(extract_features(k, (make_kps(), 1.0), 1.0, 0.3)[18:22] == 0)


def test_masked_core_gives_zero_vector():
    k = make_kps()
    k[11, 2] = 0.0
    f = extract_features(k, None, 0.0, 0.3)
    assert not f.any()
    k = make_kps()
    k[5, 2] = 0.0
    assert not extract_features(k, None, 0.0, 0.3).any()


def test_finite_on_degenerate_inputs():
    cases = [np.zeros((17, 3)), make_kps(0.0), np.full((17, 3), 5.0)]
    k = make_kps()
    k[5:7] = k[11:13]  # zero torso length
    cases.append(k)
    k = make_kps()
    k[13, :2] = k[11, :2]  # zero-length knee vector
    cases.append(k)
    for c in cases:
        f = extract_features(c, (c, 0.0), 0.0, 0.3)
        assert f.shape == (30,) and np.all(np.isfinite(f))
        f = extract_features(c, (make_kps(), 0.0), 0.05, 0.3)
        assert np.all(np.isfinite(f))


def test_buffer_resets_on_absence_and_gap():
    b = FeatureBuffer(window=3, max_gap_s=0.2)
    p = pose(make_kps())
    for i in range(3):
        b.push(p, i * 0.03)
    assert b.window().shape == (3, 30)
    b.push(None, 0.1)
    assert b.window() is None
    for i in range(2):
        b.push(p, 1.0 + i * 0.03)
    assert b.window() is None
    b.push(p, 1.06)
    assert b.window() is not None
    b.push(p, 1.5)  # gap > 0.2 -> reset, current frame is first entry
    assert b.window() is None
    b.push(p, 1.53)
    b.push(p, 1.56)
    assert b.window() is not None


def test_buffer_resets_on_track_change_and_first_velocity_zero():
    b = FeatureBuffer(window=2, max_gap_s=0.2)
    b.push(pose(make_kps(), 1), 0.0)
    k = make_kps()
    k[15, 1] += 8
    b.push(pose(k, 2), 0.03)  # different person -> fresh buffer
    assert b.window() is None
    assert np.all(b._rows[0][18:22] == 0)
    b.push(pose(k, 2), 0.06)
    assert b.window().shape == (2, 30)


def test_buffer_window_slides_and_from_config():
    b = FeatureBuffer.from_config(FeaturesConfig(window=2, max_gap_s=0.2))
    for i in range(5):
        b.push(pose(make_kps()), i * 0.03)
    assert b.window().shape == (2, 30) and b.window().dtype == np.float32
