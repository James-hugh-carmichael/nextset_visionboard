import numpy as np
import pandas as pd
import pytest

from nextset.config import AppConfig
from nextset.eval.experiments import run_tracking_experiment
from nextset.pose import save_pose_cache
from nextset.types import FramePoses, PoseDetection

N = 30


def _box(i):
    return np.array([100 + 3 * i, 100, 200 + 3 * i, 300], dtype=np.float32)


def _frames():
    out = []
    for i in range(N):
        b = _box(i)
        kps = np.zeros((17, 3), dtype=np.float32)
        kps[:, 0] = b[0] + 10
        kps[:, 1] = b[1] + 10
        kps[:, 2] = 0.9
        det = PoseDetection(bbox=b, score=0.9, keypoints=kps)
        out.append(FramePoses(frame_idx=i, timestamp=i / 30.0, image_size=(640, 480), detections=[det]))
    return out


@pytest.fixture
def setup(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    save_pose_cache(_frames(), cache / "c1.poses.npz")
    lines = []
    for i in range(N):
        b = _box(i)
        lines.append(f"{i + 1},1,{b[0]},{b[1]},{b[2] - b[0]},{b[3] - b[1]},1,1,1")
    (tmp_path / "gt.txt").write_text("\n".join(lines))
    manifest = pd.DataFrame(
        [
            dict(clip="c1", session="s1", sensor="rgb", condition="bright", split="test",
                 video="c1.mp4", gt_track="gt.txt", gt_gestures=""),
            dict(clip="c2", session="s1", sensor="rgb", condition="bright", split="test",
                 video="c2.mp4", gt_track="", gt_gestures=""),
        ]
    )
    return tmp_path, cache, manifest


def test_runner_on_synthetic_clip(setup):
    tmp_path, cache, manifest = setup
    results = tmp_path / "results"
    df = run_tracking_experiment(
        manifest, ["bytetrack", "ocsort"], AppConfig(),
        base_dir=tmp_path, cache_dir=cache, results_dir=results,
    )
    assert len(df) == 2
    assert {"clip", "tracker", "sensor", "condition", "availability", "id_switches"} <= set(df.columns)
    assert set(df["tracker"]) == {"bytetrack", "ocsort"}
    assert (df["availability"] > 0.5).all()
    assert (df["ms_per_frame_mean"] > 0).all()
    names = sorted(p.name for p in results.iterdir())
    assert len(names) == 3
    assert any(n.endswith("_summary.csv") for n in names)
    assert any(n.endswith("_config.yaml") for n in names)
    assert any(n.startswith("tracking_") and n.endswith(".csv") and "summary" not in n for n in names)
