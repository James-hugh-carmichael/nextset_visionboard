"""YOLO26 Pose estimator and per-clip pose cache (.npz, no pickle)."""
from __future__ import annotations

import logging
from importlib import metadata
from pathlib import Path

import numpy as np

from nextset.config import PoseConfig
from nextset.types import FramePoses, PoseDetection


log = logging.getLogger(__name__)


def _ultralytics_version() -> str:
    try:
        return metadata.version("ultralytics")
    except metadata.PackageNotFoundError:
        return "unknown"


class PoseEstimator:
    def __init__(self, weights: str, device: str = "cpu", conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.weights = weights
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

    def estimate(self, frame_idx: int, timestamp: float, image: np.ndarray) -> FramePoses:
        h, w = image.shape[:2]
        res = self.model.predict(
            image, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        dets: list[PoseDetection] = []
        if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            conf = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            kps = res.keypoints.data.detach().cpu().numpy().astype(np.float32)
            for b, c, k in zip(xyxy, conf, kps):
                dets.append(PoseDetection(bbox=b, score=float(c), keypoints=k))
        return FramePoses(frame_idx, float(timestamp), (int(w), int(h)), dets)


def save_pose_cache(frames: list[FramePoses], path: Path, meta: dict | None = None) -> None:
    """Write the cache. ``meta`` (weights, conf, imgsz, ultralytics) is stored as provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = np.array([len(f.detections) for f in frames], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    dets = [d for f in frames for d in f.detections]
    np.savez_compressed(
        path,
        frame_idx=np.array([f.frame_idx for f in frames], dtype=np.int64),
        timestamp=np.array([f.timestamp for f in frames], dtype=np.float64),
        image_size=np.array([f.image_size for f in frames], dtype=np.int64).reshape(-1, 2),
        offsets=offsets,
        bbox=np.array([d.bbox for d in dets], dtype=np.float32).reshape(-1, 4),
        score=np.array([d.score for d in dets], dtype=np.float32),
        keypoints=np.array([d.keypoints for d in dets], dtype=np.float32).reshape(-1, 17, 3),
        **{f"meta_{k}": np.array(v) for k, v in (meta or {}).items()},
    )


def pose_meta(est: PoseEstimator) -> dict:
    return {
        "weights": str(est.weights),
        "conf": float(est.conf),
        "imgsz": int(est.imgsz),
        "ultralytics": _ultralytics_version(),
    }


def _check_meta(z, path: Path, expected: PoseConfig) -> None:
    if "meta_weights" not in z.files:
        log.warning("pose cache %s has no provenance metadata; cannot verify it matches the config", path)
        return
    got = {
        "weights": str(z["meta_weights"]),
        "conf": float(z["meta_conf"]),
        "imgsz": int(z["meta_imgsz"]),
    }
    want = {"weights": expected.weights, "conf": float(expected.conf), "imgsz": int(expected.imgsz)}
    bad = [
        f"{k}: cache={got[k]!r} config={want[k]!r}"
        for k in want
        if (not np.isclose(got[k], want[k]) if k == "conf" else got[k] != want[k])
    ]
    if bad:
        raise ValueError(
            f"pose cache {path} was made with different pose settings ({'; '.join(bad)}). "
            "Re-run `nextset cache-poses --force` so all compared runs share one pose config."
        )


def load_pose_cache(path: Path, expected: PoseConfig | None = None) -> list[FramePoses]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if expected is not None:
            _check_meta(z, path, expected)
        idx, ts, size, off = z["frame_idx"], z["timestamp"], z["image_size"], z["offsets"]
        bbox, score, kps = z["bbox"], z["score"], z["keypoints"]
    frames = []
    for i in range(len(idx)):
        dets = [
            PoseDetection(bbox=bbox[j].copy(), score=float(score[j]), keypoints=kps[j].copy())
            for j in range(off[i], off[i + 1])
        ]
        frames.append(
            FramePoses(int(idx[i]), float(ts[i]), (int(size[i][0]), int(size[i][1])), dets)
        )
    return frames
