"""YOLO26 Pose estimator and per-clip pose cache (.npz, no pickle)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nextset.types import FramePoses, PoseDetection


class PoseEstimator:
    def __init__(self, weights: str, device: str = "cpu", conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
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


def save_pose_cache(frames: list[FramePoses], path: Path) -> None:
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
    )


def load_pose_cache(path: Path) -> list[FramePoses]:
    with np.load(Path(path), allow_pickle=False) as z:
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
