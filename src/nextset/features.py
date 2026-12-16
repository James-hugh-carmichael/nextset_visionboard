"""Keypoint feature extraction shared by the rule-based and TCN recognisers.

Layout of the 30-d vector:
  [0:16]  normalised (x, y) of joints 5, 6, 11, 12, 13, 14, 15, 16
  [16:18] left/right knee angle (hip-knee-ankle, radians, 0 if masked)
  [18:22] left/right ankle velocity (vx, vy) in torso-lengths/s
  [22:30] per-joint confidence mask for the 8 joints above
Image orientation is kept (y grows downward).
"""
from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from nextset.config import FeaturesConfig
    from nextset.types import TrackedPose

FEATURE_DIM = 30
JOINTS = (5, 6, 11, 12, 13, 14, 15, 16)
_EPS = 1e-6


def _knee_angle(kps: np.ndarray, hip: int, knee: int, ankle: int) -> float:
    a = kps[hip, :2] - kps[knee, :2]
    b = kps[ankle, :2] - kps[knee, :2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < _EPS or nb < _EPS:
        return 0.0
    c = float(np.dot(a, b) / (na * nb))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def extract_features(
    kps: np.ndarray,
    prev: tuple[np.ndarray, float] | None,
    timestamp: float,
    min_conf: float,
) -> np.ndarray:
    out = np.zeros(FEATURE_DIM, dtype=np.float32)
    kps = np.asarray(kps, dtype=np.float64)
    ok = (kps[:, 2] >= min_conf) & np.all(np.isfinite(kps), axis=1)
    if not (ok[5] and ok[6] and ok[11] and ok[12]):
        return out
    hip_c = (kps[11, :2] + kps[12, :2]) / 2
    sh_c = (kps[5, :2] + kps[6, :2]) / 2
    scale = float(np.linalg.norm(sh_c - hip_c))
    if scale < _EPS:
        return out

    for i, j in enumerate(JOINTS):
        if ok[j]:
            out[2 * i : 2 * i + 2] = (kps[j, :2] - hip_c) / scale
            out[22 + i] = 1.0
    for slot, (h, k, a) in enumerate(((11, 13, 15), (12, 14, 16))):
        if ok[h] and ok[k] and ok[a]:
            out[16 + slot] = _knee_angle(kps, h, k, a)

    if prev is not None:
        pk = np.asarray(prev[0], dtype=np.float64)
        dt = timestamp - prev[1]
        if dt > 0:
            p_ok = (pk[:, 2] >= min_conf) & np.all(np.isfinite(pk), axis=1)
            for slot, a in enumerate((15, 16)):
                if ok[a] and p_ok[a]:
                    # current frame's origin/scale for both positions
                    out[18 + 2 * slot : 20 + 2 * slot] = (kps[a, :2] - pk[a, :2]) / scale / dt
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class FeatureBuffer:
    def __init__(self, window: int, max_gap_s: float = 0.2, min_conf: float = 0.3):
        self.window_size = window
        self.max_gap_s = max_gap_s
        self.min_conf = min_conf
        self._rows: deque[np.ndarray] = deque(maxlen=window)
        self._prev: tuple[np.ndarray, float] | None = None
        self._last_t: float | None = None
        self._track_id: int | None = None

    @classmethod
    def from_config(cls, cfg: FeaturesConfig) -> FeatureBuffer:
        return cls(cfg.window, cfg.max_gap_s, cfg.min_kp_conf)

    def reset(self) -> None:
        self._rows.clear()
        self._prev = None
        self._last_t = None
        self._track_id = None

    def push(self, target: TrackedPose | None, timestamp: float) -> None:
        if target is None:
            self.reset()
            return
        if self._last_t is not None and (
            timestamp - self._last_t > self.max_gap_s or target.track_id != self._track_id
        ):
            self.reset()
        kps = np.asarray(target.keypoints)
        self._rows.append(extract_features(kps, self._prev, timestamp, self.min_conf))
        self._prev = (kps.copy(), timestamp)
        self._last_t = timestamp
        self._track_id = target.track_id

    def window(self) -> np.ndarray | None:
        if len(self._rows) < self.window_size:
            return None
        return np.stack(self._rows).astype(np.float32)
