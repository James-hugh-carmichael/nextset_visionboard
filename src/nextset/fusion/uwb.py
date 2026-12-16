"""UWB position source and floor-to-image homography.

A UWB tag on the guitarist gives an independent floor position (metres). Projected through a
floor homography it becomes a pixel point that ``TargetSelector.select(position_hint=...)``
matches against each track's feet (bbox bottom-centre).

Clock alignment: UWB timestamps MUST be in the same time base (seconds) as the video
timestamps. There is no automatic sync; measure the constant clock difference (e.g. from a
clap/step visible in both) and pass it as ``offset_s`` (added to the UWB timestamps).

Only offline CSV playback is implemented. A live serial reader can implement the same
``.at(timestamp)`` interface later; it is out of scope here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import yaml


class UwbCsvSource:
    """UWB samples from a CSV with columns ``timestamp,x_m,y_m``."""

    def __init__(self, path: Path | str, offset_s: float = 0.0, max_age_s: float = 0.2) -> None:
        df = pd.read_csv(path)
        missing = {"timestamp", "x_m", "y_m"} - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        df = df.sort_values("timestamp", kind="stable")
        self._t = df["timestamp"].to_numpy(dtype=float) + float(offset_s)
        self._xy = df[["x_m", "y_m"]].to_numpy(dtype=float)
        if len(self._t) == 0:
            raise ValueError(f"{path}: no UWB samples")
        self.max_age_s = float(max_age_s)

    def at(self, timestamp: float) -> np.ndarray | None:
        """Linearly interpolated (x_m, y_m), or None if the nearest sample is too old."""
        t = self._t
        i = int(np.searchsorted(t, timestamp))
        nearest = min((abs(timestamp - t[j]) for j in (i - 1, i) if 0 <= j < len(t)))
        if nearest > self.max_age_s:
            return None
        if i == 0:
            return self._xy[0].copy()
        if i == len(t):
            return self._xy[-1].copy()
        t0, t1 = t[i - 1], t[i]
        if t1 == t0:
            return self._xy[i].copy()
        w = (timestamp - t0) / (t1 - t0)
        return (1.0 - w) * self._xy[i - 1] + w * self._xy[i]


class FloorHomography:
    """Floor plane (metres) to image (pixels) homography from 4 taped markers."""

    def __init__(self, matrix: np.ndarray, image_pts: np.ndarray, floor_pts_m: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=float)
        self.image_pts = np.asarray(image_pts, dtype=float)
        self.floor_pts_m = np.asarray(floor_pts_m, dtype=float)

    @classmethod
    def from_points(cls, image_pts, floor_pts_m) -> "FloorHomography":
        img = np.asarray(image_pts, dtype=float)
        floor = np.asarray(floor_pts_m, dtype=float)
        if img.shape != (4, 2) or floor.shape != (4, 2):
            raise ValueError(f"need (4,2) point arrays, got {img.shape} and {floor.shape}")
        m, _ = cv2.findHomography(floor, img, 0)
        if m is None or not np.all(np.isfinite(m)) or abs(np.linalg.det(m)) < 1e-12:
            raise ValueError("degenerate calibration points (homography not found)")
        return cls(m, img, floor)

    def floor_to_image(self, xy_m) -> np.ndarray:
        p = self.matrix @ np.array([float(xy_m[0]), float(xy_m[1]), 1.0])
        return p[:2] / p[2]

    def save(self, path: Path | str) -> None:
        data = {
            "image_pts": self.image_pts.tolist(),
            "floor_pts_m": self.floor_pts_m.tolist(),
        }
        Path(path).write_text(yaml.safe_dump(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "FloorHomography":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_points(data["image_pts"], data["floor_pts_m"])


def make_hint_fn(
    csv: Path | str,
    calibration: Path | str,
    offset_s: float = 0.0,
    max_age_s: float = 0.2,
) -> Callable[[float], np.ndarray | None]:
    """timestamp -> pixel point of the UWB tag on the floor, or None if no fresh sample."""
    source = UwbCsvSource(csv, offset_s, max_age_s)
    homography = FloorHomography.load(calibration)

    def hint(timestamp: float) -> np.ndarray | None:
        xy = source.at(timestamp)
        return None if xy is None else homography.floor_to_image(xy)

    return hint


def make_position_hint(cfg, base_dir: Path | str = ".") -> Callable[[float], np.ndarray | None] | None:
    """Position-hint function from ``cfg.uwb``; None when UWB is disabled."""
    u = cfg.uwb
    if not u.enabled:
        return None
    if not u.csv or not u.calibration:
        raise ValueError("uwb.enabled requires uwb.csv and uwb.calibration")

    def res(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else Path(base_dir) / path

    return make_hint_fn(res(u.csv), res(u.calibration), u.offset_s, u.max_age_s)
