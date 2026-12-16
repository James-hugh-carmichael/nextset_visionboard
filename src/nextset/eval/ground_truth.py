"""Ground-truth loaders for evaluation (MOT 1.1 target track; gestures added later)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from nextset.types import GestureEvent


def load_target_gt(path: Path, target_id: int = 1) -> dict[int, np.ndarray | None]:
    """Read a MOT 1.1 ``gt.txt`` and return ``frame_idx -> target xyxy | None``.

    Rows are ``frame,id,left,top,width,height,conf/active,class,visibility`` with
    1-based frames; output frame indices are 0-based. The frame range is
    ``0..max frame in the file`` (any id). A frame maps to None when the target
    has no row, or its row has ``active == 0`` or ``visibility == 0``.
    """
    target: dict[int, np.ndarray | None] = {}
    max_frame = 0
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        f = line.split(",")
        frame = int(float(f[0])) - 1
        max_frame = max(max_frame, frame)
        if int(float(f[1])) != target_id:
            continue
        left, top, w, h = (float(v) for v in f[2:6])
        active = float(f[6]) if len(f) > 6 else 1.0
        vis = float(f[8]) if len(f) > 8 else 1.0
        if active == 0 or vis == 0:
            target[frame] = None
        else:
            target[frame] = np.array([left, top, left + w, top + h], dtype=float)
    return {i: target.get(i) for i in range(max_frame + 1)}


def load_gesture_gt(path: Path) -> list[GestureEvent]:
    """Read ``label,timestamp`` CSV (timestamp = impact moment, s); sorted by time."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        events = [GestureEvent(r["label"], float(r["timestamp"]), 1.0) for r in csv.DictReader(f)]
    return sorted(events, key=lambda e: e.timestamp)


def save_gesture_gt(events: list[GestureEvent], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "timestamp"])
        for e in sorted(events, key=lambda e: e.timestamp):
            w.writerow([e.label, f"{e.timestamp:.6f}"])
