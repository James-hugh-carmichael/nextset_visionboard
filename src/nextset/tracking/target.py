from __future__ import annotations

import numpy as np

from nextset.config import TargetConfig
from nextset.types import TrackedPose


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _centre(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


class TargetSelector:
    """Picks and holds the one designated guitarist among tracked people.

    Reacquisition policy: once the target is lost (at ``_lost_since``), only tracks
    first seen at or after that moment are candidates. Before ``lost_timeout_s`` they
    must also lie within ``reacquire_gate`` x last target height of the last position;
    after it, any such new track qualifies. A track that coexisted with the target is
    never adopted automatically. ``position_hint`` (UWB) and ``initialise`` override.
    """

    def __init__(
        self,
        reacquire_gate: float = 0.75,
        lost_timeout_s: float = 3.0,
        init_iou: float = 0.3,
    ) -> None:
        self.reacquire_gate = reacquire_gate
        self.lost_timeout_s = lost_timeout_s
        self.init_iou = init_iou
        self._target_id: int | None = None
        self._pending: np.ndarray | None = None
        self._last_bbox: np.ndarray | None = None
        self._lost_since: float | None = None
        self._first_seen: dict[int, float] = {}

    @classmethod
    def from_config(cls, cfg: TargetConfig) -> TargetSelector:
        return cls(cfg.reacquire_gate, cfg.lost_timeout_s, cfg.init_iou)

    @property
    def target_id(self) -> int | None:
        return self._target_id

    def initialise(self, bbox: np.ndarray) -> None:
        self._pending = np.asarray(bbox, dtype=float)
        self._target_id = None
        self._last_bbox = None
        self._lost_since = None

    def _adopt(self, t: TrackedPose) -> TrackedPose:
        self._target_id = t.track_id
        self._last_bbox = np.asarray(t.bbox, dtype=float)
        self._lost_since = None
        self._pending = None
        return t

    def select(
        self,
        tracks: list[TrackedPose],
        timestamp: float,
        position_hint: np.ndarray | None = None,
    ) -> TrackedPose | None:
        for t in tracks:
            self._first_seen.setdefault(t.track_id, timestamp)
        if not tracks:
            self._mark_lost(timestamp)
            return None

        if position_hint is not None:
            hint = np.asarray(position_hint, dtype=float)
            feet = lambda t: np.array([(t.bbox[0] + t.bbox[2]) / 2.0, t.bbox[3]])  # noqa: E731
            return self._adopt(min(tracks, key=lambda t: np.linalg.norm(feet(t) - hint)))

        if self._target_id is None and self._last_bbox is None:
            return self._select_initial(tracks)

        for t in tracks:
            if t.track_id == self._target_id:
                return self._adopt(t)

        self._mark_lost(timestamp)
        assert self._last_bbox is not None and self._lost_since is not None
        last_c = _centre(self._last_bbox)
        height = float(self._last_bbox[3] - self._last_bbox[1])
        timed_out = timestamp - self._lost_since >= self.lost_timeout_s
        # Only tracks born at/after the loss are eligible: a track that coexisted
        # with the target (e.g. a bandmate) is never adopted automatically.
        cands = [t for t in tracks if self._first_seen[t.track_id] >= self._lost_since]
        if not timed_out:
            gate = self.reacquire_gate * height
            cands = [t for t in cands if np.linalg.norm(_centre(t.bbox) - last_c) <= gate]
        if not cands:
            return None
        return self._adopt(min(cands, key=lambda t: np.linalg.norm(_centre(t.bbox) - last_c)))

    def _select_initial(self, tracks: list[TrackedPose]) -> TrackedPose | None:
        if self._pending is None:
            return None
        best = max(tracks, key=lambda t: _iou(self._pending, t.bbox))
        if _iou(self._pending, best.bbox) >= self.init_iou:
            return self._adopt(best)
        return None

    def _mark_lost(self, timestamp: float) -> None:
        if self._lost_since is None and self._last_bbox is not None:
            self._lost_since = timestamp
