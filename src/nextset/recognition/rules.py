"""Rule-based stomp recogniser (baseline for the TCN comparison).

Per side a state machine GROUNDED -> LIFTED -> GROUNDED runs on the normalised
ankle y (image y grows downward, so a raised foot has a *smaller* y) and the
ankle's vertical velocity (positive = moving down) from `extract_features`.

Landing is one-sided: `land_tol` is how far *above* baseline (in torso lengths)
the ankle may still be and count as landed, i.e. landed when
y >= baseline - land_tol. Overshooting below the baseline also counts, because a
fast stomp can move more than the tolerance in a single frame.
"""
from __future__ import annotations

from collections import deque
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from nextset.features import extract_features
from nextset.types import GestureEvent

if TYPE_CHECKING:
    from nextset.config import RulesConfig
    from nextset.types import TrackedPose

_MIN_BASELINE_SAMPLES = 3
# (label, y index, vy index, mask index) into the 30-d feature vector
_SIDES = (
    ("stomp_left", 13, 19, 28),
    ("stomp_right", 15, 21, 29),
)


class _Side:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.baseline: deque[tuple[float, float]] = deque()
        self.clear_state()
        self.cooldown_until = float("-inf")

    def clear_state(self) -> None:
        self.lifted = False
        self.lift_t = 0.0
        self.fast_seen = False
        self.timed_out = False  # lifted too long: ignore until the foot is back down


class RuleBasedStompRecogniser:
    def __init__(self, cfg: RulesConfig, min_conf: float = 0.3, max_gap_s: float = 0.2):
        self.cfg = cfg
        self.min_conf = min_conf
        self.max_gap_s = max_gap_s
        self.reset()

    def reset(self) -> None:
        self._sides = [_Side(), _Side()]
        self._prev: tuple[np.ndarray, float] | None = None
        self._last_t: float | None = None
        self._track_id: int | None = None

    def _reset_tracking(self) -> None:
        # keep cooldowns so a lost frame cannot be used to retrigger
        for s in self._sides:
            s.baseline.clear()
            s.clear_state()
        self._prev = None

    def update(self, target: TrackedPose | None, timestamp: float) -> list[GestureEvent]:
        if target is None:
            self._reset_tracking()
            self._last_t = None
            self._track_id = None
            return []
        if self._track_id is not None and target.track_id != self._track_id:
            self._reset_tracking()
        elif self._last_t is not None and timestamp - self._last_t > self.max_gap_s:
            self._reset_tracking()
        self._track_id = target.track_id
        self._last_t = timestamp

        kps = np.asarray(target.keypoints, dtype=np.float64)
        feats = extract_features(kps, self._prev, timestamp, self.min_conf)
        self._prev = (kps, timestamp)

        events: list[GestureEvent] = []
        for side, (label, iy, ivy, imask) in zip(self._sides, _SIDES):
            if feats[imask] < 0.5:  # ankle (or hips/shoulders) masked
                side.clear_state()
                side.baseline.clear()
                continue
            ev = self._step(side, label, float(feats[iy]), float(feats[ivy]), timestamp)
            if ev is not None:
                events.append(ev)
        return events

    def _step(
        self, side: _Side, label: str, y: float, vy: float, t: float
    ) -> GestureEvent | None:
        cfg = self.cfg
        while side.baseline and side.baseline[0][0] < t - cfg.baseline_s:
            side.baseline.popleft()
        base = (
            median(v for _, v in side.baseline)
            if len(side.baseline) >= _MIN_BASELINE_SAMPLES
            else None
        )

        if not side.lifted:
            if side.timed_out:
                if base is None or y >= base - cfg.lift_thresh:
                    side.timed_out = False
                return None
            if base is not None and y < base - cfg.lift_thresh:
                side.lifted = True
                side.lift_t = t
                side.fast_seen = vy >= cfg.min_down_speed
            else:
                side.baseline.append((t, y))
            return None

        # LIFTED
        if base is None:  # baseline expired while lifted
            side.clear_state()
            return None
        if t - side.lift_t > cfg.max_stomp_s:
            side.clear_state()
            side.timed_out = True
            return None
        if vy >= cfg.min_down_speed:
            side.fast_seen = True
        if y >= base - cfg.land_tol:
            fast = side.fast_seen
            side.clear_state()
            if fast and t >= side.cooldown_until:
                side.cooldown_until = t + cfg.cooldown_s
                return GestureEvent(label, t, 1.0)
        return None
