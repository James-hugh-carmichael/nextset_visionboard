"""Gesture labelling tool: key handling (testable) and the OpenCV window loop."""

from __future__ import annotations

import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np

from nextset.eval.ground_truth import load_gesture_gt, save_gesture_gt
from nextset.sources import to_bgr
from nextset.types import GestureEvent

KEY_LABELS = {"l": "stomp_left", "r": "stomp_right"}
# Label convention: left/right is the PERFORMER's own foot, so "stomp_left" is the foot that
# appears on the image RIGHT when the performer faces the camera.
LABEL_CONVENTION = "l = performer's LEFT foot (image right when facing camera), r = performer's RIGHT foot"


class Annotator:
    """Holds the event list; ``handle_key`` returns the action taken."""

    def __init__(self, events: list[GestureEvent] | None = None) -> None:
        self.events: list[GestureEvent] = list(events or [])
        self._initial: list[GestureEvent] = list(self.events)

    @property
    def dirty(self) -> bool:
        """True when the labels differ from those the session started with."""
        return self.events != self._initial

    @property
    def last_label(self) -> str:
        return self.events[-1].label if self.events else ""

    def handle_key(self, key: str, timestamp: float) -> str:
        if key in KEY_LABELS:
            self.events.append(GestureEvent(KEY_LABELS[key], timestamp, 1.0))
            return "add"
        if key == "u":
            if self.events:
                self.events.pop()
            return "undo"
        if key == "q":
            return "save"
        if key == ",":
            return "prev"
        if key == ".":
            return "next"
        return "noop"


class FrameSeeker:
    """On-demand frame access with a bounded LRU cache (never holds the whole video).

    Timestamps come from one grab-only pass (CAP_PROP_POS_MSEC / 1000 after each
    frame), matching ``VideoFileSource``; no images are kept.
    """

    def __init__(self, video: Path, cache_size: int = 32) -> None:
        import cv2

        self._cv2 = cv2
        self.path = Path(video)
        if not self.path.is_file():
            raise FileNotFoundError(f"video not found: {self.path}")
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video: {self.path}")
        self.cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.timestamps: list[float] = []
        while self._cap.grab():
            self.timestamps.append(self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next = 0  # index the capture will decode next

    @property
    def count(self) -> int:
        return len(self.timestamps)

    def get(self, idx: int) -> tuple[float, np.ndarray]:
        if not 0 <= idx < self.count:
            raise IndexError(idx)
        if idx in self._cache:
            self._cache.move_to_end(idx)
        else:
            if idx != self._next:
                self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError(f"could not read frame {idx}")
            self._next = idx + 1
            self._cache[idx] = to_bgr(frame)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return self.timestamps[idx], self._cache[idx]

    def close(self) -> None:
        self._cap.release()


def save_on_exit(ann: Annotator, out: Path) -> bool:
    """Write labels if changed this session (even if now empty); keep a ``.bak``."""
    if not ann.dirty:
        return False
    out = Path(out)
    if out.exists():
        shutil.copyfile(out, out.with_name(out.name + ".bak"))
    save_gesture_gt(ann.events, out)
    return True


def run_annotator(video: Path, out: Path) -> int:
    """Interactive loop; labels are saved on q, window close or Ctrl-C."""
    import cv2

    seeker = FrameSeeker(video)
    if seeker.count == 0:
        seeker.close()
        raise ValueError(f"no frames in {video}")
    ann = Annotator(load_gesture_gt(out) if Path(out).exists() else None)
    idx = 0
    win = "annotate (, . step | l performer-left foot | r performer-right foot | u undo | q save+quit)"
    try:
        while True:
            ts, img = seeker.get(idx)
            view = img.copy()
            text = f"t={ts:.3f}s  frame {idx + 1}/{seeker.count}  n={len(ann.events)}  last={ann.last_label}"
            cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(view, LABEL_CONVENTION, (10, view.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imshow(win, view)
            k = cv2.waitKey(100)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k < 0:
                continue
            action = ann.handle_key(chr(k & 0xFF) if (k & 0xFF) < 128 else "", ts)
            if action == "prev":
                idx = max(0, idx - 1)
            elif action == "next":
                idx = min(seeker.count - 1, idx + 1)
            elif action == "save":
                break
    finally:
        seeker.close()
        cv2.destroyAllWindows()
        if save_on_exit(ann, out):
            print(f"saved {len(ann.events)} events -> {out}")
    return len(ann.events)
