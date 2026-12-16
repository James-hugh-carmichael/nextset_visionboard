"""Gesture labelling tool: key handling (testable) and the OpenCV window loop."""

from __future__ import annotations

from pathlib import Path

from nextset.eval.ground_truth import save_gesture_gt
from nextset.types import GestureEvent

KEY_LABELS = {"l": "stomp_left", "r": "stomp_right"}


class Annotator:
    """Holds the event list; ``handle_key`` returns the action taken."""

    def __init__(self, events: list[GestureEvent] | None = None) -> None:
        self.events: list[GestureEvent] = list(events or [])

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


def run_annotator(video: Path, out: Path) -> int:
    """Interactive loop. Frames are decoded to memory; keys: , . l r u q."""
    import cv2

    from nextset.sources import VideoFileSource

    frames = [(ts, img) for _, ts, img in VideoFileSource(video)]
    if not frames:
        raise ValueError(f"no frames in {video}")
    ann = Annotator()
    idx = 0
    win = "annotate (, . step | l stomp_left | r stomp_right | u undo | q save+quit)"
    while True:
        ts, img = frames[idx]
        view = img.copy()
        text = f"t={ts:.3f}s  frame {idx + 1}/{len(frames)}  n={len(ann.events)}  last={ann.last_label}"
        cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(0) & 0xFF
        action = ann.handle_key(chr(k) if k < 128 else "", ts)
        if action == "prev":
            idx = max(0, idx - 1)
        elif action == "next":
            idx = min(len(frames) - 1, idx + 1)
        elif action == "save":
            break
    cv2.destroyAllWindows()
    save_gesture_gt(ann.events, out)
    print(f"saved {len(ann.events)} events -> {out}")
    return len(ann.events)
