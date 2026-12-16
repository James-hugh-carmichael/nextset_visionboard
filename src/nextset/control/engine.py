from __future__ import annotations

import logging

import mido

from nextset.control.mapping import CcAction, MappingConfig, NoteAction, ProgramAction
from nextset.types import GestureEvent, TrackedPose

log = logging.getLogger(__name__)

HIP_L, HIP_R = 11, 12


class ControlEngine:
    def __init__(self, mapping: MappingConfig, min_kp_conf: float = 0.3) -> None:
        self.mapping = mapping
        self.min_kp_conf = min_kp_conf
        self._toggle_state: dict[tuple[int, int], bool] = {}
        self._last_sent: dict[str, float] = {}
        self._pending_off: list[tuple[float, mido.Message]] = []
        self._last_x: int | None = None
        self._warned: set[str] = set()

    def handle(
        self,
        events: list[GestureEvent],
        target: TrackedPose | None,
        image_size: tuple[int, int],
        timestamp: float,
    ) -> list[mido.Message]:
        out = self._due_note_offs(timestamp)
        if target is None:
            return out
        ch = self.mapping.channel
        for e in events:
            action = self.mapping.gestures.get(e.label)
            if action is None:
                if e.label not in self._warned:
                    self._warned.add(e.label)
                    log.info("No mapping for gesture %r; ignoring", e.label)
                continue
            last = self._last_sent.get(e.label)
            if last is not None and timestamp - last < self.mapping.cooldown_s:
                continue
            self._last_sent[e.label] = timestamp
            if isinstance(action, NoteAction):
                # Retrigger before the previous note-off: release it now so the
                # stale off cannot truncate the new note.
                stale = [m for _, m in self._pending_off if m.channel == ch and m.note == action.note]
                if stale:
                    out.extend(stale)
                    self._pending_off = [
                        (t, m) for t, m in self._pending_off if not (m.channel == ch and m.note == action.note)
                    ]
                out.append(mido.Message("note_on", channel=ch, note=action.note, velocity=action.velocity))
                off = mido.Message("note_off", channel=ch, note=action.note, velocity=0)
                self._pending_off.append((timestamp + action.duration_s, off))
            elif isinstance(action, CcAction):
                value = action.value
                if action.toggle:
                    key = (ch, action.control)
                    on = not self._toggle_state.get(key, False)
                    self._toggle_state[key] = on
                    value = action.value if on else 0
                out.append(mido.Message("control_change", channel=ch, control=action.control, value=value))
            elif isinstance(action, ProgramAction):
                out.append(mido.Message("program_change", channel=ch, program=action.program))
        out.extend(self._position(target, image_size))
        return out

    def flush(self) -> list[mido.Message]:
        msgs = [m for _, m in self._pending_off]
        self._pending_off = []
        return msgs

    def _due_note_offs(self, timestamp: float) -> list[mido.Message]:
        due = [m for t, m in self._pending_off if timestamp >= t]
        self._pending_off = [(t, m) for t, m in self._pending_off if timestamp < t]
        return due

    def _position(self, target: TrackedPose, image_size: tuple[int, int]) -> list[mido.Message]:
        pos = self.mapping.position
        if pos is None:
            return []
        w = image_size[0]
        kp = target.keypoints
        if kp[HIP_L, 2] >= self.min_kp_conf and kp[HIP_R, 2] >= self.min_kp_conf:
            x = float((kp[HIP_L, 0] + kp[HIP_R, 0]) / 2)
        else:
            x = float((target.bbox[0] + target.bbox[2]) / 2)
        value = round(min(max(x / w, 0.0), 1.0) * 127)
        if self._last_x is not None and abs(value - self._last_x) < pos.x_cc.min_delta:
            return []
        self._last_x = value
        return [mido.Message("control_change", channel=self.mapping.channel, control=pos.x_cc.control, value=value)]
