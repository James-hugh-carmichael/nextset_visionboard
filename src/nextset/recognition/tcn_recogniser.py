"""Online (frame-by-frame) TCN gesture recogniser.

Window length and class names come from the checkpoint so live inference matches
training. A class emits once its probability has been >= ``threshold`` on
``consecutive`` frames in a row (at the timestamp of the last of them), subject
to a per-class cooldown measured from the emission time.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from nextset.features import FeatureBuffer
from nextset.recognition.tcn import load_tcn
from nextset.types import GestureEvent

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torch import nn

    from nextset.config import AppConfig
    from nextset.types import TrackedPose


class TcnRecogniser:
    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.7,
        consecutive: int = 2,
        cooldown_s: float = 0.4,
        device: str = "cpu",
        max_gap_s: float = 0.2,
        min_conf: float = 0.3,
    ):
        model, meta = load_tcn(Path(model_path))
        self._init(model, meta, threshold, consecutive, cooldown_s, device, max_gap_s, min_conf)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        meta: dict,
        *,
        threshold: float = 0.7,
        consecutive: int = 2,
        cooldown_s: float = 0.4,
        device: str = "cpu",
        max_gap_s: float = 0.2,
        min_conf: float = 0.3,
    ) -> TcnRecogniser:
        """Build from an in-memory model + checkpoint metadata (tests, experiments)."""
        self = cls.__new__(cls)
        self._init(model, meta, threshold, consecutive, cooldown_s, device, max_gap_s, min_conf)
        return self

    @classmethod
    def from_config(cls, cfg: AppConfig) -> TcnRecogniser:
        t = cfg.tcn
        return cls(
            Path(t.model_path),
            t.threshold,
            t.consecutive,
            t.cooldown_s,
            t.device,
            cfg.features.max_gap_s,
            cfg.features.min_kp_conf,
        )

    def _init(self, model, meta, threshold, consecutive, cooldown_s, device, max_gap_s, min_conf):
        # The checkpoint's feature settings win: the model was trained with them.
        for key, runtime in (("min_kp_conf", min_conf), ("max_gap_s", max_gap_s)):
            if key in meta and not np.isclose(float(meta[key]), float(runtime)):
                log.warning(
                    "runtime features.%s=%s differs from checkpoint's %s; using the checkpoint's",
                    key, runtime, meta[key],
                )
        min_conf = float(meta.get("min_kp_conf", min_conf))
        max_gap_s = float(meta.get("max_gap_s", max_gap_s))
        self.threshold = threshold
        self.consecutive = consecutive
        self.cooldown_s = cooldown_s
        self.classes: list[str] = list(meta["classes"])
        self._device = torch.device(device)
        self._model = model.to(self._device).eval()
        self._buffer = FeatureBuffer(int(meta["window"]), max_gap_s, min_conf)
        self.reset()

    def reset(self) -> None:
        self._buffer.reset()
        n = len(self.classes)
        self._streak = np.zeros(n, dtype=np.int64)
        self._cooldown_until = np.full(n, -np.inf)

    def update(self, target: TrackedPose | None, timestamp: float) -> list[GestureEvent]:
        self._buffer.push(target, timestamp)
        win = self._buffer.window()
        if win is None:
            self._streak[:] = 0
            return []
        x = torch.from_numpy(win).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            probs = torch.softmax(self._model(x)[0], dim=-1).cpu().numpy()

        above = probs >= self.threshold
        above[0] = False  # class 0 is "none"
        self._streak = np.where(above, self._streak + 1, 0)

        best = -1
        for c in np.flatnonzero(self._streak == self.consecutive):
            if timestamp < self._cooldown_until[c]:
                continue
            if best < 0 or probs[c] > probs[best]:
                best = int(c)
        if best < 0:
            return []
        self._cooldown_until[best] = timestamp + self.cooldown_s
        return [GestureEvent(self.classes[best], timestamp, float(probs[best]))]
