from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from nextset.config import AppConfig
    from nextset.types import GestureEvent, TrackedPose


class GestureRecogniser(Protocol):
    def update(self, target: TrackedPose | None, timestamp: float) -> list[GestureEvent]: ...

    def reset(self) -> None: ...


def make_recogniser(cfg: AppConfig) -> GestureRecogniser:
    name = cfg.recogniser.name
    if name == "rules":
        from nextset.recognition.rules import RuleBasedStompRecogniser

        return RuleBasedStompRecogniser(
            cfg.rules, cfg.features.min_kp_conf, cfg.features.max_gap_s
        )
    if name == "tcn":
        from nextset.recognition.tcn_recogniser import TcnRecogniser

        return TcnRecogniser.from_config(cfg)
    raise ValueError(f"unknown recogniser: {name}")
