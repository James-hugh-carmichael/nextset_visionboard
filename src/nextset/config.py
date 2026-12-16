from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PoseConfig(_Section):
    weights: str = "yolo26n-pose.pt"
    conf: float = 0.25
    device: str = "cpu"
    imgsz: int = 640


class TrackerConfig(_Section):
    name: Literal["bytetrack", "ocsort", "deepocsort"] = "ocsort"
    reid_weights: str = "osnet_x0_25_msmt17.pt"  # deepocsort only
    device: str = "cpu"  # deepocsort ReID device
    half: bool = False  # deepocsort ReID fp16
    det_thresh: float = 0.5  # min detection conf; identical for all trackers


class TargetConfig(_Section):
    reacquire_gate: float = 0.75
    lost_timeout_s: float = 3.0
    init_iou: float = 0.3


class FeaturesConfig(_Section):
    min_kp_conf: float = 0.3
    window: int = 32
    max_gap_s: float = 0.2


class RecogniserConfig(_Section):
    name: Literal["rules", "tcn"] = "rules"


class RulesConfig(_Section):
    baseline_s: float = 2.0  # window for the grounded-ankle baseline (median)
    lift_thresh: float = 0.15  # torso lengths the ankle must rise above baseline
    land_tol: float = 0.05  # torso lengths from baseline that counts as landed
    min_down_speed: float = 1.5  # torso lengths/s downward speed required
    max_stomp_s: float = 0.6  # max time from lift to landing
    cooldown_s: float = 0.4  # per-side refractory period after an event


class TcnConfig(_Section):
    window: int = 32  # must equal features.window in use
    classes: list[str] = ["none", "stomp_left", "stomp_right"]  # index 0 is always "none"
    channels: list[int] = [64, 64, 64]
    kernel: int = 3
    dropout: float = 0.2
    epochs: int = 50
    lr: float = 1.0e-3
    batch: int = 64
    label_horizon_s: float = 0.2  # window gets a label if an event lies in [t_end - h, t_end]
    patience: int = 10  # early stopping on val macro-F1
    seed: int = 0
    model_path: str = "data/models/tcn.pt"
    threshold: float = 0.7  # online: min class probability
    consecutive: int = 2  # online: frames in a row at/above threshold before emitting
    cooldown_s: float = 0.4  # online: per-class refractory period after an emission
    device: str = "cpu"

    @field_validator("classes")
    @classmethod
    def _none_first(cls, v: list[str]) -> list[str]:
        if not v or v[0] != "none":
            raise ValueError("tcn.classes[0] must be 'none'")
        return v


class MidiConfig(_Section):
    port: str = "loopMIDI Port"


class EvalConfig(_Section):
    match_tolerance_s: float = 0.5


class UwbConfig(_Section):
    enabled: bool = False  # inert unless set
    csv: str = ""  # timestamp,x_m,y_m
    calibration: str = ""  # FloorHomography YAML (4 image + 4 floor points)
    offset_s: float = 0.0  # added to UWB timestamps to align with the video clock
    max_age_s: float = 0.2  # no hint if the nearest UWB sample is older than this


class AppConfig(_Section):
    pose: PoseConfig = PoseConfig()
    tracker: TrackerConfig = TrackerConfig()
    target: TargetConfig = TargetConfig()
    features: FeaturesConfig = FeaturesConfig()
    recogniser: RecogniserConfig = RecogniserConfig()
    rules: RulesConfig = RulesConfig()
    tcn: TcnConfig = TcnConfig()
    midi: MidiConfig = MidiConfig()
    eval: EvalConfig = EvalConfig()
    uwb: UwbConfig = UwbConfig()
    mapping_path: str = "configs/mapping.example.yaml"


def load_config(path: str | Path) -> AppConfig:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppConfig.model_validate(data)
