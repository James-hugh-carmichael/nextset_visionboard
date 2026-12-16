from pathlib import Path

import pytest
from pydantic import ValidationError

from nextset.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_loads():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.pose.weights == "yolo26n-pose.pt"
    assert cfg.tracker.name == "ocsort"
    assert cfg.features.min_kp_conf == 0.3


def test_unknown_tracker_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("tracker: {name: sort9000}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p)
