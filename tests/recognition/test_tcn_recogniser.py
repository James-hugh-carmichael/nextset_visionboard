from __future__ import annotations

import numpy as np
import torch
from torch import nn

from nextset.config import AppConfig
from nextset.features import FEATURE_DIM
from nextset.recognition.base import make_recogniser
from nextset.recognition.tcn import TCN
from nextset.recognition.tcn_recogniser import TcnRecogniser
from nextset.types import TrackedPose

CLASSES = ["none", "stomp_left", "stomp_right"]
W = 4


class StubModel(nn.Module):
    """Returns scripted class probabilities (as log-probs) one row per call."""

    def __init__(self, script):
        super().__init__()
        self.script = [np.asarray(r, dtype=np.float32) for r in script]
        self.calls = 0

    def forward(self, x):
        row = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return torch.log(torch.from_numpy(row)).unsqueeze(0)


def _pose(track_id=1, x=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5], k[6] = (140 + x, 200, 0.9), (160 + x, 200, 0.9)
    k[11], k[12] = (140 + x, 300, 0.9), (160 + x, 300, 0.9)
    return TrackedPose(track_id, np.array([0, 0, 1, 1.0]), 0.9, k)


def _rec(script, **kw):
    meta = {"classes": CLASSES, "window": W}
    # W-1 warm-up frames never reach the model, so prepend nothing to the script
    return TcnRecogniser.from_model(StubModel(script), meta, **kw)


def _run(rec, n, start=0, dt=0.033):
    out = []
    for i in range(start, start + n):
        out.append(rec.update(_pose(), i * dt))
    return out


N = [0.9, 0.05, 0.05]
L = [0.1, 0.85, 0.05]
R = [0.1, 0.05, 0.85]


def test_no_model_calls_until_window_full():
    rec = _rec([N])
    _run(rec, W - 1)
    assert rec._model.calls == 0
    _run(rec, 1, start=W - 1)
    assert rec._model.calls == 1


def test_single_frame_spike_no_event():
    rec = _rec([N, L, N, N])
    evs = _run(rec, W - 1 + 4)
    assert all(e == [] for e in evs)


def test_two_consecutive_frames_emit_once_at_second_frame():
    rec = _rec([N, L, L, L, L, N])
    evs = _run(rec, W - 1 + 6)
    flat = [(i, e) for i, es in enumerate(evs) for e in es]
    assert len(flat) == 1
    i, e = flat[0]
    assert i == W - 1 + 2  # second above-threshold frame
    assert e.label == "stomp_left"
    assert e.timestamp == i * 0.033
    assert abs(e.confidence - 0.85) < 1e-5


def test_cooldown_respected_and_expires():
    # streak breaks and restarts inside the cooldown -> suppressed; after it -> emitted
    script = [L, L, N, L, L, N, L, L]
    rec = _rec(script, cooldown_s=0.4)
    evs = _run(rec, W - 1 + len(script), dt=0.1)
    times = [e.timestamp for es in evs for e in es]
    # emissions at script idx 1 (t=0.4), idx 4 (t=0.7, in cooldown), idx 7 (t=1.0)
    assert len(times) == 2
    assert abs(times[0] - (W - 1 + 1) * 0.1) < 1e-9
    assert abs(times[1] - (W - 1 + 7) * 0.1) < 1e-9


def test_none_target_resets_streak():
    # contiguous timestamps throughout: no gap-based reset can mask a broken None path
    rec = _rec([L])  # every model call says "left"
    dt = 0.033
    evs = _run(rec, W, dt=dt)  # first model call -> streak of 1
    assert rec._model.calls == 1 and all(e == [] for e in evs)
    assert rec.update(None, W * dt) == []
    resumed = _run(rec, W + 1, start=W + 1, dt=dt)
    # buffer must refill (W frames) then 2 above-threshold frames: event only on the last
    assert all(e == [] for e in resumed[:W])
    assert len(resumed[W]) == 1 and resumed[W][0].label == "stomp_left"


def test_no_window_joined_across_none():
    rec = _rec([N])
    dt = 0.033
    _run(rec, W, dt=dt)
    assert rec._model.calls == 1
    rec.update(None, W * dt)
    _run(rec, W - 1, start=W + 1, dt=dt)
    assert rec._model.calls == 1  # old frames were not reused
    rec.update(_pose(), (2 * W) * dt)
    assert rec._model.calls == 2


def test_both_classes_same_frame_emits_higher():
    both = [0.1, 0.4, 0.5]  # both non-none classes clear a 0.4 threshold
    rec = _rec([both, both], threshold=0.4)
    evs = _run(rec, W + 1)
    flat = [e for es in evs for e in es]
    assert len(flat) == 1 and flat[0].label == "stomp_right"


def test_reset_clears_cooldown():
    rec = _rec([L, L, L, L], cooldown_s=10.0)
    evs = _run(rec, W + 1)
    assert sum(len(e) for e in evs) == 1
    rec.reset()
    evs = _run(rec, W + 1, start=100)
    assert sum(len(e) for e in evs) == 1


def test_make_recogniser_tcn_uses_checkpoint_window(tmp_path):
    model = TCN(FEATURE_DIM, 3, [8, 8], 3, 0.0)
    path = tmp_path / "m.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": CLASSES,
            "window": 12,
            "feature_dim": FEATURE_DIM,
            "channels": [8, 8],
            "kernel": 3,
            "dropout": 0.0,
        },
        path,
    )
    cfg = AppConfig()
    cfg.recogniser.name = "tcn"
    cfg.tcn.model_path = str(path)
    cfg.tcn.window = 32
    rec = make_recogniser(cfg)
    assert isinstance(rec, TcnRecogniser)
    assert rec._buffer.window_size == 12
    assert rec.classes == CLASSES
    for i in range(15):
        rec.update(_pose(), i / 30.0)  # runs real model end to end


def test_checkpoint_feature_settings_win_and_warn_on_mismatch(caplog):
    meta = {"classes": CLASSES, "window": W, "min_kp_conf": 0.5, "max_gap_s": 0.1}
    with caplog.at_level("WARNING"):
        rec = TcnRecogniser.from_model(StubModel([np.array([0.9, 0.05, 0.05])]), meta, min_conf=0.3, max_gap_s=0.2)
    assert "min_kp_conf" in caplog.text and "max_gap_s" in caplog.text
    assert rec._buffer.min_conf == 0.5 and rec._buffer.max_gap_s == 0.1


def test_matching_checkpoint_feature_settings_do_not_warn(caplog):
    meta = {"classes": CLASSES, "window": W, "min_kp_conf": 0.3, "max_gap_s": 0.2}
    with caplog.at_level("WARNING"):
        TcnRecogniser.from_model(StubModel([np.array([0.9, 0.05, 0.05])]), meta, min_conf=0.3, max_gap_s=0.2)
    assert caplog.text == ""
