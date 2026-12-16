from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from nextset.config import AppConfig, TcnConfig
from nextset.eval.experiments import targets_for_clip
from nextset.features import FEATURE_DIM, FeatureBuffer, features_from_targets
from nextset.pose import save_pose_cache
from nextset.recognition.tcn import TCN, build_windows, load_tcn, train
from nextset.types import FramePoses, GestureEvent, PoseDetection, TrackedPose

CLASSES = ["none", "stomp_left", "stomp_right"]


def test_output_shape():
    m = TCN(FEATURE_DIM, 3).eval()
    assert m(torch.randn(8, 32, FEATURE_DIM)).shape == (8, 3)
    assert m.forward_all(torch.randn(8, 32, FEATURE_DIM)).shape == (8, 32, 3)


def test_causal():
    torch.manual_seed(0)
    m = TCN(FEATURE_DIM, 3).eval()
    x = torch.randn(4, 32, FEATURE_DIM)
    x2 = x.clone()
    x2[:, 31] += 5.0
    with torch.no_grad():
        a, b = m.forward_all(x), m.forward_all(x2)
    assert torch.allclose(a[:, :31], b[:, :31], atol=1e-6)
    assert not torch.allclose(a[:, 31], b[:, 31])
    with torch.no_grad():  # prefix re-run agrees too
        assert torch.allclose(m.forward_all(x[:, :31]), a[:, :31], atol=1e-5)


def test_build_windows_labels():
    ts = np.arange(60) / 30.0
    feats = np.zeros((60, FEATURE_DIM), dtype=np.float32)
    seg = np.zeros(60, dtype=int)
    X, y = build_windows(feats, ts, seg, [GestureEvent("stomp_left", 1.0, 1.0)], 8, CLASSES)
    assert X.shape == (53, 8, FEATURE_DIM) and X.dtype == np.float32
    t_end = ts[7:]
    expect = np.where((t_end >= 1.0 - 1e-9) & (t_end <= 1.2 + 1e-9), 1, 0)
    assert np.array_equal(y, expect)
    assert y.dtype == np.int64 and y.sum() > 0


def test_build_windows_closest_event_wins_and_unknown_ignored():
    ts = np.arange(60) / 30.0
    feats = np.zeros((60, FEATURE_DIM), dtype=np.float32)
    seg = np.zeros(60, dtype=int)
    gt = [GestureEvent("stomp_left", 1.0, 1.0), GestureEvent("stomp_right", 1.1, 1.0),
          GestureEvent("wave", 0.5, 1.0)]
    _, y = build_windows(feats, ts, seg, gt, 8, CLASSES)
    t_end = ts[7:]
    i = int(np.argmin(np.abs(t_end - 1.15)))
    assert y[i] == 2  # right event (1.1) is closer to ~1.15 than left (1.0)
    assert set(np.unique(y)) <= {0, 1, 2}


def test_build_windows_skips_cross_segment():
    ts = np.arange(40) / 30.0
    feats = np.zeros((40, FEATURE_DIM), dtype=np.float32)
    seg = np.array([0] * 20 + [1] * 20)
    X, _ = build_windows(feats, ts, seg, [], 8, CLASSES)
    assert len(X) == (20 - 7) * 2


def test_overfits_tiny_dataset():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    y = np.array([0, 1, 2] * 7)[:20]
    X = rng.normal(size=(20, 32, FEATURE_DIM)).astype(np.float32)
    X[:, -1, 0] += y * 3.0
    m = TCN(FEATURE_DIM, 3, channels=[16, 16], dropout=0.0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(200):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(xt), yt).backward()
        opt.step()
    m.eval()
    assert (m(xt).argmax(1) == yt).float().mean().item() == 1.0


def _pose(track_id, x=0.0):
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5], k[6] = (140 + x, 200, 0.9), (160 + x, 200, 0.9)
    k[11], k[12] = (140 + x, 300, 0.9), (160 + x, 300, 0.9)
    k[13], k[14] = (140, 400, 0.9), (160, 400, 0.9)
    k[15], k[16] = (140 + 3 * x, 500, 0.9), (160, 500 - x, 0.9)
    return TrackedPose(track_id, np.array([0, 0, 1, 1.0]), 0.9, k)


def test_features_from_targets_parity_with_buffer():
    ids = [1] * 6 + [None] + [1] * 4 + [2] * 4 + [2] * 3
    ts = np.array([i / 30 for i in range(len(ids))])
    ts[-3:] += 1.0  # gap > max_gap_s
    targets = [None if i is None else _pose(i, x=float(n)) for n, i in enumerate(ids)]
    f, t, seg = features_from_targets(targets, ts, 0.2, 0.3)

    buf = FeatureBuffer(window=1000, max_gap_s=0.2, min_conf=0.3)
    rows, rts, segs, cur = [], [], [], 0
    for tg, tt in zip(targets, ts):
        buf.push(tg, float(tt))
        if tg is None:
            continue
        w = buf._rows[-1]
        if len(buf._rows) == 1 and rows:  # fresh start after a reset: new segment
            cur += 1
        rows.append(w)
        rts.append(tt)
        segs.append(cur)
    assert f.shape == (len(rows), FEATURE_DIM)
    assert np.allclose(f, np.stack(rows))
    assert np.allclose(t, rts)
    assert np.array_equal(seg, segs)
    assert len(set(seg)) == 4  # initial, after None, after id change, after gap


def _train_sets(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 8, FEATURE_DIM)).astype(np.float32)
    X[:, -1, 0] += y * 4.0
    return X, y.astype(np.int64)


def test_train_and_checkpoint_roundtrip(tmp_path):
    cfg = TcnConfig(window=8, channels=[8, 8], epochs=4, batch=16, patience=3, lr=1e-2)
    out = tmp_path / "m" / "tcn.pt"
    hist = train([_train_sets(60, 0)], [_train_sets(30, 1)], cfg, out)
    assert len(hist["train_loss"]) == len(hist["val_macro_f1"]) >= 1
    ck = torch.load(out, weights_only=True)
    assert {"state_dict", "classes", "window", "feature_dim", "channels", "kernel", "dropout",
            "val_macro_f1", "epoch"} <= set(ck)
    model, meta = load_tcn(out)
    assert meta["classes"] == CLASSES and meta["window"] == 8
    X, _ = _train_sets(5, 2)
    assert model(torch.from_numpy(X)).shape == (5, 3)


def test_train_empty_val_saves_last(tmp_path):
    cfg = TcnConfig(window=8, channels=[8], epochs=2, batch=16)
    out = tmp_path / "t.pt"
    train([_train_sets(30)], [], cfg, out)
    assert torch.load(out, weights_only=True)["epoch"] == 2


def test_tcn_config_requires_none_first():
    with pytest.raises(ValueError):
        TcnConfig(classes=["stomp_left", "none"])


def test_targets_for_clip(tmp_path):
    def box(i):
        return np.array([100 + 3 * i, 100, 200 + 3 * i, 300], dtype=np.float32)

    frames = []
    for i in range(10):
        dets = []
        for b, s in ((box(i), 0.9), (np.array([400, 100, 450, 150], dtype=np.float32), 0.9)):
            kps = np.zeros((17, 3), dtype=np.float32)
            kps[:, 2] = 0.9
            dets.append(PoseDetection(b, s, kps))
        frames.append(FramePoses(i, i / 30.0, (640, 480), dets))
    cache = tmp_path / "cache"
    save_pose_cache(frames, cache / "c1.poses.npz")
    gt = "\n".join(
        f"{i + 1},1,{box(i)[0]},{box(i)[1]},100,200,1,1,1" for i in range(10)
    )
    (tmp_path / "gt.txt").write_text(gt)
    cfg = AppConfig()
    for gt_track in ("gt.txt", ""):  # with GT init, and largest-detection fallback
        row = pd.Series(dict(clip="c1", video="c1.mp4", gt_track=gt_track))
        targets, ts = targets_for_clip(row, cfg, tmp_path, cache)
        assert len(targets) == len(ts) == 10
        assert np.allclose(ts, [i / 30.0 for i in range(10)])
        got = [t for t in targets if t is not None]
        assert len(got) >= 5
        assert len({t.track_id for t in got}) == 1


def test_cli_train_tcn_smoke(tmp_path, capsys):
    from nextset.cli import main

    n = 90
    frames = []
    for i in range(n):
        b = np.array([100, 100, 200, 300], dtype=np.float32)
        k = np.zeros((17, 3), dtype=np.float32)
        k[:, 2] = 0.9
        k[5], k[6] = (140, 200, 0.9), (160, 200, 0.9)
        k[11], k[12] = (140, 300, 0.9), (160, 300, 0.9)
        k[15], k[16] = (140, 500 - (20 if 40 < i < 46 else 0), 0.9), (160, 500, 0.9)
        frames.append(FramePoses(i, i / 30.0, (640, 480), [PoseDetection(b, 0.9, k)]))
    cache = tmp_path / "cache"
    rows = []
    for name, split in (("a", "train"), ("b", "val")):
        save_pose_cache(frames, cache / f"{name}.poses.npz")
        (tmp_path / f"{name}.csv").write_text("label,timestamp\nstomp_left,1.5\n")
        rows.append(dict(clip=name, session=name, sensor="rgb", condition="x", split=split,
                         video=f"{name}.mp4", gt_track="", gt_gestures=f"{name}.csv"))
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("tcn:\n  window: 8\n  channels: [8]\n  epochs: 2\n  batch: 16\n")
    out = tmp_path / "m.pt"
    rc = main(["train-tcn", "--manifest", str(tmp_path / "manifest.csv"), "--config", str(cfg),
               "--cache-dir", str(cache), "--out", str(out), "--tracker", "ocsort"])
    assert rc == 0 and out.exists() and (tmp_path / "m.pt.history.json").exists()
    assert "class counts" in capsys.readouterr().out
    from nextset.recognition.tcn import load_tcn as _load

    _, meta = _load(out)
    assert meta["tracker"] == "ocsort" and meta["min_kp_conf"] == 0.3 and meta["max_gap_s"] == 0.2


def test_train_stores_extra_meta(tmp_path):
    cfg = TcnConfig(window=8, channels=[8], epochs=1, batch=16, classes=CLASSES)
    out = tmp_path / "m.pt"
    train([_train_sets(30)], [], cfg, out, extra_meta={"tracker": "bytetrack", "min_kp_conf": 0.4, "max_gap_s": 0.1})
    _, meta = load_tcn(out)
    assert meta["tracker"] == "bytetrack" and meta["min_kp_conf"] == pytest.approx(0.4)
