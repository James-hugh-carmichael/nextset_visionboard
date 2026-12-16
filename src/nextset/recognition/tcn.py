"""Causal dilated TCN gesture classifier, window dataset builder and training loop."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nextset.features import FEATURE_DIM

if TYPE_CHECKING:
    from nextset.config import TcnConfig
    from nextset.types import GestureEvent

log = logging.getLogger(__name__)
_EPS = 1e-9


class _CausalConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation  # left padding only: output t sees inputs <= t
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class _Block(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.c1 = _CausalConv(c_in, c_out, kernel, dilation)
        self.c2 = _CausalConv(c_out, c_out, kernel, dilation)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.relu(self.c1(x)))
        h = self.drop(F.relu(self.c2(h)))
        return F.relu(h + self.res(x))


class TCN(nn.Module):
    """Class 0 is "none". ``forward`` returns last-timestep logits (B, n_classes)."""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        n_classes: int = 3,
        channels: list[int] | None = None,
        kernel: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        channels = list(channels) if channels is not None else [64, 64, 64]
        blocks, c_prev = [], in_dim
        for i, c in enumerate(channels):
            blocks.append(_Block(c_prev, c, kernel, 2**i, dropout))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(c_prev, n_classes)

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, T, F) -> logits at every timestep (B, T, n_classes)."""
        h = self.blocks(x.transpose(1, 2))
        return self.head(h.transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[:, -1]


def build_windows(
    features: np.ndarray,
    timestamps: np.ndarray,
    segment_ids: np.ndarray,
    gt: list[GestureEvent],
    window: int,
    classes: list[str],
    label_horizon_s: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """One window per end index whose last ``window`` rows share a segment.

    Label c if a GT event of class c has timestamp in [t_end - label_horizon_s, t_end]
    (closest to t_end wins if several classes qualify), else 0.
    """
    idx = {c: i for i, c in enumerate(classes)}
    events: list[tuple[float, int]] = []
    unknown: set[str] = set()
    for e in gt:
        if e.label in idx and idx[e.label] != 0:
            events.append((e.timestamp, idx[e.label]))
        else:
            unknown.add(e.label)
    if unknown:
        log.warning("ignoring GT events with labels not in classes %s: %s", classes, sorted(unknown))
    ev_t = np.array([t for t, _ in events], dtype=float)
    ev_c = np.array([c for _, c in events], dtype=np.int64)

    feats = np.asarray(features, dtype=np.float32)
    ts = np.asarray(timestamps, dtype=float)
    seg = np.asarray(segment_ids)
    xs, ys = [], []
    for end in range(window - 1, len(ts)):
        if seg[end - window + 1] != seg[end]:
            continue
        t_end = ts[end]
        label = 0
        if len(ev_t):
            d = t_end - ev_t
            ok = (d >= -_EPS) & (d <= label_horizon_s + _EPS)
            if ok.any():
                label = int(ev_c[np.where(ok)[0][np.argmin(d[ok])]])
        xs.append(feats[end - window + 1 : end + 1])
        ys.append(label)
    if not xs:
        return np.zeros((0, window, feats.shape[1]), np.float32), np.zeros(0, np.int64)
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.int64)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over classes present in the labels or predictions."""
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def _concat(sets: list[tuple[np.ndarray, np.ndarray]]):
    sets = [(x, y) for x, y in sets if len(y)]
    if not sets:
        return None
    return np.concatenate([x for x, _ in sets]), np.concatenate([y for _, y in sets])


def _predict(model: TCN, X: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i : i + batch])).argmax(1).numpy())
    return np.concatenate(out)


def train(
    train_sets: list[tuple[np.ndarray, np.ndarray]],
    val_sets: list[tuple[np.ndarray, np.ndarray]],
    cfg: TcnConfig,
    out: Path,
    extra_meta: dict | None = None,
) -> dict:
    """Train and save the best checkpoint. ``extra_meta`` (tracker, features settings) is stored in it."""
    tr = _concat(train_sets)
    if tr is None:
        raise ValueError("no training windows")
    Xtr, ytr = tr
    va = _concat(val_sets)
    n_classes = len(cfg.classes)
    feat_dim = int(Xtr.shape[-1])

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    counts = np.maximum(np.bincount(ytr, minlength=n_classes), 1).astype(np.float64)
    weights = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32)

    model = TCN(feat_dim, n_classes, cfg.channels, cfg.kernel, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)

    hist: dict = {"train_loss": [], "val_macro_f1": []}
    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0

    def save(state: dict, f1: float, epoch: int) -> None:
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": state,
                "classes": list(cfg.classes),
                "window": int(cfg.window),
                "feature_dim": feat_dim,
                "channels": [int(c) for c in cfg.channels],
                "kernel": int(cfg.kernel),
                "dropout": float(cfg.dropout),
                "val_macro_f1": float(f1),
                "epoch": int(epoch),
                **(extra_meta or {}),
            },
            out_p,
        )

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(len(yt))
        total = 0.0
        for i in range(0, len(perm), cfg.batch):
            b = torch.from_numpy(perm[i : i + cfg.batch])
            opt.zero_grad()
            loss = F.cross_entropy(model(Xt[b]), yt[b], weight=weights)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        hist["train_loss"].append(total / len(yt))

        if va is None:
            continue
        f1 = macro_f1(va[1], _predict(model, va[0]), n_classes)
        hist["val_macro_f1"].append(f1)
        if f1 > best_f1:
            best_f1, best_epoch, bad = f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if va is None:
        save(model.state_dict(), float("nan"), cfg.epochs)
        hist.update(best_epoch=cfg.epochs, best_val_macro_f1=None)
    else:
        save(best_state, best_f1, best_epoch)
        hist.update(best_epoch=best_epoch, best_val_macro_f1=best_f1)
    return hist


def load_tcn(path: Path) -> tuple[TCN, dict]:
    ck = torch.load(Path(path), weights_only=True)
    model = TCN(
        ck["feature_dim"], len(ck["classes"]), ck["channels"], ck["kernel"], ck["dropout"]
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, {k: v for k, v in ck.items() if k != "state_dict"}
