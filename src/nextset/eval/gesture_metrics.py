"""Gesture recogniser metrics: one-to-one greedy matching of predictions to GT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nextset.types import GestureEvent


@dataclass
class GestureResult:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    false_activations_per_min: float
    missed: int
    latency_mean_s: float
    latency_p95_s: float


def match_latencies(
    gt: list[GestureEvent], pred: list[GestureEvent], tolerance_s: float = 0.5
) -> list[float]:
    """Greedy one-to-one matching; returns the latency (pred - gt, s) of each true positive."""
    gts = sorted(gt, key=lambda e: e.timestamp)
    used = [False] * len(gts)
    latencies: list[float] = []
    for p in sorted(pred, key=lambda e: e.timestamp):
        for i, g in enumerate(gts):
            if (
                not used[i]
                and g.label == p.label
                and abs(p.timestamp - g.timestamp) <= tolerance_s
            ):
                used[i] = True
                latencies.append(p.timestamp - g.timestamp)
                break
    return latencies


def compute_gesture_metrics(
    gt: list[GestureEvent],
    pred: list[GestureEvent],
    duration_s: float,
    tolerance_s: float = 0.5,
) -> GestureResult:
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")
    latencies = match_latencies(gt, pred, tolerance_s)
    gts = gt
    tp = len(latencies)
    fp = len(pred) - tp
    fn = len(gts) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return GestureResult(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        false_activations_per_min=float(fp / (duration_s / 60.0)),
        missed=fn,
        latency_mean_s=float(np.mean(latencies)) if tp else 0.0,
        latency_p95_s=float(np.percentile(latencies, 95)) if tp else 0.0,
    )
