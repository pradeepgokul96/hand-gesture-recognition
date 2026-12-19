"""Shared evaluation metrics (story F-3).

Every track imports these so that all numbers in the experiment log and the
slides are computed the same way.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score

Box = Sequence[float]  # (x, y, w, h) in pixels, x/y = top-left corner


def iou(box_a: Box | None, box_b: Box | None) -> float:
    """Intersection over Union of two (x, y, w, h) boxes.

    A missing prediction (None) scores 0, matching the competition rule
    that a missed detection counts as IoU 0.
    """
    if box_a is None or box_b is None:
        return 0.0
    ax, ay, aw, ah = (float(v) for v in box_a)
    bx, by, bw, bh = (float(v) for v in box_b)
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0

    inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def mean_iou(predicted: Sequence[Box | None], truth: Sequence[Box]) -> float:
    """Mean IoU over images; predicted[i] may be None for a miss."""
    if len(predicted) != len(truth):
        raise ValueError(f"{len(predicted)} predictions for {len(truth)} ground-truth boxes")
    if len(truth) == 0:
        raise ValueError("no boxes to score")
    return float(np.mean([iou(p, t) for p, t in zip(predicted, truth, strict=True)]))


def share_at_least(predicted: Sequence[Box | None], truth: Sequence[Box], threshold: float) -> float:
    """Share of images whose IoU is at least `threshold` (reported at 0.5 and 0.75)."""
    scores = [iou(p, t) for p, t in zip(predicted, truth, strict=True)]
    return float(np.mean([s >= threshold for s in scores]))


def macro_f1(y_true: Sequence, y_pred: Sequence) -> float:
    """Track B leaderboard metric."""
    return float(f1_score(y_true, y_pred, average="macro"))
