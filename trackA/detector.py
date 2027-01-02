"""Sliding-window hand detector with non-maximum suppression (story A-3).

Every window of a photo is scored by trackA.scan.scan_windows (pyramid 1/1.25, 16 px
stride). Overlapping windows are then reduced to the best-scoring one. There is no score
threshold: after hard-negative mining (A-2) most hands score below 0, so callers should
take the top box. A-11 tunes the overlap limit and a threshold.
"""

from __future__ import annotations

import numpy as np

from trackA.scan import scan_windows

NMS_IOU = 0.3


def _iou_with_each(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """common.metrics.iou of one box against many at once; a photo has about 2,900 windows."""
    low = np.maximum(box[:2], boxes[:, :2])
    high = np.minimum(box[:2] + box[2:], boxes[:, :2] + boxes[:, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=1)
    return shared / (box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - shared)


def nms(boxes: np.ndarray, scores: np.ndarray, max_iou: float = NMS_IOU) -> np.ndarray:
    """Indices of the boxes to keep, best score first.

    A box is dropped when its IoU with a better box that was kept is above max_iou.
    """
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order):
        best, rest = order[0], order[1:]
        kept.append(best)
        order = rest[_iou_with_each(boxes[best], boxes[rest]) <= max_iou]
    return np.array(kept, dtype=int)


def detect_hands(gray: np.ndarray, model, max_iou: float = NMS_IOU) -> tuple[np.ndarray, np.ndarray]:
    """(boxes, scores) after NMS, best first; boxes are (x, y, w, h) in original pixels."""
    boxes, scores = scan_windows(gray, model.coef_[0], model.intercept_[0])
    kept = nms(boxes, scores, max_iou)
    return boxes[kept], scores[kept]


def best_box(gray: np.ndarray, model) -> tuple[float, float, float, float] | None:
    """The top-scoring box, or None when the photo is too small to hold a window."""
    boxes, _ = detect_hands(gray, model)
    if len(boxes) == 0:
        return None
    x, y, w, h = (float(v) for v in boxes[0])
    return x, y, w, h
