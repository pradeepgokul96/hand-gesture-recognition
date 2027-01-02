"""Hard negatives: background windows the detector wrongly scores as a hand (story A-2)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from common.crops import square_window
from common.metrics import iou
from trackA.features import NEG_MAX_IOU, WINDOW, hog_features
from trackA.scan import scan_windows

MAX_PER_PHOTO = 5


def hard_negatives(
    gray: np.ndarray, box_px: Sequence[float], weights: np.ndarray, bias: float, cap: int = MAX_PER_PHOTO
) -> tuple[np.ndarray, np.ndarray]:
    """(boxes, features) of up to `cap` false positives in one photo, highest score first.

    A false positive scores above 0 with IoU < 0.1 against the hand box. The windows are cut
    out again with the same code as the A-1 training windows: on features taken straight from
    the scan, the model learns how the features were made instead of what a hand looks like.
    """
    boxes, scores = scan_windows(gray, weights, bias)
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] <= 0 or len(kept) == cap:
            break
        if iou(boxes[i], box_px) < NEG_MAX_IOU:
            kept.append(i)
    features = [hog_features(square_window(gray, box, size=WINDOW)) for box in boxes[kept]]
    return boxes[kept], np.array(features, dtype=np.float32).reshape(len(kept), np.size(weights))
