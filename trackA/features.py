"""HOG features for hand and background windows (story A-1).

Positives are the ground-truth box grown by a 10% margin on each side, cut with the
shared common.crops.square_window (square around the centre, padded) and resized to a
64x64 grayscale window. Negatives are random square windows from the same photo that
overlap the hand box with IoU < 0.1. A-5 later shrinks predicted boxes by 1/1.2 to
undo the margin.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np

from common import split
from common.crops import square_window
from common.metrics import iou

WINDOW = 64
POS_MARGIN = 0.10
N_NEGATIVES = 10
NEG_MAX_IOU = 0.1
MIN_NEG_SIDE = 24
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
SEED = split.SEED


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    import cv2

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def box_to_pixels(box: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Normalised (x, y, w, h) from train.csv to pixels for an image of this size."""
    x, y, w, h = (float(v) for v in box)
    return x * width, y * height, w * width, h * height


def hog_features(window: np.ndarray) -> np.ndarray:
    """HOG of one 64x64 grayscale window: 9 orientations, 8x8 cells, 2x2 blocks (1,764 values)."""
    from skimage.feature import hog

    if window.shape[:2] != (WINDOW, WINDOW):
        raise ValueError(f"window must be {WINDOW}x{WINDOW}, got {window.shape[:2]}")
    return hog(window, feature_vector=True, **HOG_PARAMS).astype(np.float32)


def positive_window(gray: np.ndarray, box_px: Sequence[float]) -> np.ndarray:
    """The hand box plus a 10% margin on each side, as a 64x64 window."""
    return square_window(gray, box_px, margin=POS_MARGIN, size=WINDOW)


def window_side(box_px: Sequence[float]) -> float:
    """Side of the square window a positive covers (box plus margin, squared)."""
    _, _, w, h = box_px
    return max(w, h) * (1 + 2 * POS_MARGIN)


def negative_boxes(
    width: int,
    height: int,
    box_px: Sequence[float],
    rng: np.random.Generator,
    n: int = N_NEGATIVES,
    max_iou: float = NEG_MAX_IOU,
    max_tries: int = 50,
) -> list[tuple[float, float, float, float]]:
    """Up to n random square windows with IoU < max_iou against the hand box.

    Sides range from half to twice the positive window, so negatives cover the scales
    the sliding window will search. Fewer than n come back only when the hand fills
    most of the photo.
    """
    longest = min(width, height)
    side_lo = min(max(MIN_NEG_SIDE, 0.5 * window_side(box_px)), longest)
    side_hi = min(max(side_lo, 2.0 * window_side(box_px)), longest)
    boxes: list[tuple[float, float, float, float]] = []
    for _ in range(n * max_tries):
        if len(boxes) == n:
            break
        side = float(rng.uniform(side_lo, side_hi))
        x = float(rng.uniform(0, width - side))
        y = float(rng.uniform(0, height - side))
        candidate = (x, y, side, side)
        if iou(candidate, box_px) < max_iou:
            boxes.append(candidate)
    return boxes


def image_rng(image_id: str) -> np.random.Generator:
    """Generator seeded by SEED and the image ID, so each photo's negatives never change."""
    return np.random.default_rng([SEED, zlib.crc32(image_id.encode("utf-8"))])


def windows_for_image(
    image: np.ndarray, box: Sequence[float], image_id: str, n_negatives: int = N_NEGATIVES
) -> tuple[np.ndarray, np.ndarray]:
    """(features, labels) for one photo: 1 positive then its negatives. `box` is normalised."""
    gray = to_gray(image)
    height, width = gray.shape[:2]
    box_px = box_to_pixels(box, width, height)
    windows = [positive_window(gray, box_px)]
    for neg in negative_boxes(width, height, box_px, image_rng(image_id), n=n_negatives):
        windows.append(square_window(gray, neg, margin=0.0, size=WINDOW))
    features = np.stack([hog_features(w) for w in windows])
    labels = np.zeros(len(windows), dtype=np.int8)
    labels[0] = 1
    return features, labels
