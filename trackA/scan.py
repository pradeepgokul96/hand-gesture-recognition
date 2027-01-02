"""Score every 64x64 window of a photo with a linear model (story A-2, reused by A-3).

The photo is shrunk by 1/1.25 per pyramid level and windows move 16 px at each level.
HOG is computed once per level and shared by all its windows, which is far faster than
cutting each window out. The gradients at a window's edge therefore see the pixels next
to it, unlike trackA.features.hog_features on a separately cut window, so the scores are
close but not equal. Never train on features taken from this scan (see trackA.mining).
"""

from __future__ import annotations

import numpy as np

from trackA.features import HOG_PARAMS, WINDOW

SCALE = 1.25
STRIDE = 16
_CELL = HOG_PARAMS["pixels_per_cell"][0]
_BLOCKS = WINDOW // _CELL - HOG_PARAMS["cells_per_block"][0] + 1  # blocks along one side of a window


def scan_windows(gray: np.ndarray, weights: np.ndarray, bias: float) -> tuple[np.ndarray, np.ndarray]:
    """(boxes, scores) of all windows; boxes are (x, y, w, h) in original pixels."""
    import cv2
    from skimage.feature import hog

    height, width = gray.shape
    weights = np.asarray(weights, dtype=np.float32).ravel()
    step = STRIDE // _CELL
    boxes, scores = [np.empty((0, 4))], [np.empty(0, dtype=np.float32)]
    scale = 1.0
    while True:
        level_h, level_w = round(height / scale), round(width / scale)
        if min(level_h, level_w) < WINDOW:
            break
        level = gray
        if scale > 1:
            level = cv2.resize(gray, (level_w, level_h), interpolation=cv2.INTER_AREA)
        blocks = hog(level, feature_vector=False, **HOG_PARAMS).astype(np.float32)
        view = np.lib.stride_tricks.sliding_window_view(blocks, (_BLOCKS, _BLOCKS), axis=(0, 1))[
            ::step, ::step
        ]
        rows, cols = view.shape[:2]
        # same value order as hog_features: block row, block column, cell row, cell column, orientation
        features = view.transpose(0, 1, 5, 6, 2, 3, 4).reshape(rows * cols, -1)
        scores.append(features @ weights + np.float32(bias))
        row, col = np.divmod(np.arange(rows * cols), cols)
        side = np.full(rows * cols, WINDOW * scale)
        boxes.append(np.stack([col * STRIDE * scale, row * STRIDE * scale, side, side], axis=1))
        scale *= SCALE
    return np.concatenate(boxes), np.concatenate(scores)
