"""Hand crops shared by Track B training, Track B prediction and the pipeline (story B-1).

Training and prediction must call the same function so the classifier always
sees crops made the same way. Before relying on the defaults, compare them with
the organisers' crops (margin, padding, size) and adjust here only.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

CROP_SIZE = 64


def make_crop(
    image: np.ndarray,
    box: Sequence[float],
    margin: float = 0.0,
    size: int = CROP_SIZE,
    pad_value: int = 0,
) -> np.ndarray:
    """Cut (x, y, w, h) out of `image`, pad it to a square and resize to size x size.

    `margin` grows the box by that fraction of its width/height on each side.
    Parts of the box outside the image are filled with `pad_value`.
    """
    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError(f"box has no area: {box}")

    x -= w * margin
    y -= h * margin
    w *= 1 + 2 * margin
    h *= 1 + 2 * margin

    # Square around the box centre so the hand is not stretched.
    side = max(w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(1, int(round(side)))

    img_h, img_w = image.shape[:2]
    out_shape = (s, s) + image.shape[2:]
    square = np.full(out_shape, pad_value, dtype=image.dtype)

    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(img_w, x0 + s), min(img_h, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        square[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]

    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
