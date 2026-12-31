"""Hand crops shared by Track B training, Track B prediction and the pipeline (story B-1).

make_crop() follows the organisers' crop recipe (crop_recipe.py in the Track B data,
the function that made the Track B test crops) step by step and uses Pillow for the
resize, so our training crops are made exactly like the test crops:

1. Convert the normalised box to pixels.
2. Enlarge it by 10% of its width on the left and right and 10% of its height on the
   top and bottom, then clip it to the image.
3. Cut the crop.
4. Pad the shorter side with black, centring the crop, until it is square.
5. Resize to 64x64 with Pillow's LANCZOS filter.

Crops come back as BGR uint8 arrays, the same as cv2.imread gives for a saved crop, so
training (make_crop) and trackB/predict.py (reading the organisers' crop files) feed the
same kind of array to the features. Open photos with load_photo() rather than
cv2.imread: Pillow decodes JPEGs the way the organisers' recipe did.

square_window() is Track A's sliding-window cut (pixel box, square around its centre,
padded outside the photo); it is not used for Track B.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

CROP_SIZE = 64
MARGIN = 0.10


def load_photo(path: str | Path):
    """A photo as an RGB Pillow image, decoded as the organisers' recipe decodes it."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _to_pil(image):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return load_photo(image)
    array = np.asarray(image)
    if array.ndim == 2:
        return Image.fromarray(array).convert("RGB")
    if array.ndim == 3 and array.shape[2] == 3:
        return Image.fromarray(np.ascontiguousarray(array[..., ::-1]))  # BGR -> RGB
    raise ValueError(f"expected a grayscale or BGR image, got shape {array.shape}")


def make_crop(image, box: Sequence[float], size: int = CROP_SIZE, margin: float = MARGIN) -> np.ndarray:
    """The organisers' 64x64 hand crop for a normalised [x, y, w, h] box, as a BGR array.

    `image` may be a Pillow image, a path, or a numpy array from cv2 (BGR or grayscale).
    """
    from PIL import Image

    x, y, w, h = (float(v) for v in box)
    if w <= 0 or h <= 0:
        raise ValueError(f"box has no area: {box}")
    pil = _to_pil(image)
    W, H = pil.size
    x0, y0, bw, bh = x * W, y * H, w * W, h * H
    left = max(0.0, x0 - margin * bw)
    top = max(0.0, y0 - margin * bh)
    right = min(float(W), x0 + bw + margin * bw)
    bottom = min(float(H), y0 + bh + margin * bh)
    crop = pil.crop((int(round(left)), int(round(top)), int(round(right)), int(round(bottom))))
    cw, ch = crop.size
    side = max(cw, ch, 1)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(crop, ((side - cw) // 2, (side - ch) // 2))
    rgb = np.asarray(square.resize((size, size), Image.LANCZOS))
    return np.ascontiguousarray(rgb[..., ::-1])  # RGB -> BGR


def square_window(
    image: np.ndarray,
    box: Sequence[float],
    margin: float = 0.0,
    size: int = CROP_SIZE,
    pad_value: int = 0,
) -> np.ndarray:
    """Track A window: cut a pixel (x, y, w, h) box as a square around its centre, resized.

    `margin` grows the box by that fraction of its width/height on each side.
    Parts of the square outside the image are filled with `pad_value`.
    """
    import cv2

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
