"""Changed copies of training crops, always cut again from the original photo (story B-9).

flip      the crop mirrored left to right
rotate    the photo turned 10 to 15 degrees either way around the box centre, then cut
jitter    the box moved by up to 10% of its width/height and resized by up to 10%, then cut
combined  one copy with a rotation, a box jitter and (half the time) a flip

perturb() is for testing, not training: it imitates the hidden test photos (small zoom,
slight brightness and contrast change), with or without box jitter on top.

Cutting from the photo matters: a moved box shows new background, and a rotated photo has
real pixels in the corners. Turning or moving the 64x64 crop itself would leave black areas
whose straight edges HOG would pick up. Random numbers depend only on the seed, the kind and
the row, so a copy is the same whatever the order or number of workers.
"""

from __future__ import annotations

import numpy as np

from common.crops import load_photo, make_crop
from common.split import SEED

JITTER = 0.10
ANGLES = (10.0, 15.0)
# The size of the organisers' changes is not published; these ranges are our guess at "small".
ZOOM = (1.0, 1.10)
CONTRAST = (0.85, 1.15)
BRIGHTNESS = (-20.0, 20.0)

KINDS = ("flip", "rotate", "jitter", "combined", "photo", "photo+jitter")


def rng_for(kind: str, row: int, seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng([seed, KINDS.index(kind), row])


def flip(crop: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(crop[:, ::-1])


def jitter_box(box, rng: np.random.Generator, amount: float = JITTER) -> tuple[float, float, float, float]:
    """Move the box centre by up to `amount` of its size and scale both sides by 1 +/- amount."""
    x, y, w, h = box
    dx, dy, ds = rng.uniform(-amount, amount, 3)
    cx, cy = x + w / 2 + dx * w, y + h / 2 + dy * h
    w, h = w * (1 + ds), h * (1 + ds)
    return cx - w / 2, cy - h / 2, w, h


def random_angle(rng: np.random.Generator) -> float:
    return float(rng.uniform(*ANGLES) * rng.choice([-1, 1]))


def rotate_photo(photo: np.ndarray, box, angle: float) -> np.ndarray:
    """Turn the photo around the box centre; the box then still frames the hand.

    Beyond the photo's border the edge pixels are repeated, so no black wedge appears. The box
    keeps its size, so fingertips near a box corner can end up just outside it; make_crop's 10%
    margin takes up most of that.
    """
    import cv2

    height, width = photo.shape[:2]
    x, y, w, h = box
    centre = ((x + w / 2) * width, (y + h / 2) * height)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        photo, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def zoom_photo(photo: np.ndarray, box, zoom: float) -> tuple[np.ndarray, tuple]:
    """Keep 1/zoom of the photo, enlarged to its old size. The window holds the whole box if it can."""
    import cv2

    height, width = photo.shape[:2]
    keep_w, keep_h = round(width / zoom), round(height / zoom)
    x, y, w, h = box

    def start(low: float, size: float, full: int, keep: int) -> int:
        middle = (full - keep) / 2
        shifted = min(max(middle, (low + size) * full - keep), low * full)
        return int(np.clip(round(shifted), 0, full - keep))

    left, top = start(x, w, width, keep_w), start(y, h, height, keep_h)
    window = photo[top : top + keep_h, left : left + keep_w]
    new_box = (
        (x * width - left) / keep_w,
        (y * height - top) / keep_h,
        w * width / keep_w,
        h * height / keep_h,
    )
    return cv2.resize(window, (width, height), interpolation=cv2.INTER_LINEAR), new_box


def relight(photo: np.ndarray, contrast: float, brightness: float) -> np.ndarray:
    changed = (photo.astype(np.float32) - 128) * contrast + 128 + brightness
    return np.clip(np.rint(changed), 0, 255).astype(np.uint8)


def augment(photo: np.ndarray, box, kind: str, rng: np.random.Generator) -> np.ndarray:
    """One changed 64x64 crop of the hand in `box` (normalised x, y, w, h) of a BGR photo."""
    if kind == "flip":
        return flip(make_crop(photo, box))
    if kind == "rotate":
        return make_crop(rotate_photo(photo, box, random_angle(rng)), box)
    if kind == "jitter":
        return make_crop(photo, jitter_box(box, rng))
    if kind == "combined":
        crop = make_crop(rotate_photo(photo, box, random_angle(rng)), jitter_box(box, rng))
        return flip(crop) if rng.random() < 0.5 else crop
    if kind in ("photo", "photo+jitter"):
        return perturb(photo, box, rng, jitter=kind == "photo+jitter")
    raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")


def perturb(photo: np.ndarray, box, rng: np.random.Generator, jitter: bool) -> np.ndarray:
    photo, box = zoom_photo(photo, box, rng.uniform(*ZOOM))
    photo = relight(photo, rng.uniform(*CONTRAST), rng.uniform(*BRIGHTNESS))
    return make_crop(photo, jitter_box(box, rng) if jitter else box)


def augment_file(path, box, kind: str, row: int, seed: int = SEED) -> np.ndarray:
    photo = np.asarray(load_photo(path))[..., ::-1]  # RGB -> BGR
    return augment(np.ascontiguousarray(photo), box, kind, rng_for(kind, row, seed))
