"""Shape features from the hand outline (story B-5).

Skin mask (threshold on YCrCb colour, then morphology) -> largest contour -> 9 values:
7 log-Hu moments, solidity (contour area / convex hull area) and the number of deep
convexity defects (gaps between fingers, a rough finger count).
A crop with no usable mask gives 9 zeros, which no real outline can give (its solidity is above 0).
"""

from __future__ import annotations

import numpy as np

# Common fixed skin range: (Y, Cr, Cb). Any brightness; black padding has Cr = Cb = 128, so it stays out.
SKIN_LOW, SKIN_HIGH = (0, 133, 77), (255, 173, 127)
MIN_AREA = 0.02  # a contour smaller than this part of the crop is noise, not a hand
MIN_DEPTH = 5.0  # pixels between the hull and the bottom of a gap between fingers
N_VALUES = 9


def skin_mask(crop: np.ndarray, adaptive: bool = True) -> np.ndarray:
    """0/255 mask of skin-coloured pixels; opening removes specks, closing fills small holes.

    adaptive=False is the usual fixed Cr/Cb range. adaptive=True splits each crop at its own Cr
    (redness) level with Otsu's method, so a warm wall or a colour cast moves the threshold too.
    """
    import cv2

    crop = np.asarray(crop)
    if crop.shape != (64, 64, 3):
        raise ValueError(f"expected a 64x64 colour crop, got {crop.shape}")
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    photo = crop.any(axis=2)  # False on the black padding
    if not adaptive:
        mask, close = cv2.inRange(ycrcb, SKIN_LOW, SKIN_HIGH), 5
    elif photo.any():
        cr = ycrcb[..., 1]
        level, _ = cv2.threshold(cr[photo].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask, close = ((cr > level) & photo).astype(np.uint8) * 255, 3
    else:
        return np.zeros((64, 64), np.uint8)
    for step, size in ((cv2.MORPH_OPEN, 3), (cv2.MORPH_CLOSE, close)):
        mask = cv2.morphologyEx(mask, step, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return mask


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    """Outline of the biggest blob, or None when there is no blob of at least MIN_AREA."""
    import cv2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = max(contours, key=cv2.contourArea, default=None)
    if best is None or cv2.contourArea(best) < MIN_AREA * mask.size:
        return None
    return best


def count_defects(contour: np.ndarray) -> int:
    """Gaps between outline and convex hull that are at least MIN_DEPTH pixels deep."""
    import cv2

    try:
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
    except cv2.error:  # OpenCV refuses some outlines that touch themselves
        return 0
    if defects is None:
        return 0
    return int((defects.reshape(-1, 4)[:, 3] / 256.0 >= MIN_DEPTH).sum())  # depth is stored x 256


def shape(crop: np.ndarray, adaptive: bool = True) -> np.ndarray:
    import cv2

    contour = largest_contour(skin_mask(crop, adaptive))
    if contour is None:
        return np.zeros(N_VALUES, np.float32)
    hu = cv2.HuMoments(cv2.moments(contour)).ravel()
    log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)  # the raw moments differ by many powers of ten
    solidity = cv2.contourArea(contour) / cv2.contourArea(cv2.convexHull(contour))
    return np.array([*log_hu, solidity, count_defects(contour)], np.float32)
