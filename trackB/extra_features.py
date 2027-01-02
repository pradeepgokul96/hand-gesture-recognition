"""LBP, edge and colour-histogram feature blocks (story B-4).

Each takes one 64x64 BGR crop and returns a 1-D float32 vector. The black bars that pad a crop
to a square are not part of the photo, so photo_mask() leaves them out of every count.
Registered in trackB/features.py, so compare_features.py can score them alone or with HOG.
"""

from __future__ import annotations

import numpy as np

SIDE = 64
BAR_LEVEL = 8  # a bar is black, give or take resize ripple
LBP_CODES = 59  # 58 uniform patterns of 8 neighbours + 1 bin for all the others


def photo_mask(crop: np.ndarray) -> np.ndarray:
    """True where the crop shows the photo, False on the black bars at its sides."""
    if crop.shape != (SIDE, SIDE, 3):
        raise ValueError(f"expected a 64x64 BGR crop, got {crop.shape}")
    bright = crop.max(axis=2) > BAR_LEVEL
    mask = np.zeros((SIDE, SIDE), bool)
    rows, cols = np.flatnonzero(bright.any(axis=1)), np.flatnonzero(bright.any(axis=0))
    if len(rows):
        mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = True
    return mask


def _inside(mask: np.ndarray) -> np.ndarray:
    """The mask without its outer pixel ring next to a bar, where the bar makes a false edge."""
    import cv2

    return cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _code_bins() -> np.ndarray:
    """Bin of each 8-bit pattern: uniform ones (at most 2 changes round the circle) get their own."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    uniform = (bits != np.roll(bits, 1, axis=1)).sum(axis=1) <= 2
    bins = np.full(256, LBP_CODES - 1)
    bins[uniform] = np.arange(uniform.sum())
    return bins


CODE_BINS = _code_bins()
NEIGHBOURS = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]  # round the circle


def lbp(crop: np.ndarray) -> np.ndarray:
    """Local binary patterns: 4x4 grid of 16-pixel cells x 59 codes = 944 values.

    A pixel's code says which of its 8 neighbours are at least as bright as it is. Each cell
    holds the share of its photo pixels with each code (all zero if the cell is only bar).
    The real neighbour pixels are compared: skimage's LBP interpolates the diagonal ones, and
    its rounding flips ties in flat areas when only the brightness changes.
    """
    import cv2

    crop = np.asarray(crop)
    mask = _inside(photo_mask(crop))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    padded = np.pad(gray, 1, mode="edge")
    codes = np.zeros((SIDE, SIDE), int)
    for bit, (dy, dx) in enumerate(NEIGHBOURS):
        codes |= (padded[1 + dy : 65 + dy, 1 + dx : 65 + dx] >= gray).astype(int) << bit
    row, col = np.indices(codes.shape) // 16
    place = (row * 4 + col) * LBP_CODES + CODE_BINS[codes]
    counts = np.bincount(place[mask], minlength=16 * LBP_CODES).reshape(16, LBP_CODES)
    return (counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)).astype(np.float32).ravel()


def edges(crop: np.ndarray) -> np.ndarray:
    """Canny edge density: share of edge pixels in a 16x16 grid of 4-pixel cells = 256 values.

    Otsu's threshold on the photo pixels sets the Canny limits, so they follow the lighting.
    """
    import cv2

    crop = np.asarray(crop)
    mask = photo_mask(crop)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if not mask.any():
        return np.zeros(256, np.float32)
    high, _ = cv2.threshold(gray[mask].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found = (cv2.Canny(gray, high / 2, high) > 0) & _inside(mask)
    return found.reshape(16, 4, 16, 4).mean(axis=(1, 3)).astype(np.float32).ravel()


def colour(crop: np.ndarray) -> np.ndarray:
    """Hue, saturation and value histograms of the whole photo area, 16 bins each = 48 values."""
    import cv2

    crop = np.asarray(crop)
    mask = photo_mask(crop)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[mask]
    tops = (180, 256, 256)  # OpenCV stores hue as 0-179
    counts = [np.histogram(hsv[:, i], bins=16, range=(0, top))[0] for i, top in enumerate(tops)]
    return (np.concatenate(counts) / max(len(hsv), 1)).astype(np.float32)


EXTRA_BLOCKS = {"lbp": lbp, "edges": edges, "colour": colour}
