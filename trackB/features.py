"""Feature blocks for Track B crops (stories B-3 to B-5).

Every block is a function from one 64x64 BGR crop to a 1-D float32 vector, listed in BLOCKS.
block() computes a block for all cached crops and keeps it as cache/<name>.npy.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from trackB.baseline import baseline_features
from trackB.extra_features import EXTRA_BLOCKS
from trackB.shape_features import shape


def hog(crop: np.ndarray, cell: int) -> np.ndarray:
    """HOG: 9 edge directions, 2x2-cell blocks moved one cell at a time, L2-Hys normalised.

    8-pixel cells give 7 x 7 blocks x 4 cells x 9 = 1764 values; 16-pixel cells give 324.
    """
    import cv2
    from skimage.feature import hog as skimage_hog  # OpenCV 5 no longer has HOGDescriptor

    crop = np.asarray(crop)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.shape != (64, 64):
        raise ValueError(f"expected a 64x64 crop, got {gray.shape}")
    values = skimage_hog(
        gray, orientations=9, pixels_per_cell=(cell, cell), cells_per_block=(2, 2), block_norm="L2-Hys"
    )
    return values.astype(np.float32)


def hog8(crop: np.ndarray) -> np.ndarray:
    return hog(crop, 8)


def hog16(crop: np.ndarray) -> np.ndarray:
    return hog(crop, 16)


BLOCKS = {"pixels": baseline_features, "hog8": hog8, "hog16": hog16}
BLOCKS.update(EXTRA_BLOCKS)  # B-4: lbp, edges, colour
BLOCKS["shape"] = shape  # B-5


def compute(name: str, crops, workers: int = 1) -> np.ndarray:
    if workers > 1 and len(crops) > 2000:
        parts = [crops[i : i + 2000] for i in range(0, len(crops), 2000)]
        with ProcessPoolExecutor(workers) as pool:
            return np.concatenate(list(pool.map(compute, [name] * len(parts), map(np.asarray, parts))))
    return np.stack([BLOCKS[name](crop) for crop in crops])


def block(name: str, crops, cache: Path) -> np.ndarray:
    """The block for all cached crops, computed once. Delete cache/<name>.npy if its code changes."""
    path = Path(cache) / f"{name}.npy"
    if path.exists():
        X = np.load(path, mmap_mode="r")
        if len(X) == len(crops):
            return X
    X = compute(name, crops, workers=6)
    part = path.with_suffix(".part.npy")
    np.save(part, X)
    part.replace(path)
    return X


def combine(names: list[str], crops, cache: Path, rows: np.ndarray) -> np.ndarray:
    """Chosen rows of several blocks, side by side."""
    return np.hstack([np.asarray(block(name, crops, cache)[rows], dtype=np.float32) for name in names])
