"""Prescribed Track B baseline (story B-2).

Each 64x64 crop (BGR, from common.crops.make_crop or an organiser crop file read with
cv2.imread) becomes grayscale, is resized to 28x28 and flattened to 784 values in [0, 1].
The classifier is StandardScaler followed by an RBF SVC with C=1 and gamma='scale'.
"""

from __future__ import annotations

import numpy as np

SIDE = 28
N_TRAIN = 10_000
SVC_PARAMS = {"kernel": "rbf", "C": 1.0, "gamma": "scale"}


def baseline_features(crop: np.ndarray) -> np.ndarray:
    """784 grayscale values in [0, 1] from one crop (BGR or grayscale, any size, padded square)."""
    import cv2

    crop = np.asarray(crop)
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if crop.shape[0] != crop.shape[1]:
        raise ValueError(f"crops are square (padded to 64x64); got {crop.shape[:2]}")
    small = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).ravel()


def baseline_model(seed: int):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return make_pipeline(StandardScaler(), SVC(random_state=seed, **SVC_PARAMS))
