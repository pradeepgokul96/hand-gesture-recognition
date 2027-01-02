"""Train the Track A hand classifier with one round of hard-negative mining (story A-2).

    python trackA/train_detector.py --annotations data/train.csv --photos data/photos/train

Takes 5,000 training photos (seed 42) from the saved person split, fits LinearSVC(C=0.01)
on their A-1 windows, scans the same photos for false positives (at most 5 per photo),
adds those as background and fits again. Prints the scores of both models on validation
people and saves the second to trackA/models/detector.joblib for the detector (A-3).
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.data import load_course_csv  # noqa: E402
from common.metrics import iou  # noqa: E402
from common.split import SEED, SPLIT_PATH, train_val  # noqa: E402
from trackA.features import (  # noqa: E402
    NEG_MAX_IOU,
    POS_MARGIN,
    box_to_pixels,
    hog_features,
    positive_window,
    to_gray,
    windows_for_image,
)
from trackA.make_features import image_path  # noqa: E402
from trackA.mining import MAX_PER_PHOTO, hard_negatives  # noqa: E402
from trackA.scan import scan_windows  # noqa: E402

DEFAULT_MODEL = ROOT / "trackA" / "models" / "detector.joblib"
C = 0.01
Row = tuple[str, float, float, float, float]  # image_id and its normalised x, y, w, h


def load_photo_gray(image_id: str, photos: Path) -> np.ndarray:
    import cv2

    image = cv2.imread(str(image_path(photos, image_id)))
    if image is None:
        raise ValueError(f"could not read image for {image_id}")
    return to_gray(image)


def without_margin(box: np.ndarray) -> tuple[float, float, float, float]:
    """Undo the 10% training margin around the box centre, for scoring only (A-5 does it in the detector)."""
    x, y, w, h = (float(v) for v in box)
    new_w, new_h = w / (1 + 2 * POS_MARGIN), h / (1 + 2 * POS_MARGIN)
    return x + (w - new_w) / 2, y + (h - new_h) / 2, new_w, new_h


# ---- one photo each; at module level so worker processes can import them ----


def _windows(row: Row, photos: Path) -> tuple[np.ndarray, np.ndarray]:
    return windows_for_image(load_photo_gray(row[0], photos), row[1:], row[0])


def _mine(row: Row, photos: Path, weights: np.ndarray, bias: float, cap: int) -> np.ndarray:
    gray = load_photo_gray(row[0], photos)
    box_px = box_to_pixels(row[1:], gray.shape[1], gray.shape[0])
    return hard_negatives(gray, box_px, weights, bias, cap)[1]


def _score(row: Row, photos: Path, weights: np.ndarray, bias: float) -> tuple[float, float, float, float]:
    """False positives, whether the hand window scores above 0, IoU of the top window, scan ms."""
    gray = load_photo_gray(row[0], photos)
    box_px = box_to_pixels(row[1:], gray.shape[1], gray.shape[0])
    start = time.perf_counter()
    boxes, scores = scan_windows(gray, weights, bias)
    ms = 1000 * (time.perf_counter() - start)
    false_positives = sum(iou(box, box_px) < NEG_MAX_IOU for box in boxes[scores > 0])
    hand_found = float(hog_features(positive_window(gray, box_px)) @ weights + bias > 0)
    top = without_margin(boxes[scores.argmax()]) if len(scores) else None
    return false_positives, hand_found, iou(top, box_px), ms


# ---- whole subsets ----


def sample_rows(df: pd.DataFrame, n: int) -> list[Row]:
    picked = df.sample(min(n, len(df)), random_state=SEED)
    return list(picked[["image_id", "x", "y", "w", "h"]].itertuples(index=False, name=None))


def fit(X: np.ndarray, y: np.ndarray) -> LinearSVC:
    return LinearSVC(C=C, random_state=SEED).fit(X, y)


def report(name: str, model: LinearSVC, pool, rows: list[Row], photos: Path) -> None:
    score = partial(_score, photos=photos, weights=model.coef_[0], bias=model.intercept_[0])
    false_positives, hand_found, top_iou, ms = np.mean(pool.map(score, rows), axis=0)
    print(
        f"{name}: top-window mean IoU {top_iou:.4f}, {false_positives:.2f} false positives per photo, "
        f"{hand_found:.1%} of hand windows score above 0, scan {ms:.0f} ms per photo "
        f"({len(rows)} validation photos)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--cap", type=int, default=MAX_PER_PHOTO, help="hard negatives kept per photo")
    parser.add_argument("--workers", type=int, default=4, help="processes; the result does not depend on it")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    import joblib

    train, val = train_val(load_course_csv(args.annotations), args.split)
    train_rows, val_rows = sample_rows(train, args.n_train), sample_rows(val, args.n_val)

    with Pool(args.workers) as pool:
        parts = pool.map(partial(_windows, photos=args.photos), train_rows)
        X = np.concatenate([features for features, _ in parts])
        y = np.concatenate([labels for _, labels in parts])
        del parts
        print(f"{len(train_rows)} training photos -> {len(y)} windows", flush=True)
        model = fit(X, y)
        report("before mining", model, pool, val_rows, args.photos)

        mine = partial(
            _mine, photos=args.photos, weights=model.coef_[0], bias=model.intercept_[0], cap=args.cap
        )
        hard = np.concatenate(pool.map(mine, train_rows))
        print(f"mined {len(hard)} hard negatives", flush=True)
        X = np.concatenate([X, hard])
        y = np.concatenate([y, np.zeros(len(hard), dtype=y.dtype)])
        model = fit(X, y)
        report("after mining", model, pool, val_rows, args.photos)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"saved {args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
