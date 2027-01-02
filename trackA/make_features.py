"""Cache HOG features for Track A training and validation (story A-1).

    python trackA/make_features.py --annotations data/train.csv --images data/photos/train

Uses the saved person split (splits/person_split.csv). Writes, per subset, to --out
(default cache/trackA, git-ignored): <subset>_X.npy (float32 HOG rows), <subset>_y.npy
(1 = hand, 0 = background) and <subset>_image_ids.csv (the photo each row came from).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.data import load_course_csv  # noqa: E402
from common.split import SEED, SPLIT_PATH, train_val  # noqa: E402
from trackA.features import N_NEGATIVES, windows_for_image  # noqa: E402

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def image_path(root: Path, image_id: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        path = root / f"{image_id}{suffix}"
        if path.exists():
            return path
    for path in root.rglob(f"{image_id}.*"):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            return path
    raise FileNotFoundError(f"no image for image_id {image_id} under {root}")


def build(
    df: pd.DataFrame, images: Path, n_negatives: int = N_NEGATIVES
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features for every photo, written into one preallocated array so memory stays near the final size."""
    import cv2

    rows = len(df) * (1 + n_negatives)
    X = y = None
    ids: list[str] = []
    n = 0
    for row in df.itertuples(index=False):
        image = cv2.imread(str(image_path(images, row.image_id)))
        if image is None:
            raise ValueError(f"could not read image for {row.image_id}")
        feats, labels = windows_for_image(image, (row.x, row.y, row.w, row.h), row.image_id, n_negatives)
        if X is None:
            X = np.empty((rows, feats.shape[1]), dtype=np.float32)
            y = np.empty(rows, dtype=np.int8)
        X[n : n + len(labels)] = feats
        y[n : n + len(labels)] = labels
        ids.extend([row.image_id] * len(labels))
        n += len(labels)
    if X is None:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int8), ids
    return X[:n], y[:n], ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--out", type=Path, default=Path("cache/trackA"))
    parser.add_argument("--limit", type=int, default=0, help="photos per subset, for a quick run (0 = all)")
    parser.add_argument("--negatives", type=int, default=N_NEGATIVES)
    args = parser.parse_args(argv)

    df = load_course_csv(args.annotations)
    train, val = train_val(df, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("val", val)):
        if args.limit and args.limit < len(subset):
            subset = subset.sample(args.limit, random_state=SEED)
        start = time.perf_counter()
        X, y, ids = build(subset, args.images, args.negatives)
        ms = 1000 * (time.perf_counter() - start) / max(len(subset), 1)
        np.save(args.out / f"{name}_X.npy", X)
        np.save(args.out / f"{name}_y.npy", y)
        pd.Series(ids, name="image_id").to_csv(args.out / f"{name}_image_ids.csv", index=False)
        print(
            f"{name}: {len(subset)} photos -> {int(y.sum())} positives, {int((y == 0).sum())} negatives, "
            f"{X.shape[1]} features, {ms:.1f} ms per photo"
        )
    print(f"wrote {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
