"""Track B entry point the organisers run (story S-1).

    python trackB/predict.py --input <folder of hand crops> --output submission.csv

Rules: load saved models only (never train here), do all preprocessing
inside this script, and write exactly the Kaggle CSV format.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "classifier.joblib"
# Same columns as the Track B sample submission on Kaggle.
CSV_COLUMNS = ["id", "label"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the gesture in each hand crop (Track B).")
    parser.add_argument("--input", required=True, type=Path, help="folder of hand crops")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="saved pipeline (.joblib)")
    return parser.parse_args(argv)


def features(crop):
    """Turn one crop into the 1,764 HOG values the final model was trained on (trackB/train_final.py)."""
    import cv2

    from trackB.features import hog8

    if crop.shape[:2] != (64, 64):  # the organisers' crops are 64x64; HOG needs exactly that
        crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return hog8(crop)


def load_crops(paths):
    """Read every crop. A file we cannot use becomes a black crop, so it still gets a row.

    Returns the crops and how many files were bad.
    """
    import cv2
    import numpy as np

    crops, bad = [], 0
    for path in paths:
        crop = cv2.imread(str(path))  # None when the file is corrupt
        if crop is None or crop.shape[0] != crop.shape[1]:
            reason = "cannot read" if crop is None else "not a square crop:"
            print(f"warning: {reason} {path}; predicting it as a black crop", file=sys.stderr)
            crop = np.zeros((64, 64, 3), dtype=np.uint8)
            bad += 1
        crops.append(crop)
    return crops, bad


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.exists():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 1

    import csv

    import joblib
    import numpy as np

    model = joblib.load(args.model)
    # Names starting with "." are hidden files (macOS "._x.png" metadata), not crops.
    images = sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")
    )
    if images:
        crops, bad = load_crops(images)
        if bad == len(images):
            print(f"no usable crops in {args.input}: is this the right folder?", file=sys.stderr)
            return 1
        X = np.stack([features(crop) for crop in crops])
        labels = model.predict(X)
    else:
        labels = []
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for path, label in zip(images, labels, strict=True):
            writer.writerow([path.stem, label])
    print(f"wrote {len(images)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
