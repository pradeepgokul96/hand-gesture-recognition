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
# Set these to the exact columns in the Track B sample submission on Kaggle.
CSV_COLUMNS = ["image_id", "label"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the gesture in each hand crop (Track B).")
    parser.add_argument("--input", required=True, type=Path, help="folder of hand crops")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="saved pipeline (.joblib)")
    return parser.parse_args(argv)


def features(crop):
    """Turn one crop into a feature vector: the B-2 baseline until B-3 to B-5 improve it."""
    from trackB.baseline import baseline_features

    return baseline_features(crop)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.exists():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 1

    import csv

    import cv2
    import joblib
    import numpy as np

    model = joblib.load(args.model)
    images = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if images:
        X = np.stack([features(cv2.imread(str(p))) for p in images])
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
