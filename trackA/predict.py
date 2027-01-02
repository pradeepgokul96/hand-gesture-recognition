"""Track A entry point the organisers run (story S-1).

    python trackA/predict.py --input <folder of full images> --output submission.csv

Rules: load saved models only (never train here), do all preprocessing
inside this script, and write exactly the Kaggle CSV format.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "detector.joblib"
# Same columns as the Track A sample submission on Kaggle. Boxes are fractions of the image
# width and height, with (x, y) the top-left corner.
CSV_COLUMNS = ["id", "x", "y", "w", "h"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one hand box per image (Track A).")
    parser.add_argument("--input", required=True, type=Path, help="folder of full RGB images")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="saved detector (.joblib)")
    return parser.parse_args(argv)


def detect(model, image):
    """Return one (x, y, w, h) box in original pixels; main() converts it to fractions.

    Filled in by stories A-3 to A-5.
    """
    from trackA.detector import best_box
    from trackA.features import to_gray

    height, width = image.shape[:2]
    # a photo too small to scan gets the whole photo until A-4 adds the fallback box
    return best_box(to_gray(image), model) or (0, 0, width, height)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.exists():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 1

    import csv

    import cv2
    import joblib

    model = joblib.load(args.model)
    images = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for path in images:
            image = cv2.imread(str(path))
            x, y, w, h = detect(model, image)
            height, width = image.shape[:2]
            writer.writerow([path.stem, x / width, y / height, w / width, h / height])
    print(f"wrote {len(images)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
