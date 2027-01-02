"""Score the Track A detector on validation people (story A-3).

    python trackA/evaluate_detector.py --annotations data/train.csv --photos data/photos/train

Prints mean IoU (the competition metric), the share of photos at IoU >= 0.5 and >= 0.75,
and the detection time per photo without reading the file. A photo with no box scores 0.
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.data import load_course_csv  # noqa: E402
from common.metrics import mean_iou, share_at_least  # noqa: E402
from common.split import SPLIT_PATH, train_val  # noqa: E402
from trackA.detector import best_box  # noqa: E402
from trackA.features import box_to_pixels  # noqa: E402
from trackA.train_detector import DEFAULT_MODEL, Row, load_photo_gray, sample_rows  # noqa: E402


def _detect(row: Row, photos: Path, model) -> tuple:
    """(predicted box, true box, ms) for one photo; at module level so workers can import it."""
    gray = load_photo_gray(row[0], photos)
    start = time.perf_counter()
    predicted = best_box(gray, model)
    ms = 1000 * (time.perf_counter() - start)
    return predicted, box_to_pixels(row[1:], gray.shape[1], gray.shape[0]), ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n-val", type=int, default=0, help="validation photos to score (0 = all)")
    parser.add_argument("--workers", type=int, default=4, help="processes; use 1 for a clean time per photo")
    args = parser.parse_args(argv)

    import joblib

    model = joblib.load(args.model)
    _, val = train_val(load_course_csv(args.annotations), args.split)
    rows = sample_rows(val, args.n_val or len(val))
    with Pool(args.workers) as pool:
        results = pool.map(partial(_detect, photos=args.photos, model=model), rows)
    predicted, truth, ms = zip(*results, strict=True)
    print(
        f"{len(rows)} validation photos: mean IoU {mean_iou(predicted, truth):.4f}, "
        f"IoU >= 0.5 on {share_at_least(predicted, truth, 0.5):.1%}, "
        f">= 0.75 on {share_at_least(predicted, truth, 0.75):.1%}, {np.mean(ms):.0f} ms per photo"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
