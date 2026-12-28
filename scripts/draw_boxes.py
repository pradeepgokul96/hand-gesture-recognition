"""Draw annotated boxes on sample images to check they line up (story F-1).

Each image's boxes are converted to pixels with that image's own size.

    python scripts/draw_boxes.py --annotations data/train.csv --images data/images --n 5 --seed 42

Writes <out>/<image_id>.jpg (default outputs/box_check, git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.data import load_course_csv, load_hagrid_json, to_pixels  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
GREEN = (0, 255, 0)


def find_image(image_root: Path, image_id: str) -> Path:
    for path in image_root.rglob(f"{image_id}.*"):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            return path
    raise FileNotFoundError(f"no image for image_id {image_id} under {image_root}")


def draw_boxes(image: np.ndarray, boxes: pd.DataFrame) -> np.ndarray:
    """Copy of `image` with each pixel box drawn in green and labelled."""
    out = image.copy()
    for box in boxes.itertuples():
        x, y, w, h = (round(v) for v in (box.x, box.y, box.w, box.h))
        cv2.rectangle(out, (x, y), (x + w, y + h), GREEN, 2)
        cv2.putText(out, box.label, (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    return out


def load_annotations(paths: list[Path]) -> pd.DataFrame:
    frames = [load_course_csv(p) if p.suffix == ".csv" else load_hagrid_json([p]) for p in paths]
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", nargs="+", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/box_check"))
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    df = load_annotations(args.annotations)
    ids = df["image_id"].drop_duplicates()
    ids = ids.sample(min(args.n, len(ids)), random_state=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for image_id in ids:
        path = find_image(args.images, image_id)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"could not read image {path}")
        height, width = image.shape[:2]
        boxes = to_pixels(df[df["image_id"] == image_id], width, height)
        cv2.imwrite(str(args.out / f"{image_id}.jpg"), draw_boxes(image, boxes))
        print(f"{args.out / f'{image_id}.jpg'}: {len(boxes)} box(es)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
