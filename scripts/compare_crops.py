"""Compare common.crops.make_crop with the organisers' crop recipe (story B-1).

    python scripts/compare_crops.py --recipe data/crop_recipe.py \
        --annotations data/train.csv --photos data/photos/train --n 20

The recipe file comes with the Track B data on Kaggle; keep it in data/ (git-ignored).
For each of --n photos (seed 42) it makes the crop both ways and reports how many
match pixel for pixel. Without --photos it uses random synthetic photos instead.
Each photo is also cropped after opening it with cv2.imread, to show whether the JPEG
decoder makes a difference (use common.crops.load_photo to avoid it).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.crops import load_photo, make_crop  # noqa: E402
from common.split import SEED  # noqa: E402


def load_recipe(path: Path):
    spec = importlib.util.spec_from_file_location("organiser_crop_recipe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_crop


def synthetic_samples(n: int, folder: Path) -> list[tuple[Path, tuple[float, float, float, float]]]:
    """n random JPEG photos (shorter side 512) with boxes, some touching the edges."""
    import cv2

    rng = np.random.default_rng(SEED)
    samples = []
    for i in range(n):
        long_side = int(rng.integers(512, 912))
        shape = (long_side, 512, 3) if i % 2 else (512, long_side, 3)
        photo = rng.integers(0, 256, size=shape, dtype=np.uint8)
        photo = cv2.GaussianBlur(photo, (7, 7), 0)
        w, h = float(rng.uniform(0.03, 0.4)), float(rng.uniform(0.03, 0.4))
        x, y = float(rng.uniform(0, 1 - w)), float(rng.uniform(0, 1 - h))
        if i % 5 == 0:
            x, y = 0.0, 1 - h  # touching the left and bottom edges
        path = folder / f"synthetic_{i}.jpg"
        cv2.imwrite(str(path), photo)
        samples.append((path, (x, y, w, h)))
    return samples


def real_samples(annotations: Path, photos: Path, n: int):
    from common.data import load_course_csv

    df = load_course_csv(annotations).sample(n, random_state=SEED)
    out = []
    for row in df.itertuples(index=False):
        matches = [
            p for p in photos.rglob(f"{row.image_id}.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if not matches:
            raise FileNotFoundError(f"no photo for {row.image_id} under {photos}")
        out.append((matches[0], (row.x, row.y, row.w, row.h)))
    return out


def compare(recipe, samples) -> dict[str, int]:
    import cv2

    same, same_cv2, worst, worst_cv2 = 0, 0, 0, 0
    for path, box in samples:
        reference = np.asarray(recipe(load_photo(path), box))[..., ::-1]  # RGB -> BGR
        ours = make_crop(load_photo(path), box)
        via_cv2 = make_crop(cv2.imread(str(path)), box)
        diff = int(np.abs(ours.astype(int) - reference.astype(int)).max())
        diff_cv2 = int(np.abs(via_cv2.astype(int) - reference.astype(int)).max())
        same += diff == 0
        same_cv2 += diff_cv2 == 0
        worst, worst_cv2 = max(worst, diff), max(worst_cv2, diff_cv2)
    return {
        "samples": len(samples),
        "identical": same,
        "max_abs_diff": worst,
        "identical_when_opened_with_cv2": same_cv2,
        "max_abs_diff_when_opened_with_cv2": worst_cv2,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args(argv)

    recipe = load_recipe(args.recipe)
    with tempfile.TemporaryDirectory() as tmp:
        if args.photos and args.annotations:
            samples, kind = real_samples(args.annotations, args.photos, args.n), "course photos"
        else:
            samples, kind = synthetic_samples(args.n, Path(tmp)), "synthetic photos"
        result = compare(recipe, samples)
    print(f"{kind}: " + ", ".join(f"{k} {v}" for k, v in result.items()))
    return 0 if result["identical"] == result["samples"] else 1


if __name__ == "__main__":
    sys.exit(main())
