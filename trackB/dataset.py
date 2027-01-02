"""All training crops, cut once and cached (story B-3); every later Track B story loads them here.

    python trackB/dataset.py --annotations data/train.csv --photos data/photos/train --cache cache

Writes cache/crops.npy (one 64x64 BGR crop per row, from common.crops.make_crop) and
cache/rows.csv (the matching annotation rows). Both stay out of git.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.crops import CROP_SIZE, load_photo, make_crop  # noqa: E402
from common.data import load_course_csv  # noqa: E402
from common.split import SEED, SPLIT_PATH, load_split, train_val  # noqa: E402

CROPS, ROWS = "crops.npy", "rows.csv"


def _cut(job) -> np.ndarray:
    path, box = job
    return make_crop(load_photo(path), box)


def build_cache(annotations: Path, photos: Path, cache: Path, workers: int = 6) -> int:
    df = load_course_csv(annotations)
    jobs = [(photos / f"{r.image_id}.jpg", (r.x, r.y, r.w, r.h)) for r in df.itertuples(index=False)]
    cache.mkdir(parents=True, exist_ok=True)
    part = cache / "crops.part.npy"  # renamed at the end, so a stopped run never looks finished
    out = np.lib.format.open_memmap(part, "w+", np.uint8, (len(df), CROP_SIZE, CROP_SIZE, 3))
    with ProcessPoolExecutor(workers) as pool:
        for i, crop in enumerate(pool.map(_cut, jobs, chunksize=200)):
            out[i] = crop
    out.flush()
    df.to_csv(cache / ROWS, index=False)
    part.replace(cache / CROPS)
    return len(df)


def load_cache(cache: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Annotation rows and their crops, in the same order (crops are memory-mapped)."""
    rows = pd.read_csv(Path(cache) / ROWS, dtype={"image_id": str, "user_id": str})
    crops = np.load(Path(cache) / CROPS, mmap_mode="r")
    if len(rows) != len(crops):
        raise ValueError(f"{cache}: {len(rows)} rows but {len(crops)} crops; rebuild the cache")
    return rows, crops


def split_indices(
    rows: pd.DataFrame, n_train: int | None = None, split: Path = SPLIT_PATH
) -> tuple[np.ndarray, np.ndarray]:
    """Cache positions of the training and validation crops, from the shared person split.

    n_train takes the same seed-42 random sample as the B-2 baseline, so scores are comparable.
    """
    numbered = rows.assign(position=np.arange(len(rows)))
    train, val = train_val(numbered, split)
    if n_train is not None and n_train < len(train):
        train = train.sample(n_train, random_state=SEED)
    return train["position"].to_numpy(), val["position"].to_numpy()


def fold_numbers(rows: pd.DataFrame, split: Path = SPLIT_PATH) -> np.ndarray:
    """Saved fold (0 = validation) of every row, for person-grouped cross-validation."""
    return rows["image_id"].map(load_split(split).set_index("image_id")["fold"]).to_numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    print(
        f"cached {build_cache(args.annotations, args.photos, args.cache, args.workers)} crops in {args.cache}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
