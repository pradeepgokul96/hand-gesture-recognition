"""Train and score the prescribed Track B baseline (story B-2).

    python trackB/train_baseline.py --annotations data/train.csv --photos data/photos/train

Takes 10,000 random training crops (seed 42) from the saved person split, cut with the
organisers' recipe (common.crops.make_crop), trains StandardScaler + SVC(RBF, C=1,
gamma='scale'), scores macro-F1 on the validation people and saves the model to
outputs/baseline.joblib. trackB/predict.py does not use it: the final model comes from
trackB/train_final.py. Pass --crops instead of --photos if you already have 64x64 crops saved
as <image_id>.png or .jpg.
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

from common.crops import load_photo, make_crop  # noqa: E402
from common.data import load_course_csv  # noqa: E402
from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH, train_val  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_features, baseline_model  # noqa: E402

DEFAULT_MODEL = ROOT / "outputs" / "baseline.joblib"  # never the final model
SUFFIXES = (".jpg", ".jpeg", ".png")


def paths_for(df, folder: Path) -> list[Path]:
    """The image file of every row, or one error naming the images that have no file.

    The folder is listed once: searching it again for every image is slow when the photos
    sit in per-class subfolders. If an image has several files, the least nested one wins,
    then the order in SUFFIXES.
    """
    files = [p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES]
    files.sort(key=lambda p: (len(p.parts), SUFFIXES.index(p.suffix.lower()), str(p)))
    by_id = {}
    for path in files:
        by_id.setdefault(path.stem, path)
    missing = [i for i in df["image_id"] if i not in by_id]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) have no file under {folder}, e.g. {missing[:5]}")
    return [by_id[i] for i in df["image_id"]]


def crop_for(row, path: Path, ready_made: bool) -> np.ndarray:
    if ready_made:
        import cv2

        crop = cv2.imread(str(path))
        if crop is None:  # cv2 returns None instead of raising
            raise ValueError("not a readable image")
        return crop
    return make_crop(load_photo(path), (row.x, row.y, row.w, row.h))


def features_for(df, paths: list[Path], ready_made: bool) -> np.ndarray:
    """One row of 784 values per crop. Bad files are collected so one run names them all."""
    features, bad = [], []
    for row, path in zip(df.itertuples(index=False), paths, strict=True):
        try:
            features.append(baseline_features(crop_for(row, path, ready_made)))
        except (OSError, ValueError, SyntaxError) as error:  # Pillow raises SyntaxError for some bad PNGs
            bad.append(f"{path}: {error}")
    if bad:
        raise ValueError(f"{len(bad)} file(s) could not be used:\n" + "\n".join(bad[:20]))
    return np.stack(features)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--photos", type=Path, help="training photos; crops are cut with make_crop")
    source.add_argument("--crops", type=Path, help="ready-made 64x64 crops named <image_id>.png/.jpg")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=0, help="validation crops to score (0 = all)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)

    import joblib

    df = load_course_csv(args.annotations)
    train, val = train_val(df, args.split)
    train = train.sample(min(args.n_train, len(train)), random_state=SEED)
    if args.n_val and args.n_val < len(val):
        val = val.sample(args.n_val, random_state=SEED)

    # Everything that can go wrong with the inputs or the output folder happens before the slow fit.
    args.model.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.concat([train, val])
    paths = paths_for(rows, args.crops or args.photos)

    start = time.perf_counter()
    X = features_for(rows, paths, ready_made=args.crops is not None)
    read_ms = 1000 * (time.perf_counter() - start) / len(rows)
    X_train, X_val = X[: len(train)], X[len(train) :]

    start = time.perf_counter()
    model = baseline_model(SEED).fit(X_train, train["label"].to_numpy())
    fit_s = time.perf_counter() - start

    start = time.perf_counter()
    predicted = model.predict(X_val)
    predict_ms = 1000 * (time.perf_counter() - start) / len(val)
    score = macro_f1(val["label"].to_numpy(), predicted)

    joblib.dump(model, args.model, compress=3)  # lossless; about half the size, under the 50 MB warning
    print(f"trained on {len(train)} crops; validation: {len(val)} crops")
    print(
        f"read and features {read_ms:.1f} ms per crop; fit {fit_s:.1f} s; predict {predict_ms:.2f} ms per crop"
    )
    print(f"validation macro-F1 {score:.4f}; saved {args.model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
