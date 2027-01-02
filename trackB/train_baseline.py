"""Train and score the prescribed Track B baseline (story B-2).

    python trackB/train_baseline.py --annotations data/train.csv --photos data/photos/train

Takes 10,000 random training crops (seed 42) from the saved person split, cut with the
organisers' recipe (common.crops.make_crop), trains StandardScaler + SVC(RBF, C=1,
gamma='scale'), scores macro-F1 on the validation people and saves the model to
trackB/models/classifier.joblib, which trackB/predict.py loads. Pass --crops instead of
--photos if you already have 64x64 crops saved as <image_id>.png or .jpg.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.crops import load_photo, make_crop  # noqa: E402
from common.data import load_course_csv  # noqa: E402
from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH, train_val  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_features, baseline_model  # noqa: E402

DEFAULT_MODEL = ROOT / "trackB" / "models" / "classifier.joblib"
SUFFIXES = (".jpg", ".jpeg", ".png")


def find(folder: Path, image_id: str) -> Path:
    for suffix in SUFFIXES:
        path = folder / f"{image_id}{suffix}"
        if path.exists():
            return path
    for path in folder.rglob(f"{image_id}.*"):
        if path.suffix.lower() in SUFFIXES:
            return path
    raise FileNotFoundError(f"no file for {image_id} under {folder}")


def crop_for(row, photos: Path | None, crops: Path | None) -> np.ndarray:
    if crops is not None:
        import cv2

        return cv2.imread(str(find(crops, row.image_id)))
    return make_crop(load_photo(find(photos, row.image_id)), (row.x, row.y, row.w, row.h))


def features_for(df, photos, crops) -> np.ndarray:
    return np.stack([baseline_features(crop_for(row, photos, crops)) for row in df.itertuples(index=False)])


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

    start = time.perf_counter()
    X_train = features_for(train, args.photos, args.crops)
    model = baseline_model(SEED).fit(X_train, train["label"].to_numpy())
    train_s = time.perf_counter() - start

    start = time.perf_counter()
    X_val = features_for(val, args.photos, args.crops)
    predicted = model.predict(X_val)
    ms = 1000 * (time.perf_counter() - start) / max(len(val), 1)
    score = macro_f1(val["label"].to_numpy(), predicted)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"trained on {len(train)} crops in {train_s:.0f} s; validation: {len(val)} crops")
    print(f"validation macro-F1 {score:.4f}; {ms:.1f} ms per crop; saved {args.model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
