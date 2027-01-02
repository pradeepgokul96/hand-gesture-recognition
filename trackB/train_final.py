"""Train the final Track B model: tuned RBF SVC on HOG, all training people (story B-10).

    python trackB/train_final.py --cache cache --flips --model trackB/models/classifier.joblib
    python trackB/train_final.py --cache cache --model outputs/real.joblib            # without flips
    python trackB/train_final.py --cache cache --compare outputs/real.joblib trackB/models/classifier.joblib

Trains on the 66,000 crops of folds 1 to 4, saves the model, then loads the saved file and scores it on
fold 0. So the file in trackB/models/ is exactly the model that was measured. It is not trained again
on all 82,500 crops: nobody would be left to measure that model on.

--flips adds a mirrored copy of every training crop (story B-9). Validation crops are never mirrored.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SPLIT_PATH, assert_no_leak  # noqa: E402
from trackB.augment import flip  # noqa: E402
from trackB.compare_augmentation import gain_range  # noqa: E402
from trackB.compare_classifiers import FEATURES  # noqa: E402
from trackB.data_vs_tuning import nested_training  # noqa: E402
from trackB.dataset import CROPS, load_cache, split_indices  # noqa: E402
from trackB.features import combine, hog8  # noqa: E402
from trackB.tune import tuned_model  # noqa: E402

MIN_GAIN = 0.003  # fixed before the flip test was run


def keep_flips(gain: float, low: float) -> bool:
    """Flips double the training set, so they must win clearly: by size and for other people too."""
    return gain > MIN_GAIN and low > 0


def _flipped_hog(job) -> np.ndarray:
    cache, positions = job
    crops = np.load(Path(cache) / CROPS, mmap_mode="r")
    return np.stack([hog8(flip(crops[i])) for i in positions])


def flipped_features(cache: Path, positions: np.ndarray, workers: int = 1) -> np.ndarray:
    """HOG of the mirrored crops, in the order of `positions`."""
    parts = np.array_split(positions, max(1, len(positions) // 1000))
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(_flipped_hog, [(cache, part) for part in parts])))


def train(cache: Path, file: Path, flips: bool, n_train: int | None, split: Path, workers: int) -> None:
    rows, crops = load_cache(cache)
    y = rows["label"].to_numpy().astype(str)
    positions = nested_training(rows, n_train, split)
    assert_no_leak(rows["user_id"].iloc[positions], rows["user_id"].iloc[split_indices(rows, None, split)[1]])
    X, target = combine(FEATURES, crops, cache, positions), y[positions]
    if flips:
        X = np.concatenate([X, flipped_features(cache, positions, workers)])
        target = np.concatenate([target, target])
    with threadpool_limits(1):
        start = time.process_time()
        model = tuned_model().fit(X, target)
        fit_s = time.process_time() - start
    file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, file, compress=3)
    print(f"trained on {len(X)} crops, flips {'on' if flips else 'off'}; fit {fit_s:.0f} CPU s", flush=True)


def score(cache: Path, file: Path, split: Path) -> np.ndarray:
    """Load a saved model and print what it does on fold 0. Returns its predictions."""
    rows, crops = load_cache(cache)
    _, val = split_indices(rows, None, split)
    truth = rows["label"].to_numpy().astype(str)[val]
    model = joblib.load(file)
    X = combine(FEATURES, crops, cache, val)
    with threadpool_limits(1):
        start = time.process_time()
        predicted = model.predict(X)
        ms = 1000 * (time.process_time() - start) / len(val)
    print(
        f"{file.name}: macro-F1 {macro_f1(truth, predicted):.4f}, accuracy "
        f"{accuracy_score(truth, predicted):.4f} on {len(val)} crops; predict {ms:.2f} CPU ms per crop "
        f"(HOG not included); {model['clf'].n_support_.sum()} support vectors; "
        f"{file.stat().st_size / 1e6:.1f} MB",
        flush=True,
    )
    return predicted


def compare(cache: Path, real: Path, flipped: Path, split: Path) -> bool:
    """The flip test: fold-0 gain of the second model over the first, and the decision."""
    before, after = (score(cache, file, split) for file in (real, flipped))
    rows = load_cache(cache)[0]
    rows = rows.iloc[split_indices(rows, None, split)[1]]
    truth, people = (rows[c].to_numpy().astype(str) for c in ("label", "user_id"))
    gain = macro_f1(truth, after) - macro_f1(truth, before)
    low, high = gain_range(truth, before, after, people)
    keep = keep_flips(gain, low)
    print(f"gain {gain:+.4f} [{low:+.4f}, {high:+.4f}]: {'keep' if keep else 'do not keep'} the flips")
    return keep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--model", type=Path, help="train, save the model here and score it")
    job.add_argument("--compare", nargs=2, type=Path, metavar=("REAL", "FLIPPED"), help="two saved models")
    parser.add_argument("--flips", action="store_true", help="add a mirrored copy of every training crop")
    parser.add_argument("--n-train", type=int, help="fewer real crops, for a quick try (default: all)")
    parser.add_argument("--workers", type=int, default=2, help="processes for the mirrored HOG values")
    args = parser.parse_args(argv)
    if args.compare:
        compare(args.cache, *args.compare, args.split)
    else:
        train(args.cache, args.model, args.flips, args.n_train, args.split, args.workers)
        score(args.cache, args.model, args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
