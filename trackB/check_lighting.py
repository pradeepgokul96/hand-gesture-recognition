"""Do feature sets survive a mild brightness/contrast change? (story B-4)

    python trackB/check_lighting.py --cache cache --features hog8 colour hog8+colour

Fits the B-2 classifier on the usual 10,000 unchanged training crops, then scores the validation
crops as they are, brighter with more contrast, and darker with less contrast.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_model  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.extra_features import photo_mask  # noqa: E402
from trackB.features import combine, compute  # noqa: E402

CHANGES = {"brighter": (1.1, 10), "darker": (0.9, -10)}  # contrast factor, brightness shift


def relight(crop: np.ndarray, contrast: float, shift: float) -> np.ndarray:
    """Change contrast around mid-grey and brightness in the photo area; the bars stay black."""
    changed = np.clip((crop.astype(np.float32) - 128) * contrast + 128 + shift, 0, 255)
    return np.where(photo_mask(crop)[..., None], np.rint(changed), crop).astype(np.uint8)


def changed_block(name: str, change: str, cache: Path, split: Path) -> np.ndarray:
    rows, crops = load_cache(cache)
    val = split_indices(rows, split=split)[1]
    return compute(name, [relight(crops[i], *CHANGES[change]) for i in val])


def score(names: list[str], changed: dict, cache: Path, n_train: int, split: Path) -> dict:
    rows, crops = load_cache(cache)
    train, val = split_indices(rows, n_train, split)
    y = rows["label"].to_numpy()
    model = baseline_model(SEED).fit(combine(names, crops, cache, train), y[train])
    scores = {"unchanged": macro_f1(y[val], model.predict(combine(names, crops, cache, val)))}
    for change in CHANGES:
        X = np.hstack([changed[name, change] for name in names])
        scores[change] = macro_f1(y[val], model.predict(X))
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--features", nargs="+", default=["hog8", "colour", "hog8+colour"])
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    sets = [f.split("+") for f in args.features]
    with ProcessPoolExecutor(args.workers) as pool:
        keys = [(name, change) for name in sorted({n for s in sets for n in s}) for change in CHANGES]
        jobs = [pool.submit(changed_block, *key, args.cache, args.split) for key in keys]
        changed = {key: job.result() for key, job in zip(keys, jobs, strict=True)}
        runs = []
        for names in sets:
            needed = {key: X for key, X in changed.items() if key[0] in names}
            runs.append(pool.submit(score, names, needed, args.cache, args.n_train, args.split))
        for names, run in zip(sets, runs, strict=True):
            text = "  ".join(f"{change} {value:.4f}" for change, value in run.result().items())
            print(f"{'+'.join(names):<28} {text}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
