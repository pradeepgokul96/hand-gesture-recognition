"""Score feature blocks with the B-2 classifier, so only the features change (story B-3).

    python trackB/compare_features.py --cache cache --features pixels hog8 hog16 hog8+hog16

Same 10,000 training crops, validation people, scaler and RBF SVC (C=1, gamma='scale') as B-2.
Join blocks with + to use them together. Prints macro-F1 and times for the experiment log.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_model  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.features import block, combine  # noqa: E402


def score(names: list[str], cache: Path, n_train: int = N_TRAIN, split: Path = SPLIT_PATH) -> dict:
    rows, crops = load_cache(cache)
    train, val = split_indices(rows, n_train, split)
    y = rows["label"].to_numpy()
    X_train, X_val = (combine(names, crops, cache, part) for part in (train, val))
    start = time.perf_counter()
    model = baseline_model(SEED).fit(X_train, y[train])
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(X_val)
    predict_ms = 1000 * (time.perf_counter() - start) / len(val)
    return {
        "features": "+".join(names),
        "values": X_train.shape[1],
        "macro_f1": macro_f1(y[val], predicted),
        "fit_s": fit_s,
        "predict_ms": predict_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--features", nargs="+", default=["pixels", "hog8", "hog16", "hog8+hog16"])
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    sets = [f.split("+") for f in args.features]
    crops = load_cache(args.cache)[1]
    for name in sorted({n for names in sets for n in names}):
        block(name, crops, args.cache)  # fill the cache once, before the parallel runs read it
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(score, names, args.cache, args.n_train, args.split) for names in sets]
        for job in jobs:
            r = job.result()
            print(
                f"{r['features']:<24} {r['values']:>5} values  macro-F1 {r['macro_f1']:.4f}  "
                f"fit {r['fit_s']:.1f} s  predict {r['predict_ms']:.2f} ms",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
