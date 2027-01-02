"""Compare six classical classifiers on equal terms (story B-6).

    python trackB/compare_classifiers.py --cache cache --out cache/b6_results.csv

Every model sees the same HOG 8x8 values, the same 10,000 training crops as B-2 and the same
person folds. Each fold 1-4 is held out once while the model trains on the other three; the winner
is chosen from those four scores. Each model is then fitted on all 10,000 crops and scored on
fold 0, only to confirm the choice. Every fit and prediction uses one thread. Settings are fixed
here, not searched; tuning them is story B-7.

Models can run in separate processes (--models, each with its own --out); join their results with
    python trackB/compare_classifiers.py --merge a.csv b.csv
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH, VAL_FOLD, assert_no_leak  # noqa: E402
from trackB.baseline import N_TRAIN, SVC_PARAMS  # noqa: E402
from trackB.dataset import fold_numbers, load_cache, split_indices  # noqa: E402
from trackB.features import combine  # noqa: E402

FEATURES = ["hog8"]

# The comparison: scikit-learn defaults, except where a comment gives the reason.
MODELS = {
    "RBF SVC": lambda: SVC(random_state=SEED, **SVC_PARAMS),  # the B-2 settings
    # C=1 was tried first and dropped: one fit had not finished after 8 minutes. C=0.01 was chosen for
    # speed after the run had begun, not by comparing scores. dual=False suits more crops than values.
    "LinearSVC": lambda: LinearSVC(C=0.01, dual=False, max_iter=5000, random_state=SEED),
    "Logistic regression": lambda: LogisticRegression(C=1.0, max_iter=1000),  # room to converge
    "Random forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),  # steadier vote
    # early stopping would hold out random crops, not people, so it is off
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(early_stopping=False, random_state=SEED),
    "kNN": lambda: KNeighborsClassifier(n_neighbors=5),
}
# Not candidates: one other setting each, to see whether a default held the simple models back.
CHECKS = {
    "Logistic regression C=0.01": lambda: LogisticRegression(C=0.01, max_iter=1000),
    "kNN k=15": lambda: KNeighborsClassifier(n_neighbors=15),
}


def build(name: str):
    """The same scaler in front of every model; it is refitted on the training part of each fold."""
    return make_pipeline(StandardScaler(), {**MODELS, **CHECKS}[name]())


def fit_and_score(name: str, X_train, y_train, X_val, y_val) -> dict:
    """Macro-F1 and one-thread times. CPU time is also kept: other programs disturb it less."""
    model = build(name)
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wall, cpu = time.perf_counter(), time.process_time()
        model.fit(X_train, y_train)
        fit_s, fit_cpu_s = time.perf_counter() - wall, time.process_time() - cpu
        wall, cpu = time.perf_counter(), time.process_time()
        predicted = model.predict(X_val)
        predict_s, predict_cpu_s = time.perf_counter() - wall, time.process_time() - cpu
    return {
        "macro_f1": macro_f1(y_val, predicted),
        "fit_s": fit_s,
        "fit_cpu_s": fit_cpu_s,
        "predict_ms": 1000 * predict_s / len(y_val),
        "predict_cpu_ms": 1000 * predict_cpu_s / len(y_val),
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
    }


def compare(
    names: list[str], cache: Path, n_train: int = N_TRAIN, split: Path = SPLIT_PATH, out: Path | None = None
) -> pd.DataFrame:
    """One result row per model and held-out fold; `fold` 0 is the confirmation fit."""
    rows, crops = load_cache(cache)
    train, val = split_indices(rows, n_train, split)
    y, people = rows["label"].to_numpy(), rows["user_id"].to_numpy()
    fold = fold_numbers(rows, split)[train]
    X, X_val = (combine(FEATURES, crops, cache, part) for part in (train, val))
    results = []
    for name in names:
        for k in [*sorted(set(fold)), VAL_FOLD]:
            if k == VAL_FOLD:
                fit_rows, test_rows = train, val
                data = X, y[train], X_val, y[val]
            else:
                fit_rows, test_rows = train[fold != k], train[fold == k]
                data = X[fold != k], y[fit_rows], X[fold == k], y[test_rows]
            assert_no_leak(people[fit_rows], people[test_rows])
            results.append({"model": name, "fold": int(k), **fit_and_score(name, *data)})
            print(results[-1], file=sys.stderr, flush=True)
            if out is not None:
                pd.DataFrame(results).to_csv(out, index=False)  # a stopped run keeps its results
    return pd.DataFrame(results)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """One row per model, best cross-validation mean first. Fold 0 plays no part in the order."""
    table = []
    for name, part in results.groupby("model", sort=False):
        cv, final = part[part.fold != VAL_FOLD], part[part.fold == VAL_FOLD].iloc[0]
        table.append(
            {
                "model": name,
                "cv_mean": cv.macro_f1.mean(),
                "cv_std": cv.macro_f1.std(ddof=1),
                "fold0": final.macro_f1,
                "fit_s": final.fit_s,
                "fit_cpu_s": final.fit_cpu_s,
                "predict_ms": final.predict_ms,
                "predict_cpu_ms": final.predict_cpu_ms,
                "converged": bool(part.converged.all()),
            }
        )
    return pd.DataFrame(table).sort_values("cv_mean", ascending=False, ignore_index=True)


def markdown(table: pd.DataFrame) -> str:
    lines = [
        "| Model | CV macro-F1, mean ± std | Fold-0 macro-F1 | Fit, s (CPU) | Predict, ms per crop (CPU) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in table.itertuples():
        note = "" if r.converged else " (did not converge)"
        lines.append(
            f"| {r.model}{note} | {r.cv_mean:.4f} ± {r.cv_std:.4f} | {r.fold0:.4f} "
            f"| {r.fit_s:.1f} ({r.fit_cpu_s:.1f}) | {r.predict_ms:.3f} ({r.predict_cpu_ms:.3f}) |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--models", nargs="+", choices=[*MODELS, *CHECKS], default=[*MODELS])
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--out", type=Path, help="CSV with one row per model and fold")
    parser.add_argument("--merge", type=Path, nargs="+", help="only print the table of these saved CSVs")
    args = parser.parse_args(argv)
    if args.merge:
        print(markdown(summarise(pd.concat([pd.read_csv(path) for path in args.merge]))))
        return 0
    print(markdown(summarise(compare(args.models, args.cache, args.n_train, args.split, args.out))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
