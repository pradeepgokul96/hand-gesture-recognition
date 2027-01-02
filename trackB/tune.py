"""Tune the RBF SVC with person-grouped cross-validation (story B-7).

    python trackB/tune.py --cache cache --grid untuned coarse logreg --out cache/b7   # search
    python trackB/tune.py --cache cache --grid fine --out cache/b7                    # second, finer search
    python trackB/tune.py --cache cache --confirm                                     # fold 0, once

The search sees only the 10,000 training crops of B-2. GridSearchCV holds out each of five groups of
people once (StratifiedGroupKFold, groups = user_id), and refits the scaler and the PCA inside the
Pipeline on the other four. Fold 0 is never used to choose. Later stories import TUNED_PARAMS or
tuned_model() from here.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import parallel_config
from joblib.externals.loky import get_reusable_executor
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH, assert_no_leak, grouped_folds  # noqa: E402
from trackB.baseline import N_TRAIN, SVC_PARAMS  # noqa: E402
from trackB.compare_classifiers import FEATURES  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.features import combine  # noqa: E402

N_VALUES = 1764  # HOG 8x8 values per crop
# After StandardScaler and without PCA, gamma="scale" is 1/1764. PCA keeps most of the distance between
# two crops, so the same fixed gamma means nearly the same thing at every PCA size; "scale" would not.
SCALE = 1 / N_VALUES
NO_PCA = "passthrough"


def pca(size: int) -> PCA:
    return PCA(size, svd_solver="covariance_eigh")  # exact, so there is no randomness to seed


def svc_model() -> Pipeline:
    """The untuned model of B-2 and B-6, with an empty place for the PCA."""
    return Pipeline(
        [("scale", StandardScaler()), ("pca", NO_PCA), ("clf", SVC(random_state=SEED, **SVC_PARAMS))]
    )


def logreg_model() -> Pipeline:
    return Pipeline(
        [("scale", StandardScaler()), ("pca", NO_PCA), ("clf", LogisticRegression(max_iter=1000))]
    )


# The best cross-validation mean of the coarse and finer searches: 0.9374 (untuned: 0.9263).
TUNED_PARAMS = {"pca_size": 150, "C": 10.0, "gamma": 2 * SCALE}


def tuned_model() -> Pipeline:
    """A new, unfitted pipeline with the chosen settings."""
    return svc_model().set_params(
        pca=pca(TUNED_PARAMS["pca_size"]), clf__C=TUNED_PARAMS["C"], clf__gamma=TUNED_PARAMS["gamma"]
    )


GRIDS = {
    "untuned": (svc_model, {"clf__C": [1.0], "clf__gamma": ["scale"]}),
    "coarse": (
        svc_model,
        {
            "pca": [pca(100), pca(200), pca(400), NO_PCA],
            "clf__C": [1.0, 10.0, 100.0],
            "clf__gamma": [SCALE / 4, SCALE, SCALE * 4],
        },
    ),
    # Chosen after the coarse search: its best settings were C=10 with gamma between 1/1764 and 4/1764 and
    # 100 to 400 PCA values. Two settings without PCA are kept, so that it gets a fair chance too.
    "fine": (
        svc_model,
        [
            {
                "pca": [pca(100), pca(150), pca(200), pca(300)],
                "clf__C": [3.0, 10.0, 30.0],
                "clf__gamma": [SCALE, SCALE * 1.5, SCALE * 2, SCALE * 3],
            },
            {"pca": [NO_PCA], "clf__C": [10.0], "clf__gamma": [SCALE * 1.5, SCALE * 2]},
        ],
    ),
    "logreg": (logreg_model, {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1]}),
}


def search(model: Pipeline, grid: dict | list[dict], X, rows: pd.DataFrame, jobs: int = 1, verbose: int = 0):
    """Fitted GridSearchCV (no refit) and the CPU seconds it used, worker processes included."""
    folds = list(grouped_folds(rows))  # StratifiedGroupKFold on user_id, and checks that no person is shared
    grid_search = GridSearchCV(
        model,
        grid,
        scoring="f1_macro",
        cv=folds,
        n_jobs=jobs,
        refit=False,
        error_score="raise",
        verbose=verbose,
    )
    get_reusable_executor().shutdown(wait=True)  # older workers must not be counted
    before = cpu_seconds()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        grid_search.fit(X, rows["label"].to_numpy())
    get_reusable_executor().shutdown(wait=True)  # a worker's CPU time is known only once it has ended
    return grid_search, cpu_seconds() - before


def cpu_seconds() -> float:
    used = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(u.ru_utime + u.ru_stime for u in used)


def results_table(grid_search: GridSearchCV) -> pd.DataFrame:
    """One row per setting, best mean first. Spread is the standard deviation over the folds."""
    found = grid_search.cv_results_
    n_folds = grid_search.n_splits_
    table = pd.DataFrame(
        {
            "pca": [getattr(p.get("pca"), "n_components", "none") for p in found["params"]],
            "C": [p["clf__C"] for p in found["params"]],
            "gamma": [p.get("clf__gamma", "") for p in found["params"]],
        }
    )
    for k in range(n_folds):
        table[f"fold_{k + 1}"] = found[f"split{k}_test_score"]
    scores = table[[f"fold_{k + 1}" for k in range(n_folds)]]
    table["cv_mean"], table["cv_std"] = scores.mean(axis=1), scores.std(axis=1, ddof=1)
    table["fit_s"], table["score_s"] = found["mean_fit_time"], found["mean_score_time"]
    return table.sort_values("cv_mean", ascending=False, ignore_index=True)


def load_training(cache: Path, n_train: int = N_TRAIN, split: Path = SPLIT_PATH):
    """Features and rows of the B-2 training sample; nobody in fold 0 is in it."""
    rows, crops = load_cache(cache)
    train, _ = split_indices(rows, n_train, split)
    return combine(FEATURES, crops, cache, train), rows.iloc[train].reset_index(drop=True)


def confirm(cache: Path, n_train: int = N_TRAIN, split: Path = SPLIT_PATH) -> dict:
    """Fit the chosen settings on the whole training sample, then score fold 0.

    The untuned model is only timed here, under the same conditions; its fold-0 score is in B-6.
    """
    rows, crops = load_cache(cache)
    train, val = split_indices(rows, n_train, split)
    assert_no_leak(rows["user_id"].iloc[train], rows["user_id"].iloc[val])
    y = rows["label"].to_numpy()
    X, X_val = (combine(FEATURES, crops, cache, part) for part in (train, val))
    result = {}
    for name, model in (("tuned", tuned_model()), ("untuned", svc_model())):
        with threadpool_limits(1):
            start = time.process_time()
            model.fit(X, y[train])
            fitted = time.process_time()
            predicted = model.predict(X_val)
            done = time.process_time()
        if name == "tuned":
            result["macro_f1"] = macro_f1(y[val], predicted)
            result["variance_kept"] = float(model["pca"].explained_variance_ratio_.sum())
        result[f"{name}_fit_cpu_s"] = fitted - start
        result[f"{name}_predict_cpu_ms"] = 1000 * (done - fitted) / len(val)
        result[f"{name}_support_vectors"] = int(model["clf"].n_support_.sum())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--grid", nargs="+", choices=list(GRIDS), default=[])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--out", type=Path, help="start of the CSV names, e.g. cache/b7")
    parser.add_argument("--confirm", action="store_true", help="score the chosen settings on fold 0")
    args = parser.parse_args(argv)
    if args.grid:
        X, rows = load_training(args.cache, args.n_train, args.split)
    for name in args.grid:
        model, grid = GRIDS[name]
        start = time.perf_counter()
        found, cpu = search(model(), grid, X, rows, args.jobs, verbose=3)
        table = results_table(found)
        table["search_cpu_s"] = cpu
        if args.out:
            table.to_csv(f"{args.out}_{name}.csv", index=False)
        print(
            f"{name}: {len(table)} settings, {cpu:.0f} CPU s, {time.perf_counter() - start:.0f} s on the clock"
        )
        print(table.drop(columns="search_cpu_s").round(5).to_string(), flush=True)
    if args.confirm:
        for name, value in confirm(args.cache, args.n_train, args.split).items():
            print(f"{name}: {value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
