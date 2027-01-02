"""Does augmenting the training crops help the HOG + RBF SVC classifier? (story B-9)

    python trackB/compare_augmentation.py --photos data/photos/train --cache cache --work outputs/b9

Starts from B-2's 10,000 training crops and adds changed copies of them (trackB/augment.py).
Because copies also make the training set bigger, real2x and real4x are the fair controls: the
same number of crops, all real and different. Only training people are ever augmented.

Every model is scored on the clean fold-0 crops and, for a seeded part of fold 0, on the same
hands clean, with photo changes (zoom, light), and with photo changes plus box jitter.
Features and predictions are kept in --work, so a stopped run carries on; delete that folder
if the code changes.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH  # noqa: E402
from trackB.augment import augment_file  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_model  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.features import block, hog8  # noqa: E402

# Parts of each training set: (which real crops, which change; None = the crop as it is).
SETS = {
    "none": [("sample", None)],
    "flip": [("sample", None), ("sample", "flip")],
    "rotate": [("sample", None), ("sample", "rotate")],
    "jitter": [("sample", None), ("sample", "jitter")],
    "combined": [("sample", None), ("sample", "combined")],
    "real2x": [("sample", None), ("extra1", None)],
    "all3": [("sample", None), ("sample", "flip"), ("sample", "rotate"), ("sample", "jitter")],
    "real4x": [("sample", None), ("extra1", None), ("extra2", None)],
    "real2x+flip": [("sample", None), ("extra1", None), ("sample", "flip"), ("extra1", "flip")],
}
VIEWS = ("clean", "subset", "photo", "photo+jitter")


def choose_rows(rows, n_train: int, n_subset: int, split: Path) -> dict[str, np.ndarray]:
    """Cache positions of every group of crops; all training groups come from training people."""
    sample, val = split_indices(rows, n_train, split)
    everyone = split_indices(rows, None, split)[0]
    rng = np.random.default_rng(SEED)
    others = rng.permutation(np.setdiff1d(everyone, sample))
    return {
        "sample": sample,
        "extra1": others[:n_train],  # real2x adds these
        "extra2": others[n_train : 3 * n_train],  # real4x adds these too
        "val": val,
        "subset": np.sort(rng.choice(val, min(n_subset, len(val)), replace=False)),
    }


def _hog_of_change(job) -> np.ndarray:
    path, box, kind, row = job
    return hog8(augment_file(path, box, kind, row))


def changed_features(rows, positions, kind: str, photos: Path, file: Path, workers: int) -> np.ndarray:
    """HOG of one changed copy per position, kept in `file`."""
    if not file.exists():
        r = rows.iloc[positions]
        paths = [photos / f"{i}.jpg" for i in r["image_id"]]
        boxes = r[["x", "y", "w", "h"]].to_numpy().tolist()
        jobs = list(zip(paths, boxes, [kind] * len(r), map(int, positions), strict=True))
        with ProcessPoolExecutor(workers) as pool:
            X = np.stack(list(pool.map(_hog_of_change, jobs, chunksize=100)))
        part = file.with_suffix(".part.npy")
        np.save(part, X)
        part.replace(file)
    return np.load(file, mmap_mode="r")


def feature_file(work: Path, group: str, kind: str) -> Path:
    return work / f"hog8_{group}_{kind}.npy"


def run(name: str, cache: Path, work: Path, groups: dict[str, np.ndarray]) -> None:
    """Fit one training set and keep its predictions for every view of the validation people."""
    out = work / f"pred_{name}.npz"
    if out.exists():
        return
    rows, crops = load_cache(cache)
    y, hog_all = rows["label"].to_numpy().astype(str), block("hog8", crops, cache)

    def load(group: str, kind: str | None) -> np.ndarray:
        if kind is None:
            return np.asarray(hog_all[groups[group]])
        return np.asarray(np.load(feature_file(work, group, kind), mmap_mode="r"))

    X = np.concatenate([load(*part) for part in SETS[name]])
    target = np.concatenate([y[groups[group]] for group, _ in SETS[name]])
    start = time.perf_counter()
    model = baseline_model(SEED).fit(X, target)
    fit_s = time.perf_counter() - start
    n_train = len(X)
    del X
    start = time.perf_counter()
    clean = model.predict(load("val", None))
    predict_ms = 1000 * (time.perf_counter() - start) / len(clean)
    np.savez(
        out,
        clean=clean,
        subset=clean[np.searchsorted(np.sort(groups["val"]), groups["subset"])],
        photo=model.predict(load("subset", "photo")),
        jitter=model.predict(load("subset", "photo+jitter")),
        info=[n_train, fit_s, predict_ms, model[-1].n_support_.sum()],
    )


def gain_range(y, before, after, people, draws: int = 300) -> tuple[float, float]:
    """95% range of the macro-F1 gain when whole validation people are redrawn (paired)."""
    rng = np.random.default_rng(SEED)
    order = np.argsort(people, kind="stable")
    members = np.split(order, np.flatnonzero(people[order][1:] != people[order][:-1]) + 1)
    gains = []
    for _ in range(draws):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        gains.append(macro_f1(y[pick], after[pick]) - macro_f1(y[pick], before[pick]))
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--work", type=Path, default=ROOT / "outputs" / "b9")
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-subset", type=int, default=5000)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    work = args.work / f"n{args.n_train}_v{args.n_subset}"  # other sizes never reuse these files
    work.mkdir(parents=True, exist_ok=True)
    rows, crops = load_cache(args.cache)
    groups = choose_rows(rows, args.n_train, args.n_subset, args.split)
    needed = {part for name in args.sets for part in SETS[name] if part[1]}
    for group, kind in sorted(needed | {("subset", "photo"), ("subset", "photo+jitter")}):
        file = feature_file(work, group, kind)
        changed_features(rows, groups[group], kind, args.photos, file, args.workers)
    block("hog8", crops, args.cache)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {name: pool.submit(run, name, args.cache, work, groups) for name in args.sets}
        for name, job in jobs.items():
            job.result()
            print(f"{name} done", flush=True)

    y, people = rows["label"].to_numpy().astype(str), rows["user_id"].to_numpy().astype(str)
    truth = {view: groups["val" if view == "clean" else "subset"] for view in VIEWS}
    results = {name: np.load(work / f"pred_{name}.npz") for name in args.sets}
    print(
        f"\n{'training set':<16}{'crops':>7}"
        + "".join(f"{v:>14}" for v in VIEWS)
        + "   fit s  ms/crop      SVs"
    )
    for name, r in results.items():
        scores = [macro_f1(y[truth[v]], r["jitter" if v == "photo+jitter" else v]) for v in VIEWS]
        n, fit_s, ms, vectors = r["info"]
        line = "".join(f"{s:>14.4f}" for s in scores)
        print(f"{name:<16}{int(n):>7}{line}{fit_s:>8.1f}{ms:>9.2f}{int(vectors):>9}")
    pairs = [(a, "none") for a in args.sets if a != "none"]
    pairs += [(a, "real2x") for a in ("flip", "rotate", "jitter", "combined", "real2x+flip")]
    pairs += [("combined", "flip"), ("all3", "combined"), ("all3", "real4x"), ("real2x+flip", "real4x")]
    print("\nmacro-F1 gain [95% range over validation people]")
    for a, b in pairs:
        if a not in results or b not in results:
            continue
        line = f"{a + ' - ' + b:<28}"
        for v in ("clean", "photo", "photo+jitter"):
            key, where = "jitter" if v == "photo+jitter" else v, truth[v]
            gain = macro_f1(y[where], results[a][key]) - macro_f1(y[where], results[b][key])
            low, high = gain_range(y[where], results[b][key], results[a][key], people[where])
            line += f"  {v} {gain:+.4f} [{low:+.4f}, {high:+.4f}]"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
