"""Does more data or more tuning help the gesture classifier more? (story B-8)

    python trackB/data_vs_tuning.py --photos data/photos/train --cache cache --chart docs/trackB/learning_curve.png

Trains the untuned (B-2, B-6) and the tuned (B-7) RBF SVC on 10,000, 20,000, 40,000 and all training
crops, and scores each on fold 0. The story asks for 80,000 crops, but only 66,000 are left once the
people of fold 0 are held out, so the last step uses all of those.

Each training set contains the smaller ones. Every model is also scored on the same 5,000 crops it was
trained on: a large gap between that score and the fold-0 score means overfitting (high variance).
Finished models are kept in --work, so a stopped run carries on; delete that folder if the code changes.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.crops import load_photo, make_crop  # noqa: E402
from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH, assert_no_leak  # noqa: E402
from trackB.baseline import N_TRAIN  # noqa: E402
from trackB.compare_augmentation import gain_range  # noqa: E402
from trackB.compare_classifiers import FEATURES  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.features import combine, hog8  # noqa: E402
from trackB.tune import svc_model, tuned_model  # noqa: E402

SIZES = (10_000, 20_000, 40_000, 66_000)
MODELS = {"untuned": svc_model, "tuned": tuned_model}
SEARCH_CPU_S = 3314 + 1305  # both SVC searches of B-7, from docs/trackB/tuning.md
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
COLOURS = {"untuned": "#257de0", "tuned": "#f47230"}


def nested_training(rows: pd.DataFrame, size: int, split: Path = SPLIT_PATH) -> np.ndarray:
    """B-2's sample first, then other training crops in a fixed random order (the order of B-9)."""
    sample, _ = split_indices(rows, N_TRAIN, split)
    everyone, _ = split_indices(rows, None, split)
    others = np.random.default_rng(SEED).permutation(np.setdiff1d(everyone, sample))
    return np.concatenate([sample, others])[:size]


def run(name: str, size: int, cache: Path, work: Path, split: Path = SPLIT_PATH, n_seen: int = 5000) -> str:
    """Train one model, and keep its fold-0 predictions, training score and CPU times."""
    out = work / f"{name}_{size}.npz"
    if not out.exists():
        rows, crops = load_cache(cache)
        y = rows["label"].to_numpy().astype(str)
        train, (_, val) = nested_training(rows, size, split), split_indices(rows, None, split)
        assert_no_leak(rows["user_id"].iloc[train], rows["user_id"].iloc[val])
        X, X_val = (combine(FEATURES, crops, cache, part) for part in (train, val))
        model = MODELS[name]()
        with threadpool_limits(1):
            start = time.process_time()
            model.fit(X, y[train])
            fitted = time.process_time()
            predicted = model.predict(X_val)
            done = time.process_time()
            seen = macro_f1(y[train[:n_seen]], model.predict(X[:n_seen]))
        part = work / f"{name}_{size}.part.npz"
        np.savez(
            part,
            predicted=predicted,
            n_train=len(train),
            train_f1=seen,
            fit_s=fitted - start,
            predict_ms=1000 * (done - fitted) / len(val),
            vectors=model["clf"].n_support_.sum(),
        )
        part.replace(out)
    return f"{name} {size}"


def prepare_ms(rows: pd.DataFrame, positions: np.ndarray, photos: Path) -> float:
    """CPU ms to read one photo, cut the crop and compute its HOG values."""
    chosen = rows.iloc[positions]
    with threadpool_limits(1):
        start = time.process_time()
        for r in chosen.itertuples(index=False):
            hog8(make_crop(load_photo(photos / f"{r.image_id}.jpg"), (r.x, r.y, r.w, r.h)))
        return 1000 * (time.process_time() - start) / len(chosen)


def add_costs(table: pd.DataFrame, per_crop_ms: float, search_s: float = SEARCH_CPU_S) -> pd.DataFrame:
    """Extra CPU hours over the first row (the baseline), and the macro-F1 gained for each of them.

    Extra cost = preparing the added crops + the longer fit + the search, if the settings are tuned.
    """
    base = table.iloc[0]
    extra = (table["n_train"] - base["n_train"]) * per_crop_ms / 1000
    extra += table["fit_s"] - base["fit_s"] + np.where(table["model"] == "tuned", search_s, 0.0)
    gain = table["val_f1"] - base["val_f1"]
    hours = extra / 3600
    return table.assign(gain=gain, extra_cpu_h=hours, gain_per_cpu_h=gain / hours.where(hours > 0))


def font(size: int):
    return ImageFont.load_default(size)


def draw_curves(table: pd.DataFrame) -> Image.Image:
    """Macro-F1 against the number of training crops: filled dots new people, open dots crops seen."""
    left, top, width, height, right = 90, 130, 660, 430, 250
    low = np.floor(50 * table["val_f1"].min() - 0.25) / 50
    image = Image.new("RGB", (left + width + right, top + height + 90), SURFACE)
    draw = ImageDraw.Draw(image)
    sizes = sorted(table["n_train"].unique())
    first, last = np.log(sizes[0]), np.log(sizes[-1])

    def at(n, score):
        across = (np.log(n) - first) / max(last - first, 1e-9)
        return left + 20 + (width - 40) * across, top + height * (1 - (score - low) / (1 - low))

    draw.text((20, 14), "Learning curves: more crops against tuned settings", INK, font(26))
    draw.text(
        (20, 52), "Macro-F1. Filled: fold 0, new people. Open: crops used for training.", MUTED, font(18)
    )
    for i, name in enumerate(COLOURS):
        draw.line((20 + 130 * i, 96, 48 + 130 * i, 96), COLOURS[name], 4)
        draw.text((56 + 130 * i, 96), name, INK, font(18), anchor="lm")
    for tick in np.arange(low, 1.0001, 0.02):
        y = at(sizes[0], tick)[1]
        draw.line((left, y, left + width, y), GRID, 1)
        draw.text((left - 10, y), f"{tick:.2f}", MUTED, font(18), anchor="rm")
    for n in sizes:
        draw.text((at(n, low)[0], top + height + 12), f"{n:,}", MUTED, font(18), anchor="mt")
    note = f"Training crops (each step right is a multiple; the score axis starts at {low:.2f})"
    draw.text((left, top + height + 46), note, MUTED, font(18))
    ends = []
    for name, part in table.sort_values("n_train").groupby("model", sort=False):
        for column, what in (("train_f1", "seen crops"), ("val_f1", "new people")):
            points = [at(n, s) for n, s in zip(part["n_train"], part[column], strict=True)]
            draw.line(points, COLOURS[name], 3, joint="curve")
            for x, y in points:
                fill = COLOURS[name] if column == "val_f1" else SURFACE
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=fill, outline=COLOURS[name], width=3)
            ends.append((points[-1][1], points[-1][0], f"{part[column].iloc[-1]:.3f} {name}, {what}"))
    place = -np.inf
    for y, x, text in sorted(ends):  # labels at least 24 pixels apart, each joined to its line
        place = max(y, place + 24)
        draw.line((x + 9, y, x + 24, place), MUTED, 1)
        draw.text((x + 28, place), text, INK, font(16), anchor="lm")
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--work", type=Path, default=ROOT / "outputs" / "b8")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chart", type=Path, help="where to save the learning curve (PNG)")
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)

    # A new process for every model, so that memory and CPU time never carry over. Longest first.
    arms = [(name, size) for size in sorted(args.sizes, reverse=True) for name in MODELS]
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=fresh, max_tasks_per_child=1) as pool:
        jobs = [pool.submit(run, *arm, args.cache, args.work, args.split) for arm in arms]
        for job in as_completed(jobs):
            print(f"{job.result()} done", flush=True)

    rows, _ = load_cache(args.cache)
    y, people = rows["label"].to_numpy().astype(str), rows["user_id"].to_numpy().astype(str)
    _, val = split_indices(rows, None, args.split)
    kept, predictions = [], {}
    for name in MODELS:
        for size in sorted(args.sizes):
            r = np.load(args.work / f"{name}_{size}.npz")
            predictions[name, size] = r["predicted"]
            numbers = {k: r[k].item() for k in ("n_train", "train_f1", "fit_s", "predict_ms", "vectors")}
            kept.append({"model": name, "size": size, "val_f1": macro_f1(y[val], r["predicted"]), **numbers})
    table = pd.DataFrame(kept)
    timed = nested_training(rows, 300, args.split)
    per_crop = prepare_ms(rows, timed, args.photos)
    table = add_costs(table, per_crop)
    table["gap"] = table["train_f1"] - table["val_f1"]
    print(f"\npreparing a crop: {per_crop:.2f} CPU ms; B-7 search: {SEARCH_CPU_S} CPU s")
    print(table.drop(columns="size").round(4).to_string(index=False))

    smallest, largest = min(args.sizes), max(args.sizes)
    pairs = [(("untuned", smallest), arm) for arm in predictions if arm != ("untuned", smallest)]
    pairs += [(("untuned", n), ("tuned", n)) for n in sorted(args.sizes) if n != smallest]
    pairs += [(("tuned", smallest), ("untuned", n)) for n in sorted(args.sizes) if n != smallest]
    pairs += [(("tuned", smallest), ("tuned", largest))] if largest != smallest else []
    print("\nmacro-F1 gain on fold 0 [95% range over validation people]")
    for before, after in pairs:
        old, new = predictions[before], predictions[after]
        low, high = gain_range(y[val], old, new, people[val])
        gain = macro_f1(y[val], new) - macro_f1(y[val], old)
        print(f"{before[0]} {before[1]} -> {after[0]} {after[1]}: {gain:+.4f} [{low:+.4f}, {high:+.4f}]")
    table.to_csv(args.work / "results.csv", index=False)
    if args.chart:
        draw_curves(table).save(args.chart)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
