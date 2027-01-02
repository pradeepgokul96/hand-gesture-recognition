"""Evaluate one saved Track B model on the validation people (story B-10).

    python trackB/evaluate.py --model outputs/trackB_evaluation/model.joblib --features hog8 \\
        --name "current model, not final" --charts docs/trackB

Works for any saved scikit-learn pipeline; --features names the blocks (trackB/features.py) it was
trained on. Add --fit-b6 to first train the B-6 winner (RBF SVC) on 10,000 crops and save it at --model.

Two kinds of output:
  --charts  confusion matrix and F1 charts, no photos, safe to commit
  --out     report.md, predictions.csv and sheets of crops. These show real people, so the script
            stops if git would be able to commit this folder.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.metrics import macro_f1  # noqa: E402
from common.split import SEED, SPLIT_PATH  # noqa: E402
from trackB.baseline import N_TRAIN, baseline_model  # noqa: E402
from trackB.dataset import load_cache, split_indices  # noqa: E402
from trackB.features import BLOCKS, combine  # noqa: E402

ASKED_PAIRS = [("one", "point"), ("peace", "two_up"), ("palm", "stop"), ("palm", "four"), ("stop", "four")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUES = [(252, 252, 251), (134, 182, 239), (42, 120, 214), (13, 54, 107)]  # light to dark


# ---------------- measurements ----------------


def measure(rows: pd.DataFrame, crops: np.ndarray) -> pd.DataFrame:
    """What may make a crop hard: hand size in the photo, brightness and black padding."""
    dark = crops.max(axis=3) <= 12  # not exactly 0: the resize leaves faint ripples beside the edge
    bars = []
    for other_axis in (2, 1):  # bars above and below, then bars left and right
        line = dark.all(axis=other_axis)
        first = np.cumprod(line, axis=1).sum(axis=1)
        last = np.cumprod(line[:, ::-1], axis=1).sum(axis=1)
        bars.append(np.minimum(first, last))  # padding is centred, so both sides must have it
    gray = crops @ np.array([0.114, 0.587, 0.299])  # BGR
    brightness = []
    for image, top, left in zip(gray, *bars, strict=True):
        inside = image[top : 64 - top, left : 64 - left]
        brightness.append(inside.mean() if inside.size else 0.0)  # a fully black crop has no inside
    # The crop recipe adds 10% of the box on every side; here the photo ended before that.
    beyond = [rows[a] - 0.1 * rows[s] < 0 for a, s in ("xw", "yh")]
    beyond += [rows[a] + 1.1 * rows[s] > 1 for a, s in ("xw", "yh")]
    at_edge = np.logical_or.reduce(beyond)
    return pd.DataFrame(
        {
            "box_percent": 100 * rows["w"].to_numpy() * rows["h"].to_numpy(),
            "brightness": brightness,
            "padding_percent": np.minimum(100, 100 * 2 * np.maximum(*bars) / 64),
            "at_photo_edge": np.asarray(at_edge).astype(int),
        }
    )


def predict(model, X: np.ndarray, workers: int = 2) -> np.ndarray:
    parts = np.array_split(X, max(1, len(X) // 1000))
    return np.concatenate(joblib.Parallel(workers)(joblib.delayed(model.predict)(part) for part in parts))


def score_gap(model, X: np.ndarray, truth, predicted) -> np.ndarray:
    """How far the model puts its wrong answer above the label. Large = confidently wrong."""
    scores = model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)
    if scores.ndim == 1:  # with two gestures scikit-learn returns one score, for the second
        scores = np.column_stack([-scores, scores])
    place = {label: i for i, label in enumerate(model.classes_)}
    at = np.arange(len(X))
    return scores[at, [place[p] for p in predicted]] - scores[at, [place[t] for t in truth]]


def time_per_crop(model, names: list[str], crops: np.ndarray) -> tuple[dict, np.ndarray]:
    """Milliseconds from a 64x64 crop array to a label, features included, on one thread."""

    def features(crop):
        return np.hstack([BLOCKS[name](crop) for name in names])

    with threadpool_limits(1):
        model.predict([features(crops[0])])  # the first call also loads libraries
        each, labels = [], []
        for crop in crops:
            start = time.perf_counter()
            labels.append(model.predict([features(crop)])[0])
            each.append(time.perf_counter() - start)
        start = time.perf_counter()
        X = np.stack([features(crop) for crop in crops])
        middle = time.perf_counter()
        model.predict(X)
        end = time.perf_counter()
    each, per = 1000 * np.array(each), 1000 / len(crops)
    return {
        "crops": len(crops),
        "single_mean": each.mean(),
        "single_median": np.median(each),
        "single_p95": np.percentile(each, 95),
        "batch": per * (end - start),
        "batch_features": per * (middle - start),
        "batch_predict": per * (end - middle),
    }, np.array(labels)


# ---------------- error analysis ----------------


def class_table(truth, predicted, labels) -> pd.DataFrame:
    precision, recall, f1, count = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    return pd.DataFrame(
        {"gesture": labels, "crops": count, "precision": precision, "recall": recall, "f1": f1}
    )


def pair_table(matrix: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Confusions of every pair of gestures, both directions added, most errors first."""
    total_errors = max(1, matrix.sum() - np.trace(matrix))
    table = []
    for i, a in enumerate(labels):
        for j in range(i + 1, len(labels)):
            a_as_b, b_as_a = int(matrix[i, j]), int(matrix[j, i])
            both = a_as_b + b_as_a
            crops = max(1, int(matrix[i].sum() + matrix[j].sum()))
            table.append((a, labels[j], a_as_b, b_as_a, both, 100 * both / crops, 100 * both / total_errors))
    columns = ["a", "b", "a_as_b", "b_as_a", "errors", "percent_of_crops", "percent_of_errors"]
    return pd.DataFrame(table, columns=columns).sort_values(
        "errors", ascending=False, ignore_index=True, kind="stable"
    )


def person_draws(people: np.ndarray, draws: int = 1000) -> np.ndarray:
    """Bootstrap by person: how often each crop counts in each draw. One person's photos are alike,
    so resampling single crops would make the ranges too narrow."""
    codes, names = pd.factorize(people)
    rng = np.random.default_rng(SEED)
    return rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws)[:, codes]


def group_table(
    values, edges, wrong: np.ndarray, truth: np.ndarray, people: np.ndarray, draws: np.ndarray
) -> pd.DataFrame:
    """Error rate in each range of a measurement, with a 95% range from resampling people.

    `expected` is the error rate the group would have if only its mix of gestures mattered, because
    some gestures are both harder and, for example, narrower (more padding) than others.
    """
    usual = pd.Series(wrong).groupby(np.asarray(truth)).transform("mean").to_numpy()
    bins = pd.cut(values, edges, include_lowest=True, duplicates="drop")
    table = []
    for interval in bins.categories:
        here = np.asarray(bins == interval)
        if not here.any():
            continue
        first = interval.left < np.min(values)
        low_end = f"{np.min(values):.1f}" if first else f"over {interval.left:.1f}"
        weight = draws[:, here]
        rates = (weight @ wrong[here]) / np.maximum(1, weight.sum(axis=1))
        low, high = np.percentile(rates, [2.5, 97.5])
        table.append(
            {
                "range": f"{low_end} to {min(interval.right, np.max(values)):.1f}",
                "crops": int(here.sum()),
                "people": len(set(people[here])),
                "errors": int(wrong[here].sum()),
                "error_percent": 100 * wrong[here].mean(),
                "low": 100 * low,
                "high": 100 * high,
                "expected": 100 * usual[here].mean(),
            }
        )
    return pd.DataFrame(table)


def people_summary(wrong: np.ndarray, truth: np.ndarray, people: np.ndarray, rounds: int = 200) -> dict:
    """Are errors concentrated in a few people? Compared with errors dropped on crops by chance.

    The chance version keeps everybody's photos and every gesture's error rate, so a person with many
    photos or hard gestures is allowed many errors there too.
    """
    codes, names = pd.factorize(people)
    usual = pd.Series(wrong).groupby(np.asarray(truth)).transform("mean").to_numpy()

    def describe(errors):
        per_person = np.sort(np.bincount(codes, weights=errors, minlength=len(names)))[::-1]
        total = max(1, per_person.sum())
        return [
            int((per_person > 0).sum()),
            100 * per_person[: max(1, round(len(names) / 100))].sum() / total,
            int(np.searchsorted(per_person.cumsum(), total / 2) + 1),
            int(per_person[0]),
        ]

    rng = np.random.default_rng(SEED)
    chance = np.mean([describe(rng.random(len(wrong)) < usual) for _ in range(rounds)], axis=0)
    keys = ["people_with_errors", "top1_percent_share", "people_for_half", "most_by_one"]
    return {
        "people": len(names),
        "seen": dict(zip(keys, describe(wrong), strict=True)),
        "chance": dict(zip(keys, chance, strict=True)),
    }


# ---------------- pictures ----------------


def font(size: int):
    return ImageFont.load_default(size)


def blue(share: float) -> tuple[int, int, int]:
    """Colour for 0..1 on a light-to-dark blue scale."""
    at = np.clip(share, 0, 1) * (len(BLUES) - 1)
    return tuple(int(np.interp(at, range(len(BLUES)), [c[k] for c in BLUES])) for k in range(3))


def draw_confusion(matrix: np.ndarray, labels: list[str], title: str, top: float = 10.0) -> Image.Image:
    """Row percentages. Blue shows errors only (full colour at `top`%), so the diagonal is grey."""
    percent = 100 * matrix / np.maximum(1, matrix.sum(axis=1, keepdims=True))
    cell, left, head = 64, 150, 190
    side = cell * len(labels)
    image = Image.new("RGB", (left + side + 30, head + side + 80), SURFACE)
    draw = ImageDraw.Draw(image)
    draw.text((20, 14), title, INK, font(26))
    draw.text((20, 50), "Each row adds up to 100% of the crops with that label.", MUTED, font(18))
    draw.text((left, 84), "Predicted gesture", MUTED, font(18))
    draw.text((20, head - 26), "Label", MUTED, font(18))
    for i, label in enumerate(labels):
        y = head + i * cell
        draw.text((left - 10, y + cell / 2), label, INK, font(18), anchor="rm")
        name = Image.new("L", (110, 24))
        ImageDraw.Draw(name).text((0, 12), label, 255, font(18), anchor="lm")
        name = name.rotate(45, expand=True, resample=Image.BICUBIC)
        image.paste(INK, (left + i * cell + 18, head - name.height + 4), name)
        for j in range(len(labels)):
            x, value = left + j * cell, percent[i, j]
            fill = GRID if i == j else blue(value / top)
            draw.rectangle((x + 1, y + 1, x + cell - 2, y + cell - 2), fill=fill)
            if value >= 0.05:
                ink = SURFACE if i != j and value / top > 0.45 else INK
                draw.text((x + cell / 2, y + cell / 2), f"{value:.1f}", ink, font(18), anchor="mm")
    note = f"Grey: correct. Blue: errors, darkest at {top:.0f}% or more. Empty: below 0.05%."
    draw.text((left, head + side + 24), note, MUTED, font(18))
    return image


def draw_f1(table: pd.DataFrame, macro: float, title: str) -> Image.Image:
    """Dot per gesture, best first, with the macro-F1 as a line."""
    table = table.sort_values("f1", ascending=False)
    low = max(0.0, np.floor(20 * table["f1"].min() - 0.5) / 20)
    left, width, head, step = 150, 720, 120, 38
    bottom = head + step * len(table)
    image = Image.new("RGB", (left + width + 90, bottom + 60), SURFACE)
    draw = ImageDraw.Draw(image)

    def at(value):
        return left + width * (value - low) / (1 - low)

    draw.text((20, 14), title, INK, font(26))
    for tick in np.arange(low, 1.001, 0.05):
        draw.line((at(tick), head, at(tick), bottom), GRID, 1)
        draw.text((at(tick), bottom + 8), f"{tick:.2f}", MUTED, font(18), anchor="mt")
    draw.line((at(macro), head - 8, at(macro), bottom), MUTED, 2)
    draw.text((at(macro), head - 12), f"macro-F1 {macro:.3f}", MUTED, font(18), anchor="mb")
    draw.text((left, bottom + 34), f"F1 (the axis starts at {low:.2f})", MUTED, font(18))
    for i, r in enumerate(table.itertuples()):
        y = head + step * (i + 0.5)
        draw.text((left - 12, y), r.gesture, INK, font(18), anchor="rm")
        draw.ellipse((at(r.f1) - 7, y - 7, at(r.f1) + 7, y + 7), fill=BLUES[2], outline=SURFACE, width=1)
        draw.text((at(r.f1) + 13, y), f"{r.f1:.3f}", INK, font(18), anchor="lm")
    return image


def draw_sheet(crops: np.ndarray, captions: list[tuple[str, str]], title: str, first_number=1, columns=8):
    """Crops (BGR) at 2.5 times their size, numbered, with two caption lines each."""
    size, wide, high = 160, 176, 222
    lines = -(-len(crops) // columns)
    image = Image.new("RGB", (24 + wide * columns, 56 + high * lines), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 12), title, INK, font(24))
    for n, (crop, (first, second)) in enumerate(zip(crops, captions, strict=True)):
        x, y = 16 + wide * (n % columns), 56 + high * (n // columns)
        photo = Image.fromarray(np.ascontiguousarray(crop[..., ::-1]))
        image.paste(photo.resize((size, size), Image.BICUBIC), (x, y))
        draw.text((x, y + size + 2), f"{first_number + n}. {first}", INK, font(16))
        draw.text((x, y + size + 22), second, INK, font(16))
    return image


def save_sheets(out: Path, name: str, crops, rows: pd.DataFrame) -> None:
    """Random errors, the most confident errors, the worst pairs, and correct crops to compare with."""
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob("*.png"):
        old.unlink()  # never mix pictures of two models
    errors = rows[rows["label"] != rows["predicted"]]

    def save(file, title, chosen, first_number=1):
        if len(chosen):
            captions = [(f"label {r.label}", f"model {r.predicted}") for r in chosen.itertuples()]
            sheet = draw_sheet(
                crops[chosen["position"].to_numpy()], captions, f"{title} ({name})", first_number
            )
            sheet.save(sheets / f"{file}.png")

    random = errors.sample(min(96, len(errors)), random_state=SEED)
    save("errors_random_1", "Random errors, 1 to 48", random[:48])
    save("errors_random_2", "Random errors, 49 to 96", random[48:], first_number=49)
    save("errors_confident", "Most confident errors", errors.sort_values("gap", ascending=False)[:48])
    pairs = errors.apply(lambda r: " and ".join(sorted((r["label"], r["predicted"]))), axis=1)
    for rank, pair in enumerate(pairs.value_counts().index[:4] if len(errors) else [], 1):
        part = errors[pairs == pair]
        save(f"pair_{rank}", f"Errors between {pair}", part.sample(min(32, len(part)), random_state=SEED))
    right = rows[rows["label"] == rows["predicted"]]
    examples = right.sample(frac=1, random_state=SEED).groupby("label").head(4).sort_values("label")
    save("correct_examples", "Correct crops, up to 4 per gesture", examples)


# ---------------- report ----------------


def markdown(table: pd.DataFrame, digits: int = 1) -> str:
    def text(value):
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(table.columns) + " |", "|" + " --- |" * table.shape[1]]
    lines += ["| " + " | ".join(map(text, r)) + " |" for r in table.itertuples(index=False)]
    return "\n".join(lines)


def require_private(folder: Path) -> None:
    """Stop unless git ignores the folder or it is outside any repository: crops show real people."""
    folder = folder.resolve()
    here = next(p for p in [folder, *folder.parents] if p.is_dir())
    inside = subprocess.run(["git", "-C", here, "rev-parse", "--is-inside-work-tree"], capture_output=True)
    if inside.returncode == 0:
        probe = folder / "sheets" / "photo.png"
        if subprocess.run(["git", "-C", here, "check-ignore", "-q", probe], check=False).returncode != 0:
            raise ValueError(f"{folder} is not git-ignored; photos of people must stay out of the repo")


def evaluate(args) -> str:
    rows, crops = load_cache(args.cache)
    train, val = split_indices(rows, N_TRAIN, args.split)
    labels = sorted(rows["label"].unique())
    if args.fit_b6:
        print("training the B-6 winner...", file=sys.stderr, flush=True)
        X_train = combine(args.features, crops, args.cache, train)
        with threadpool_limits(1):
            fitted = baseline_model(SEED).fit(X_train, rows["label"].to_numpy()[train])
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, args.model, compress=3)
        del X_train, fitted
    model = joblib.load(args.model)

    X = combine(args.features, crops, args.cache, val)
    if getattr(model, "n_features_in_", X.shape[1]) != X.shape[1]:
        raise ValueError(
            f"the model expects {model.n_features_in_} values but {'+'.join(args.features)} gives "
            f"{X.shape[1]}; pass the --features it was trained on"
        )
    print(f"predicting {len(val)} validation crops...", file=sys.stderr, flush=True)
    rows = rows.iloc[val].assign(position=val, predicted=predict(model, X)).reset_index(drop=True)
    truth, predicted, people = (rows[c].to_numpy(dtype=object) for c in ("label", "predicted", "user_id"))
    wrong = truth != predicted
    rows["gap"] = 0.0
    if wrong.any():
        rows.loc[wrong, "gap"] = score_gap(model, X[wrong], truth[wrong], predicted[wrong])
    rows = pd.concat([rows, measure(rows, np.asarray(crops[val]))], axis=1)

    print("timing and error analysis...", file=sys.stderr, flush=True)
    timed = np.random.default_rng(SEED).choice(len(val), min(args.n_time, len(val)), replace=False)
    speed, timed_labels = time_per_crop(model, args.features, np.stack([crops[i] for i in val[timed]]))
    changed = int((timed_labels != predicted[timed]).sum())

    matrix = confusion_matrix(truth, predicted, labels=labels)
    macro, accuracy = macro_f1(truth, predicted), accuracy_score(truth, predicted)
    per_class, pairs = class_table(truth, predicted, labels), pair_table(matrix, labels)
    draws = person_draws(people)
    code = {label: i for i, label in enumerate(labels)}
    t, p = (np.array([code[v] for v in values]) for values in (truth, predicted))
    f1s = [macro_f1(np.repeat(t, d), np.repeat(p, d)) for d in draws[:500]]
    low, high = np.percentile(f1s, [2.5, 97.5])

    for folder in (args.charts, args.out):
        folder.mkdir(parents=True, exist_ok=True)
    draw_confusion(matrix, labels, f"Confusion matrix, {args.name}").save(
        args.charts / "evaluation_confusion.png"
    )
    draw_f1(per_class, macro, f"F1 per gesture, {args.name}").save(args.charts / "evaluation_f1.png")
    save_sheets(args.out, args.name, crops, rows)
    rows.to_csv(args.out / "predictions.csv", index=False)

    asked = {frozenset(pair) for pair in ASKED_PAIRS}
    is_asked = pairs.apply(lambda r: frozenset((r["a"], r["b"])) in asked, axis=1)
    pairs.insert(0, "rank", np.arange(1, len(pairs) + 1))
    text = [
        f"# Evaluation: {args.name}",
        f"Model file {args.model.name}, features {'+'.join(args.features)}, {len(val)} validation crops of "
        f"{len(set(people))} people.",
        f"Accuracy {accuracy:.4f}, macro-F1 {macro:.4f} (95% range {low:.4f} to {high:.4f}, resampling "
        f"people), {int(wrong.sum())} errors.",
        "## Per gesture",
        markdown(per_class, 3),
        "## Most confused pairs",
        markdown(pairs[:10]),
        "## Pairs the story asks about",
        markdown(pairs[is_asked]),
    ]
    seen_photos = rows.groupby("user_id")["user_id"].transform("size").to_numpy()
    fifths = [0, 0.2, 0.4, 0.6, 0.8, 1]
    groups = {
        "Hand box, % of the photo area (five equal groups)": ("box_percent", fifths),
        "Brightness without padding, 0 to 255 (five equal groups)": ("brightness", fifths),
        "Black padding, % of the crop": ("padding_percent", [0, 5, 15, 25, 35, 50, 100]),
        "Hand at the edge of the photo (0 no, 1 yes)": ("at_photo_edge", [-1, 0, 1]),
    }
    for title, (column, edges) in groups.items():
        values = rows[column].to_numpy()
        edges = np.quantile(values, edges) if edges is fifths else edges
        text += [f"## {title}", markdown(group_table(values, edges, wrong, truth, people, draws))]
    counts = group_table(seen_photos, [0, 1, 5, 20, 50, np.inf], wrong, truth, people, draws)
    text += ["## Validation photos of the same person", markdown(counts)]
    who = people_summary(wrong, truth, people)
    text += [
        f"## Who the errors come from ({who['people']} people)",
        markdown(pd.DataFrame({"": who["seen"].keys(), "seen": who["seen"].values(),
                               "by chance": who["chance"].values()})),
        "## Time per crop (ms, one thread, 64x64 array to label)",
        markdown(pd.DataFrame([speed]), 2),
        f"Labels that differ between one-at-a-time and cached features: {changed} of {len(timed)}.",
    ]  # fmt: skip
    report = "\n\n".join(text) + "\n"
    (args.out / "report.md").write_text(report, encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="saved pipeline (.joblib)")
    parser.add_argument("--features", default="hog8", help="blocks joined with +, e.g. hog8+hog16")
    parser.add_argument("--name", required=True, help="written on every output, e.g. 'final model'")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "trackB_evaluation")
    parser.add_argument("--charts", type=Path, help="folder for the two charts (default: --out)")
    parser.add_argument("--n-time", type=int, default=2000, help="crops to time")
    parser.add_argument("--fit-b6", action="store_true", help="first train the B-6 winner into --model")
    args = parser.parse_args(argv)
    args.features = args.features.split("+")
    args.charts = args.charts or args.out
    unknown = set(args.features) - set(BLOCKS)
    if unknown:
        parser.error(f"unknown feature blocks {sorted(unknown)}; choose from {sorted(BLOCKS)}")
    if args.fit_b6 and (ROOT / "trackB" / "models") in args.model.resolve().parents:
        parser.error("--fit-b6 is for scratch models; trackB/models/ holds only the submitted one")
    require_private(args.out)
    print(evaluate(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
