"""Make and save the person-independent split both tracks use (story F-2).

    python scripts/make_split.py --annotations data/train.csv

Writes splits/person_split.csv (image_id, user_id, fold; seed 42, 5 folds; fold 0 is
validation) and prints the numbers for the experiments/log.csv row. Commit the CSV.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.data import load_course_csv, load_hagrid_json  # noqa: E402
from common.split import SPLIT_PATH, VAL_FOLD, apply_split, load_split, save_split  # noqa: E402


def summary(df, split) -> list[str]:
    train, val = apply_split(df, split)
    lengths = df.drop_duplicates("user_id")["user_id"].astype(str).str.len().value_counts().sort_index()
    per_class = val["label"].value_counts()
    lines = [
        f"rows {len(df)}, images {df['image_id'].nunique()}, people {df['user_id'].nunique()}",
        f"train: {len(train)} rows, {train['user_id'].nunique()} people",
        f"val (fold {VAL_FOLD}): {len(val)} rows ({len(val) / len(df):.1%}), {val['user_id'].nunique()} people",
        "shared people between train and val: " + str(len(set(train["user_id"]) & set(val["user_id"]))),
        f"val rows per class: min {per_class.min()} max {per_class.max()} over {len(per_class)} classes",
        "people by user_id length: " + ", ".join(f"{n} chars: {c}" for n, c in lengths.items()),
    ]
    for fold, group in split.groupby("fold"):
        lines.append(f"fold {fold}: {len(group)} images, {group['user_id'].nunique()} people")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=SPLIT_PATH)
    args = parser.parse_args(argv)

    frames = [
        load_course_csv(p) if p.suffix.lower() == ".csv" else load_hagrid_json([p]) for p in args.annotations
    ]
    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    save_split(df, args.out)
    split = load_split(args.out)
    print(f"wrote {args.out}")
    for line in summary(df, split):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
