"""Person-independent train/validation split (story F-2).

Images of one person must never appear in both training and validation,
so every split in this project goes through these functions.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import SEED


class LeakageError(AssertionError):
    """Raised when one person appears on both sides of a split."""


def assert_no_leak(train_groups, val_groups) -> None:
    shared = set(np.asarray(train_groups)) & set(np.asarray(val_groups))
    if shared:
        sample = sorted(map(str, shared))[:5]
        raise LeakageError(f"{len(shared)} person IDs in both train and validation, e.g. {sample}")


def person_split(
    df: pd.DataFrame,
    label_col: str = "label",
    group_col: str = "user_id",
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out roughly 1/n_splits of people, keeping class balance where possible."""
    folds = list(grouped_folds(df, label_col, group_col, n_splits, seed))
    train_idx, val_idx = folds[0]
    train, val = df.iloc[train_idx], df.iloc[val_idx]
    assert_no_leak(train[group_col], val[group_col])
    return train.reset_index(drop=True), val.reset_index(drop=True)


N_FOLDS = 5
VAL_FOLD = 0  # the fold person_split() holds out
# Committed, so Track A and Track B train and validate on exactly the same people.
SPLIT_PATH = Path(__file__).resolve().parent.parent / "splits" / "person_split.csv"


def assign_folds(
    df: pd.DataFrame,
    label_col: str = "label",
    group_col: str = "user_id",
    n_splits: int = N_FOLDS,
    seed: int = SEED,
) -> pd.Series:
    """Fold number (0..n_splits-1) for every row; fold VAL_FOLD is the person_split validation set."""
    fold = np.full(len(df), -1)
    for k, (_, val_idx) in enumerate(grouped_folds(df, label_col, group_col, n_splits, seed)):
        fold[val_idx] = k
    return pd.Series(fold, index=df.index, name="fold")


def save_split(
    df: pd.DataFrame,
    path: str | Path = SPLIT_PATH,
    label_col: str = "label",
    group_col: str = "user_id",
    n_splits: int = N_FOLDS,
) -> pd.DataFrame:
    """Write image_id, user_id and fold (seed 42) so both tracks read the very same split."""
    folds = df[["image_id", group_col]].assign(
        fold=assign_folds(df, label_col, group_col, n_splits).to_numpy()
    )
    per_image = folds.drop_duplicates().sort_values("image_id").reset_index(drop=True)
    clash = per_image["image_id"][per_image["image_id"].duplicated()]
    if not clash.empty:
        raise ValueError(
            f"{clash.nunique()} image(s) have more than one person or fold, e.g. {clash.iloc[0]}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(path, index=False)
    return per_image


def load_split(path: str | Path = SPLIT_PATH, group_col: str = "user_id") -> pd.DataFrame:
    """The saved split, checked again so that no person sits in two folds."""
    split = pd.read_csv(path, dtype={"image_id": str, group_col: str, "fold": int})
    folds_per_person = split.groupby(group_col)["fold"].nunique()
    if (folds_per_person > 1).any():
        person = folds_per_person[folds_per_person > 1].index[0]
        raise LeakageError(f"{path}: person {person} is in more than one fold")
    return split


def apply_split(
    df: pd.DataFrame, split: pd.DataFrame, val_fold: int = VAL_FOLD, group_col: str = "user_id"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and validation rows of `df` according to a saved split."""
    fold = df["image_id"].map(split.set_index("image_id")["fold"])
    missing = int(fold.isna().sum())
    if missing:
        raise ValueError(
            f"{missing} row(s) are not in the saved split; regenerate it with scripts/make_split.py"
        )
    train, val = df[fold != val_fold], df[fold == val_fold]
    assert_no_leak(train[group_col], val[group_col])
    return train.reset_index(drop=True), val.reset_index(drop=True)


def train_val(df: pd.DataFrame, path: str | Path = SPLIT_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The one train/validation split both tracks use: `train, val = train_val(load_course_csv(...))`."""
    return apply_split(df, load_split(path))


def saved_folds(df: pd.DataFrame, path: str | Path = SPLIT_PATH) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, val_idx) for each saved fold, for person-grouped cross-validation."""
    split = load_split(path)
    fold = df["image_id"].map(split.set_index("image_id")["fold"])
    if fold.isna().any():
        raise ValueError("some rows are not in the saved split; regenerate it with scripts/make_split.py")
    fold = fold.to_numpy()
    for k in sorted(set(fold)):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def grouped_folds(
    df: pd.DataFrame,
    label_col: str = "label",
    group_col: str = "user_id",
    n_splits: int = 5,
    seed: int = SEED,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) folds grouped by person, for cross-validation."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    groups = df[group_col].to_numpy()
    for train_idx, val_idx in cv.split(df, df[label_col], groups):
        assert_no_leak(groups[train_idx], groups[val_idx])
        yield train_idx, val_idx
