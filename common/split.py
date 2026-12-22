"""Person-independent train/validation split (story F-2).

Images of one person must never appear in both training and validation,
so every split in this project goes through these functions.
"""

from __future__ import annotations

from collections.abc import Iterator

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
