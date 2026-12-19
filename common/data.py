"""Annotation loading (story F-1).

HaGRID stores one JSON file per gesture: {image_id: {"bboxes": [[x, y, w, h], ...],
"labels": [...], "user_id": ...}} with boxes normalised to [0, 1] and (x, y) the
top-left corner. If the course's Kaggle data uses a CSV instead, add a loader
here that returns the same columns, so nothing downstream has to change.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

CLASSES = (
    "call",
    "dislike",
    "fist",
    "four",
    "grabbing",
    "grip",
    "one",
    "palm",
    "peace",
    "point",
    "rock",
    "stop",
    "three_gun",
    "thumb_index",
    "two_up",
)

COLUMNS = ["image_id", "label", "user_id", "x", "y", "w", "h"]


def load_hagrid_json(paths: Iterable[str | Path], classes: Iterable[str] = CLASSES) -> pd.DataFrame:
    """One row per annotated hand whose label is in `classes`; boxes stay normalised."""
    keep = set(classes)
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            annotations = json.load(f)
        for image_id, ann in annotations.items():
            for box, label in zip(ann["bboxes"], ann["labels"], strict=True):
                if label in keep:
                    rows.append((image_id, label, ann["user_id"], *box))
    return pd.DataFrame(rows, columns=COLUMNS)


def to_pixels(df: pd.DataFrame, width: int | pd.Series, height: int | pd.Series) -> pd.DataFrame:
    """Return a copy with x, y, w, h converted from [0, 1] to pixels."""
    out = df.copy()
    out["x"] = out["x"] * width
    out["w"] = out["w"] * width
    out["y"] = out["y"] * height
    out["h"] = out["h"] * height
    return out
