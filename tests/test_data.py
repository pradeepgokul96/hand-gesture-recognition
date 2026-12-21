import json
from pathlib import Path

import pandas as pd
import pytest

from common.data import COLUMNS, load_hagrid_json, to_pixels


def write_json(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_json_keeps_only_project_classes(tmp_path):
    p = write_json(
        tmp_path,
        {
            "img1": {
                "bboxes": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.1, 0.1]],
                "labels": ["call", "no_gesture"],
                "user_id": "u1",
            }
        },
    )
    df = load_hagrid_json([p])
    assert list(df.columns) == COLUMNS
    assert df["label"].tolist() == ["call"]
    assert df.iloc[0][["x", "y", "w", "h"]].tolist() == [0.1, 0.2, 0.3, 0.4]


def test_json_mismatched_boxes_and_labels_raise(tmp_path):
    p = write_json(
        tmp_path, {"img1": {"bboxes": [[0, 0, 1, 1]], "labels": ["call", "fist"], "user_id": "u1"}}
    )
    with pytest.raises(ValueError):
        load_hagrid_json([p])


def test_json_empty_file_gives_empty_frame_with_columns(tmp_path):
    df = load_hagrid_json([write_json(tmp_path, {})])
    assert df.empty
    assert list(df.columns) == COLUMNS


def test_to_pixels_scales_and_does_not_mutate():
    df = pd.DataFrame([["i", "call", "u", 0.5, 0.25, 0.25, 0.5]], columns=COLUMNS)
    out = to_pixels(df, 640, 480)
    assert out.iloc[0][["x", "y", "w", "h"]].tolist() == [320, 120, 160, 240]
    assert df.iloc[0]["x"] == 0.5


def test_to_pixels_per_row_sizes():
    df = pd.DataFrame(
        [["a", "call", "u", 0.5, 0.5, 0.1, 0.1], ["b", "fist", "u", 0.5, 0.5, 0.1, 0.1]], columns=COLUMNS
    )
    out = to_pixels(df, pd.Series([100, 200]), pd.Series([100, 400]))
    assert out["x"].tolist() == [50, 100]
    assert out["h"].tolist() == [10, 40]
