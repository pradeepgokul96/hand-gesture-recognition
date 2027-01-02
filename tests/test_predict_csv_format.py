"""predict.py must write the same columns and units as the Kaggle sample submissions."""

import csv

import cv2
import joblib
import numpy as np
import pytest

from trackA import predict as predict_a
from trackB import predict as predict_b


class OneLabelModel:
    def predict(self, X):
        return ["palm"] * len(X)


def run(module, tmp_path, sizes):
    """Run main() on blank images of the given {name: (width, height)}; return the CSV rows."""
    images = tmp_path / "images"
    images.mkdir()
    for name, (width, height) in sizes.items():
        cv2.imwrite(str(images / f"{name}.png"), np.zeros((height, width, 3), np.uint8))
    model = tmp_path / "model.joblib"
    joblib.dump(OneLabelModel(), model)
    out = tmp_path / "out.csv"
    args = ["--input", str(images), "--output", str(out), "--model", str(model)]
    assert module.main(args) == 0
    with open(out, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_track_a_writes_fractions_of_each_images_own_size(tmp_path, monkeypatch):
    monkeypatch.setattr(predict_a, "detect", lambda model, image: (50, 20, 100, 40))
    rows = run(predict_a, tmp_path, {"a1": (200, 100), "b2": (400, 200)})
    assert rows[0] == ["id", "x", "y", "w", "h"]
    assert [r[0] for r in rows[1:]] == ["a1", "b2"]
    assert [float(v) for v in rows[1][1:]] == pytest.approx([0.25, 0.2, 0.5, 0.4])
    assert [float(v) for v in rows[2][1:]] == pytest.approx([0.125, 0.1, 0.25, 0.2])


def test_track_b_writes_id_and_label(tmp_path, monkeypatch):
    monkeypatch.setattr(predict_b, "features", lambda crop: np.zeros(3))
    rows = run(predict_b, tmp_path, {"a1": (64, 64), "b2": (64, 64)})
    assert rows == [["id", "label"], ["a1", "palm"], ["b2", "palm"]]
