"""Story B-10: the final model is trained without fold 0, and the saved file is the one that is scored."""

import joblib
import numpy as np
import pandas as pd
import pytest

from common.metrics import macro_f1
from trackB import data_vs_tuning, train_final, tune
from trackB.augment import flip
from trackB.features import hog8


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """120 crops of 40 people: a bright bar at the left (fist), right (palm) or top (peace), plus noise."""
    rng = np.random.default_rng(42)
    crops = rng.integers(0, 60, (120, 64, 64, 3), dtype=np.uint8)
    which, user = np.tile(np.arange(3), 40), np.repeat(np.arange(40), 3)
    for crop, kind in zip(crops, which, strict=True):
        crop[[np.s_[10:50, 8:24], np.s_[10:50, 40:56], np.s_[8:24, 10:50]][kind]] = 220
    rows = pd.DataFrame(
        {
            "image_id": [f"img{i}" for i in range(120)],
            "label": np.array(["fist", "palm", "peace"])[which],
            "user_id": [f"user{u}" for u in user],
        }
    )
    rows.to_csv(tmp_path / "rows.csv", index=False)
    rows[["image_id", "user_id"]].assign(fold=user % 5).to_csv(tmp_path / "split.csv", index=False)
    np.save(tmp_path / "crops.npy", crops)
    np.save(tmp_path / "hog8.npy", np.stack([hog8(c) for c in crops]))
    monkeypatch.setattr(data_vs_tuning, "N_TRAIN", 30)
    monkeypatch.setitem(tune.TUNED_PARAMS, "pca_size", 5)
    return tmp_path, crops, rows, user % 5


def run(folder, *args):
    fixed = ["--cache", folder, "--split", folder / "split.csv", "--workers", 1]
    return train_final.main([str(a) for a in [*fixed, *args]])


class Recorder:
    """Stands in for the pipeline and keeps what it was trained on."""

    def fit(self, X, y):
        Recorder.X, Recorder.y = X, y
        return self


@pytest.mark.parametrize("flips", [False, True])
def test_trains_on_every_training_crop_and_never_on_fold_0(cached, monkeypatch, flips):
    folder, crops, rows, fold = cached
    monkeypatch.setattr(train_final, "tuned_model", Recorder)
    train_final.train(folder, folder / "m.joblib", flips, None, folder / "split.csv", 1)
    train = data_vs_tuning.nested_training(rows, None, folder / "split.csv")
    assert sorted(train) == list(np.flatnonzero(fold != 0))
    labels = rows["label"].to_numpy()[train]
    real = np.stack([hog8(crops[i]) for i in train])
    if flips:
        mirrored = np.stack([hog8(flip(crops[i])) for i in train])
        assert np.array_equal(Recorder.X, np.concatenate([real, mirrored]))
        assert list(Recorder.y) == [*labels, *labels]
    else:
        assert np.array_equal(Recorder.X, real) and list(Recorder.y) == list(labels)


def test_the_saved_file_gives_the_printed_score(cached, capsys):
    folder, _, rows, fold = cached
    assert run(folder, "--model", folder / "models" / "m.joblib") == 0
    model = joblib.load(folder / "models" / "m.joblib")
    predicted = model.predict(np.load(folder / "hog8.npy")[fold == 0])
    expected = macro_f1(rows["label"].to_numpy()[fold == 0], predicted)
    out = capsys.readouterr().out
    assert "trained on 96 crops" in out and f"macro-F1 {expected:.4f}" in out and "on 24 crops" in out


def test_compare_prints_the_gain_and_the_decision(cached, capsys):
    folder, *_ = cached
    run(folder, "--model", folder / "a.joblib")
    assert run(folder, "--compare", folder / "a.joblib", folder / "a.joblib") == 0
    assert "gain +0.0000 [+0.0000, +0.0000]: do not keep" in capsys.readouterr().out


@pytest.mark.parametrize(
    "gain, low, keep",
    [(0.004, 0.001, True), (0.004, 0.0, False), (0.003, 0.001, False), (0.01, -0.001, False)],
)
def test_flip_rule(gain, low, keep):
    assert train_final.keep_flips(gain, low) is keep
