"""Story B-8: nested, leak-free training sets and honest costs. Small made-up data, so scores mean nothing."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from common.metrics import macro_f1
from trackB import data_vs_tuning as b8
from trackB import tune
from trackB.compare_augmentation import choose_rows

LABELS = np.array(["fist", "palm", "peace"])


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """300 crops of 100 people; fold 0 holds 20 of them. The first sample has 60 crops."""
    rng = np.random.default_rng(42)
    which, user = np.tile(np.arange(3), 100), np.repeat(np.arange(100), 3)
    X = rng.normal(0, 1.5, (3, 6))[which] + rng.normal(0, 1, (300, 6))
    rows = pd.DataFrame(
        {
            "image_id": [f"img{i}" for i in range(300)],
            "label": LABELS[which],
            "user_id": [f"user{u}" for u in user],
            "x": 0.1,
            "y": 0.1,
            "w": 0.5,
            "h": 0.5,
        }
    )
    rows.to_csv(tmp_path / "rows.csv", index=False)
    rows[["image_id", "user_id"]].assign(fold=user % 5).to_csv(tmp_path / "split.csv", index=False)
    np.save(tmp_path / "crops.npy", np.zeros((300, 64, 64, 3), np.uint8))
    np.save(tmp_path / "hog8.npy", X.astype(np.float32))
    monkeypatch.setattr(b8, "N_TRAIN", 60)
    monkeypatch.setitem(tune.TUNED_PARAMS, "pca_size", 3)
    return tmp_path, rows, user % 5


def test_each_training_set_contains_the_smaller_ones_and_nobody_from_fold_0(cached):
    folder, rows, fold = cached
    sets = [b8.nested_training(rows, n, folder / "split.csv") for n in (60, 120, 240)]
    for small, large in zip(sets, sets[1:], strict=False):
        assert np.array_equal(large[: len(small)], small)
    assert sorted(sets[-1]) == list(np.flatnonzero(fold != 0))


def test_training_sets_are_the_ones_of_b9(cached):
    folder, rows, _ = cached
    groups = choose_rows(rows, 60, 10, folder / "split.csv")
    expected = np.concatenate([groups["sample"], groups["extra1"], groups["extra2"]])
    assert np.array_equal(b8.nested_training(rows, 240, folder / "split.csv"), expected)


def test_run_keeps_predictions_and_does_not_train_twice(cached, monkeypatch):
    folder, rows, fold = cached
    b8.run("tuned", 120, folder, folder, folder / "split.csv", n_seen=50)
    kept = np.load(folder / "tuned_120.npz")
    train = b8.nested_training(rows, 120, folder / "split.csv")
    X, y = np.load(folder / "hog8.npy"), rows.label.to_numpy()
    model = tune.tuned_model().fit(X[train], y[train])
    assert np.array_equal(kept["predicted"], model.predict(X[fold == 0]))
    assert kept["train_f1"] == pytest.approx(macro_f1(y[train[:50]], model.predict(X[train[:50]])))
    assert kept["n_train"] == 120
    monkeypatch.setitem(b8.MODELS, "tuned", None)  # would fail if it were trained again
    assert b8.run("tuned", 120, folder, folder, folder / "split.csv") == "tuned 120"


def test_costs_count_added_crops_longer_fit_and_search():
    table = pd.DataFrame(
        {
            "model": ["untuned", "untuned", "tuned"],
            "n_train": [1000, 3000, 1000],
            "fit_s": [10.0, 30.0, 10.0],
            "val_f1": [0.90, 0.92, 0.91],
        }
    )
    found = b8.add_costs(table, per_crop_ms=8.0, search_s=3600)
    assert found.extra_cpu_h.tolist() == pytest.approx([0, 36 / 3600, 1.0])  # 2000 x 8 ms + 20 s
    assert np.isnan(found.gain_per_cpu_h[0])
    assert found.gain_per_cpu_h[1:].tolist() == pytest.approx([2.0, 0.01])


def test_script_prints_all_arms_and_saves_the_chart(cached, capsys, monkeypatch):
    folder, _, _ = cached
    monkeypatch.setattr(b8, "prepare_ms", lambda *a: 5.0)
    for name in b8.MODELS:
        for size in (60, 240):  # made here, because a new process would not see the small settings
            b8.run(name, size, folder, folder, folder / "split.csv")
    args = ["--photos", folder, "--cache", folder, "--work", folder, "--split", folder / "split.csv"]
    args += ["--sizes", 60, 240, "--workers", 1, "--chart", folder / "curve.png"]
    assert b8.main([str(a) for a in args]) == 0
    assert "tuned 60 -> tuned 240" in capsys.readouterr().out
    assert len(pd.read_csv(folder / "results.csv")) == 4
    assert Image.open(folder / "curve.png").width > 800
