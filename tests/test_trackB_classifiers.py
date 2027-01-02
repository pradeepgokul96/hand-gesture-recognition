"""Story B-6: the classifier comparison is fair. Small made-up data, so the scores mean nothing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common.split import LeakageError
from trackB import compare_classifiers as cc

LABELS = ["fist", "palm", "peace"]


@pytest.fixture
def cached(tmp_path):
    """150 rows, 50 people with 3 crops each, 5 folds, and ready-made features near one centre per class."""
    rng = np.random.default_rng(42)
    people = np.repeat(np.arange(50), 3)
    labels = np.tile(LABELS, 50)
    centres = rng.normal(0, 3, (3, 6))
    X = centres[np.tile(np.arange(3), 50)] + rng.normal(0, 1, (150, 6))
    ids, users = [f"img{i}" for i in range(150)], [f"user{p}" for p in people]
    pd.DataFrame({"image_id": ids, "label": labels, "user_id": users}).to_csv(
        tmp_path / "rows.csv", index=False
    )
    pd.DataFrame({"image_id": ids, "user_id": users, "fold": people % 5}).to_csv(
        tmp_path / "split.csv", index=False
    )
    np.save(tmp_path / "crops.npy", np.zeros((150, 64, 64, 3), np.uint8))
    np.save(tmp_path / "hog8.npy", X.astype(np.float32))
    return tmp_path


def test_at_least_five_models_each_behind_the_same_scaler():
    assert len(cc.MODELS) >= 5
    for name in [*cc.MODELS, *cc.CHECKS]:
        steps = cc.build(name).steps
        assert len(steps) == 2 and isinstance(steps[0][1], StandardScaler)


def test_every_model_gets_the_same_people_separated_folds(cached, monkeypatch):
    seen = {}

    def spy(name, X_train, y_train, X_val, y_val):
        seen.setdefault(name, []).append((np.array(X_train), np.array(X_val)))
        return {"macro_f1": 0.5}

    monkeypatch.setattr(cc, "fit_and_score", spy)
    results = cc.compare(["kNN", "RBF SVC"], cached, n_train=100, split=cached / "split.csv")
    assert results.fold.tolist() == [1, 2, 3, 4, 0] * 2
    for a, b in zip(seen["kNN"], seen["RBF SVC"], strict=True):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

    X = np.load(cached / "hog8.npy")
    fold = pd.read_csv(cached / "split.csv")["fold"].to_numpy()

    def folds_of(part):
        return {int(fold[np.flatnonzero((X == row).all(axis=1))[0]]) for row in part}

    for k, (fitted, tested) in zip([1, 2, 3, 4, 0], seen["kNN"], strict=True):
        assert folds_of(tested) == {k}
        assert folds_of(fitted) == {1, 2, 3, 4} - {k}  # fold 0 is never trained on
    assert len(seen["kNN"][-1][0]) == 100 and len(seen["kNN"][-1][1]) == 30


def test_a_person_in_two_folds_is_refused(cached):
    split = pd.read_csv(cached / "split.csv")
    split.loc[0, "fold"] = 1  # user0 is otherwise in fold 0
    split.to_csv(cached / "split.csv", index=False)
    with pytest.raises(LeakageError):
        cc.compare(["kNN"], cached, n_train=100, split=cached / "split.csv")


def test_winner_comes_from_cross_validation_not_fold_0():
    def rows(name, cv, final):
        times = {"fit_s": 1.0, "fit_cpu_s": 1.0, "predict_ms": 1.0, "predict_cpu_ms": 1.0, "converged": True}
        return [{"model": name, "fold": k, "macro_f1": s, **times} for k, s in enumerate([final, *cv])]

    table = cc.summarise(pd.DataFrame(rows("a", [0.7] * 4, 0.99) + rows("b", [0.7, 0.8, 0.9, 0.8], 0.5)))
    assert table.model.tolist() == ["b", "a"]
    assert table.cv_mean.tolist() == pytest.approx([0.8, 0.7])
    assert table.cv_std[0] == pytest.approx(np.std([0.7, 0.8, 0.9, 0.8], ddof=1))


def test_a_model_that_stops_early_is_reported(monkeypatch):
    monkeypatch.setitem(cc.MODELS, "short", lambda: LogisticRegression(max_iter=1))
    X = np.random.default_rng(42).normal(size=(60, 5))
    y = np.repeat(LABELS, 20)
    assert not cc.fit_and_score("short", X, y, X, y)["converged"]
    assert cc.fit_and_score("kNN", X, y, X, y)["converged"]


def test_script_prints_the_table_and_saves_every_fold(cached, capsys):
    args = ["--cache", cached, "--split", cached / "split.csv", "--out", cached / "out.csv"]
    assert cc.main([str(a) for a in [*args, "--models", "kNN", "RBF SVC"]]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4 and lines[0].startswith("| Model | CV macro-F1")
    saved = pd.read_csv(cached / "out.csv")
    assert len(saved) == 10 and saved.macro_f1.between(0, 1).all()
    assert cc.main(["--merge", str(cached / "out.csv")]) == 0
    assert capsys.readouterr().out.splitlines() == lines
