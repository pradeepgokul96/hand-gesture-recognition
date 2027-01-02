"""Story B-7: the search is grouped by person and leak-free. Small made-up data, so the scores mean nothing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from common.metrics import macro_f1
from common.split import LeakageError
from trackB import tune

LABELS = ["fist", "palm", "peace"]
SMALL_GRID = {"pca": [PCA(3), tune.NO_PCA], "clf__C": [1.0, 10.0]}


@pytest.fixture
def people():
    """150 crops of 50 people, 3 each, with features near one centre per gesture."""
    rng = np.random.default_rng(42)
    which = np.tile(np.arange(3), 50)
    X = rng.normal(0, 1.5, (3, 6))[which] + rng.normal(0, 1, (150, 6))
    user = np.repeat(np.arange(50), 3)
    rows = pd.DataFrame(
        {
            "image_id": [f"img{i}" for i in range(150)],
            "label": np.array(LABELS)[which],
            "user_id": [f"user{u}" for u in user],
        }
    )
    return X.astype(np.float32), rows, user % 5


@pytest.fixture
def cached(tmp_path, people):
    X, rows, fold = people
    rows.to_csv(tmp_path / "rows.csv", index=False)
    rows[["image_id", "user_id"]].assign(fold=fold).to_csv(tmp_path / "split.csv", index=False)
    np.save(tmp_path / "crops.npy", np.zeros((150, 64, 64, 3), np.uint8))
    np.save(tmp_path / "hog8.npy", X)
    return tmp_path


def test_folds_are_stratified_and_keep_each_person_on_one_side(people):
    X, rows, _ = people
    found, _ = tune.search(tune.svc_model(), SMALL_GRID, X, rows)
    expected = StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, rows.label, rows.user_id)
    for (fit, held), (fit2, held2) in zip(found.cv, expected, strict=True):
        assert np.array_equal(fit, fit2) and np.array_equal(held, held2)
        assert not set(rows.user_id.iloc[fit]) & set(rows.user_id.iloc[held])


def test_a_person_on_both_sides_stops_the_search(people, monkeypatch):
    X, rows, _ = people
    monkeypatch.setattr("common.split.StratifiedGroupKFold.split", lambda *a: [(np.arange(4), np.arange(4))])
    with pytest.raises(LeakageError):
        tune.search(tune.svc_model(), SMALL_GRID, X, rows)


def test_scaler_and_pca_are_fitted_on_the_training_part_only(people, monkeypatch):
    X, rows, _ = people
    sizes = {StandardScaler: [], PCA: []}
    for step in sizes:
        original = step.fit_transform

        def spy(self, X, *args, _step=step, _original=original, **kwargs):
            sizes[_step].append(len(X))
            return _original(self, X, *args, **kwargs)

        monkeypatch.setattr(step, "fit_transform", spy)
    found, _ = tune.search(tune.svc_model(), {"pca": [PCA(3)]}, X, rows)
    assert sizes[StandardScaler] == sizes[PCA] == [len(fit) for fit, _ in found.cv]


def test_score_is_the_shared_macro_f1(people):
    X, rows, _ = people
    found, cpu = tune.search(tune.svc_model(), {"clf__C": [1.0]}, X, rows)
    fit, held = found.cv[0]
    y = rows.label.to_numpy()
    predicted = tune.svc_model().fit(X[fit], y[fit]).predict(X[held])
    assert found.scoring == "f1_macro"
    assert found.cv_results_["split0_test_score"][0] == pytest.approx(macro_f1(y[held], predicted))
    assert cpu > 0


def test_table_has_every_setting_best_first(people):
    X, rows, _ = people
    table = tune.results_table(tune.search(tune.svc_model(), SMALL_GRID, X, rows)[0])
    assert set(zip(table.pca, table.C, strict=True)) == {(3, 1.0), (3, 10.0), ("none", 1.0), ("none", 10.0)}
    assert table.cv_mean.is_monotonic_decreasing
    folds = table.loc[0, [f"fold_{k}" for k in range(1, 6)]].astype(float)
    assert table.cv_mean[0] == pytest.approx(folds.mean())
    assert table.cv_std[0] == pytest.approx(folds.std(ddof=1))


def test_grids_include_no_pca_and_untuned_settings_are_the_baseline():
    assert tune.NO_PCA in tune.GRIDS["coarse"][1]["pca"]
    steps = dict(tune.svc_model().steps)
    assert list(steps) == ["scale", "pca", "clf"]
    assert (steps["clf"].C, steps["clf"].gamma, steps["clf"].kernel) == (1.0, "scale", "rbf")


def test_search_data_never_contains_fold_0(cached, people):
    _, rows, fold = people
    _, used = tune.load_training(cached, n_train=100, split=cached / "split.csv")
    assert len(used) == 100
    assert not set(used.user_id) & set(rows.user_id[fold == 0])


def test_tuned_model_has_the_logged_settings_and_is_new_each_time():
    model = tune.tuned_model()
    assert model is not tune.tuned_model()
    assert [name for name, _ in model.steps] == ["scale", "pca", "clf"]
    assert model["pca"].n_components == tune.TUNED_PARAMS["pca_size"]
    assert (model["clf"].C, model["clf"].gamma) == (tune.TUNED_PARAMS["C"], tune.TUNED_PARAMS["gamma"])


def test_script_searches_saves_and_confirms(cached, capsys, monkeypatch):
    monkeypatch.setitem(tune.TUNED_PARAMS, "pca_size", 3)
    monkeypatch.setitem(tune.GRIDS, "coarse", (tune.svc_model, SMALL_GRID))
    args = ["--cache", cached, "--split", cached / "split.csv", "--n-train", 100, "--jobs", 1]
    args += ["--grid", "coarse", "--out", cached / "b7", "--confirm"]
    assert tune.main([str(a) for a in args]) == 0
    saved = pd.read_csv(cached / "b7_coarse.csv")
    assert len(saved) == 4 and saved.cv_mean.between(0, 1).all() and (saved.search_cpu_s > 0).all()
    printed = capsys.readouterr().out
    assert "coarse: 4 settings" in printed and "macro_f1: " in printed
