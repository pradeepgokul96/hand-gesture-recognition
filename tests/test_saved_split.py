"""Story F-2: the split is saved once (seed 42) and both tracks read the same file."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.split import (
    VAL_FOLD,
    LeakageError,
    apply_split,
    assign_folds,
    load_split,
    person_split,
    save_split,
    saved_folds,
    train_val,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def hands():
    """40 people, 5 images each, and every 10th image holds a second hand of the same person."""
    rng = np.random.default_rng(42)
    rows = []
    for p in range(40):
        for i in range(5):
            image_id = f"img{p}_{i}"
            label = rng.choice(["call", "fist", "palm"])
            rows.append((image_id, label, f"user{p}"))
            if (p * 5 + i) % 10 == 0:
                rows.append((image_id, rng.choice(["call", "fist", "palm"]), f"user{p}"))
    df = pd.DataFrame(rows, columns=["image_id", "label", "user_id"])
    return df.assign(x=0.1, y=0.1, w=0.2, h=0.2)


def test_folds_cover_every_row_and_keep_people_together(hands):
    fold = assign_folds(hands)
    assert set(fold) == {0, 1, 2, 3, 4}
    assert (hands.assign(fold=fold).groupby("user_id")["fold"].nunique() == 1).all()


def test_saved_split_matches_person_split(hands, tmp_path):
    path = tmp_path / "split.csv"
    save_split(hands, path)
    train, val = train_val(hands, path)
    expected_train, expected_val = person_split(hands)
    assert set(val["image_id"]) == set(expected_val["image_id"])
    assert set(train["image_id"]) == set(expected_train["image_id"])
    assert len(train) + len(val) == len(hands)


def test_saved_file_has_one_row_per_image(hands, tmp_path):
    path = tmp_path / "split.csv"
    saved = save_split(hands, path)
    on_disk = pd.read_csv(path)
    assert list(on_disk.columns) == ["image_id", "user_id", "fold"]
    assert len(on_disk) == hands["image_id"].nunique() == len(saved)


def test_saving_twice_gives_the_same_file(hands, tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    save_split(hands, a)
    save_split(hands.sample(frac=1, random_state=42), b)
    assert a.read_text() == b.read_text()


def test_load_split_catches_a_person_in_two_folds(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("image_id,user_id,fold\na,u1,0\nb,u1,1\n")
    with pytest.raises(LeakageError, match="u1"):
        load_split(path)


def test_image_with_two_people_is_refused(hands, tmp_path):
    bad = pd.concat([hands, hands.iloc[[0]].assign(user_id="someone_else")], ignore_index=True)
    with pytest.raises(ValueError, match="more than one person or fold"):
        save_split(bad, tmp_path / "split.csv")


def test_rows_missing_from_the_split_are_refused(hands, tmp_path):
    path = tmp_path / "split.csv"
    save_split(hands, path)
    extra = pd.concat([hands, hands.iloc[[0]].assign(image_id="new_image")], ignore_index=True)
    with pytest.raises(ValueError, match="1 row"):
        apply_split(extra, load_split(path))


def test_saved_folds_are_person_independent(hands, tmp_path):
    path = tmp_path / "split.csv"
    save_split(hands, path)
    folds = list(saved_folds(hands, path))
    assert len(folds) == 5
    users = hands["user_id"].to_numpy()
    for train_idx, val_idx in folds:
        assert set(users[train_idx]).isdisjoint(users[val_idx])
    _, val = train_val(hands, path)
    assert set(hands.iloc[folds[VAL_FOLD][1]]["image_id"]) == set(val["image_id"])


def test_make_split_script_writes_the_file(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("make_split", ROOT / "scripts" / "make_split.py")
    make_split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_split)
    csv = tmp_path / "train.csv"
    rows = ["image_id,sign,x,y,w,h,user_id"]
    for p in range(10):
        for i in range(3):
            rows.append(f"img{p}_{i},{['call', 'fist', 'palm'][i]},0.1,0.1,0.2,0.2,user{p}")
    csv.write_text("\n".join(rows) + "\n")
    out = tmp_path / "split.csv"
    assert make_split.main(["--annotations", str(csv), "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 30
    printed = capsys.readouterr().out
    assert "shared people between train and val: 0" in printed
    assert "people by user_id length" in printed
