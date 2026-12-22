import numpy as np
import pandas as pd
import pytest

from common.split import LeakageError, assert_no_leak, grouped_folds, person_split


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    users = np.repeat([f"u{i}" for i in range(40)], 5)
    labels = rng.choice(["call", "fist", "palm"], size=len(users))
    return pd.DataFrame({"user_id": users, "label": labels})


def test_person_split_has_no_shared_people(frame):
    train, val = person_split(frame)
    assert set(train.user_id).isdisjoint(val.user_id)
    assert len(train) + len(val) == len(frame)


def test_person_split_is_reproducible(frame):
    _, val_a = person_split(frame)
    _, val_b = person_split(frame)
    assert val_a.equals(val_b)


def test_every_fold_is_person_independent(frame):
    groups = frame.user_id.to_numpy()
    for train_idx, val_idx in grouped_folds(frame):
        assert set(groups[train_idx]).isdisjoint(groups[val_idx])


def test_leak_is_caught():
    with pytest.raises(LeakageError):
        assert_no_leak(["u1", "u2"], ["u2", "u3"])


def test_common_seed_is_shared():
    import common
    import common.split

    assert common.SEED == 42 and common.split.SEED is common.SEED
