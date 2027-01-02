"""Story B-9: augmented training crops and the comparison script."""

import numpy as np
import pandas as pd
import pytest

from common.crops import make_crop
from trackB import augment, compare_augmentation, dataset

cv2 = pytest.importorskip("cv2")
BOX = (0.3, 0.3, 0.4, 0.3)


@pytest.fixture
def photo():
    return np.random.default_rng(42).integers(1, 256, (120, 90, 3), dtype=np.uint8)


@pytest.mark.parametrize("kind", augment.KINDS)
def test_same_row_gives_the_same_crop_and_another_row_differs(photo, kind):
    first, again, other = (augment.augment(photo, BOX, kind, augment.rng_for(kind, r)) for r in (5, 5, 6))
    assert first.shape == (64, 64, 3) and first.dtype == np.uint8
    assert np.array_equal(first, again)
    assert np.array_equal(first, other) == (kind == "flip")  # only the flip has nothing random


def test_unknown_kind_is_refused(photo):
    with pytest.raises(ValueError, match="unknown kind"):
        augment.augment(photo, BOX, "blur", np.random.default_rng(42))


def test_jitter_stays_within_ten_percent():
    rng = np.random.default_rng(42)
    x, y, w, h = BOX
    for _ in range(200):
        a, b, c, d = augment.jitter_box(BOX, rng)
        assert abs(a + c / 2 - x - w / 2) <= 0.1 * w + 1e-9
        assert abs(b + d / 2 - y - h / 2) <= 0.1 * h + 1e-9
        assert 0.9 <= c / w <= 1.1 and d / h == pytest.approx(c / w)


def test_jitter_is_cut_from_the_photo_with_the_moved_box(photo):
    moved = augment.jitter_box(BOX, augment.rng_for("jitter", 3))
    got = augment.augment(photo, BOX, "jitter", augment.rng_for("jitter", 3))
    assert np.array_equal(got, make_crop(photo, moved))


def test_angles_are_ten_to_fifteen_degrees_both_ways():
    rng = np.random.default_rng(42)
    angles = np.array([augment.random_angle(rng) for _ in range(200)])
    assert ((np.abs(angles) >= 10) & (np.abs(angles) <= 15)).all()
    assert (angles > 0).any() and (angles < 0).any()


def test_rotation_keeps_the_box_centre_and_adds_no_black():
    photo = np.full((120, 90, 3), 200, np.uint8)
    photo[18:23, 11:16] = 90  # a mark at the centre of a box that touches the photo's corner
    box = (0.0, 0.0, 27 / 90, 41 / 120)
    turned = augment.rotate_photo(photo, box, 15)
    assert turned.shape == photo.shape and turned.min() >= 90
    assert turned[20, 13].tolist() == [90, 90, 90]


def test_zoom_keeps_the_hand_in_the_box_even_at_the_edge():
    photo = np.zeros((200, 100, 3), np.uint8)
    photo[160:200, 70:100] = 255
    zoomed, (x, y, w, h) = augment.zoom_photo(photo, (0.7, 0.8, 0.3, 0.2), 1.1)
    assert zoomed.shape == photo.shape and w > 0.3 and h > 0.2
    assert x + w <= 1.0001 and y + h <= 1.0001
    inside = zoomed[round(y * 200) + 2 : round((y + h) * 200), round(x * 100) + 2 : round((x + w) * 100)]
    assert inside.min() > 250


def test_relight_clips():
    out = augment.relight(np.array([[0, 128, 255]], np.uint8), 1.1, 20)
    assert out.tolist() == [[7, 148, 255]]


@pytest.fixture
def cached(tmp_path):
    rng = np.random.default_rng(42)
    photos = tmp_path / "photos"
    photos.mkdir()
    rows, split = [], []
    for i in range(80):
        image = rng.integers(0, 60, (100, 80, 3), dtype=np.uint8)
        label = ["fist", "palm"][i % 2]
        image[(slice(40, 60), slice(20, 60)) if label == "fist" else (slice(20, 80), slice(35, 45))] = 255
        cv2.imwrite(str(photos / f"img{i}.jpg"), image)
        rows.append((f"img{i}", label, 0.2, 0.2, 0.6, 0.6, f"user{i // 2}"))
        split.append((f"img{i}", f"user{i // 2}", (i // 2) % 5))
    names = ["image_id", "sign", "x", "y", "w", "h", "user_id"]
    pd.DataFrame(rows, columns=names).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(split, columns=["image_id", "user_id", "fold"]).to_csv(tmp_path / "split.csv", index=False)
    dataset.build_cache(tmp_path / "train.csv", photos, tmp_path / "cache", workers=1)
    return tmp_path


def test_groups_never_mix_training_and_validation_people(cached):
    rows, _ = dataset.load_cache(cached / "cache")
    g = compare_augmentation.choose_rows(rows, 12, 8, cached / "split.csv")
    training = np.concatenate([g["sample"], g["extra1"], g["extra2"]])
    assert len(training) == len(set(training)) == 48  # the controls are all different crops
    assert not set(rows.user_id[training]) & set(rows.user_id[g["val"]])
    assert set(g["subset"]) <= set(g["val"]) and len(g["subset"]) == 8
    used = {group for parts in compare_augmentation.SETS.values() for group, _ in parts}
    assert used == {"sample", "extra1", "extra2"}


def test_compare_script_scores_every_set(cached, capsys):
    args = ["--photos", cached / "photos", "--cache", cached / "cache", "--work", cached / "work"]
    args += ["--split", cached / "split.csv", "--n-train", 12, "--n-subset", 8, "--workers", 1]
    assert compare_augmentation.main([str(a) for a in args]) == 0
    out = capsys.readouterr().out
    for name, size in {"none": 12, "combined": 24, "all3": 48, "real4x": 48}.items():
        assert any(line.split()[:2] == [name, str(size)] for line in out.splitlines())
    saved = np.load(cached / "work" / "n12_v8" / "pred_none.npz")
    assert len(saved["clean"]) == 16 and len(saved["photo"]) == len(saved["jitter"]) == 8
