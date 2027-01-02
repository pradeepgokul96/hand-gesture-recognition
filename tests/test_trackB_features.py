"""Story B-3: cached crops and HOG features."""

import numpy as np
import pandas as pd
import pytest

from common.crops import load_photo, make_crop
from trackB import compare_features, dataset, features

cv2 = pytest.importorskip("cv2")


@pytest.fixture
def cached(tmp_path):
    rng = np.random.default_rng(42)
    photos = tmp_path / "photos"
    photos.mkdir()
    rows, split = [], []
    for i in range(40):
        photo = rng.integers(0, 60, (100, 80, 3), dtype=np.uint8)
        label = ["fist", "palm"][i % 2]
        photo[40:60, 20:60] = 255 if label == "fist" else photo[40:60, 20:60]
        photo[20:80, 35:45] = photo[20:80, 35:45] if label == "fist" else 255
        cv2.imwrite(str(photos / f"img{i}.jpg"), photo)
        rows.append((f"img{i}", label, 0.2, 0.2, 0.6, 0.6, f"user{i}"))
        split.append((f"img{i}", f"user{i}", (i // 2) % 5))
    names = ["image_id", "sign", "x", "y", "w", "h", "user_id"]
    pd.DataFrame(rows, columns=names).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(split, columns=["image_id", "user_id", "fold"]).to_csv(tmp_path / "split.csv", index=False)
    dataset.build_cache(tmp_path / "train.csv", photos, tmp_path / "cache", workers=1)
    return tmp_path


def test_cached_crops_are_make_crop_in_row_order(cached):
    rows, crops = dataset.load_cache(cached / "cache")
    for i in (0, 7, 39):
        r = rows.iloc[i]
        expected = make_crop(load_photo(cached / "photos" / f"{r.image_id}.jpg"), (r.x, r.y, r.w, r.h))
        assert np.array_equal(crops[i], expected)


def test_split_indices_keep_people_apart_and_match_the_baseline_sample(cached):
    from common.split import SEED, train_val

    rows, _ = dataset.load_cache(cached / "cache")
    train, val = dataset.split_indices(rows, 10, cached / "split.csv")
    assert not set(rows.user_id[train]) & set(rows.user_id[val])
    expected = train_val(rows, cached / "split.csv")[0].sample(10, random_state=SEED)
    assert rows.image_id[train].tolist() == expected.image_id.tolist()
    fold = dataset.fold_numbers(rows, cached / "split.csv")
    assert (fold[val] == 0).all() and (fold[train] != 0).all()


@pytest.mark.parametrize(("name", "size"), [("hog8", 1764), ("hog16", 324)])
def test_hog_size_and_lighting(name, size):
    crop = np.random.default_rng(42).integers(0, 120, (64, 64, 3), dtype=np.uint8)
    f = features.BLOCKS[name](crop)
    assert f.shape == (size,) and f.dtype == np.float32 and np.isfinite(f).all()
    gray = crop[..., 0]  # one channel, so doubling is exact (colour to gray rounds)
    assert np.allclose(features.BLOCKS[name](gray), features.BLOCKS[name](gray * 2), atol=1e-4)
    assert not features.BLOCKS[name](np.zeros((64, 64, 3), np.uint8)).any()  # black crop: no edges


def test_hog_refuses_other_sizes():
    with pytest.raises(ValueError, match="64x64"):
        features.hog8(np.zeros((32, 32), np.uint8))


def test_block_is_computed_once(cached, monkeypatch):
    crops = dataset.load_cache(cached / "cache")[1]
    first = features.block("hog16", crops, cached / "cache")
    monkeypatch.setattr(features, "compute", lambda *a, **k: pytest.fail("computed twice"))
    assert np.array_equal(first, features.block("hog16", crops, cached / "cache"))


def test_compare_features_prints_one_line_per_set(cached, capsys):
    args = ["--cache", cached / "cache", "--split", cached / "split.csv", "--workers", 1]
    assert compare_features.main([str(a) for a in [*args, "--features", "hog16", "pixels+hog16"]]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and "324 values" in out[0] and "1108 values" in out[1]
