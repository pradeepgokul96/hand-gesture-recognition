"""Story A-1: HOG features for hand and background windows."""

import numpy as np
import pandas as pd
import pytest

from common.metrics import iou
from trackA import features as F
from trackA import make_features


@pytest.fixture
def photo():
    """A 512x683 BGR photo with a bright 'hand' square at (200, 300), 80x100 px."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 60, size=(683, 512, 3), dtype=np.uint8)
    image[300:400, 200:280] = 220
    box = (200 / 512, 300 / 683, 80 / 512, 100 / 683)
    return image, box


def test_hog_has_the_story_parameters():
    feats = F.hog_features(np.zeros((64, 64), np.uint8))
    # 64/8 = 8 cells -> 7x7 blocks of 2x2 cells x 9 orientations
    assert feats.shape == (7 * 7 * 2 * 2 * 9,) and feats.dtype == np.float32


def test_hog_refuses_other_window_sizes():
    with pytest.raises(ValueError, match="64x64"):
        F.hog_features(np.zeros((32, 64), np.uint8))


def test_positive_is_box_plus_margin_resized(photo):
    image, box = photo
    gray = F.to_gray(image)
    box_px = F.box_to_pixels(box, 512, 683)
    assert box_px == pytest.approx((200, 300, 80, 100))
    window = F.positive_window(gray, box_px)
    assert window.shape == (64, 64)
    # the hand fills the middle of the window; the margin keeps some background at the edges
    assert window[32, 32] > 200
    assert window[1, 1] < 100


def test_negatives_avoid_the_hand(photo):
    image, box = photo
    box_px = F.box_to_pixels(box, 512, 683)
    negs = F.negative_boxes(512, 683, box_px, np.random.default_rng(42))
    assert len(negs) == F.N_NEGATIVES
    for x, y, w, h in negs:
        assert w == h and 0 <= x and 0 <= y and x + w <= 512 and y + h <= 683
        assert iou((x, y, w, h), box_px) < F.NEG_MAX_IOU


def test_negatives_cover_a_range_of_scales(photo):
    _, box = photo
    box_px = F.box_to_pixels(box, 512, 683)
    sides = [w for _, _, w, _ in F.negative_boxes(512, 683, box_px, np.random.default_rng(42), n=200)]
    side = F.window_side(box_px)
    assert min(sides) >= 0.5 * side - 1e-6 and max(sides) <= 2 * side + 1e-6


def test_a_hand_filling_the_photo_gives_fewer_negatives():
    negs = F.negative_boxes(100, 100, (2, 2, 96, 96), np.random.default_rng(42), max_tries=5)
    assert len(negs) < F.N_NEGATIVES


def test_windows_for_image_is_one_positive_then_negatives(photo):
    image, box = photo
    X, y = F.windows_for_image(image, box, "img1")
    assert X.shape == (1 + F.N_NEGATIVES, 1764)
    assert y.tolist() == [1] + [0] * F.N_NEGATIVES


def test_same_photo_always_gives_the_same_features(photo):
    image, box = photo
    a, _ = F.windows_for_image(image, box, "img1")
    b, _ = F.windows_for_image(image, box, "img1")
    c, _ = F.windows_for_image(image, box, "img2")
    assert np.array_equal(a, b)
    assert not np.array_equal(a[1:], c[1:])


def test_make_features_writes_the_cache(photo, tmp_path):
    cv2 = pytest.importorskip("cv2")
    image, box = photo
    images = tmp_path / "photos" / "train"
    images.mkdir(parents=True)
    rows, split_rows = [], []
    for p in range(10):
        image_id = f"img{p}"
        cv2.imwrite(str(images / f"{image_id}.jpg"), image)
        rows.append((image_id, ["call", "fist"][p % 2], *box, f"user{p}"))
        split_rows.append((image_id, f"user{p}", p % 5))
    csv = tmp_path / "train.csv"
    pd.DataFrame(rows, columns=["image_id", "sign", "x", "y", "w", "h", "user_id"]).to_csv(csv, index=False)
    split_csv = tmp_path / "split.csv"
    pd.DataFrame(split_rows, columns=["image_id", "user_id", "fold"]).to_csv(split_csv, index=False)

    out = tmp_path / "cache"
    args = ["--annotations", str(csv), "--images", str(tmp_path / "photos"), "--split", str(split_csv)]
    assert make_features.main([*args, "--out", str(out)]) == 0
    X, y = np.load(out / "train_X.npy"), np.load(out / "train_y.npy")
    ids = pd.read_csv(out / "train_image_ids.csv")["image_id"]
    assert len(X) == len(y) == len(ids) == 8 * (1 + F.N_NEGATIVES)  # folds 1-4 are training
    assert int(y.sum()) == 8
    assert np.load(out / "val_y.npy").sum() == 2
    assert set(ids).isdisjoint(pd.read_csv(out / "val_image_ids.csv")["image_id"])
