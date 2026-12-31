from pathlib import Path

import numpy as np
import pytest

from common.crops import CROP_SIZE, load_photo, make_crop, square_window

ROOT = Path(__file__).resolve().parent.parent
RECIPE = ROOT / "data" / "crop_recipe.py"  # organisers' file from the Track B data (git-ignored)


# ---- make_crop: the organisers' Track B recipe ----


def test_crop_is_64x64_bgr_uint8():
    image = np.zeros((683, 512, 3), dtype=np.uint8)
    crop = make_crop(image, (0.2, 0.3, 0.1, 0.2))
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3) and crop.dtype == np.uint8


def test_colour_order_is_bgr_like_cv2():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[..., 0] = 200  # blue channel in cv2's BGR order
    crop = make_crop(image, (0.25, 0.25, 0.5, 0.5))
    assert crop[32, 32].tolist() == [200, 0, 0]


def test_margin_is_ten_percent_of_width_and_height():
    image = np.zeros((200, 200), dtype=np.uint8)
    image[50:150, 50:150] = 255  # box 100x100 at (50, 50); margin 10 px each side
    crop = make_crop(image, (0.25, 0.25, 0.5, 0.5), size=120)
    # 120 px crop of a 120 px region: 10 px black margin, then white
    assert crop[5, 60].max() == 0 and crop[15, 60].min() == 255


def test_box_is_clipped_then_padded_black_and_centred():
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    # tall box touching the top edge: the clipped crop is narrower than tall, so it is
    # padded left and right, not shifted
    crop = make_crop(image, (0.4, 0.0, 0.1, 0.8), size=64)
    assert crop[32, 0].max() == 0 and crop[32, 63].max() == 0
    assert crop[32, 32].min() == 255


def test_pillow_and_array_and_path_inputs_agree(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
    path = tmp_path / "p.png"
    cv2.imwrite(str(path), image)
    box = (0.1, 0.2, 0.3, 0.25)
    from_array = make_crop(image, box)
    assert np.array_equal(from_array, make_crop(path, box))
    assert np.array_equal(from_array, make_crop(load_photo(path), box))


def test_empty_box_rejected():
    with pytest.raises(ValueError):
        make_crop(np.zeros((10, 10), dtype=np.uint8), (0.1, 0.1, 0, 0.5))


@pytest.mark.skipif(not RECIPE.exists(), reason="organisers' crop_recipe.py is not in data/")
def test_matches_the_organisers_recipe_on_20_photos():
    import importlib.util

    spec = importlib.util.spec_from_file_location("compare_crops", ROOT / "scripts" / "compare_crops.py")
    compare_crops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_crops)
    assert compare_crops.main(["--recipe", str(RECIPE), "--n", "20"]) == 0


# ---- square_window: Track A sliding-window cut ----


def test_window_is_square_and_fixed_size():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    crop = square_window(image, (100, 100, 40, 80))
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert crop.dtype == np.uint8


def test_window_outside_image_is_padded():
    image = np.full((100, 100), 255, dtype=np.uint8)
    crop = square_window(image, (-50, -50, 100, 100), size=10)
    # Top-left quarter came from outside the image, so it is pad (0).
    assert crop[0, 0] == 0
    assert crop[-1, -1] == 255


def test_window_margin_grows_the_box():
    image = np.zeros((200, 200), dtype=np.uint8)
    image[90:110, 90:110] = 255  # 20x20 white square
    tight = square_window(image, (90, 90, 20, 20), size=20)
    loose = square_window(image, (90, 90, 20, 20), margin=0.5, size=20)
    assert tight.mean() > loose.mean()


def test_window_empty_box_rejected():
    with pytest.raises(ValueError):
        square_window(np.zeros((10, 10), dtype=np.uint8), (0, 0, 0, 5))
