import numpy as np
import pytest

from common.crops import CROP_SIZE, make_crop


def test_crop_is_square_and_fixed_size():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    crop = make_crop(image, (100, 100, 40, 80))
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert crop.dtype == np.uint8


def test_box_outside_image_is_padded():
    image = np.full((100, 100), 255, dtype=np.uint8)
    crop = make_crop(image, (-50, -50, 100, 100), size=10)
    # Top-left quarter came from outside the image, so it is pad (0).
    assert crop[0, 0] == 0
    assert crop[-1, -1] == 255


def test_margin_grows_the_box():
    image = np.zeros((200, 200), dtype=np.uint8)
    image[90:110, 90:110] = 255  # 20x20 white square
    tight = make_crop(image, (90, 90, 20, 20), size=20)
    loose = make_crop(image, (90, 90, 20, 20), margin=0.5, size=20)
    assert tight.mean() > loose.mean()


def test_empty_box_rejected():
    with pytest.raises(ValueError):
        make_crop(np.zeros((10, 10), dtype=np.uint8), (0, 0, 0, 5))
