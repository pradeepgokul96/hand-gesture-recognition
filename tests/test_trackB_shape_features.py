"""Story B-5: shape features from the hand outline."""

import numpy as np
import pytest

from trackB import shape_features as sf
from trackB.features import BLOCKS

cv2 = pytest.importorskip("cv2")

SKIN, WALL = (120, 150, 200), (160, 160, 160)  # BGR


def hand(fingers: int) -> np.ndarray:
    """A skin-coloured palm with straight fingers on a grey wall.

    Fingertips form an arc, as on a real hand: a tip level with its neighbours is not a hull corner,
    and OpenCV reports one gap per hull side.
    """
    crop = np.full((64, 64, 3), WALL, np.uint8)
    crop[36:58, 8:56] = SKIN
    for i in range(fingers):
        top = 14 if i in (0, 3) else 6
        crop[top:40, 8 + 14 * i : 14 + 14 * i] = SKIN
    return crop


def test_block_is_registered():
    assert BLOCKS["shape"] is sf.shape


@pytest.mark.parametrize("adaptive", [True, False])
def test_gaps_between_fingers_are_counted(adaptive):
    four, fist = sf.shape(hand(4), adaptive), sf.shape(hand(0), adaptive)
    assert four[8] == 3 and fist[8] == 0
    assert four[7] < 0.9 < fist[7] <= 1  # solidity drops when the fingers are spread


@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("kind", ["black", "one colour", "noise", "tiny blob"])
def test_bad_crops_give_finite_fixed_length(kind, adaptive):
    crop = np.zeros((64, 64, 3), np.uint8)
    if kind == "one colour":
        crop[:] = SKIN
    elif kind == "noise":
        crop = np.random.default_rng(42).integers(0, 256, crop.shape, dtype=np.uint8)
    elif kind == "tiny blob":
        crop[:] = WALL
        crop[30:35, 30:35] = SKIN
    f = sf.shape(crop, adaptive)
    assert f.shape == (sf.N_VALUES,) and f.dtype == np.float32 and np.isfinite(f).all()
    if kind in ("black", "tiny blob"):
        assert not f.any()


def test_black_padding_is_never_skin():
    crop = hand(4)
    crop[:, :6] = 0
    assert not sf.skin_mask(crop)[:, :4].any()


def test_colour_cast_moves_the_adaptive_threshold():
    blue = np.clip(hand(4).astype(int) + (60, 0, -60), 0, 255).astype(np.uint8)
    assert not sf.shape(blue, adaptive=False).any()
    assert sf.shape(blue)[8] == 3


def test_outline_opencv_refuses_counts_as_no_gaps(monkeypatch):
    def refuse(*args):
        raise cv2.error("not monotonous")

    monkeypatch.setattr(cv2, "convexityDefects", refuse)
    assert sf.shape(hand(4))[8] == 0


def test_other_sizes_are_refused():
    with pytest.raises(ValueError, match="64x64"):
        sf.shape(np.zeros((32, 32, 3), np.uint8))
