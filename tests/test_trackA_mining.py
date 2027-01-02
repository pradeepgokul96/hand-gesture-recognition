"""Story A-2: scanning a photo and mining hard negatives."""

import numpy as np
import pytest

from common.crops import square_window
from common.metrics import iou
from trackA import features as F
from trackA.mining import hard_negatives
from trackA.scan import scan_windows

ZERO = np.zeros(1764)


@pytest.fixture
def gray():
    cv2 = pytest.importorskip("cv2")
    noise = np.random.default_rng(42).integers(0, 256, size=(192, 256), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 4)


def test_scan_covers_every_level_inside_the_photo():
    boxes, scores = scan_windows(np.zeros((128, 192), np.uint8), ZERO, 0.5)
    # levels 128x192, 102x154, 82x123 and 66x98 give 45 + 18 + 8 + 3 windows
    assert boxes.shape == (74, 4) and scores.tolist() == [0.5] * 74
    assert boxes[1].tolist() == [16, 0, 64, 64]
    assert sorted(set(boxes[:, 2].round(2))) == [64, 80, 100, 125]
    assert (boxes[:, :2] >= 0).all()
    assert (boxes[:, 0] + boxes[:, 2] <= 193).all() and (boxes[:, 1] + boxes[:, 3] <= 129).all()


def test_scan_of_a_photo_smaller_than_a_window_is_empty():
    boxes, scores = scan_windows(np.zeros((40, 300), np.uint8), ZERO, 1.0)
    assert boxes.shape == (0, 4) and len(scores) == 0


def test_scan_scores_agree_with_features_of_the_same_window(gray):
    weights = np.random.default_rng(42).normal(size=1764)
    boxes, scores = scan_windows(gray, weights, 0.0)
    level0 = boxes[:, 2] == 64
    cut = [F.hog_features(square_window(gray, b)) @ weights for b in boxes[level0]]
    assert np.corrcoef(cut, scores[level0])[0, 1] > 0.9


def test_hard_negatives_avoid_the_hand_and_respect_the_cap(gray):
    hand = (80, 60, 70, 70)
    boxes, X = hard_negatives(gray, hand, ZERO, 1.0, cap=7)  # bias 1: every window is a false positive
    assert boxes.shape == (7, 4) and X.shape == (7, 1764) and X.dtype == np.float32
    assert all(iou(b, hand) < F.NEG_MAX_IOU for b in boxes)


def test_hard_negatives_are_the_highest_scoring_ones(gray):
    hand, weights = (80, 60, 70, 70), np.random.default_rng(42).normal(size=1764)
    boxes, scores = scan_windows(gray, weights, 5.0)
    allowed = [s for b, s in zip(boxes, scores, strict=True) if s > 0 and iou(b, hand) < F.NEG_MAX_IOU]
    mined, _ = hard_negatives(gray, hand, weights, 5.0, cap=3)
    lookup = {tuple(b): s for b, s in zip(boxes, scores, strict=True)}
    assert [lookup[tuple(b)] for b in mined] == sorted(allowed, reverse=True)[:3]


def test_mined_features_are_cut_like_the_training_windows(gray):
    boxes, X = hard_negatives(gray, (80, 60, 70, 70), ZERO, 1.0, cap=5)
    assert np.array_equal(X, np.stack([F.hog_features(square_window(gray, b)) for b in boxes]))


def test_a_photo_with_no_false_positives_gives_nothing(gray):
    boxes, X = hard_negatives(gray, (80, 60, 70, 70), ZERO, -1.0)
    assert boxes.shape == (0, 4) and X.shape == (0, 1764)
