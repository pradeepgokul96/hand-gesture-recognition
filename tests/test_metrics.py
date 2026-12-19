import pytest

from common.metrics import iou, macro_f1, mean_iou, share_at_least


def test_identical_boxes_score_one():
    assert iou((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)


def test_disjoint_boxes_score_zero():
    assert iou((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0


def test_missed_detection_scores_zero():
    assert iou(None, (0, 0, 10, 10)) == 0.0


def test_half_overlap():
    # 10x10 boxes shifted by 5 px: intersection 50, union 150.
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_margin_box_caps_iou():
    # A box 1.2x larger on each side, perfectly centred, gives 1/1.44 (story A-5).
    truth = (100, 100, 100, 100)
    padded = (90, 90, 120, 120)
    assert iou(padded, truth) == pytest.approx(1 / 1.44)


def test_mean_iou_counts_misses_as_zero():
    truth = [(0, 0, 10, 10), (0, 0, 10, 10)]
    assert mean_iou([(0, 0, 10, 10), None], truth) == pytest.approx(0.5)


def test_mean_iou_rejects_length_mismatch():
    with pytest.raises(ValueError):
        mean_iou([(0, 0, 1, 1)], [(0, 0, 1, 1), (0, 0, 1, 1)])


def test_share_at_least():
    truth = [(0, 0, 10, 10)] * 2
    assert share_at_least([(0, 0, 10, 10), (5, 0, 10, 10)], truth, 0.5) == pytest.approx(0.5)


def test_macro_f1_weights_classes_equally():
    y_true = ["a", "a", "a", "b"]
    y_pred = ["a", "a", "a", "a"]
    # Class a: F1 = 6/7; class b: F1 = 0. Macro average = 3/7.
    assert macro_f1(y_true, y_pred) == pytest.approx(3 / 7)
