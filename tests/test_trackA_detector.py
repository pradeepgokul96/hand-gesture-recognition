"""Story A-3: the sliding-window detector."""

import csv

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.svm import LinearSVC

from common.crops import square_window
from common.metrics import iou
from trackA import evaluate_detector, predict
from trackA import features as F
from trackA.detector import best_box, detect_hands, nms

HAND = (150, 75, 100, 100)  # x, y, w, h in pixels: not a 64 px window, so the pyramid must find it


def make_photo(hand=HAND, size=(300, 400)):
    """Soft noise with a ring pattern as the 'hand'."""
    cv2 = pytest.importorskip("cv2")
    noise = np.random.default_rng(42).integers(90, 160, size=size, dtype=np.uint8)
    image = cv2.GaussianBlur(noise, (0, 0), 3)
    x, y, w, h = hand
    yy, xx = np.mgrid[0:h, 0:w]
    image[y : y + h, x : x + w] = np.where(np.hypot(xx - w / 2, yy - h / 2) // 10 % 2, 230, 30)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def model():
    """A LinearSVC whose weights are the ring's own HOG pattern, so no training is needed."""
    template = F.hog_features(square_window(F.to_gray(make_photo()), HAND))
    svc = LinearSVC(C=0.01, random_state=42)
    svc.coef_, svc.intercept_ = (template - template.mean())[None, :], np.array([0.0])
    svc.classes_ = np.array([0, 1])
    return svc


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 10, 10], [50, 50, 10, 10]], float)
    assert nms(boxes, np.array([0.2, 0.9, -0.5])).tolist() == [1, 2]


def test_nms_matches_the_shared_iou():
    rng = np.random.default_rng(42)
    boxes = np.column_stack([rng.uniform(0, 60, (80, 2)), rng.uniform(10, 50, (80, 2))])
    scores = rng.normal(size=80)
    expected = []
    for i in np.argsort(-scores):
        if all(iou(boxes[i], boxes[j]) <= 0.3 for j in expected):
            expected.append(i)
    assert nms(boxes, scores, max_iou=0.3).tolist() == expected


def test_detector_finds_the_hand_in_original_pixels(model):
    assert iou(best_box(F.to_gray(make_photo()), model), HAND) > 0.8


def test_detections_are_sorted_and_do_not_overlap(model):
    boxes, scores = detect_hands(F.to_gray(make_photo()), model)
    assert len(boxes) > 1 and (np.diff(scores) <= 0).all()
    assert all(iou(a, b) <= 0.3 for i, a in enumerate(boxes) for b in boxes[:i])


def test_photo_smaller_than_a_window_has_no_box(model):
    assert best_box(np.zeros((40, 300), np.uint8), model) is None


def test_predict_writes_a_box_for_every_photo(model, tmp_path):
    cv2 = pytest.importorskip("cv2")
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "a.png"), make_photo())
    cv2.imwrite(str(photos / "tiny.png"), np.zeros((40, 50, 3), np.uint8))
    joblib.dump(model, tmp_path / "m.joblib")
    out = tmp_path / "out.csv"
    args = ["--input", str(photos), "--output", str(out), "--model", str(tmp_path / "m.joblib")]
    assert predict.main(args) == 0
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    assert [r[0] for r in rows] == ["a", "tiny"] and all(len(r) == 5 for r in rows)


def test_evaluation_scores_validation_people_only(model, tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    x, y, w, h = HAND
    cv2.imwrite(str(tmp_path / "val1.png"), make_photo())  # the training photo does not exist on purpose
    rows = [(i, "call", x / 400, y / 300, w / 400, h / 300, u) for i, u in (("val1", "u1"), ("train1", "u2"))]
    columns = ["image_id", "sign", "x", "y", "w", "h", "user_id"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "train.csv", index=False)
    (tmp_path / "split.csv").write_text("image_id,user_id,fold\nval1,u1,0\ntrain1,u2,1\n")
    joblib.dump(model, tmp_path / "m.joblib")
    args = ["--annotations", "train.csv", "--split", "split.csv", "--model", "m.joblib"]
    args = [str(tmp_path / a) if "." in a else a for a in args]
    assert evaluate_detector.main([*args, "--photos", str(tmp_path), "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "1 validation photos" in out and "IoU >= 0.5 on 100.0%" in out
