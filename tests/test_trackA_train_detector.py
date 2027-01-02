"""Story A-2: training the detector end to end on a tiny dataset."""

import joblib
import numpy as np
import pandas as pd
import pytest

from trackA import train_detector


@pytest.fixture
def course_args(tmp_path):
    """Ten photos of a striped 'hand' on noise, one person each; fold 0 (2 photos) is validation."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    photos = tmp_path / "photos"
    photos.mkdir()
    rows, split_rows = [], []
    for p in range(10):
        image = cv2.GaussianBlur(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8), (0, 0), 3)
        x, y = (int(v) for v in rng.integers(20, 150, size=2))
        image[y : y + 80, x : x + 80] = 255 * (np.arange(80) // 10 % 2)[None, :, None]
        cv2.imwrite(str(photos / f"img{p}.png"), image)
        rows.append((f"img{p}", "call", x / 256, y / 256, 80 / 256, 80 / 256, f"user{p}"))
        split_rows.append((f"img{p}", f"user{p}", p % 5))
    csv, split = tmp_path / "train.csv", tmp_path / "split.csv"
    pd.DataFrame(rows, columns=["image_id", "sign", "x", "y", "w", "h", "user_id"]).to_csv(csv, index=False)
    pd.DataFrame(split_rows, columns=["image_id", "user_id", "fold"]).to_csv(split, index=False)
    return ["--annotations", str(csv), "--photos", str(photos), "--split", str(split), "--workers", "2"]


def test_training_saves_the_story_model_and_reports_both_rounds(course_args, tmp_path, capsys):
    path = tmp_path / "detector.joblib"
    assert train_detector.main([*course_args, "--model", str(path)]) == 0
    model = joblib.load(path)
    assert type(model).__name__ == "LinearSVC" and model.C == 0.01 and model.random_state == 42
    assert model.coef_.shape == (1, 1764) and model.classes_.tolist() == [0, 1]
    out = capsys.readouterr().out
    assert "before mining" in out and "mined" in out and "after mining" in out


def test_training_twice_gives_the_same_model(course_args, tmp_path):
    for name in ("a", "b"):
        train_detector.main([*course_args, "--model", str(tmp_path / name)])
    a, b = (joblib.load(tmp_path / n) for n in "ab")
    assert np.array_equal(a.coef_, b.coef_) and np.array_equal(a.intercept_, b.intercept_)


def test_unreadable_photo_is_named(tmp_path):
    (tmp_path / "bad1.jpg").write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="bad1"):
        train_detector.load_photo_gray("bad1", tmp_path)
