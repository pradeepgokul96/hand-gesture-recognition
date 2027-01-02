"""trackB/predict.py must survive a few bad files in the organisers' folder (story B-2)."""

import numpy as np
import pandas as pd
import pytest

from common.data import CLASSES
from trackB import predict
from trackB.baseline import baseline_model
from trackB.features import hog8

cv2 = pytest.importorskip("cv2")
joblib = pytest.importorskip("joblib")


def half_bright(height=64, width=64):
    """A bright right half. HOG sees edges only, so a plain bright crop would look like a black one."""
    crop = np.zeros((height, width, 3), np.uint8)
    crop[:, width // 2 :] = 255
    return crop


@pytest.fixture
def run(tmp_path):
    """Run predict.py on tmp_path/crops with a tiny model: black crops are fist, half-bright are palm."""
    black = np.zeros((64, 64, 3), np.uint8)
    X = np.stack([predict.features(crop) for crop in (black, black, half_bright(), half_bright())])
    joblib.dump(baseline_model(42).fit(X, ["fist", "fist", "palm", "palm"]), tmp_path / "m.joblib")
    (tmp_path / "crops").mkdir()
    out = tmp_path / "sub.csv"

    def _run():
        args = ["--input", str(tmp_path / "crops"), "--output", str(out)]
        code = predict.main([*args, "--model", str(tmp_path / "m.joblib")])
        return code, pd.read_csv(out).values.tolist() if out.exists() else None

    return _run


def save_bright(path, height=64, width=64):
    assert cv2.imwrite(str(path), half_bright(height, width))


@pytest.mark.parametrize("content", [b"", b"not an image"], ids=["empty", "garbage"])
def test_unreadable_image_still_gets_a_row(run, tmp_path, capsys, content):
    save_bright(tmp_path / "crops" / "a.png")
    (tmp_path / "crops" / "b.png").write_bytes(content)
    save_bright(tmp_path / "crops" / "c.png")
    code, rows = run()
    assert code == 0
    assert rows == [["a", "palm"], ["b", "fist"], ["c", "palm"]]  # b is scored as a black crop
    err = capsys.readouterr().err
    assert "warning" in err and "b.png" in err and "a.png" not in err


def test_non_square_image_still_gets_a_row(run, tmp_path, capsys):
    save_bright(tmp_path / "crops" / "a.png")
    save_bright(tmp_path / "crops" / "b.png", height=60)
    code, rows = run()
    assert code == 0
    assert rows == [["a", "palm"], ["b", "fist"]]  # b is scored as a black crop
    assert "b.png" in capsys.readouterr().err


def test_square_crop_of_another_size_is_resized(run, tmp_path, capsys):
    save_bright(tmp_path / "crops" / "a.png", height=100, width=100)
    assert run() == (0, [["a", "palm"]])
    assert "warning" not in capsys.readouterr().err


def test_features_match_the_ones_the_model_was_trained_on():
    crop = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    assert np.array_equal(predict.features(crop), hog8(crop))


def test_shipped_model_takes_these_features_and_knows_the_15_gestures():
    model = joblib.load(predict.DEFAULT_MODEL)
    assert model.n_features_in_ == len(predict.features(half_bright()))
    assert list(model.classes_) == sorted(CLASSES)


def test_folder_with_no_usable_crop_fails(run, tmp_path, capsys):
    """Most likely the wrong folder (e.g. full photos): do not write a CSV of made-up labels."""
    save_bright(tmp_path / "crops" / "a.png", height=100)
    code, rows = run()
    assert code == 1 and rows is None
    assert "no usable crops" in capsys.readouterr().err


def test_hidden_files_get_no_row(run, tmp_path):
    """macOS can leave a '._a.png' metadata file next to a.png; it is not an input image."""
    save_bright(tmp_path / "crops" / "a.png")
    (tmp_path / "crops" / "._a.png").write_bytes(b"\x00\x05\x16\x07")
    assert run() == (0, [["a", "palm"]])


def test_csv_matches_the_kaggle_sample_submission(run, tmp_path):
    """Kaggle's sample_submission.csv: header id,label; id is the crop file name without .png."""
    save_bright(tmp_path / "crops" / "a9cea67b.png")
    assert run()[0] == 0
    assert (tmp_path / "sub.csv").read_text().splitlines() == ["id,label", "a9cea67b,palm"]
