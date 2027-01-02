"""trackB/predict.py must survive a few bad files in the organisers' folder (story B-2)."""

import numpy as np
import pandas as pd
import pytest

from trackB import predict
from trackB.baseline import baseline_features, baseline_model

cv2 = pytest.importorskip("cv2")
joblib = pytest.importorskip("joblib")


@pytest.fixture
def run(tmp_path):
    """Run predict.py on tmp_path/crops with a tiny model: dark crops are fist, bright are palm."""
    X = np.stack([baseline_features(np.full((64, 64), v, np.uint8)) for v in (0, 0, 255, 255)])
    joblib.dump(baseline_model(42).fit(X, ["fist", "fist", "palm", "palm"]), tmp_path / "m.joblib")
    (tmp_path / "crops").mkdir()
    out = tmp_path / "sub.csv"

    def _run():
        args = ["--input", str(tmp_path / "crops"), "--output", str(out)]
        code = predict.main([*args, "--model", str(tmp_path / "m.joblib")])
        return code, pd.read_csv(out).values.tolist() if out.exists() else None

    return _run


def save_bright(path, height=64):
    assert cv2.imwrite(str(path), np.full((height, 64, 3), 255, np.uint8))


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
    assert [row[0] for row in rows] == ["a", "b"] and rows[0][1] == "palm"
    assert "b.png" in capsys.readouterr().err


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
