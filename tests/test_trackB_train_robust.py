"""Story B-2: the one long training run must fail early and clearly, not after the slow fit."""

import re
import time

import numpy as np
import pandas as pd
import pytest

from trackB import train_baseline

cv2 = pytest.importorskip("cv2")
joblib = pytest.importorskip("joblib")

N = 30  # people 0, 5, 10, ... are in fold 0, the validation set


@pytest.fixture
def data(tmp_path):
    """30 small photos in per-class subfolders, with annotations and a split."""
    rng = np.random.default_rng(42)
    rows, split = [], []
    for i in range(N):
        label = ["fist", "palm"][i % 2]
        folder = tmp_path / "photos" / label
        folder.mkdir(parents=True, exist_ok=True)
        photo = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(folder / f"img{i}.png"), photo)
        rows.append((f"img{i}", label, 0.2, 0.2, 0.5, 0.5, f"user{i}"))
        split.append((f"img{i}", f"user{i}", i % 5))
    columns = ["image_id", "sign", "x", "y", "w", "h", "user_id"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(split, columns=["image_id", "user_id", "fold"]).to_csv(tmp_path / "split.csv", index=False)
    return tmp_path


def run(data, source="--photos", model="model.joblib"):
    args = ["--annotations", data / "train.csv", "--split", data / "split.csv", source, data / "photos"]
    return train_baseline.main([str(a) for a in [*args, "--model", data / model]])


@pytest.fixture
def no_fit(monkeypatch):
    """Fail the test if the script reaches the slow fit."""

    def reached(seed):
        pytest.fail("started fitting before checking its inputs")

    monkeypatch.setattr(train_baseline, "baseline_model", reached)


def test_missing_photos_are_all_reported_before_any_photo_is_opened(data, no_fit, monkeypatch):
    (data / "photos" / "palm" / "img5.png").unlink()  # validation
    (data / "photos" / "palm" / "img7.png").unlink()  # training
    monkeypatch.setattr(train_baseline, "crop_for", lambda *a: pytest.fail("opened a photo"))
    with pytest.raises(FileNotFoundError, match="2 image.*img") as error:
        run(data)
    assert "img5" in str(error.value) and "img7" in str(error.value)


@pytest.mark.parametrize("source", ["--photos", "--crops"])
def test_unreadable_files_are_all_named_before_fitting(data, no_fit, source):
    for i in (5, 7):  # one validation, one training
        (data / "photos" / "palm" / f"img{i}.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="2 file") as error:
        run(data, source)
    assert "img5.png" in str(error.value) and "img7.png" in str(error.value)


def test_bad_output_folder_fails_before_fitting(data, no_fit):
    (data / "a_file").write_text("")
    with pytest.raises(OSError):
        run(data, model="a_file/model.joblib")


def test_photos_in_subfolders_are_listed_once(data, monkeypatch):
    scans = []
    rglob = train_baseline.Path.rglob

    def counted(self, *args, **kwargs):
        scans.append(self)
        return rglob(self, *args, **kwargs)

    monkeypatch.setattr(train_baseline.Path, "rglob", counted)
    assert run(data) == 0
    assert len(scans) <= 1


def test_reading_time_is_not_reported_as_fit_or_predict_time(data, monkeypatch, capsys):
    crop_for = train_baseline.crop_for

    def slow(*args):
        time.sleep(0.1)
        return crop_for(*args)

    monkeypatch.setattr(train_baseline, "crop_for", slow)
    assert run(data) == 0
    out = capsys.readouterr().out
    fit_s = float(re.search(r"fit ([\d.]+) s", out).group(1))
    predict_ms = float(re.search(r"predict ([\d.]+) ms", out).group(1))
    read_ms = float(re.search(r"read and features ([\d.]+) ms", out).group(1))
    assert fit_s < 1 and predict_ms < 50 and read_ms >= 100


def test_saved_model_is_compressed_and_predicts_the_same(data, monkeypatch):
    fitted = []
    build = train_baseline.baseline_model

    def keep(seed):
        fitted.append(build(seed))
        return fitted[-1]

    monkeypatch.setattr(train_baseline, "baseline_model", keep)
    assert run(data) == 0
    path = data / "model.joblib"
    joblib.dump(fitted[0], data / "plain.joblib")
    assert path.stat().st_size < 0.8 * (data / "plain.joblib").stat().st_size
    X = np.random.default_rng(42).random((50, 784), dtype=np.float32)
    assert np.array_equal(joblib.load(path).decision_function(X), fitted[0].decision_function(X))
