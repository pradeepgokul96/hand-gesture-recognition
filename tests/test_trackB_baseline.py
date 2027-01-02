"""Story B-2: the prescribed baseline classifier."""

import numpy as np
import pandas as pd
import pytest

from trackB import train_baseline
from trackB.baseline import SVC_PARAMS, baseline_features, baseline_model
from trackB.features import hog8


def test_features_are_784_values_in_0_1():
    crop = np.full((64, 64, 3), 255, dtype=np.uint8)
    crop[:32] = 0
    f = baseline_features(crop)
    assert f.shape == (784,) and f.dtype == np.float32
    assert f.min() == 0.0 and f.max() == 1.0
    assert f[:28].max() == 0.0 and f[-28:].min() == 1.0  # top rows dark, bottom rows bright


def test_grayscale_crop_gives_the_same_features():
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    bgr = np.repeat(gray[..., None], 3, axis=2)
    assert np.allclose(baseline_features(gray), baseline_features(bgr), atol=1 / 255)


def test_non_square_crop_is_refused():
    with pytest.raises(ValueError, match="square"):
        baseline_features(np.zeros((64, 32), dtype=np.uint8))


def test_model_is_scaler_then_rbf_svc():
    model = baseline_model(42)
    scaler, svc = (step for _, step in model.steps)
    assert type(scaler).__name__ == "StandardScaler"
    assert {k: svc.get_params()[k] for k in SVC_PARAMS} == SVC_PARAMS


def test_training_script_trains_scores_and_saves(tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    joblib = pytest.importorskip("joblib")
    photos = tmp_path / "photos"
    photos.mkdir()
    rows, split_rows = [], []
    for i in range(60):
        label = ["call", "fist", "palm"][i % 3]
        photo = np.zeros((300, 200, 3), dtype=np.uint8)
        # each gesture is a different bright shape inside the box
        if label == "call":
            photo[100:200, 50:150] = 255
        elif label == "fist":
            photo[100:150, 50:150] = 255
        else:
            photo[100:200, 50:100] = 255
        image_id = f"img{i}"
        cv2.imwrite(str(photos / f"{image_id}.png"), photo)
        rows.append((image_id, label, 50 / 200, 100 / 300, 100 / 200, 100 / 300, f"user{i}"))
        split_rows.append((image_id, f"user{i}", i % 5))
    csv = tmp_path / "train.csv"
    pd.DataFrame(rows, columns=["image_id", "sign", "x", "y", "w", "h", "user_id"]).to_csv(csv, index=False)
    split = tmp_path / "split.csv"
    pd.DataFrame(split_rows, columns=["image_id", "user_id", "fold"]).to_csv(split, index=False)
    model_path = tmp_path / "classifier.joblib"

    args = ["--annotations", str(csv), "--photos", str(photos), "--split", str(split)]
    assert train_baseline.main([*args, "--model", str(model_path)]) == 0
    out = capsys.readouterr().out
    assert "trained on 48 crops" in out and "validation: 12 crops" in out
    assert "macro-F1 1.0000" in out
    model = joblib.load(model_path)
    assert model.predict(baseline_features(np.zeros((64, 64), np.uint8))[None]).shape == (1,)


def test_predict_writes_labels_for_crops(tmp_path):
    cv2 = pytest.importorskip("cv2")
    joblib = pytest.importorskip("joblib")
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    black, half = np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)
    half[:, 32:] = 255  # predict.py uses HOG, which sees edges and not plain brightness
    X = np.stack([hog8(crop) for crop in (black, black, half, half)])
    model = baseline_model(42).fit(X, ["fist", "fist", "palm", "palm"])
    model_path = tmp_path / "m.joblib"
    joblib.dump(model, model_path)
    crops = tmp_path / "crops"
    crops.mkdir()
    cv2.imwrite(str(crops / "a.png"), black)
    cv2.imwrite(str(crops / "b.png"), half)
    out = tmp_path / "sub.csv"
    cmd = [sys.executable, str(root / "trackB" / "predict.py"), "--input", str(crops), "--output", str(out)]
    result = subprocess.run([*cmd, "--model", str(model_path)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert pd.read_csv(out).values.tolist() == [["a", "fist"], ["b", "palm"]]


def test_the_baseline_never_overwrites_the_final_model_by_default():
    from trackB import predict, train_baseline

    assert train_baseline.DEFAULT_MODEL != predict.DEFAULT_MODEL
    assert train_baseline.DEFAULT_MODEL.parent.name == "outputs"
