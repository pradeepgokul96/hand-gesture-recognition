"""Story S-4: the rule check catches every banned method the course names."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_rules", ROOT / "scripts" / "check_rules.py")
check_rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_rules)


def errors_for(tmp_path, monkeypatch, name, content):
    monkeypatch.setattr(check_rules, "ROOT", tmp_path)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return check_rules.check([path])[0]


@pytest.mark.parametrize(
    "src",
    [
        "import os, torch\n",
        "import numpy as np, tensorflow as tf\n",
        "    import dlib\n",
        "from huggingface_hub import hf_hub_download\n",
        "import face_recognition\n",
    ],
)
def test_banned_imports_are_caught(tmp_path, monkeypatch, src):
    assert errors_for(tmp_path, monkeypatch, "trackA/m.py", src)


@pytest.mark.parametrize(
    "src",
    [
        "m = importlib.import_module('torch')\n",
        'm = __import__("tensorflow.keras")\n',
    ],
)
def test_dynamic_imports_are_caught(tmp_path, monkeypatch, src):
    errors = errors_for(tmp_path, monkeypatch, "trackB/m.py", src)
    assert any("dynamically" in e for e in errors)


def test_dnn_from_import_is_caught(tmp_path, monkeypatch):
    errors = errors_for(tmp_path, monkeypatch, "trackA/m.py", "x = 1\nfrom cv2 import dnn\n")
    assert len(errors) == 1 and ":2:" in errors[0] and "cv2.dnn" in errors[0]


@pytest.mark.parametrize(
    "src",
    [
        "from sklearn.neural_network import MLPClassifier\n",
        "det = cv2.FaceDetectorYN.create('m.onnx', '', (320, 320))\n",
    ],
)
def test_neural_networks_and_dnn_detectors_are_caught(tmp_path, monkeypatch, src):
    assert errors_for(tmp_path, monkeypatch, "trackB/m.py", src)


@pytest.mark.parametrize(
    "line",
    ["torch==2.5.0", "Tensorflow_CPU==2.17.0", "dlib==19.24.6", "huggingface-hub[cli]==0.26.0"],
)
def test_banned_package_in_requirements_is_caught(tmp_path, monkeypatch, line):
    errors = errors_for(tmp_path, monkeypatch, "requirements.txt", f"numpy==2.5.3\n{line}\n")
    assert len(errors) == 1 and "banned package" in errors[0] and ":2:" in errors[0]


def test_allowed_requirements_pass(tmp_path, monkeypatch):
    src = "# pinned\nnumpy==2.5.3\nscikit-learn==1.9.1\nopencv-python-headless==5.0.0.93\n-r other.txt\n"
    assert errors_for(tmp_path, monkeypatch, "requirements.txt", src) == []


@pytest.mark.parametrize("name", ["m.safetensors", "m.ckpt", "deploy.prototxt"])
def test_more_weight_files_are_caught(tmp_path, monkeypatch, name):
    assert errors_for(tmp_path, monkeypatch, f"downloads/{name}", "x")


@pytest.mark.parametrize("name", ["trackA/models/detector.pkl", "trackB/models/resnet.bin"])
def test_model_folders_hold_only_joblib(tmp_path, monkeypatch, name):
    errors = errors_for(tmp_path, monkeypatch, name, "x")
    assert len(errors) == 1 and "joblib" in errors[0]


@pytest.mark.parametrize(
    "name",
    ["trackA/models/detector.joblib", "trackB/models/classifier.joblib", "trackB/models/.gitkeep"],
)
def test_team_models_pass(tmp_path, monkeypatch, name):
    assert errors_for(tmp_path, monkeypatch, name, "x") == []


def test_classical_code_passes(tmp_path, monkeypatch):
    src = (
        "import os, numpy as np\nimport cv2\nfrom skimage.feature import hog\n"
        "from sklearn.svm import LinearSVC\nhog_desc = cv2.HOGDescriptor()\n"
        "mod = importlib.import_module('sklearn.svm')\n"
    )
    assert errors_for(tmp_path, monkeypatch, "trackA/ok.py", src) == []
