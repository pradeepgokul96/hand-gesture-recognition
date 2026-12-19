import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_rules", ROOT / "scripts" / "check_rules.py")
check_rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_rules)


def write(tmp_path, monkeypatch, name, content):
    monkeypatch.setattr(check_rules, "ROOT", tmp_path)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_banned_import_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/bad.py", "import numpy\nfrom torch import nn\n")
    errors, _ = check_rules.check([path])
    assert any("torch" in e for e in errors)


def test_pretrained_cascade_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/bad.py", "c = cv2.CascadeClassifier('x.xml')\n")
    errors, _ = check_rules.check([path])
    assert any("CascadeClassifier" in e for e in errors)


def test_unpinned_requirement_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "requirements.txt", "numpy==2.0.0\nscikit-learn>=1.5\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and "scikit-learn" in errors[0]


def test_clean_code_passes(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/ok.py", "from skimage.feature import hog\nimport cv2\n")
    errors, _ = check_rules.check([path])
    assert errors == []


def test_weight_file_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "models/resnet.pth", "x")
    errors, _ = check_rules.check([path])
    assert errors
