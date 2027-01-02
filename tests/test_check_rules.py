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


def test_wrong_random_state_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackB/m.py", "import x\nclf = SVC(random_state=0)\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and ":2:" in errors[0] and "random_state=0" in errors[0]


def test_random_state_none_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackB/m.py", "clf = SVC(random_state=None)\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and "must be 42" in errors[0]


def test_unseeded_rng_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/m.py", "rng = np.random.default_rng()\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and "must be 42" in errors[0]


def test_wrong_global_seed_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/m.py", "np.random.seed(1)\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and "must be 42" in errors[0]


def test_seed_42_and_names_pass(tmp_path, monkeypatch):
    src = (
        "SVC(random_state=42)\nKFold(random_state=SEED)\nnp.random.default_rng(42)\n"
        "df.sample(3, random_state=args.seed)\nfoo(seed=42)\n"
    )
    path = write(tmp_path, monkeypatch, "trackA/ok.py", src)
    assert check_rules.check([path])[0] == []


def test_seed_in_comment_is_ignored(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/ok.py", "x = 1  # was random_state=0\n")
    assert check_rules.check([path])[0] == []


def test_seed_in_docstring_or_string_is_ignored(tmp_path, monkeypatch):
    src = '"""Pass random_state=0 to reproduce the paper."""\nlog.info("seed=0 gave bad folds")\n'
    path = write(tmp_path, monkeypatch, "trackA/ok.py", src)
    assert check_rules.check([path])[0] == []


def test_annotated_wrong_seed_default_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/m.py", "def f(seed: int = 0):\n    pass\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and ":1:" in errors[0] and "must be 42" in errors[0]


def test_hash_inside_string_does_not_hide_seed(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackA/m.py", 'ax.set_title("fold #1"); clf = SVC(random_state=0)\n')
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and "random_state=0" in errors[0]
