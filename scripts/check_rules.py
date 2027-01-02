"""Course-rule and repo-hygiene checks run on every pull request (story S-4).

Fails the build when the code:
  * imports a deep-learning or pretrained-vision library,
  * calls a pretrained OpenCV detector (Haar/LBP cascades, default HOG people detector, cv2.dnn),
  * commits pretrained weight files or cascade XMLs,
  * commits a file too large for GitHub, or images outside tests/fixtures and docs/,
  * leaves a requirements*.txt line unpinned (organisers must install the exact versions),
  * seeds randomness with anything but 42 (story F-4: use common.SEED). Only literals are
    judged (random_state=0, seed: int = 0, seed=None, default_rng(), np.random.seed(1)), and
    comments and strings are ignored. NOT caught, so reviewers still check: an estimator that
    never sets random_state, argparse default=0, random.Random(0), check_random_state(0).

Run locally before pushing:  python scripts/check_rules.py
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).resolve()
# These files name the banned items on purpose, so the content scan skips them.
SCAN_EXEMPT = {
    SELF,
    (ROOT / "tests" / "test_check_rules.py").resolve(),
    (ROOT / "tests" / "test_banned_methods.py").resolve(),
}

# Story S-4 widened these lists: packages that ship or load pretrained models
# (dlib, face_recognition, huggingface_hub, ...) are banned as well as the frameworks.
BANNED_MODULES = [
    "torch", "torchvision", "tensorflow", "keras", "jax", "flax", "ultralytics", "mediapipe",
    "timm", "transformers", "onnxruntime", "onnx", "paddle", "mxnet", "fastai", "detectron2",
    "cvzone", "yolov5", "keras_cv", "tflite_runtime",
    "dlib", "face_recognition", "huggingface_hub", "pytorch_lightning", "lightning",
    "sentence_transformers", "open_clip", "segment_anything", "openvino", "tensorrt",
    "caffe", "tf_keras", "theano", "insightface", "rembg",
]  # fmt: skip
_BANNED_ALT = "|".join(map(re.escape, BANNED_MODULES))
# `from torch import nn`, `import torch`, and also `import os, torch` or `import numpy as np, torch`.
IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+|import[ \t]+(?:[\w.]+(?:[ \t]+as[ \t]+\w+)?[ \t]*,[ \t]*)*)("
    + _BANNED_ALT
    + r")\b",
    re.MULTILINE,
)
DYNAMIC_IMPORT_RE = re.compile(r"""(?:import_module|__import__)\(\s*["'](""" + _BANNED_ALT + r")\b")
CV2_DNN_IMPORT_RE = re.compile(r"^[ \t]*from[ \t]+cv2(?:\.\w+)*[ \t]+import[ \t].*\bdnn\b", re.MULTILINE)
# pip names in requirements*.txt, normalised as PEP 503 does (lower case, runs of -_. become -).
BANNED_PACKAGES = {re.sub(r"[-_.]+", "-", m).lower() for m in BANNED_MODULES} | {
    "paddlepaddle", "tensorflow-cpu", "tensorflow-gpu", "tensorflow-intel", "onnxruntime-gpu",
    "open-clip-torch", "face-recognition-models", "keras-nlp", "jaxlib", "ultralytics-thop",
}  # fmt: skip
BANNED_CALLS = {
    "CascadeClassifier": "pretrained Haar/LBP cascade detector",
    "getDefaultPeopleDetector": "pretrained HOG people detector",
    "getDaimlerPeopleDetector": "pretrained HOG people detector",
    "cv2.dnn": "OpenCV deep-learning module",
    "readNet": "pretrained network loader",
    "FaceDetectorYN": "pretrained OpenCV face detector (DNN model)",
    "FaceRecognizerSF": "pretrained OpenCV face recogniser (DNN model)",
    "sklearn.neural_network": "neural network (multi-layer perceptron)",
    "MLPClassifier": "neural network (multi-layer perceptron)",
    "MLPRegressor": "neural network (multi-layer perceptron)",
}
BANNED_SUFFIXES = {
    ".pt", ".pth", ".h5", ".keras", ".onnx", ".pb", ".tflite", ".caffemodel", ".weights",
    ".safetensors", ".ckpt", ".mlmodel", ".prototxt", ".pdparams", ".engine",
}  # fmt: skip
CASCADE_RE = re.compile(r"(haar|lbp)cascade", re.IGNORECASE)
# Only models the team trained and saved with joblib may be committed (story S-4).
MODEL_DIRS = ("trackA/models/", "trackB/models/", "pipeline/models/")
MODEL_FILES_ALLOWED = {".joblib", ".json", ".md"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_DIRS_ALLOWED = ("tests/fixtures/", "docs/")
WARN_BYTES = 50 * 1024 * 1024
MAX_BYTES = 95 * 1024 * 1024  # GitHub rejects files over 100 MB
PIN_RE = re.compile(r"^[A-Za-z0-9_.\-\[\],]+==[^=\s]+(\s*;.*)?$")
SEED_VALUE = 42
SEED_KWARG_RE = re.compile(r"\b(?:random_state|seed)\s*(?::\s*[\w.\[\]| ]+)?=\s*(None|-?\d+)\b")
SEED_CALL_RE = re.compile(r"\b(?:default_rng|RandomState|np\.random\.seed|random\.seed)\(\s*([^)]*?)\s*\)")
PROSE_TOKENS = {tokenize.COMMENT, tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}


def _code_only(text: str) -> str:
    """The source with comments and string contents blanked out, keeping line and column positions."""
    lines = text.splitlines(keepends=True)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):  # e.g. notebook magics: fall back to dropping comments
        return "".join(line.split("#", 1)[0] + ("\n" if line.endswith("\n") else "") for line in lines)
    masked = [list(line) for line in lines]
    for tok in tokens:
        if tok.type not in PROSE_TOKENS:
            continue
        (row, col), (end_row, end_col) = tok.start, tok.end
        for r in range(row, end_row + 1):
            chars = masked[r - 1]
            stop = end_col if r == end_row else len(chars)
            for c in range(col if r == row else 0, stop):
                if chars[c] != "\n":
                    chars[c] = " "
    return "".join("".join(chars) for chars in masked)


def seed_violations(text: str) -> list[tuple[int, str]]:
    """(line number, snippet) for every literal seed that is not 42; comments and strings are ignored."""
    code = _code_only(text)
    found = []
    for match in SEED_KWARG_RE.finditer(code):
        if match.group(1) != str(SEED_VALUE):
            found.append((code.count("\n", 0, match.start()) + 1, match.group(0)))
    for match in SEED_CALL_RE.finditer(code):
        arg = match.group(1)
        if arg in ("", "None") or (re.fullmatch(r"-?\d+", arg) and arg != str(SEED_VALUE)):
            found.append((code.count("\n", 0, match.start()) + 1, " ".join(match.group(0).split())))
    return sorted(found)


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True, text=True
        ).stdout
        files = [ROOT / p for p in out.split("\0") if p]
    except (subprocess.CalledProcessError, FileNotFoundError):
        skip = {".git", ".venv", "venv", "__pycache__", "data"}
        files = [p for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.relative_to(ROOT).parts)]
    return [p for p in files if p.exists()]


def source_text(path: Path) -> str | None:
    if path.suffix == ".py":
        return path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".ipynb":
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return "\n".join(
            "".join(cell.get("source", [])) for cell in nb.get("cells", []) if cell.get("cell_type") == "code"
        )
    return None


def check(files: list[Path]) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size

        if size > MAX_BYTES:
            errors.append(
                f"{rel}: {size / 1e6:.0f} MB is over GitHub's limit; use Git LFS or a release asset"
            )
        elif size > WARN_BYTES:
            warnings.append(f"{rel}: {size / 1e6:.0f} MB; consider Git LFS")

        if path.suffix.lower() in BANNED_SUFFIXES:
            errors.append(f"{rel}: deep-learning weight file ({path.suffix}) is not allowed")
        if path.suffix.lower() == ".xml" and CASCADE_RE.search(path.name):
            errors.append(f"{rel}: pretrained OpenCV cascade file is not allowed")
        if path.suffix.lower() in IMAGE_SUFFIXES and not rel.startswith(IMAGE_DIRS_ALLOWED):
            errors.append(f"{rel}: images belong in data/ (git-ignored), tests/fixtures/ or docs/")
        if (
            rel.startswith(MODEL_DIRS)
            and path.name != ".gitkeep"
            and path.suffix.lower() not in MODEL_FILES_ALLOWED
        ):
            errors.append(
                f"{rel}: model folders hold only models the team trained, saved with joblib (.joblib)"
            )

        if path.name.startswith("requirements") and path.suffix == ".txt":
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if line and not line.startswith(("#", "-r ", "--")) and not PIN_RE.match(line):
                    errors.append(f"{rel}:{n}: '{line}' must be pinned with == (exact version)")
                package = re.split(r"[\s\[=<>!~;]", line, maxsplit=1)[0]
                if (
                    line
                    and not line.startswith(("#", "-"))
                    and re.sub(r"[-_.]+", "-", package).lower() in BANNED_PACKAGES
                ):
                    errors.append(f"{rel}:{n}: banned package '{package}' (deep learning / pretrained)")

        if path.resolve() in SCAN_EXEMPT:
            continue
        text = source_text(path)
        if text is None:
            continue
        for match in IMPORT_RE.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            errors.append(f"{rel}:{line_no}: banned library '{match.group(1)}' (deep learning / pretrained)")
        for match in DYNAMIC_IMPORT_RE.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            errors.append(f"{rel}:{line_no}: banned library '{match.group(1)}' imported dynamically")
        for match in CV2_DNN_IMPORT_RE.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            errors.append(f"{rel}:{line_no}: imports cv2.dnn (OpenCV deep-learning module)")
        for needle, why in BANNED_CALLS.items():
            if needle in text:
                errors.append(f"{rel}: uses {needle} ({why})")
        for line_no, snippet in seed_violations(text):
            errors.append(f"{rel}:{line_no}: random seed must be 42 (use common.SEED), found '{snippet}'")
        if CASCADE_RE.search(text):
            errors.append(f"{rel}: refers to a pretrained OpenCV cascade")
    return errors, warnings


def main() -> int:
    files = tracked_files()
    errors, warnings = check(files)
    for w in warnings:
        print(f"::warning::{w}")
    for e in errors:
        print(f"::error::{e}")
    if errors:
        print(f"\n{len(errors)} rule violation(s). See the course rules: classical CV and ML only.")
        return 1
    print(f"Rule check passed on {len(files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
