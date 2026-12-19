"""Smoke tests: every predict.py the organisers run must at least start and fail cleanly."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["trackA/predict.py", "trackB/predict.py", "pipeline/predict.py"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_runs(script):
    result = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "--input" in result.stdout


@pytest.mark.parametrize("script", ["trackA/predict.py", "trackB/predict.py"])
def test_missing_model_fails_cleanly(script, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / script),
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.csv"),
            "--model",
            str(tmp_path / "missing.joblib"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1
    assert "model not found" in result.stderr
