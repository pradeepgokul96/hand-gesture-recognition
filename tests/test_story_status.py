"""Bug #49: the story-status workflow script, checked with node when it is installed."""

import shutil
import subprocess
from pathlib import Path

import pytest

CHECKS = Path(__file__).resolve().parent / "js" / "story_status_check.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_story_status_script():
    result = subprocess.run(["node", str(CHECKS)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "story_status checks passed" in result.stdout
