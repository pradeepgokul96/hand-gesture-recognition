"""The photo-runs workflow keeps the Kaggle token safe and runs the photo steps."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "photo-runs.yml"


def load():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML reads the key `on` as True
    return data, data.get("on", data.get(True))


def test_runs_only_when_started_by_hand():
    _, triggers = load()
    assert set(triggers) == {"workflow_dispatch"}  # never on pull requests, so forks never see the secret


def test_token_is_read_only_and_used_in_one_step():
    data, _ = load()
    assert data["permissions"] == {"contents": "read"}
    steps = data["jobs"]["photo-runs"]["steps"]
    with_secret = [s["name"] for s in steps if "secrets." in str(s)]
    assert with_secret == ["Download the course data from Kaggle"]


def test_runs_the_photo_steps_and_keeps_results():
    data, _ = load()
    text = WORKFLOW.read_text(encoding="utf-8")
    for command in ("scripts/box_stats.py", "trackA/make_features.py"):
        assert command in text
    assert "train_baseline" not in text  # Track B's final model is trained and committed; never overwrite it
    upload = [s for s in data["jobs"]["photo-runs"]["steps"] if "upload-artifact" in str(s.get("uses"))]
    assert upload and "box_prior.json" in upload[0]["with"]["path"]
    assert "data/" not in upload[0]["with"]["path"]  # the photos are never uploaded
