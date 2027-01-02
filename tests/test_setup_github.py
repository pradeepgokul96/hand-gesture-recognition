import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("setup_github", ROOT / "scripts" / "setup_github.py")
setup_github = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup_github)

TEAM = {
    "members": {"A1": {"github": "ann"}, "B1": {"github": "@bob "}, "M5": {"github": "max"}},
    "codeowners": {"/trackA/": ["B1", "M5"], "/trackB/": ["A1", "M5"]},
}


def test_codeowners_text_maps_roles_to_users():
    text, skipped = setup_github.codeowners_text(TEAM)
    lines = text.splitlines()
    assert lines[2:] == ["/trackA/ @bob @max", "/trackB/ @ann @max"]
    assert all(line.startswith("#") for line in lines[:2])
    assert skipped == []


def test_codeowners_text_skips_blank_members():
    team = {**TEAM, "members": {**TEAM["members"], "A1": {"github": ""}, "B2": {"github": " "}}}
    text, skipped = setup_github.codeowners_text(team)
    assert text.splitlines()[2:] == ["/trackA/ @bob @max", "/trackB/ @max"]
    assert skipped == ["A1", "B2"]
    assert "@ " not in text and not text.rstrip().endswith("@")


def test_codeowners_text_path_with_no_owner_raises():
    team = {
        "members": {"A1": {"github": ""}, "M5": {"github": ""}},
        "codeowners": {"/trackB/": ["A1", "M5"]},
    }
    with pytest.raises(ValueError, match="/trackB/"):
        setup_github.codeowners_text(team)


def test_team_codeowners_are_cross_track():
    team = setup_github.load_yaml(setup_github.TEAM)
    owners = team["codeowners"]
    assert not any(r.startswith("A") for r in owners["/trackA/"])
    assert not any(r.startswith("B") for r in owners["/trackB/"])
    for folder in ("/common/", "/trackA/", "/trackB/", "/pipeline/"):
        assert owners[folder], folder
    assert {r for roles in owners.values() for r in roles} <= set(team["members"])


def test_team_codeowners_cover_everything_without_lockout():
    team = setup_github.load_yaml(setup_github.TEAM)
    owners = team["codeowners"]
    # CODEOWNERS: the last matching line wins, so the catch-all must come first
    assert next(iter(owners)) == "*"
    # no path may rest on M5 alone: authors cannot approve their own PRs
    for path, roles in owners.items():
        assert len(roles) >= 2, path
