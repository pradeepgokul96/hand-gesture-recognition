"""One-time GitHub setup for the team repo.

Creates, in order (each step is safe to re-run; existing items are skipped):
  labels      status, track, priority and type labels
  issues      one issue per story in planning/user_stories.yml, titled "[ID] title"
  project     a project board with Status (Todo / In Progress / In Review / Done),
              Priority, Points, Role and Story ID fields, every story added as Todo
  codeowners  .github/CODEOWNERS from planning/team.yml (cross-track reviewers)
  invite      collaborator invitations from planning/team.yml (only with --invite)
  settings    squash-merge only, delete branches after merge
  protect     branch protection on main: PR + 1 approval + all CI checks green

Requirements: GitHub CLI logged in with project scope:
    gh auth login
    gh auth refresh -s project
    pip install pyyaml

Usage (from the repo root, after the first push to main):
    python scripts/setup_github.py --dry-run          # print what would happen
    python scripts/setup_github.py                    # do it
    python scripts/setup_github.py --invite           # also invite team.yml members
    python scripts/setup_github.py --steps issues,project
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
STORIES = ROOT / "planning" / "user_stories.yml"
TEAM = ROOT / "planning" / "team.yml"
CODEOWNERS = ROOT / ".github" / "CODEOWNERS"

ALL_STEPS = ["labels", "issues", "project", "codeowners", "invite", "settings", "protect"]
REQUIRED_CHECKS = ["Lint (ruff)", "Course rules", "Unit tests", "Linked story"]
ROLES = ["A1", "A2", "B1", "B2", "M5", "Team"]
STATUS_OPTIONS = [
    ("Todo", "GRAY", "Not started; nobody assigned"),
    ("In Progress", "BLUE", "Someone is assigned and working on it"),
    ("In Review", "YELLOW", "Pull request open and waiting for review"),
    ("Done", "GREEN", "Merged and issue closed"),
]
BASE_LABELS = {
    "user story": ("1d76db", "A development story from the backlog"),
    "bug": ("d73a4a", "Something is broken"),
    "status: todo": ("ededed", "Not started"),
    "status: in progress": ("0e8a16", "Someone is working on it"),
    "status: in review": ("fbca04", "Pull request waiting for review"),
    "priority: must": ("b60205", "Needed for baseline marks or submission"),
    "priority: should": ("d93f0b", "Likely validated gain"),
    "priority: could": ("c5def5", "Only if time allows"),
}


class Gh:
    def __init__(self, dry_run: bool):
        self.dry_run = dry_run

    def __call__(self, *args: str, stdin: str | None = None, read: bool = False, check: bool = True):
        """Run `gh args`. Reads also run in dry-run mode; writes are only printed."""
        cmd = ["gh", *args]
        if self.dry_run and not read:
            print("  would run:", " ".join(_quote(a) for a in cmd))
            return ""
        result = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
        if check and result.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)}\n{result.stderr.strip()}")
        return result.stdout if result.returncode == 0 else None

    def json(self, *args: str, read: bool = True):
        out = self(*args, read=read)
        return json.loads(out) if out else None


def _quote(arg: str) -> str:
    return f'"{arg}"' if any(c in arg for c in " ,#()[]") else arg


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def role_of(owner: str) -> str:
    return owner if owner in ROLES else "Team"


def issue_title(story: dict) -> str:
    return f"[{story['id']}] {story['title']}"


def issue_body(story: dict, section_name: str) -> str:
    criteria = "\n".join(f"- [ ] {c}" for c in story["acceptance"])
    return (
        f"## User story\n\n{story['story']}\n\n"
        f"## Acceptance criteria\n\n{criteria}\n"
        f"- [ ] Validation result added to `experiments/log.csv`\n\n"
        f"| Story | Section | Owner role | Points | Priority |\n"
        f"| --- | --- | --- | --- | --- |\n"
        f"| {story['id']} | {section_name} | {story['owner']} | {story['points']} | {story['priority']} |\n\n"
        f"**To take this story:** assign yourself. Status moves to *In progress* automatically; "
        f"open a PR with `Closes #<this issue>` and it moves to *In review*, then *Done* on merge."
    )


# ---------------------------------------------------------------- steps


def step_labels(gh: Gh, repo: str, plan: dict) -> None:
    labels = dict(BASE_LABELS)
    for section in plan["sections"].values():
        labels[section["label"]] = ("5319e7", section["name"])
    for name, (color, description) in labels.items():
        gh("label", "create", name, "-R", repo, "--color", color, "--description", description, "--force")
    print(f"  {len(labels)} labels ready")


def existing_issues(gh: Gh, repo: str) -> dict[str, dict]:
    issues = gh.json(
        "issue", "list", "-R", repo, "--state", "all", "--limit", "1000", "--json", "number,title,url"
    )
    found = {}
    for issue in issues or []:
        title = issue["title"]
        if title.startswith("[") and "]" in title:
            found[title[1 : title.index("]")]] = issue
    return found


def step_issues(gh: Gh, repo: str, plan: dict) -> None:
    have = existing_issues(gh, repo)
    created = 0
    for story in plan["stories"]:
        if story["id"] in have:
            continue
        section = plan["sections"][story["section"]]
        labels = ",".join(
            ["user story", "status: todo", section["label"], f"priority: {story['priority'].lower()}"]
        )
        gh(
            "issue",
            "create",
            "-R",
            repo,
            "--title",
            issue_title(story),
            "--label",
            labels,
            "--body-file",
            "-",
            stdin=issue_body(story, section["name"]),
        )
        created += 1
    print(f"  {created} issues created, {len(plan['stories']) - created} already existed")


def find_or_create_project(gh: Gh, owner: str, title: str) -> dict | None:
    listing = gh.json("project", "list", "--owner", owner, "--format", "json", "--limit", "100")
    for project in (listing or {}).get("projects", []):
        if project["title"] == title:
            print(f"  using existing project #{project['number']}: {project['url']}")
            return project
    project = gh.json("project", "create", "--owner", owner, "--title", title, "--format", "json", read=False)
    if project:
        print(f"  created project #{project['number']}: {project['url']}")
    return project


def ensure_status_options(gh: Gh, field: dict) -> None:
    names = {o["name"] for o in field.get("options", [])}
    if {n for n, _, _ in STATUS_OPTIONS} <= names:
        return
    options = ", ".join(f'{{name: "{n}", color: {c}, description: "{d}"}}' for n, c, d in STATUS_OPTIONS)
    query = (
        f'mutation {{ updateProjectV2Field(input: {{fieldId: "{field["id"]}", '
        f"singleSelectOptions: [{options}]}}) {{ projectV2Field {{ ... on ProjectV2SingleSelectField {{ id }} }} }} }}"
    )
    if gh("api", "graphql", "-f", f"query={query}", check=False) is None:
        print(
            "  ! could not add 'In Review' to Status; add it on the board: Status column menu > Edit options"
        )


def project_fields(gh: Gh, number: int, owner: str) -> dict[str, dict]:
    data = gh.json(
        "project", "field-list", str(number), "--owner", owner, "--format", "json", "--limit", "50"
    )
    return {f["name"]: f for f in (data or {}).get("fields", [])}


def ensure_fields(gh: Gh, number: int, owner: str) -> dict[str, dict]:
    fields = project_fields(gh, number, owner)
    wanted = {
        "Priority": ["--data-type", "SINGLE_SELECT", "--single-select-options", "Must,Should,Could"],
        "Role": ["--data-type", "SINGLE_SELECT", "--single-select-options", ",".join(ROLES)],
        "Points": ["--data-type", "NUMBER"],
        "Story ID": ["--data-type", "TEXT"],
    }
    for name, spec in wanted.items():
        if name not in fields:
            gh("project", "field-create", str(number), "--owner", owner, "--name", name, *spec)
    if "Status" in fields:
        ensure_status_options(gh, fields["Status"])
    return project_fields(gh, number, owner)


def option_id(field: dict, name: str) -> str | None:
    for option in field.get("options", []):
        if option["name"].lower() == name.lower():
            return option["id"]
    return None


def step_project(gh: Gh, repo: str, plan: dict, title: str) -> int | None:
    owner, name = repo.split("/")
    project = find_or_create_project(gh, owner, title)
    if not project:
        print("  (dry run) project fields and items would be set up after creation")
        return None
    number, project_id = project["number"], project["id"]
    gh("project", "link", str(number), "--owner", owner, "--repo", name, check=False)
    fields = ensure_fields(gh, number, owner)

    items = gh.json(
        "project", "item-list", str(number), "--owner", owner, "--format", "json", "--limit", "500"
    )
    on_board = {i.get("content", {}).get("url") for i in (items or {}).get("items", [])}
    issues = existing_issues(gh, repo)

    added = 0
    for story in plan["stories"]:
        issue = issues.get(story["id"])
        if not issue or issue["url"] in on_board:
            continue
        item = gh.json(
            "project",
            "item-add",
            str(number),
            "--owner",
            owner,
            "--url",
            issue["url"],
            "--format",
            "json",
            read=False,
        )
        if not item:
            continue
        values = {
            "Status": ("single", "Todo"),
            "Priority": ("single", story["priority"]),
            "Role": ("single", role_of(story["owner"])),
            "Points": ("number", story["points"]),
            "Story ID": ("text", story["id"]),
        }
        for field_name, (kind, value) in values.items():
            field = fields.get(field_name)
            if not field:
                continue
            args = [
                "project",
                "item-edit",
                "--id",
                item["id"],
                "--project-id",
                project_id,
                "--field-id",
                field["id"],
            ]
            if kind == "single":
                oid = option_id(field, str(value))
                if not oid:
                    continue
                args += ["--single-select-option-id", oid]
            elif kind == "number":
                args += ["--number", str(value)]
            else:
                args += ["--text", str(value)]
            gh(*args, check=False)
        added += 1
    print(f"  {added} stories added to the board")
    print(
        f"  Set repo variable PROJECT_NUMBER={number} and secret PROJECT_TOKEN "
        f"to let the Story status workflow move cards (see CONTRIBUTING.md)."
    )
    return number


def step_codeowners(gh: Gh, team: dict) -> bool:
    users = {role: m.get("github", "").strip().lstrip("@") for role, m in team["members"].items()}
    missing = [role for role, user in users.items() if not user]
    if missing:
        print(f"  skipped: fill in GitHub usernames for {', '.join(missing)} in planning/team.yml")
        return CODEOWNERS.exists()
    lines = [
        "# Generated by scripts/setup_github.py from planning/team.yml",
        "# Any one listed owner can approve.",
    ]
    for path, roles in team["codeowners"].items():
        lines.append(f"{path} " + " ".join(f"@{users[r]}" for r in roles))
    content = "\n".join(lines) + "\n"
    if gh.dry_run:
        print("  would write .github/CODEOWNERS:\n    " + content.replace("\n", "\n    "))
        return True
    CODEOWNERS.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", str(CODEOWNERS)], cwd=ROOT, check=False)
    committed = subprocess.run(["git", "commit", "-m", "Add CODEOWNERS for cross-track review"], cwd=ROOT)
    pushed = committed.returncode == 0 and subprocess.run(["git", "push"], cwd=ROOT).returncode == 0
    print("  CODEOWNERS committed and pushed" if pushed else "  CODEOWNERS written; commit and push it")
    return True


def step_invite(gh: Gh, repo: str, team: dict) -> None:
    for role, member in team["members"].items():
        user = member.get("github", "").strip().lstrip("@")
        if user:
            gh("api", "-X", "PUT", f"repos/{repo}/collaborators/{user}", "-f", "permission=push", check=False)
            print(f"  invited {user} ({role})")


def step_settings(gh: Gh, repo: str) -> None:
    gh(
        "api",
        "-X",
        "PATCH",
        f"repos/{repo}",
        "-F",
        "allow_squash_merge=true",
        "-F",
        "allow_merge_commit=false",
        "-F",
        "allow_rebase_merge=false",
        "-F",
        "delete_branch_on_merge=true",
    )
    print("  squash-merge only; branches deleted after merge")


def step_protect(gh: Gh, repo: str, code_owners: bool) -> None:
    rules = {
        "required_status_checks": {"strict": True, "contexts": REQUIRED_CHECKS},
        "enforce_admins": True,
        "required_pull_request_reviews": {
            "dismiss_stale_reviews": True,
            "require_code_owner_reviews": code_owners,
            "required_approving_review_count": 1,
        },
        "restrictions": None,
        "required_linear_history": True,
        "allow_force_pushes": False,
        "allow_deletions": False,
        "required_conversation_resolution": True,
    }
    try:
        gh(
            "api",
            "-X",
            "PUT",
            f"repos/{repo}/branches/main/protection",
            "--input",
            "-",
            stdin=json.dumps(rules),
        )
    except RuntimeError as err:
        if "Upgrade to GitHub Pro" in str(err) or "403" in str(err):
            print(
                "  ! Branch protection on a PRIVATE repo needs GitHub Pro (free with the GitHub Student "
                "Developer Pack) or a public repo. CI still runs on every PR, but merging is not blocked."
            )
            return
        raise
    print(f"  main protected: PR + 1 approval + checks {', '.join(REQUIRED_CHECKS)}")


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--repo", help="owner/name (default: the repo of this clone)")
    parser.add_argument("--project-title", default="Hand Gesture Recognition")
    parser.add_argument("--steps", default=",".join(s for s in ALL_STEPS if s != "invite"))
    parser.add_argument(
        "--invite", action="store_true", help="also invite members listed in planning/team.yml"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the changes without making them")
    args = parser.parse_args()

    gh = Gh(args.dry_run)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if args.invite and "invite" not in steps:
        steps.insert(steps.index("settings") if "settings" in steps else len(steps), "invite")
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        parser.error(f"unknown steps: {', '.join(sorted(unknown))}")

    repo = args.repo
    if not repo:
        info = gh.json("repo", "view", "--json", "nameWithOwner")
        if not info:
            parser.error("could not detect the repo; pass --repo owner/name")
        repo = info["nameWithOwner"]

    plan, team = load_yaml(STORIES), load_yaml(TEAM)
    print(f"Repo: {repo}{'  (dry run)' if args.dry_run else ''}")

    code_owners = CODEOWNERS.exists()
    for step in steps:
        print(f"\n== {step}")
        if step == "labels":
            step_labels(gh, repo, plan)
        elif step == "issues":
            step_issues(gh, repo, plan)
        elif step == "project":
            step_project(gh, repo, plan, args.project_title)
        elif step == "codeowners":
            code_owners = step_codeowners(gh, team)
        elif step == "invite":
            step_invite(gh, repo, team)
        elif step == "settings":
            step_settings(gh, repo)
        elif step == "protect":
            step_protect(gh, repo, code_owners)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
