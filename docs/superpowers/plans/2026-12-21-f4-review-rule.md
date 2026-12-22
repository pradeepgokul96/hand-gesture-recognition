# F-4 Seed Rule and Cross-Track Review Rule Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish story F-4 (issue #4). CI should fail any code that seeds randomness with something other than 42, and `main` should only accept merges approved by the cross-track buddy listed in CODEOWNERS.

**Architecture:**
- One constant, `common.SEED = 42`, imported by every module that seeds anything.
- `scripts/check_rules.py` already runs in CI as the "Course rules" job. It gets a regex seed scan, so the rule holds for code written later as well as code that exists today.
- The review rule exists only as config in `planning/team.yml`. A tested `codeowners_text()` in `scripts/setup_github.py` turns that config into `.github/CODEOWNERS`. A repo admin then runs the existing setup steps once, which writes CODEOWNERS and protects `main`.

**Tech Stack:** Python 3.12, pytest 9.1.1, ruff 0.16.9, pyyaml 6.0.3, GitHub CLI (`gh`, admin task only).

**Spec:** GitHub issue #4 ([F-4] Repository layout and review rule) and its comment from pradeepgokul96. The story's source is `planning/user_stories.yml` (id F-4).

## Global Constraints

- Acceptance criteria to close: "random_state=42 used everywhere"; "No merge to main without a review from the cross-track buddy"; "Validation result added to `experiments/log.csv`". The layout criterion is already ticked.
- The review rule comes from `planning/team.yml` `codeowners`: `/trackA/` → B1, B2, M5; `/trackB/` → A1, A2, M5; `/common/` → M5, A1, B1; `/pipeline/` → A1, B1, M5. Amended after the final review, with the user's approval: a catch-all `"*"` → M5, A1, B1 is listed first, and `/.github/` and `/requirements*.txt` → M5, A1, B1, so no path rests on M5 alone.
- Protection settings are the ones `step_protect` already defines: 1 approval, code-owner reviews, checks `Lint (ruff)`, `Course rules`, `Unit tests`, `Linked story` all green, linear history.
- Branch: `F-4-review-rule`, cut from `main`. It does not depend on the unmerged F-1 branch.
- Before every push: `ruff check . && ruff format . && pytest && python scripts/check_rules.py`. Run tools through `.venv/bin/`.
- No new dependencies.

## Review Focus

1. **A seed inside a comment or docstring.** For example, `# was random_state=0`. The commented line must not fail CI. Pinned by `test_seed_in_comment_is_ignored` in Task 1.
2. **A seed passed through a variable or argument.** For example, `random_state=args.seed` or `random_state=SEED`. These must pass, because the scan only judges literals. Pinned by `test_seed_42_and_names_pass` in Task 1.
3. **An estimator that never sets `random_state`.** For example, `RandomForestClassifier()`. Regex cannot see an argument that is missing, so this stays a gap. The reviewer checks that the PR description and the `check_rules.py` docstring both say so plainly. Nothing must claim the rule is fully automatic.
4. **A gap in `team.yml` mappings.** If a mapping gains a same-track reviewer, or a folder loses all its owners, the review rule silently stops being cross-track. Pinned by `test_team_codeowners_are_cross_track` in Task 2.
5. **Running setup while some usernames are still blank.** Two teammates have no GitHub accounts yet. Setup must still write CODEOWNERS from the members who do. It must never write an empty `@` handle, never write a placeholder name, and must print which roles it left out. It refuses only when a folder would be left with no owner at all. Pinned by `test_codeowners_text_skips_blank_members` and `test_codeowners_text_path_with_no_owner_raises` in Task 2.

---

### Task 1: One seed constant, enforced by the rule check

**Files:**
- Modify: `common/__init__.py`: add `SEED = 42`.
- Modify: `common/split.py`: replace its own `SEED = 42` with `from common import SEED`. `common.split.SEED` must keep working.
- Modify: `scripts/check_rules.py`: add the seed scan and mention it in the module docstring.
- Modify: `tests/test_split.py:10`: change `np.random.default_rng(0)` to `np.random.default_rng(42)`. Otherwise the new rule fails on the repo itself.
- Test: `tests/test_check_rules.py`

**Interfaces:**
- Produces: `common.SEED: int = 42`.
- Produces: `check_rules.seed_violations(text: str) -> list[tuple[int, str]]`. It returns `(line_no, offending_snippet)` pairs, with line numbers starting at 1. `check()` calls it for every scanned source file and adds `f"{rel}:{line}: random seed must be 42 (use common.SEED), found '{snippet}'"` to the errors.

The scan reads each line up to its first `#` and flags:

| Pattern | Flagged when |
| --- | --- |
| `random_state\s*=\s*(None\|-?\d+)` | the value is not 42 |
| `\bseed\s*=\s*(None\|-?\d+)\b` | the value is not 42 |
| `(default_rng\|RandomState\|np\.random\.seed\|random\.seed)\(\s*([^)]*)\)` | the argument is empty, `None`, or an integer literal other than 42 |

Names and attributes, such as `SEED` or `args.seed`, always pass.

- [ ] **Step 1: Write the failing tests** in `tests/test_check_rules.py`, using its existing `write(tmp_path, monkeypatch, name, content)` helper and `check_rules.check([path])`:

```python
def test_wrong_random_state_is_caught(tmp_path, monkeypatch):
    path = write(tmp_path, monkeypatch, "trackB/m.py", "import x\nclf = SVC(random_state=0)\n")
    errors, _ = check_rules.check([path])
    assert len(errors) == 1 and ":2:" in errors[0] and "random_state=0" in errors[0]

def test_random_state_none_is_caught(tmp_path, monkeypatch):  # "random_state=None"
def test_unseeded_rng_is_caught(tmp_path, monkeypatch):       # "rng = np.random.default_rng()"
def test_wrong_global_seed_is_caught(tmp_path, monkeypatch):  # "np.random.seed(1)"
    # each: errors has exactly one entry and it contains "must be 42"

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
```

Also add this to `tests/test_split.py`:

```python
def test_common_seed_is_shared():
    import common, common.split

    assert common.SEED == 42 and common.split.SEED is common.SEED
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_check_rules.py tests/test_split.py -v`
Expected: the four "is_caught" tests fail with `assert 0 == 1` or similar. `test_common_seed_is_shared` fails with `AttributeError: module 'common' has no attribute 'SEED'`. The two "pass/ignored" tests already pass, which is expected because nothing flags them yet.

- [ ] **Step 3: Implement `SEED`, `seed_violations` and the `check()` call, and change `tests/test_split.py:10` to 42**

- [ ] **Step 4: Run the tests and the real repo check**

Run: `.venv/bin/python -m pytest -q && .venv/bin/python scripts/check_rules.py`
Expected: all tests pass and the output ends with `Rule check passed on <N> files.`

- [ ] **Step 5: Commit**

```bash
git add common/__init__.py common/split.py scripts/check_rules.py tests/test_check_rules.py tests/test_split.py
git commit -m "F-4: one SEED=42 constant, enforced by check_rules"
```

---

### Task 2: Tested CODEOWNERS generation and a cross-track guard

**Files:**
- Modify: `scripts/setup_github.py`: move the line-building in `step_codeowners` (lines 472-488) into a pure function, and stop requiring every username. `step_codeowners` keeps its commit and push behaviour.
- Create: `tests/test_setup_github.py`. Load the script with `importlib`, the same way `tests/test_check_rules.py` does.

**Interfaces:**
- Produces: `setup_github.codeowners_text(team: dict) -> tuple[str, list[str]]`. It returns `(text, skipped_roles)`.
  - `text` has the two `#` header lines, then `"<path> @user @user"` for each entry in `team["codeowners"]` in file order, ending with `"\n"`.
  - Usernames are stripped and lose a leading `@`.
  - A role whose `github` is blank or missing is left off every line.
  - `skipped_roles` lists those blank roles, sorted, whether or not any path uses them.
  - If a path would end up with no owners, it raises `ValueError` naming that path.
- `step_codeowners`:
  - prints `"  left out (no GitHub username yet): A2, B2"` when `skipped_roles` is not empty;
  - on `ValueError`, prints `"  skipped: <error>; fill in planning/team.yml"` and returns `CODEOWNERS.exists()`, as the current skip branch does;
  - otherwise writes, commits and pushes as before.
- Consumes: `planning/team.yml` (`members`, `codeowners`).

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `.venv/bin/python -m pytest tests/test_setup_github.py -v`
Expected: the first three tests fail with `AttributeError: ... has no attribute 'codeowners_text'`. `test_team_codeowners_are_cross_track` passes, because it guards config that is already correct. Note that in the ledger; it is not a TDD miss.

- [ ] **Step 3: Implement `codeowners_text`, and update `step_codeowners` as its Interfaces entry describes**

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest -q && .venv/bin/python scripts/setup_github.py --dry-run --steps codeowners`
Expected: all tests pass. With `team.yml` still fully blank, every path has no owner, so the dry run prints a `skipped: ... /trackA/ ...; fill in planning/team.yml` line and writes nothing. The dry run needs `gh`. If `gh` is missing, skip that command, record a ruling, and rely on the tests.

- [ ] **Step 5: Commit**

```bash
git add scripts/setup_github.py tests/test_setup_github.py
git commit -m "F-4: test CODEOWNERS generation and cross-track mapping"
```

---

### Task 3: Turn on the review rule (repo admin, partly manual)

Only the repo admin (pradeepgokul96, role M5) can run the `settings` and `protect` steps. This task needs two inputs the plan cannot decide, so ask for them and do not guess:
- the GitHub usernames that exist today (two teammates have no account yet);
- who runs the admin steps.

Never put a placeholder or made-up username in `team.yml`. It could be a stranger's real account, and `--invite` would give that stranger push access. Leave missing members as `github: ""`.

**Files:**
- Modify: `planning/team.yml`: fill in `github:` for every member who has an account. M5 must be filled, because M5 is the one owner every folder shares.
- Create (by script): `.github/CODEOWNERS`.
- Modify: `experiments/log.csv`: add one row.

**Interfaces:**
- Consumes: `codeowners_text` (Task 2), and `step_settings` and `step_protect` (unchanged).

- [ ] **Step 1: Fill in usernames.** Fill in `planning/team.yml` with usernames supplied by the team. Then run `.venv/bin/python -m pytest tests/test_setup_github.py -q`.
  Expected: all pass, so the cross-track guard still holds.

- [ ] **Step 2: Do a dry run as the repo admin.** Prerequisites: `gh auth login`, then `gh auth refresh -s project`.
  Run: `python scripts/setup_github.py --dry-run --steps codeowners,settings,protect`
  Expected:
  - a `left out (no GitHub username yet): ...` line naming exactly the members without accounts;
  - one CODEOWNERS line per `team.yml` path, each with only real `@handles`;
  - a `would run: gh api -X PATCH repos/...` line;
  - a `would run: gh api -X PUT repos/.../branches/main/protection` line.

- [ ] **Step 3: Apply the changes, on branch `F-4-review-rule`.** `step_codeowners` commits and pushes to the current branch, so CODEOWNERS arrives through the F-4 PR.
  Run: `python scripts/setup_github.py --steps codeowners,settings,protect`
  Expected: `CODEOWNERS committed and pushed`, `squash-merge only; branches deleted after merge`, and `main protected: PR + 1 approval + checks Lint (ruff), Course rules, Unit tests, Linked story`.

- [ ] **Step 4: Verify from outside.**
  Run: `curl -s https://api.github.com/repos/pradeepgokul96/hand-gesture-recognition/branches/main | python3 -c "import json,sys;print(json.load(sys.stdin)['protected'])"`
  Expected: `True`. Today it prints `False`.

- [ ] **Step 5: Log the result and commit**
  Add this row to `experiments/log.csv`, with today's date, your login and the HEAD short hash:
  `<date>,<login>,F-4,foundation,SEED=42 rule in check_rules + cross-track CODEOWNERS + main protection,"seed scan: random_state/seed/default_rng/RandomState/np.random.seed literals",rule check + branch protection,"0 seed violations on <N> files; main protected=True",,<hash>,yes,"regex cannot see a missing random_state=; reviewers still check estimators"`

```bash
git add planning/team.yml experiments/log.csv
git commit -m "F-4: team usernames and validation log row"
```

In the log row's notes, also record which roles are still left out of CODEOWNERS.

- [ ] **Step 6 (later, when the missing teammates have accounts):** this needs no new story.
  1. Fill in their `github:` values in `planning/team.yml`.
  2. Run `pytest tests/test_setup_github.py -q`.
  3. Run `python scripts/setup_github.py --steps codeowners`.
  The step regenerates CODEOWNERS with them and prints no `left out` line. It reaches `main` through a normal PR. Optionally, add `--invite` to send them collaborator invitations. Branch protection does not need to be re-run.

`experiments/log.csv` also gets a row on the F-1 branch. Whichever PR merges second keeps both rows when rebasing.

---

## Final checks (before opening the PR)

- `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m pytest -q && .venv/bin/python scripts/check_rules.py`. Expected: all pass, and the format check reports no files to change.
- `git diff main --stat` touches only the files named in Tasks 1–3, plus this plan.
- The PR body says `Closes #4`. It states the Review Focus item 3 limitation, and asks a cross-track buddy for review. That PR is the first one under the new rule.
