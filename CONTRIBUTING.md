# How we work

Every piece of work is a **user story issue**. The issue's status tells the team who is doing what, and it updates itself.

## Story status at a glance

| Status | What it means | How it gets there |
| --- | --- | --- |
| Todo | Free to take | Issue created, or last assignee removed |
| In progress | Someone is on it (their avatar shows on the issue) | They **assigned themselves** |
| In review | Code is waiting for review | A pull request saying `Closes #N` was opened (draft PRs stay In progress) |
| Done | Merged | The PR was merged, which closes the issue |

Status shows as a `status: …` label on the issue and as the column on the project board.
**Before you start anything, check the board: never start a story that already has an assignee.**

## Taking a story, step by step

1. Open the **[START] Story pick order** issue (or filter issues by the current wave milestone). Take the **lowest pick number in your track** whose *Blocked by* stories are all closed; issues still waiting show a **Blocked** badge. **Assign yourself** before you start. The order lives in `planning/pick_order.yml`.
2. Create a branch named after the story:
   ```bash
   git switch main && git pull
   git switch -c A-3-sliding-window
   ```
3. Commit small steps. Run the checks locally before pushing:
   ```bash
   ruff check . && ruff format . && pytest && python scripts/check_rules.py
   ```
4. Push and open a pull request into `main`. Keep `Closes #<issue number>` in the description (use `Refs #N` for partial work that should not close the story). Fill in the before/after validation table.
5. The CI checks run. Your **cross-track buddy** (shown in `.github/CODEOWNERS`) reviews it, and they must be able to explain the change.
6. Once approved and green, click **Squash and merge**. The issue closes and moves to Done; the branch is deleted.

## Merge checks on `main`

Nobody can push straight to `main`, including the repo owner. A pull request can merge only when:

| Check | What it enforces |
| --- | --- |
| Lint (ruff) | Code style and common bugs (`ruff check`, `ruff format --check`) |
| Course rules | No deep learning, pretrained models, OpenCV cascades or weight files; no images outside `tests/fixtures/`; no file over 95 MB; every requirement pinned with `==` |
| Unit tests | `pytest` passes, including the person-independent split, metrics and `predict.py` smoke tests |
| Linked story | The PR description references its story issue |
| Review | 1 approval from a code owner; new commits dismiss old approvals; all review comments resolved |
| Up to date | The branch includes the latest `main` |

## Rules of the road

- Use `common/split.py` for every split and `common/metrics.py` for every score. Never write your own. Get train and validation with `train_val(df)`, which reads the committed `splits/person_split.csv` (see `splits/README.md`).
- Add a row to `experiments/log.csv` for every experiment, including the ones that did not help (the course requires honest reporting).
- Data, caches (`.npy`) and scratch models stay out of git (see `.gitignore`). Only the final models go in `trackA/models/` and `trackB/models/`.
- New work that is not in the backlog: open an issue with the **User story** template first.

## Running the steps that need the photos (GitHub Actions)

The A-1 features, the F-6 pixel box statistics and the B-2 baseline model need the 7.9 GB of
training photos. The **Photo runs** workflow downloads them from Kaggle onto a GitHub runner,
runs all three and keeps the model and numbers as a run artifact. The photos never leave the
runner.

One-time setup (repo owner):

1. On Kaggle, open **Settings → API** and create an API token. Copy it; Kaggle shows it once.
2. In this repo, open **Settings → Secrets and variables → Actions → New repository secret**.
   Name it `KAGGLE_API_TOKEN` and paste the token.

To run: **Actions → Photo runs → Run workflow**. It takes about an hour. Download the
`photo-run-results` artifact from the run page, commit `trackB/models/classifier.joblib`, and
add the printed numbers (shown on the run page) to `experiments/log.csv`.

## Letting the bot move project-board cards (one-time, repo owner)

Labels update with no setup. To also move cards on the project board:

1. Create a classic personal access token (GitHub **Settings → Developer settings → Tokens (classic)**) with the `repo` and `project` scopes.
2. Repo **Settings → Secrets and variables → Actions**: add secret `PROJECT_TOKEN` (the token) and variable `PROJECT_NUMBER` (the board number printed by the setup script).
3. On the board, open **Workflows** and switch on *Item closed → Done* and *Pull request merged → Done*.
