# F-1 Shared Annotation Loader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish story F-1 (issue #1): load the course's `data/train.csv` into the same table as the existing HaGRID JSON loader, with tests and a visual check that the boxes line up on 5 real images.

**Architecture:** `common/data.py` already has `load_hagrid_json()` and `to_pixels()` (the two ticked criteria). This plan pins their behaviour with tests and adds `load_course_csv()`, which returns exactly the same columns. It also adds `scripts/draw_boxes.py`, which draws boxes on sample images for the visual check. Downstream code (F-2 split, Track A, Track B) only ever sees the shared table.

**Tech Stack:** Python 3.12, pandas 3.0.5, opencv-python-headless 5.0.0.93, numpy 2.5.3, pytest 9.1.1, ruff 0.16.9.

**Spec:** GitHub issue #1 "[F-1] Shared HaGRID annotation loader" and its comment, plus the F-1 entry in `planning/user_stories.yml`. Remaining acceptance criteria:
- Boxes drawn on 5 sample images look correct
- Validation result added to `experiments/log.csv`
- (issue comment) Check the loader against the course/Kaggle data format; add a CSV loader if it differs

## Course data: what `data/train.csv` contains (profiled 2026-12-21)

| Fact | Value |
| --- | --- |
| Header | `image_id,sign,x,y,w,h,user_id` |
| Rows | 82,500, one hand per image (82,500 distinct `image_id`) |
| Labels (`sign`) | exactly the 15 `CLASSES`, same spelling, 5,500 rows each |
| Boxes | normalised to [0, 1]. (x, y) is the **top-left** corner: no row has `x + w > 1`, but 3,999 rows would cross the left edge if x were the centre |
| Box range | w 0.022–0.939, h 0.023–0.987; no zero-size boxes |
| Missing values | none |
| `user_id` | 17,113 distinct; 52,164 rows have 64-character IDs, 30,336 have 32-character IDs |
| Images | **not in `data/` yet**. Task 4 needs them |

So the CSV differs from HaGRID JSON only in layout and in naming the label column `sign`. It needs no box conversion and no label mapping.

## Global Constraints

- Work on branch `F-1-annotation-loader`; the PR description must contain `Closes #1`.
- Before pushing: `ruff check . && ruff format . && pytest && python scripts/check_rules.py` all pass.
- No deep learning or pretrained models; OpenCV drawing functions only.
- No image files committed outside `tests/fixtures/` or `docs/`. Tests make their images in `tmp_path`; outputs go to `outputs/` (git-ignored). The dataset stays in `data/` (git-ignored).
- No new dependencies.
- The loader's output contract is `common.data.COLUMNS = ["image_id", "label", "user_id", "x", "y", "w", "h"]`, one row per hand, only the 15 labels in `CLASSES`, boxes normalised to [0, 1] with (x, y) the top-left corner.
- Seed 42 wherever sampling happens (matches F-2).

## Review Focus

1. **Images of different sizes:** converting with one global width/height draws wrong boxes on every other image. Task 3 tests two images of different sizes.
2. **`user_id` comes in two formats** (32 and 64 characters): if one person appears under both, F-2's person-independent split leaks. This plan doesn't resolve it. Task 4 records the counts in the log and the PR, so F-2's owner sees it.
3. **Missing `user_id` in a future CSV** (for example a test-set file): F-2 cannot group such rows. `load_course_csv()` raises `ValueError` naming the count (test in Task 2).
4. **A CSV whose columns differ** (renamed or missing `sign`): a bare `KeyError` deep in pandas is hard to read. `load_course_csv()` raises `ValueError` listing the missing columns (test in Task 2).
5. **Image not found for a sampled `image_id`**: the visual check must say which ID is missing instead of crashing with a `None` image from `cv2.imread`. Task 3 tests `find_image` raising `FileNotFoundError` with the ID.

---

### Task 1: Characterisation tests for the existing JSON loader

The code exists and two criteria are ticked, but nothing tests it. These tests pin current behaviour before Task 2 adds a second loader that must match it. They are expected to **pass** straight away. If one fails, the existing code has a bug: stop and report it rather than editing the test.

**Files:**
- Create: `tests/test_data.py`

**Interfaces:**
- Consumes: `common.data.load_hagrid_json(paths, classes=CLASSES) -> pd.DataFrame`, `common.data.to_pixels(df, width, height) -> pd.DataFrame`, `COLUMNS`, `CLASSES`
- Produces: a helper `write_json(tmp_path: Path, data: dict) -> Path` in `tests/test_data.py`. Task 2 reuses it.

- [ ] **Step 1: Write the tests**

```python
def test_json_keeps_only_project_classes(tmp_path):
    p = write_json(
        tmp_path,
        {
            "img1": {
                "bboxes": [[0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.1, 0.1]],
                "labels": ["call", "no_gesture"],
                "user_id": "u1",
            }
        },
    )
    df = load_hagrid_json([p])
    assert list(df.columns) == COLUMNS
    assert df["label"].tolist() == ["call"]
    assert df.iloc[0][["x", "y", "w", "h"]].tolist() == [0.1, 0.2, 0.3, 0.4]


def test_json_mismatched_boxes_and_labels_raise(tmp_path):
    p = write_json(
        tmp_path, {"img1": {"bboxes": [[0, 0, 1, 1]], "labels": ["call", "fist"], "user_id": "u1"}}
    )
    with pytest.raises(ValueError):
        load_hagrid_json([p])


def test_json_empty_file_gives_empty_frame_with_columns(tmp_path):
    df = load_hagrid_json([write_json(tmp_path, {})])
    assert df.empty and list(df.columns) == COLUMNS


def test_to_pixels_scales_and_does_not_mutate():
    df = pd.DataFrame([["i", "call", "u", 0.5, 0.25, 0.25, 0.5]], columns=COLUMNS)
    out = to_pixels(df, 640, 480)
    assert out.iloc[0][["x", "y", "w", "h"]].tolist() == [320, 120, 160, 240]
    assert df.iloc[0]["x"] == 0.5


def test_to_pixels_per_row_sizes():
    df = pd.DataFrame(
        [["a", "call", "u", 0.5, 0.5, 0.1, 0.1], ["b", "fist", "u", 0.5, 0.5, 0.1, 0.1]], columns=COLUMNS
    )
    out = to_pixels(df, pd.Series([100, 200]), pd.Series([100, 400]))
    assert out["x"].tolist() == [50, 100] and out["h"].tolist() == [10, 40]
```

- [ ] **Step 2: Run them**

Run: `pytest tests/test_data.py -v`
Expected: 5 passed.

- [ ] **Step 3: Commit**

```bash
git add tests/test_data.py
git commit -m "F-1: test the HaGRID JSON loader and to_pixels"
```

---

### Task 2: Course CSV loader

**Files:**
- Modify: `common/data.py` (add `CSV_COLUMNS` and `load_course_csv`, and describe the CSV format in the module docstring)
- Create: `tests/fixtures/course_annotations.csv`
- Modify: `tests/test_data.py`

**Interfaces:**
- Consumes: `COLUMNS`, `CLASSES`, and `write_json` from Task 1
- Produces:
  - `CSV_COLUMNS = {"sign": "label"}`: renames from CSV names to `COLUMNS` names.
  - `load_course_csv(path: str | Path, classes: Iterable[str] = CLASSES) -> pd.DataFrame`: returns `COLUMNS`, with boxes as given (already normalised top-left), filtered to `classes`, and the index reset.

- [ ] **Step 1: Write the fixture**

`tests/fixtures/course_annotations.csv` has the header `image_id,sign,x,y,w,h,user_id` and these 4 rows copied verbatim from `data/train.csv`:
- `000003eb-7813-433b-8814-258dc765d3f3` (grip)
- `00001bb7-a8d2-4561-9e86-c94708108d32` (three_gun)
- `00007c6a-8397-4720-84f3-7beee4864b22` (grabbing)
- `0000c7f7-f45a-4621-a92a-57314264950f` (peace)

It also has one hand-written row, `fake-no-gesture,no_gesture,0.1,0.1,0.2,0.2,u0`, to exercise the class filter.

- [ ] **Step 2: Write the failing tests**

```python
FIXTURE = Path(__file__).parent / "fixtures" / "course_annotations.csv"


def test_csv_matches_json_contract():
    df = load_course_csv(FIXTURE)
    assert list(df.columns) == COLUMNS
    assert df["label"].tolist() == ["grip", "three_gun", "grabbing", "peace"]
    assert df.index.tolist() == [0, 1, 2, 3]


def test_csv_boxes_unchanged():
    row = load_course_csv(FIXTURE).iloc[0]
    assert row[["x", "y", "w", "h"]].tolist() == pytest.approx(
        [0.58925522, 0.47165869, 0.11796832, 0.11172018]
    )
    assert row["user_id"] == "a8fa668e0b527a529b505b82112b97c4"


def test_csv_and_json_agree(tmp_path):
    csv_path = tmp_path / "one.csv"
    csv_path.write_text("image_id,sign,x,y,w,h,user_id\nimg1,call,0.1,0.2,0.3,0.4,u1\n")
    json_path = write_json(
        tmp_path, {"img1": {"bboxes": [[0.1, 0.2, 0.3, 0.4]], "labels": ["call"], "user_id": "u1"}}
    )
    pd.testing.assert_frame_equal(load_course_csv(csv_path), load_hagrid_json([json_path]), check_dtype=False)


def test_csv_missing_user_id_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("image_id,sign,x,y,w,h,user_id\na,call,0.1,0.1,0.2,0.2,\nb,fist,0.1,0.1,0.2,0.2,u2\n")
    with pytest.raises(ValueError, match="1 row"):
        load_course_csv(p)


def test_csv_missing_columns_raise(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("image_id,gesture,x,y,w,h,user_id\na,call,0.1,0.1,0.2,0.2,u1\n")
    with pytest.raises(ValueError, match="sign"):
        load_course_csv(p)
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/test_data.py -k csv -v`
Expected: FAIL with `ImportError: cannot import name 'load_course_csv'`.

- [ ] **Step 4: Implement `load_course_csv(path, classes=CLASSES) -> pd.DataFrame` in `common/data.py`**

The steps, in order:
1. Read the CSV.
2. Raise `ValueError(f"missing columns: {sorted(missing)}")` if any of `image_id, sign, x, y, w, h, user_id` is absent.
3. Rename with `CSV_COLUMNS`.
4. Raise `ValueError(f"{n} row(s) have no user_id")` if any `user_id` is missing.
5. Keep only `classes`.
6. Return `df[COLUMNS].reset_index(drop=True)`.

Replace the module docstring's "If the course's Kaggle data uses a CSV instead…" sentence with one sentence on the CSV layout from the table above.

- [ ] **Step 5: Run the tests, then the real file**

Run: `pytest tests/test_data.py -v`
Expected: 10 passed.

Run: `python -c "from common.data import load_course_csv; d=load_course_csv('data/train.csv'); print(d.shape, d.label.nunique())"`
Expected: `(82500, 7) 15`.

- [ ] **Step 6: Commit**

```bash
git add common/data.py tests/test_data.py tests/fixtures/course_annotations.csv
git commit -m "F-1: add load_course_csv for data/train.csv"
```

---

### Task 3: Box-drawing check script

**Files:**
- Create: `scripts/draw_boxes.py`
- Create: `tests/test_draw_boxes.py`

**Interfaces:**
- Consumes: `load_course_csv`, `load_hagrid_json`, `to_pixels`
- Produces:
  - `find_image(image_root: Path, image_id: str) -> Path`: the first `image_root.rglob(f"{image_id}.*")` match with suffix in `{.jpg, .jpeg, .png}`. Raises `FileNotFoundError(image_id)` if there is none.
  - `draw_boxes(image: np.ndarray, boxes: pd.DataFrame) -> np.ndarray`: draws on a copy. `boxes` are in pixels (`COLUMNS`). Each box gets a green `(0, 255, 0)` rectangle, 2 px thick, with its label written above it via `cv2.putText`.
  - `main(argv: list[str] | None = None) -> int`, with these options:
    - `--annotations PATH...` (`.csv` goes to `load_course_csv`, `.json` to `load_hagrid_json`)
    - `--images DIR`
    - `--out DIR` (default `outputs/box_check`)
    - `--n 5`
    - `--seed 42`

    It samples `min(n, available)` distinct `image_id`s with `random_state=seed`. For each one it converts that image's boxes with **its own** `image.shape`, then writes `<out>/<image_id>.jpg`. It returns 0.

- [ ] **Step 1: Write the failing tests**

Load the script the way `tests/test_check_rules.py` does: `importlib.util.spec_from_file_location("draw_boxes", ROOT / "scripts" / "draw_boxes.py")`. There is no `scripts/__init__.py`.

```python
def test_draw_boxes_marks_edge_and_leaves_input():
    img = np.zeros((100, 100, 3), np.uint8)
    boxes = pd.DataFrame([["i", "call", "u", 10, 10, 20, 20]], columns=COLUMNS)
    out = draw_boxes(img, boxes)
    assert tuple(out[30, 20]) == (0, 255, 0)  # bottom edge, y = 10 + 20
    assert tuple(out[60, 60]) == (0, 0, 0)
    assert img.sum() == 0


def test_find_image(tmp_path):
    (tmp_path / "call").mkdir()
    cv2.imwrite(str(tmp_path / "call" / "abc.jpg"), np.zeros((4, 4, 3), np.uint8))
    assert find_image(tmp_path, "abc").name == "abc.jpg"
    with pytest.raises(FileNotFoundError, match="missing"):
        find_image(tmp_path, "missing")


def test_main_uses_each_images_own_size(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "small.png"), np.zeros((100, 100, 3), np.uint8))
    cv2.imwrite(str(imgs / "big.png"), np.zeros((200, 400, 3), np.uint8))  # h=200, w=400
    csv = tmp_path / "a.csv"
    csv.write_text(
        "image_id,sign,x,y,w,h,user_id\nsmall,call,0.5,0.5,0.25,0.25,u1\nbig,fist,0.5,0.5,0.25,0.25,u2\n"
    )
    assert (
        main(["--annotations", str(csv), "--images", str(imgs), "--out", str(tmp_path / "out"), "--n", "10"])
        == 0
    )
    assert sorted(p.stem for p in (tmp_path / "out").glob("*.jpg")) == ["big", "small"]
    big = cv2.imread(str(tmp_path / "out" / "big.jpg"))
    assert big[150, 250][1] > 200  # bottom edge at y = 0.75*200, x = 250 inside 200..300
    assert (
        big[75, 60][1] < 50
    )  # bottom edge if converted with the small image's 100x100 size: (50,50)-(75,75)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_draw_boxes.py -v`
Expected: FAIL with `FileNotFoundError` for `scripts/draw_boxes.py`.

- [ ] **Step 3: Implement `find_image`, `draw_boxes` and `main` in `scripts/draw_boxes.py`**

Add a `sys.path` insert of the repo root at the top, so `from common.data import ...` works when the script is run directly. The `E402` ignore for `predict.py` does not cover this file, so put `# noqa: E402` on those imports.

- [ ] **Step 4: Run the tests and all checks**

Run: `pytest -v && ruff check . && python scripts/check_rules.py`
Expected: all pass; the rule check reports no image files outside allowed folders.

- [ ] **Step 5: Commit**

```bash
git add scripts/draw_boxes.py tests/test_draw_boxes.py
git commit -m "F-1: add draw_boxes.py to check boxes on sample images"
```

---

### Task 4: Visual check on real images, log the result, open the PR

**Files:**
- Modify: `experiments/log.csv`

**Interfaces:**
- Consumes: `scripts/draw_boxes.py` `main`

- [ ] **Step 1: Get the images**

Download the course images that match `data/train.csv` into `data/images/` (git-ignored). Confirm with:
`python -c "from pathlib import Path; print(sum(1 for _ in Path('data/images').rglob('*.jpg')))"`
Expected: a count near 82,500. At least the 5 sampled IDs must be present.

- [ ] **Step 2: Draw 5 samples**

Run: `python scripts/draw_boxes.py --annotations data/train.csv --images data/images --n 5 --seed 42`
Expected: 5 files in `outputs/box_check/`.

- [ ] **Step 3: Look at all 5 images**

Every box must hug a hand, and its label must match the gesture.

If the boxes are shifted by half their size, the profiling conclusion (top-left) was wrong. Re-check it, then add a conversion in `load_course_csv` with a test first, and re-run.

- [ ] **Step 4: Append one row to `experiments/log.csv`**

`<date>,<github user>,F-1,foundation,course CSV loader + visual box check,n=5 seed=42 data/train.csv,visual box alignment,5/5 aligned,,<short sha>,yes,"82500 rows, 15x5500, top-left normalised; user_id lengths 32 (30336) and 64 (52164): check before F-2"`

- [ ] **Step 5: Run all checks**

Run: `ruff check . && ruff format --check . && pytest && python scripts/check_rules.py`
Expected: all pass.

- [ ] **Step 6: Commit and open the PR**

```bash
git add experiments/log.csv
git commit -m "F-1: log the visual box check"
git push -u origin F-1-annotation-loader
```

Open the PR into `main` with:
- `Closes #1` in the description
- the template's validation table filled in (`5/5 aligned`)
- 1–2 of the drawn images attached to the PR description (not committed)
- the two `user_id` formats noted for the F-2 owner

Tick the two remaining boxes on issue #1.
