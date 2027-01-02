"""Story B-10: evaluation and error analysis of a saved Track B model."""

import subprocess

import numpy as np
import pandas as pd
import pytest

from common.metrics import macro_f1
from trackB import evaluate

pytest.importorskip("cv2")


@pytest.fixture
def cached(tmp_path):
    """60 people, one crop each: a vertical or horizontal bar, a few with the wrong label."""
    rng = np.random.default_rng(42)
    cache = tmp_path / "cache"
    cache.mkdir()
    crops = rng.integers(20, 60, (60, 64, 64, 3), dtype=np.uint8)
    rows, split = [], []
    for i in range(60):
        label = ["fist", "palm"][i % 2]
        if label == "fist":
            crops[i, 25:40, 8:56] = 250
        else:
            crops[i, 8:56, 25:40] = 250
        if i in (0, 10):  # validation people whose label is swapped, so there are errors to draw
            label = "palm"
        rows.append((f"img{i}", label, f"user{i}", 0.1, 0.1, 0.2, 0.3))
        split.append((f"img{i}", f"user{i}", i % 5 if i % 2 == 0 else (i // 2) % 5))
    np.save(cache / "crops.npy", crops)
    names = ["image_id", "label", "user_id", "x", "y", "w", "h"]
    pd.DataFrame(rows, columns=names).to_csv(cache / "rows.csv", index=False)
    pd.DataFrame(split, columns=["image_id", "user_id", "fold"]).to_csv(tmp_path / "split.csv", index=False)
    return tmp_path


def run(folder, *extra):
    args = ["--model", folder / "m.joblib", "--cache", folder / "cache", "--split", folder / "split.csv"]
    args += ["--out", folder / "out", "--charts", folder / "charts", "--name", "test model", "--n-time", 5]
    return evaluate.main([str(a) for a in [*args, *extra]])


def test_one_command_scores_a_saved_model_and_labels_every_output(cached, capsys):
    assert run(cached, "--features", "hog16", "--fit-b6") == 0
    report = capsys.readouterr().out
    saved = pd.read_csv(cached / "out" / "predictions.csv")
    score = macro_f1(saved.label, saved.predicted)
    assert f"macro-F1 {score:.4f}" in report and "# Evaluation: test model" in report
    split = pd.read_csv(cached / "split.csv").set_index("image_id")["fold"]
    assert (saved.image_id.map(split) == 0).all()
    assert (saved.label != saved.predicted).sum() == 2  # exactly the two swapped labels
    assert "differ between one-at-a-time and cached features: 0 of 5" in report
    assert {p.name for p in (cached / "charts").iterdir()} == {
        "evaluation_confusion.png",
        "evaluation_f1.png",
    }
    assert (cached / "out" / "sheets" / "errors_random_1.png").exists()
    assert run(cached, "--features", "hog16") == 0  # the saved model alone is enough
    with pytest.raises(ValueError, match="expects 324 values"):
        run(cached, "--features", "hog8")


def test_photos_are_refused_where_git_could_commit_them(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_text("outputs/\n")
    evaluate.require_private(tmp_path / "outputs" / "new")
    with pytest.raises(ValueError, match="not git-ignored"):
        evaluate.require_private(tmp_path / "docs" / "new")


def test_measurements_of_a_padded_crop():
    crops = np.full((3, 64, 64, 3), 100, dtype=np.uint8)
    crops[1, :, :16] = crops[1, :, 48:] = 0  # bars left and right: half the crop
    crops[2] = 0
    rows = pd.DataFrame(
        {"x": [0.2, 0.0, 0.2], "y": [0.2, 0.2, 0.79], "w": [0.5, 0.1, 0.1], "h": [0.5, 0.2, 0.2]}
    )
    m = evaluate.measure(rows, crops)
    assert m.padding_percent.tolist() == [0, 50, 100]
    assert np.allclose(m.brightness, [100, 100, 0])  # padding does not count as darkness
    assert np.allclose(m.box_percent, [25, 2, 2])
    assert m.at_photo_edge.tolist() == [0, 1, 1]  # 0.79 + 0.2 plus its 10% margin passes the edge


def test_pairs_add_both_directions():
    pairs = evaluate.pair_table(np.array([[8, 2, 0], [3, 7, 0], [1, 0, 9]]), ["a", "b", "c"])
    first = pairs.iloc[0]
    assert (first.a, first.b, first.a_as_b, first.b_as_a, first.errors) == ("a", "b", 2, 3, 5)
    assert first.percent_of_crops == 25 and np.isclose(first.percent_of_errors, 500 / 6)


def test_groups_count_everything_once_and_expose_the_gesture_mix():
    truth = np.array(["easy"] * 50 + ["hard"] * 50, dtype=object)
    wrong = np.array([False] * 50 + [True, False] * 25)
    people = np.arange(100).astype(str)
    values = np.repeat([1.0, 2.0], 50)  # the group is the gesture, so the mix explains everything
    table = evaluate.group_table(values, [0, 1, 2], wrong, truth, people, evaluate.person_draws(people, 200))
    assert table.crops.sum() == 100 and table.errors.sum() == 25
    assert table.error_percent.tolist() == table.expected.tolist() == [0, 50]
    assert table.low[1] < 50 < table.high[1]


def test_people_summary_tells_one_bad_person_from_chance():
    people = np.repeat(np.arange(100), 10).astype(str)
    truth = np.array(["a"] * 1000, dtype=object)
    wrong = np.zeros(1000, dtype=bool)
    wrong[:10] = True
    s = evaluate.people_summary(wrong, truth, people, rounds=20)
    assert s["seen"]["people_with_errors"] == 1 and s["seen"]["most_by_one"] == 10
    assert s["chance"]["people_with_errors"] > 5
