"""Story F-6: box statistics for search scales, aspect ratios and the fallback box."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common import box_stats
from common.data import COLUMNS

ROOT = Path(__file__).resolve().parent.parent


def table(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


@pytest.fixture
def boxes():
    return table(
        [
            ["a", "call", "u1", 0.1, 0.2, 0.2, 0.4],
            ["a", "fist", "u1", 0.6, 0.2, 0.2, 0.2],
            ["b", "call", "u2", 0.4, 0.4, 0.2, 0.2],
            ["c", "fist", "u3", 0.4, 0.4, 0.1, 0.1],
        ]
    )


@pytest.fixture
def sizes():
    return pd.DataFrame({"image_id": ["a", "b", "c"], "width": [100, 200, 100], "height": [200, 100, 100]})


def test_heights_are_in_each_images_pixels(boxes, sizes):
    px = box_stats.with_pixels(boxes, sizes)
    assert px["h_px"].tolist() == [80, 40, 20, 10]
    assert px["w_px"].tolist() == [20, 20, 40, 10]
    stats = box_stats.height_percentiles(px)
    assert stats["p50"] == pytest.approx(30.0)
    assert set(stats) == {"p5", "p50", "p95"}


def test_missing_image_size_is_refused(boxes, sizes):
    with pytest.raises(ValueError, match="1 row"):
        box_stats.with_pixels(boxes, sizes[sizes.image_id != "c"])


def test_aspect_ratio_per_gesture_uses_pixels(boxes, sizes):
    ratios = box_stats.aspect_ratios(boxes, sizes)
    assert list(ratios.index) == ["call", "fist"]
    # call: a 20/80 = 0.25, b 40/20 = 2.0; fist: a 20/40 = 0.5, c 10/10 = 1.0
    assert ratios.loc["call", "median"] == pytest.approx(1.125)
    assert ratios.loc["fist", "median"] == pytest.approx(0.75)
    assert ratios.loc["call", "n"] == 2


def test_aspect_ratio_without_sizes_is_normalised(boxes):
    ratios = box_stats.aspect_ratios(boxes)
    assert ratios.loc["call", "median"] == pytest.approx((0.5 + 1.0) / 2)


def test_hands_per_image(boxes):
    counts = box_stats.hands_per_image(boxes)
    assert counts.to_dict() == {1: 2, 2: 1}


def test_centre_heatmap_counts_every_box_in_the_right_cell(boxes):
    heat = box_stats.centre_heatmap(boxes, bins=10)
    assert heat.shape == (10, 10) and heat.sum() == 4
    assert heat[4, 2] == 1  # box a "call": centre (0.2, 0.4) -> row 4 (y), column 2 (x)
    assert heat[5, 5] == 1  # box b: centre (0.5, 0.5)


def test_box_on_the_far_edge_is_still_counted():
    heat = box_stats.centre_heatmap(table([["a", "call", "u", 0.8, 0.8, 0.4, 0.4]]), bins=4)
    assert heat.sum() == 1 and heat[3, 3] == 1


def test_prior_box_is_median_and_inside_the_image(boxes, tmp_path):
    prior = box_stats.prior_box(boxes)
    x, y, w, h = prior
    assert (w, h) == (0.2, 0.2)
    assert 0 <= x <= 1 - w and 0 <= y <= 1 - h
    path = tmp_path / "prior.json"
    box_stats.save_prior(prior, path, n_boxes=4)
    assert box_stats.load_prior(path) == prior


def test_prior_box_is_clipped_into_the_image():
    prior = box_stats.prior_box(table([["a", "call", "u", 0.9, 0.9, 0.3, 0.3]]))
    assert prior[0] + prior[2] <= 1 and prior[1] + prior[3] <= 1


def load_script():
    spec = importlib.util.spec_from_file_location("box_stats_script", ROOT / "scripts" / "box_stats.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def write_course_data(tmp_path):
    """Three photos; photo c belongs to a validation person (fold 0) and must be left out."""
    csv = tmp_path / "train.csv"
    csv.write_text(
        "image_id,sign,x,y,w,h,user_id\na,call,0.1,0.2,0.2,0.4,u1\nb,call,0.4,0.4,0.2,0.2,u2\n"
        "c,fist,0.0,0.0,0.9,0.9,u3\n"
    )
    split = tmp_path / "split.csv"
    split.write_text("image_id,user_id,fold\na,u1,1\nb,u2,2\nc,u3,0\n")
    return csv, split


def test_script_writes_stats_and_prior(tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    images = tmp_path / "images" / "call"
    images.mkdir(parents=True)
    cv2.imwrite(str(images / "a.jpg"), np.zeros((200, 100, 3), np.uint8))
    cv2.imwrite(str(images / "b.png"), np.zeros((100, 200, 3), np.uint8))
    csv, split = write_course_data(tmp_path)
    out, prior = tmp_path / "out", tmp_path / "prior.json"
    args = ["--annotations", str(csv), "--split", str(split), "--out", str(out), "--prior", str(prior)]
    assert load_script().main([*args, "--images", str(tmp_path / "images")]) == 0
    for name in ("summary.json", "aspect_ratios.csv", "centre_heatmap.csv", "centre_heatmap.png"):
        assert (out / name).exists(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rows"] == 2 and summary["images_read_for_pixel_sizes"] == 2
    assert box_stats.load_prior(prior) == box_stats.prior_box(
        table([["a", "call", "u1", 0.1, 0.2, 0.2, 0.4], ["b", "call", "u2", 0.4, 0.4, 0.2, 0.2]])
    )
    assert '"box_height_px"' in capsys.readouterr().out


def test_script_without_photos_skips_pixel_stats(tmp_path, capsys):
    pytest.importorskip("cv2")
    csv, split = write_course_data(tmp_path)
    out, prior = tmp_path / "out", tmp_path / "prior.json"
    args = ["--annotations", str(csv), "--split", str(split), "--out", str(out), "--prior", str(prior)]
    assert load_script().main(args) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["box_height_px"] is None and summary["images_read_for_pixel_sizes"] == 0
    assert not (out / "aspect_ratios.csv").exists()
    assert prior.exists()
    assert "pixel heights and pixel aspect ratios skipped" in capsys.readouterr().out
