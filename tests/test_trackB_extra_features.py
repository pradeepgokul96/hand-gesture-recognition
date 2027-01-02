"""Story B-4: LBP, edge and colour-histogram blocks, and the lighting check."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")

from trackB import check_lighting, features  # noqa: E402
from trackB.extra_features import EXTRA_BLOCKS, LBP_CODES, colour, edges, lbp, photo_mask  # noqa: E402

SIZES = {"lbp": 944, "edges": 256, "colour": 48}


def noise(low=40, high=200):
    return np.random.default_rng(42).integers(low, high, (64, 64, 3), dtype=np.uint8)


def with_bars():
    crop = noise()
    crop[:, :16] = crop[:, 48:] = 0
    return crop


@pytest.mark.parametrize("name", SIZES)
def test_blocks_are_registered_finite_and_cope_with_a_black_crop(name):
    assert features.BLOCKS[name] is EXTRA_BLOCKS[name]
    f = features.BLOCKS[name](noise())
    assert f.shape == (SIZES[name],) and f.dtype == np.float32 and np.isfinite(f).all() and f.any()
    assert not features.BLOCKS[name](np.zeros((64, 64, 3), np.uint8)).any()
    with pytest.raises(ValueError, match="64x64"):
        features.BLOCKS[name](np.zeros((32, 32, 3), np.uint8))


def test_mask_drops_bars_but_keeps_dark_pixels_inside_the_photo():
    crop = with_bars()
    crop[30:34, 30:34] = 0
    mask = photo_mask(crop)
    assert mask[:, 16:48].all() and not mask[:, :16].any() and not mask[:, 48:].any()


def test_bars_add_nothing_to_any_block():
    crop = with_bars()
    cells = lbp(crop).reshape(4, 4, LBP_CODES)
    assert not cells[:, [0, 3]].any() and np.allclose(cells[:, 1:3].sum(axis=2), 1)
    assert np.allclose(colour(crop).reshape(3, 16).sum(axis=1), 1)
    plain = np.full((64, 64, 3), 150, np.uint8)
    plain[:, :16] = plain[:, 48:] = 0
    assert not edges(plain).any()  # the bar's own border is not an edge of the photo


def test_edges_are_found_where_they_are():
    crop = np.full((64, 64, 3), 60, np.uint8)
    crop[:, 34:] = 200
    density = edges(crop).reshape(16, 16)
    assert density[:, 8].all() and not density[:, :7].any() and not density[:, 10:].any()


def test_lbp_ignores_brightness_and_colour_does_not():
    crop = np.repeat(noise()[..., :1], 3, axis=2)  # grey, so the shift is exact
    assert np.array_equal(lbp(crop), lbp(crop + 20))
    assert not np.allclose(colour(crop), colour(crop + 20))


def test_relight_changes_the_photo_but_not_the_bars():
    crop = with_bars()
    bright, dark = (check_lighting.relight(crop, *c) for c in check_lighting.CHANGES.values())
    assert not bright[:, :16].any() and not bright[:, 48:].any()
    assert dark.mean() < crop.mean() < bright.mean() and bright.dtype == np.uint8


def test_lighting_check_prints_three_scores_per_set(tmp_path, capsys):
    crops = np.stack(
        [np.full((64, 64, 3), (60, 60, 200) if i % 2 else (200, 60, 60), np.uint8) for i in range(40)]
    )
    np.save(tmp_path / "crops.npy", crops)
    ids, people = [f"img{i}" for i in range(40)], [f"user{i}" for i in range(40)]
    rows = {"image_id": ids, "user_id": people, "label": ["fist", "palm"] * 20}
    pd.DataFrame(rows).to_csv(tmp_path / "rows.csv", index=False)
    split = {"image_id": ids, "user_id": people, "fold": [(i // 2) % 5 for i in range(40)]}
    pd.DataFrame(split).to_csv(tmp_path / "split.csv", index=False)
    args = ["--cache", tmp_path, "--split", tmp_path / "split.csv", "--workers", 1, "--features", "colour"]
    assert check_lighting.main([str(a) for a in args]) == 0
    out = capsys.readouterr().out
    assert all(word in out for word in ("colour", "unchanged", "brighter", "darker"))
