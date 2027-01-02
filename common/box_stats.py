"""Bounding-box statistics for choosing search scales, aspect ratios and a fallback box (story F-6).

Works on the table from common.data (boxes normalised, top-left x, y). Pixel statistics
need each image's own size, so pass a table with `width` and `height` columns
(see image_sizes()).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

PERCENTILES = (5, 50, 95)
HEATMAP_BINS = 20
PRIOR_PATH = Path(__file__).resolve().parent.parent / "trackA" / "models" / "box_prior.json"


def image_sizes(image_ids: Iterable[str], image_root: str | Path) -> pd.DataFrame:
    """image_id, width, height read from the images under image_root (any sub-folder)."""
    import cv2

    root = Path(image_root)
    wanted = set(image_ids)
    rows = []
    for path in root.rglob("*"):
        if path.stem in wanted and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"could not read image {path}")
            height, width = image.shape[:2]
            rows.append((path.stem, width, height))
            wanted.discard(path.stem)
    if wanted:
        raise FileNotFoundError(f"{len(wanted)} image(s) not found under {root}, e.g. {sorted(wanted)[0]}")
    return pd.DataFrame(rows, columns=["image_id", "width", "height"])


def with_pixels(df: pd.DataFrame, sizes: pd.DataFrame) -> pd.DataFrame:
    """Annotations joined to image sizes, with box width and height in pixels added."""
    out = df.merge(sizes, on="image_id", how="left", validate="many_to_one")
    missing = int(out["width"].isna().sum())
    if missing:
        raise ValueError(f"{missing} row(s) have no image size")
    return out.assign(w_px=out["w"] * out["width"], h_px=out["h"] * out["height"])


def height_percentiles(df_px: pd.DataFrame, percentiles: Iterable[int] = PERCENTILES) -> dict[str, float]:
    """5th, 50th and 95th percentile box height in pixels."""
    values = np.percentile(df_px["h_px"], list(percentiles))
    return {f"p{p}": round(float(v), 1) for p, v in zip(percentiles, values, strict=True)}


def aspect_ratios(df: pd.DataFrame, sizes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Width-to-height ratio per gesture (in pixels when sizes are given), with spread."""
    if sizes is not None:
        df = with_pixels(df, sizes)
        ratio = df["w_px"] / df["h_px"]
    else:
        ratio = df["w"] / df["h"]
    table = (
        df.assign(ratio=ratio)
        .groupby("label")["ratio"]
        .agg(
            n="count",
            p5=lambda r: r.quantile(0.05),
            median="median",
            p95=lambda r: r.quantile(0.95),
        )
        .round(3)
    )
    return table.sort_index()


def hands_per_image(df: pd.DataFrame) -> pd.Series:
    """How many images have 1, 2, ... annotated hands."""
    counts = df.groupby("image_id").size()
    return counts.value_counts().sort_index().rename_axis("hands").rename("images")


def centre_heatmap(df: pd.DataFrame, bins: int = HEATMAP_BINS) -> np.ndarray:
    """bins x bins counts of normalised box centres; row 0 is the top of the image."""
    cx = (df["x"] + df["w"] / 2).clip(0, 1 - 1e-9)
    cy = (df["y"] + df["h"] / 2).clip(0, 1 - 1e-9)
    heat, _, _ = np.histogram2d(cy, cx, bins=bins, range=[[0, 1], [0, 1]])
    return heat.astype(int)


def heatmap_image(heat: np.ndarray, size: int = 400) -> np.ndarray:
    """A colour picture of the heatmap (BGR, size x size) for the write-up."""
    import cv2

    scaled = (255 * heat / max(heat.max(), 1)).astype(np.uint8)
    big = cv2.resize(scaled, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(big, cv2.COLORMAP_INFERNO)


def prior_box(df: pd.DataFrame) -> list[float]:
    """Fallback box for A-4: median centre and median size, as normalised top-left [x, y, w, h]."""
    w, h = float(df["w"].median()), float(df["h"].median())
    cx, cy = float((df["x"] + df["w"] / 2).median()), float((df["y"] + df["h"] / 2).median())
    x, y = min(max(cx - w / 2, 0.0), 1 - w), min(max(cy - h / 2, 0.0), 1 - h)
    return [round(v, 4) for v in (x, y, w, h)]


def save_prior(box: list[float], path: str | Path = PRIOR_PATH, n_boxes: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"box_xywh_normalised": box, "made_by": "scripts/box_stats.py (story F-6)", "n_boxes": n_boxes}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_prior(path: str | Path = PRIOR_PATH) -> list[float]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["box_xywh_normalised"]
