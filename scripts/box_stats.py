"""Bounding-box statistics for Track A (story F-6).

    python scripts/box_stats.py --annotations data/train.csv --images data/photos/train --sample 3000

Prints the numbers for experiments/log.csv, writes tables and the centre heatmap to
--out (default outputs/box_stats, git-ignored), and saves the fallback box for A-4 to
trackA/models/box_prior.json (commit that file). Everything is computed on the
training people of the saved split (splits/person_split.csv), so validation people
never shape the fallback box. Pixel heights and pixel aspect ratios need the photos,
so they come from --sample photos (seed 42) and are skipped when --images is left out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common import box_stats  # noqa: E402
from common.data import load_course_csv, load_hagrid_json  # noqa: E402
from common.split import SEED, SPLIT_PATH, train_val  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--annotations", nargs="+", type=Path, required=True)
    parser.add_argument("--images", type=Path, help="photos folder; without it, pixel statistics are skipped")
    parser.add_argument(
        "--split", type=Path, default=SPLIT_PATH, help="saved person split; training people only"
    )
    parser.add_argument("--sample", type=int, default=3000, help="images to read for pixel sizes (0 = all)")
    parser.add_argument("--out", type=Path, default=Path("outputs/box_stats"))
    parser.add_argument("--prior", type=Path, default=box_stats.PRIOR_PATH)
    args = parser.parse_args(argv)

    frames = [
        load_course_csv(p) if p.suffix.lower() == ".csv" else load_hagrid_json([p]) for p in args.annotations
    ]
    df, _ = train_val(pd.concat(frames, ignore_index=True), args.split)

    heights, ratios, n_sizes = None, None, 0
    if args.images is not None:
        ids = df["image_id"].drop_duplicates()
        if args.sample and args.sample < len(ids):
            ids = ids.sample(args.sample, random_state=SEED)
        sizes = box_stats.image_sizes(ids, args.images)
        sampled = df[df["image_id"].isin(set(ids))]
        heights = box_stats.height_percentiles(box_stats.with_pixels(sampled, sizes))
        ratios = box_stats.aspect_ratios(sampled, sizes)
        n_sizes = len(sizes)
    hands = box_stats.hands_per_image(df)
    heat = box_stats.centre_heatmap(df)
    prior = box_stats.prior_box(df)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(heat).to_csv(args.out / "centre_heatmap.csv", index=False)
    import cv2

    cv2.imwrite(str(args.out / "centre_heatmap.png"), box_stats.heatmap_image(heat))
    if ratios is not None:
        ratios.to_csv(args.out / "aspect_ratios.csv")
    summary = {
        "rows": len(df),
        "images": int(df["image_id"].nunique()),
        "people": int(df["user_id"].nunique()),
        "images_read_for_pixel_sizes": n_sizes,
        "box_height_px": heights,
        "hands_per_image": {int(k): int(v) for k, v in hands.items()},
        "prior_box_xywh": prior,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    box_stats.save_prior(prior, args.prior, n_boxes=len(df))

    print(json.dumps(summary, indent=2))
    if ratios is not None:
        print("\nwidth / height per gesture (pixels):")
        print(ratios.to_string())
    else:
        print("\nno --images: pixel heights and pixel aspect ratios skipped")
    print(f"\nwrote {args.out}/ and {args.prior}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
