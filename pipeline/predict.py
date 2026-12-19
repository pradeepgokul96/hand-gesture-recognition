"""Optional end-to-end entry point (stories P-1 to P-3): full image -> box -> crop -> gesture.

    python pipeline/predict.py --input <folder of full images> --output submission.csv

Build this only if the P-1 go/no-go decision says go.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full image to gesture label (extra credit).")
    parser.add_argument("--input", required=True, type=Path, help="folder of full RGB images")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parse_args(argv)
    print("integrated pipeline not built yet (stories P-2, P-3)", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
