from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.universe import normalize_universe_pit_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize a point-in-time universe CSV.")
    parser.add_argument("--input", required=True, help="Source PIT CSV path.")
    parser.add_argument("--out", required=True, help="Normalized CSV path.")
    parser.add_argument("--format", default="auto", help="snapshot, interval, or auto.")
    parser.add_argument("--symbol-column", default=None)
    parser.add_argument("--date-column", default=None)
    parser.add_argument("--start-column", default=None)
    parser.add_argument("--end-column", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    normalized = normalize_universe_pit_csv(
        input_path=PROJECT_ROOT / args.input,
        output_path=PROJECT_ROOT / args.out,
        fmt=args.format,
        symbol_column=args.symbol_column,
        date_column=args.date_column,
        start_column=args.start_column,
        end_column=args.end_column,
    )
    print(f"Rows: {len(normalized)}")
    print(f"Saved: {PROJECT_ROOT / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
