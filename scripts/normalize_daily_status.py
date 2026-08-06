from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.data import normalize_daily_status_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize vendor daily status CSV into the project daily_status_file format.")
    parser.add_argument("--input", required=True, help="Input daily status CSV in long or supported wide format.")
    parser.add_argument("--out", required=True, help="Output CSV path, e.g. data/status/daily_status.csv.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = PROJECT_ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    output_path = PROJECT_ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    normalized = normalize_daily_status_csv(input_path, output_path)
    print(f"Rows: {len(normalized)}")
    if not normalized.empty:
        print(f"Dates: {normalized['Date'].min()} to {normalized['Date'].max()}")
        print(f"Symbols: {normalized['code'].nunique()}")
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
