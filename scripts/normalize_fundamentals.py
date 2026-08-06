from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.data import normalize_fundamentals_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize vendor fundamentals CSV into the project factor format.")
    parser.add_argument("--input", required=True, help="Input fundamentals CSV in long format.")
    parser.add_argument("--out", required=True, help="Output CSV path, e.g. data/fundamentals/fundamentals.csv.")
    parser.add_argument("--date-column", default=None, help="Report date column. Auto-detected by default.")
    parser.add_argument("--ticker-column", default=None, help="Ticker/code column. Auto-detected by default.")
    parser.add_argument("--announce-date-column", default=None, help="Announcement/disclosure date column. Auto-detected by default.")
    parser.add_argument(
        "--factor-columns",
        default=None,
        help="Comma-separated factor columns to keep. Defaults to every numeric non-id column.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = PROJECT_ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    output_path = PROJECT_ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    factor_columns = None
    if args.factor_columns:
        factor_columns = [part.strip() for part in args.factor_columns.split(",") if part.strip()]

    normalized = normalize_fundamentals_csv(
        input_path=input_path,
        output_path=output_path,
        date_column=args.date_column,
        ticker_column=args.ticker_column,
        announce_date_column=args.announce_date_column,
        factor_columns=factor_columns,
    )
    print(f"Rows: {len(normalized)}")
    if not normalized.empty:
        print(f"Report dates: {normalized['Date'].min()} to {normalized['Date'].max()}")
        announce_dates = normalized["AnnounceDate"].dropna()
        if not announce_dates.empty:
            print(f"Announce dates: {announce_dates.min()} to {announce_dates.max()}")
        print(f"Symbols: {normalized['Ticker'].nunique()}")
        print(f"Factors: {', '.join(normalized.columns[3:])}")
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
