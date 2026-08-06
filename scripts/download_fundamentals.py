from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config
from cn_multifactor.downloaders import DISCLOSURE_DEFAULT_CATEGORIES, download_fundamentals_to_csv
from cn_multifactor.universe import load_universe_symbols, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download A-share financial indicators via AkShare and save the project fundamentals_file format."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.fundamental.yml"))
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config universe.")
    parser.add_argument("--start", default=None, help="Report period start date, e.g. 2016-01-01.")
    parser.add_argument("--end", default=None, help="Report period end date, e.g. 2026-08-05.")
    parser.add_argument("--out", default="data/fundamentals/fundamentals.csv")
    parser.add_argument(
        "--factor-columns",
        default=None,
        help="Comma-separated canonical factors to keep, e.g. roe_ttm,gross_margin_ttm,asset_growth.",
    )
    parser.add_argument(
        "--disclosure-categories",
        default=",".join(DISCLOSURE_DEFAULT_CATEGORIES),
        help="Comma-separated CNInfo disclosure categories used for AnnounceDate matching.",
    )
    parser.add_argument("--no-announcements", action="store_true", help="Skip disclosure downloads and leave AnnounceDate blank.")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    universe_cfg = config.get("universe", {})
    start = args.start or data_cfg.get("start")
    end = args.end or data_cfg.get("end")
    out_path = PROJECT_ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)

    if args.symbols:
        symbols = unique_symbols([part.strip() for part in args.symbols.split(",") if part.strip()])
    else:
        symbols = load_universe_symbols(config)
    if not symbols:
        raise ValueError("No symbols were provided. Use --symbols or configure a universe.")

    factor_columns = [part.strip() for part in args.factor_columns.split(",") if part.strip()] if args.factor_columns else None
    categories = [part.strip() for part in args.disclosure_categories.split(",") if part.strip()]

    frame, errors = download_fundamentals_to_csv(
        symbols=symbols,
        out_path=out_path,
        start=start,
        end=end,
        factor_columns=factor_columns,
        include_announcements=not args.no_announcements,
        disclosure_categories=categories,
        sleep_seconds=args.sleep,
        fail_fast=args.fail_fast,
    )

    print(f"Rows: {len(frame)}")
    if not frame.empty:
        print(f"Report dates: {frame['Date'].min()} to {frame['Date'].max()}")
        announce_dates = frame["AnnounceDate"].dropna()
        if not announce_dates.empty:
            print(f"Announce dates: {announce_dates.min()} to {announce_dates.max()}")
        print(f"Symbols: {frame['Ticker'].nunique()}")
        print(f"Factors: {', '.join(frame.columns[3:])}")
    if errors:
        print(f"Warnings: {len(errors)} downloads failed or announcements were unavailable.")
        for message in errors[:10]:
            print(f"- {message}")
        if len(errors) > 10:
            print(f"- ... {len(errors) - 10} more")
    max_symbols = universe_cfg.get("max_symbols")
    if max_symbols is not None:
        print(f"Universe capped by config max_symbols={max_symbols}.")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
