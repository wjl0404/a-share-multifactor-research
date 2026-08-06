from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config, resolve_path
from cn_multifactor.downloaders import download_daily_status_to_csv
from cn_multifactor.universe import load_universe_symbols, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the standard daily_status_file from price CSVs and optional AkShare status snapshots."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config universe.")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--price-dir", default=None, help="Price CSV directory used to derive Paused from missing/zero-volume days.")
    parser.add_argument("--out", default="data/status/daily_status.csv")
    parser.add_argument("--no-price-derived", action="store_true", help="Do not derive Paused from local price CSVs.")
    parser.add_argument("--limit-pools", action="store_true", help="Query AkShare daily limit-up/down pools for LimitUp/LimitDown rows.")
    parser.add_argument("--current-st", action="store_true", help="Query AkShare's current ST list and mark IsST on the end date.")
    parser.add_argument("--spot", action="store_true", help="Query AkShare's current spot table and derive current IsST/Paused hints.")
    parser.add_argument("--include-normal-days", action="store_true", help="Keep explicit Paused=False rows instead of writing only abnormal days.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between AkShare daily limit-pool calls.")
    parser.add_argument("--fail-fast", action="store_true", help="Raise immediately when an AkShare status endpoint fails.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    start = args.start or data_cfg.get("start") or "2016-01-01"
    end = args.end or data_cfg.get("end") or pd.Timestamp.today().normalize().date().isoformat()
    price_dir = Path(args.price_dir) if args.price_dir else resolve_path(config, data_cfg.get("csv_dir"))
    out_path = PROJECT_ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)

    if args.symbols:
        symbols = unique_symbols([part.strip() for part in args.symbols.split(",") if part.strip()])
    else:
        symbols = load_universe_symbols(config)
    if not symbols:
        raise ValueError("No symbols were provided. Use --symbols or configure a universe.")

    include_price_derived = not args.no_price_derived
    if include_price_derived and price_dir is None:
        raise ValueError("Missing price directory. Use --price-dir or --no-price-derived.")

    frame, errors = download_daily_status_to_csv(
        symbols=symbols,
        out_path=out_path,
        start=start,
        end=end,
        price_dir=price_dir,
        include_price_derived=include_price_derived,
        include_limit_pools=args.limit_pools,
        include_current_st=args.current_st,
        include_spot=args.spot,
        include_normal_days=args.include_normal_days,
        sleep_seconds=args.sleep,
        fail_fast=args.fail_fast,
    )

    print(f"Rows: {len(frame)}")
    if not frame.empty:
        print(f"Dates: {frame['Date'].min()} to {frame['Date'].max()}")
        print(f"Symbols: {frame['code'].nunique()}")
    if errors:
        print(f"Warnings: {len(errors)} AkShare status calls failed or were unavailable.")
        for message in errors[:10]:
            print(f"- {message}")
        if len(errors) > 10:
            print(f"- ... {len(errors) - 10} more")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
