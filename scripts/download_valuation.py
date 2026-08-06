from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config
from cn_multifactor.downloaders import download_valuation_to_csv
from cn_multifactor.universe import load_universe_symbols, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download A-share historical valuation indicators and save a fundamentals-compatible factor file."
    )
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.csi300.yml"))
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config universe.")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--out", default="data/fundamentals/valuation.csv")
    parser.add_argument(
        "--factor-columns",
        default=None,
        help="Comma-separated valuation factors, e.g. pe_ttm,pb,earnings_yield,bp,total_market_cap.",
    )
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
    frame, errors = download_valuation_to_csv(
        symbols=symbols,
        out_path=out_path,
        start=start,
        end=end,
        factor_columns=factor_columns,
        sleep_seconds=args.sleep,
        fail_fast=args.fail_fast,
    )

    print(f"Rows: {len(frame)}")
    if not frame.empty:
        print(f"Dates: {frame['Date'].min()} to {frame['Date'].max()}")
        print(f"Symbols: {frame['Ticker'].nunique()}")
        print(f"Factors: {', '.join(frame.columns[3:])}")
    if errors:
        print(f"Warnings: {len(errors)} valuation downloads failed.")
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
