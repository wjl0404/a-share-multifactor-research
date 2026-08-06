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
from cn_multifactor.downloaders import download_prices_to_csv
from cn_multifactor.universe import load_universe_symbols, normalize_symbol, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download A-share daily prices via AkShare.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config universe plus benchmark.")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--adjust", default="qfq", choices=["", "qfq", "hfq"], help="AkShare adjustment mode for stocks.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    strategy_cfg = config["strategy"]
    start = args.start or data_cfg.get("start") or "2016-01-01"
    end = args.end or data_cfg.get("end") or pd.Timestamp.today().normalize().date().isoformat()
    out_dir = Path(args.out_dir) if args.out_dir else resolve_path(config, data_cfg.get("csv_dir"))
    if out_dir is None:
        raise ValueError("Missing output directory.")

    if args.symbols:
        symbols = unique_symbols([part.strip() for part in args.symbols.split(",") if part.strip()])
    else:
        symbols = unique_symbols([*load_universe_symbols(config), normalize_symbol(strategy_cfg.get("benchmark", "000300.SH"))])

    saved = download_prices_to_csv(
        symbols=symbols,
        out_dir=out_dir,
        start=start,
        end=end,
        adjust=args.adjust,
        sleep_seconds=args.sleep,
    )
    print(f"Downloaded files: {len(saved)}")
    for symbol, path in saved.items():
        print(f"{symbol}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
