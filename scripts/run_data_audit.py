from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.audit import audit_daily_status_coverage, audit_price_coverage
from cn_multifactor.config import load_config, resolve_path
from cn_multifactor.universe import load_universe_symbols, normalize_symbol, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit A-share market data coverage.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.csi300.yml"))
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols. Defaults to config universe.")
    parser.add_argument("--price-dir", default=None, help="Price CSV directory. Defaults to data.csv_dir.")
    parser.add_argument("--daily-status-file", default=None, help="Optional daily_status_file to audit.")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--reference-symbol", default=None, help="Reference symbol used for date coverage. Defaults to benchmark.")
    parser.add_argument("--out-dir", default="outputs/data_audit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    strategy_cfg = config.get("strategy", {})

    start = args.start or data_cfg.get("start")
    end = args.end or data_cfg.get("end")
    price_dir = Path(args.price_dir) if args.price_dir else resolve_path(config, data_cfg.get("csv_dir"))
    if price_dir is None:
        raise ValueError("Missing price directory. Use --price-dir or configure data.csv_dir.")

    if args.symbols:
        symbols = unique_symbols([part.strip() for part in args.symbols.split(",") if part.strip()])
    else:
        symbols = load_universe_symbols(config)

    reference_symbol = normalize_symbol(args.reference_symbol or strategy_cfg.get("benchmark", "000300.SH"))
    symbols = unique_symbols([*symbols, reference_symbol])
    summary, detail, reference_dates = audit_price_coverage(
        price_dir=price_dir,
        symbols=symbols,
        start=start,
        end=end,
        reference_symbol=reference_symbol,
    )
    summary["price_dir"] = str(price_dir)
    summary["reference_symbol"] = reference_symbol
    summary["start"] = start
    summary["end"] = end

    status_path = args.daily_status_file or data_cfg.get("daily_status_file")
    if status_path:
        resolved_status = resolve_path(config, status_path)
        if resolved_status is None or not resolved_status.exists():
            raise FileNotFoundError(f"Daily status file does not exist: {resolved_status}")
        status_summary = audit_daily_status_coverage(
            resolved_status,
            expected_symbols=symbols,
            reference_dates=reference_dates,
        )
        summary.update(status_summary)
        summary["daily_status_file"] = str(resolved_status)
    else:
        summary.update(
            {
                "status_rows": 0,
                "status_unique_dates": 0,
                "status_unique_symbols": 0,
                "status_symbol_overlap_ratio": pd.NA,
                "status_date_overlap_ratio": pd.NA,
            }
        )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    detail_path = out_dir / "symbols.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    detail.to_csv(detail_path, index=False)

    print(f"Summary: {summary_path}")
    print(f"Symbols: {detail_path}")
    print(pd.DataFrame([summary]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
