from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.audit import audit_fundamentals_file
from cn_multifactor.config import load_config, resolve_path
from cn_multifactor.universe import load_universe_symbols, unique_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit A-share fundamentals and valuation factor CSV quality.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.fundamental.yml"))
    parser.add_argument("--fundamentals-file", default=None, help="Override data.fundamentals_file.")
    parser.add_argument("--symbols", default=None, help="Comma-separated expected symbols. Defaults to config universe.")
    parser.add_argument("--out-dir", default="outputs/fundamentals_audit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    path = resolve_path(config, args.fundamentals_file or data_cfg.get("fundamentals_file"))
    if path is None:
        raise ValueError("Missing fundamentals file. Use --fundamentals-file or configure data.fundamentals_file.")

    if args.symbols:
        expected_symbols = unique_symbols([part.strip() for part in args.symbols.split(",") if part.strip()])
    else:
        expected_symbols = load_universe_symbols(config)

    summary, factors, symbols = audit_fundamentals_file(
        path=path,
        data_config=data_cfg,
        expected_symbols=expected_symbols,
        factor_weights=config.get("factor_weights", {}),
    )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    factors_path = out_dir / "factors.csv"
    symbols_path = out_dir / "symbols.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    factors.to_csv(factors_path, index=False)
    symbols.to_csv(symbols_path, index=False)

    print(f"Summary: {summary_path}")
    print(f"Factors: {factors_path}")
    print(f"Symbols: {symbols_path}")
    print(pd.DataFrame([summary]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
