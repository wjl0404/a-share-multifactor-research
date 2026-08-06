from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.audit import audit_factor_coverage
from cn_multifactor.config import load_config
from cn_multifactor.data import load_fundamental_factor_frames, load_market_data
from cn_multifactor.factors import build_eligibility_mask, compute_price_factor_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit configured factor coverage before portfolio construction.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic market data for a smoke test.")
    parser.add_argument("--out-dir", default="outputs/factor_coverage_audit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    market_data = load_market_data(config, synthetic=args.synthetic)
    price_factors = compute_price_factor_frames(market_data)
    fundamental_factors = load_fundamental_factor_frames(config, market_data.close.index, market_data.tickers)
    factor_frames = {**price_factors, **fundamental_factors}
    eligible = build_eligibility_mask(market_data, config)
    summary, factor_detail, daily = audit_factor_coverage(
        factor_frames=factor_frames,
        factor_weights=config.get("factor_weights", {}),
        eligible=eligible,
    )

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.csv"
    factors_path = out_dir / "factors.csv"
    daily_path = out_dir / "daily.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    factor_detail.to_csv(factors_path, index=False)
    daily.to_csv(daily_path, index=False)

    print(f"Summary: {summary_path}")
    print(f"Factors: {factors_path}")
    print(f"Daily: {daily_path}")
    print(pd.DataFrame([summary]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
