from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config
from cn_multifactor.data import load_fundamental_factor_frames, load_market_data
from cn_multifactor.diagnostics import (
    build_factor_diagnostic_tables,
    compute_factor_diagnostics,
    save_factor_diagnostics,
    summarize_factor_observations_by_period,
)
from cn_multifactor.factors import build_eligibility_mask, compute_price_factor_frames
from cn_multifactor.strategy import get_rebalance_dates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share factor diagnostics.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", default="outputs/factor_diagnostics")
    parser.add_argument("--horizon-days", type=int, default=21)
    parser.add_argument("--quantile", type=float, default=0.20)
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--top-k", type=int, default=12, help="Rows to keep in each top period table.")
    parser.add_argument("--min-ic-drop", type=float, default=0.05, help="Validation IC drop threshold for unstable_factors.")
    parser.add_argument("--min-hit-rate-drop", type=float, default=0.10, help="Validation hit-rate drop threshold for unstable_factors.")
    parser.add_argument("--min-validation-observations", type=int, default=12, help="Flag factors with fewer validation observations.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    market_data = load_market_data(config, synthetic=args.synthetic)
    price_factors = compute_price_factor_frames(market_data)
    fundamental_factors = load_fundamental_factor_frames(config, market_data.close.index, market_data.tickers)
    factor_frames = {**price_factors, **fundamental_factors}
    eligible = build_eligibility_mask(market_data, config)
    rebalance_dates = get_rebalance_dates(market_data.close.index, config["strategy"].get("rebalance", "monthly"))
    observations, summary = compute_factor_diagnostics(
        factor_frames=factor_frames,
        close=market_data.close,
        eligible=eligible,
        rebalance_dates=rebalance_dates,
        horizon_days=args.horizon_days,
        quantile=args.quantile,
    )
    period_summary = summarize_factor_observations_by_period(
        observations,
        periods=[
            ("train", args.train_start, args.train_end),
            ("validation", args.test_start, args.test_end),
            ("full", args.train_start, args.test_end),
        ],
    )
    diagnostic_tables = build_factor_diagnostic_tables(
        period_summary,
        top_k=args.top_k,
        min_ic_drop=args.min_ic_drop,
        min_hit_rate_drop=args.min_hit_rate_drop,
        min_validation_observations=args.min_validation_observations,
    )
    paths = save_factor_diagnostics(
        observations,
        summary,
        PROJECT_ROOT / args.out_dir,
        period_summary=period_summary,
        diagnostic_tables=diagnostic_tables,
    )
    print("Factor diagnostics complete.")
    for name, path in paths.items():
        print(f"{name}: {path}")
    if not summary.empty:
        print("\nSummary:")
        print(summary.to_string(index=False))
    if not period_summary.empty:
        print("\nPeriod summary:")
        print(period_summary.to_string(index=False))
    unstable = diagnostic_tables.get("unstable_factors")
    if unstable is not None and not unstable.empty:
        print("\nUnstable factors:")
        print(unstable.head(args.top_k).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
