from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.backtest import performance_metrics, relative_performance_metrics
from cn_multifactor.config import load_config
from cn_multifactor.pipeline import execute_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share train/validation split.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--out-dir", default="outputs/walk_forward")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    run = execute_backtest(config, synthetic=args.synthetic, output_dir=PROJECT_ROOT / args.out_dir / "full")
    result = run["result"]
    periods = [
        ("train", args.train_start, args.train_end),
        ("validation", args.test_start, args.test_end),
        ("full", args.train_start, args.test_end),
    ]
    rows = []
    for name, start, end in periods:
        strategy_returns = slice_series(result["returns"], start, end)
        benchmark_returns = slice_series(result["benchmark_returns"], start, end)
        strategy_equity = (1.0 + strategy_returns.fillna(0.0)).cumprod()
        benchmark_equity = (1.0 + benchmark_returns.fillna(0.0)).cumprod()
        row = {
            "period": name,
            "start": strategy_returns.index.min().date().isoformat() if not strategy_returns.empty else start,
            "end": strategy_returns.index.max().date().isoformat() if not strategy_returns.empty else end,
        }
        row.update(prefix_dict("strategy", performance_metrics(strategy_returns, strategy_equity)))
        row.update(prefix_dict("benchmark", performance_metrics(benchmark_returns, benchmark_equity)))
        row.update(prefix_dict("relative", relative_performance_metrics(strategy_returns, benchmark_returns)))
        rows.append(row)

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Summary: {summary_path}")
    print(summary.to_string(index=False))
    return 0


def slice_series(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series.copy()
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out.dropna()


def prefix_dict(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


if __name__ == "__main__":
    raise SystemExit(main())
