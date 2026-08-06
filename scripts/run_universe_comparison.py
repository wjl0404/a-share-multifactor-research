from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.backtest import performance_metrics, relative_performance_metrics
from cn_multifactor.config import load_config
from cn_multifactor.pipeline import execute_backtest
from cn_multifactor.universe import load_universe_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare static and point-in-time universe backtests.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.csi300.yml"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic prices and indicators.")
    parser.add_argument("--pit-file", default=None, help="Override universe.pit_file for the PIT-aware variant.")
    parser.add_argument("--pit-format", default=None, help="Override universe.pit_format, e.g. snapshot or interval.")
    parser.add_argument("--out-dir", default="outputs/universe_comparison")
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--skip-union", action="store_true", help="Do not run the union-without-PIT-filter variant.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config = load_config(args.config)
    if args.pit_file:
        base_config.setdefault("universe", {})["pit_file"] = args.pit_file
    if args.pit_format:
        base_config.setdefault("universe", {})["pit_format"] = args.pit_format

    variants = build_universe_variants(base_config, include_union=not args.skip_union)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    print(f"Running {len(variants)} universe variants ...")
    for variant in variants:
        variant_out_dir = out_dir / variant["name"]
        run = execute_backtest(variant["config"], synthetic=args.synthetic, output_dir=variant_out_dir)
        variant_rows = summarize_run(variant["name"], variant["description"], variant["config"], run, args)
        rows.extend(variant_rows)
        full_row = next(row for row in variant_rows if row["period"] == "full")
        print(
            f"{variant['name']}: "
            f"CAGR={full_row.get('strategy_cagr'):.4f}, "
            f"Sharpe={full_row.get('strategy_sharpe'):.4f}, "
            f"IR={full_row.get('relative_information_ratio'):.4f}, "
            f"avg eligible={full_row.get('avg_eligible_names'):.1f}"
        )

    summary = pd.DataFrame(rows)
    summary = add_deltas(summary, baseline_name="current_static")
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"\nSummary: {summary_path}")
    print(summary.loc[summary["period"] == "full", display_columns()].to_string(index=False))
    return 0


def build_universe_variants(base_config: dict[str, Any], include_union: bool = True) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []

    current_static = deepcopy(base_config)
    current_static.setdefault("universe", {})["pit_file"] = None
    current_static.setdefault("universe", {})["pit_format"] = "auto"
    variants.append(
        {
            "name": "current_static",
            "description": "Static universe.file/tickers only; PIT membership disabled.",
            "config": current_static,
        }
    )

    pit_file = base_config.get("universe", {}).get("pit_file")
    if include_union and pit_file:
        union_symbols = load_universe_symbols(base_config)
        union_static = deepcopy(base_config)
        union_static["universe"] = deepcopy(base_config.get("universe", {}))
        union_static["universe"]["file"] = None
        union_static["universe"]["tickers"] = union_symbols
        union_static["universe"]["pit_file"] = None
        variants.append(
            {
                "name": "union_static",
                "description": "Static union of current and historical PIT members; PIT membership disabled.",
                "config": union_static,
            }
        )

    if pit_file:
        pit_aware = deepcopy(base_config)
        variants.append(
            {
                "name": "pit_aware",
                "description": "Static/PIT symbol union loaded; eligibility is filtered by PIT membership.",
                "config": pit_aware,
            }
        )
    return variants


def summarize_run(
    variant_name: str,
    description: str,
    config: dict[str, Any],
    run: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    periods = [
        ("train", args.train_start, args.train_end),
        ("validation", args.test_start, args.test_end),
        ("full", args.train_start, args.test_end),
    ]
    rows = []
    for period, start, end in periods:
        row: dict[str, Any] = {
            "variant": variant_name,
            "period": period,
            "description": description,
            "pit_file": config.get("universe", {}).get("pit_file"),
            "pit_format": config.get("universe", {}).get("pit_format"),
            "loaded_symbols": len(run["market_data"].tickers),
        }
        row.update(period_metrics(run, start, end))
        rows.append(row)
    return rows


def period_metrics(run: dict[str, Any], start: str | None, end: str | None) -> dict[str, Any]:
    result = run["result"]
    strategy_returns = slice_series(result["returns"], start, end)
    benchmark_returns = slice_series(result["benchmark_returns"], start, end)
    weights = slice_frame(result["weights"], start, end)
    target_weights = slice_frame(run["target_weights"], start, end)
    eligible = slice_frame(run["eligible"], start, end)
    buy_turnover = slice_series(result["buy_turnover"], start, end)
    sell_turnover = slice_series(result["sell_turnover"], start, end)
    blocked_buy_turnover = slice_series(result["blocked_buy_turnover"], start, end)
    blocked_sell_turnover = slice_series(result["blocked_sell_turnover"], start, end)
    strategy_equity = (1.0 + strategy_returns.fillna(0.0)).cumprod()
    benchmark_equity = (1.0 + benchmark_returns.fillna(0.0)).cumprod()

    out: dict[str, Any] = {
        "start": strategy_returns.index.min().date().isoformat() if not strategy_returns.empty else start,
        "end": strategy_returns.index.max().date().isoformat() if not strategy_returns.empty else end,
        "avg_eligible_names": float(eligible.sum(axis=1).mean()) if not eligible.empty else np.nan,
        "min_eligible_names": float(eligible.sum(axis=1).min()) if not eligible.empty else np.nan,
        "latest_eligible_names": float(eligible.sum(axis=1).iloc[-1]) if not eligible.empty else np.nan,
        "avg_target_names": float((target_weights.abs() > 1e-9).sum(axis=1).mean()) if not target_weights.empty else np.nan,
        "avg_actual_names": float((weights.abs() > 1e-9).sum(axis=1).mean()) if not weights.empty else np.nan,
        "avg_gross_exposure": float(weights.sum(axis=1).mean()) if not weights.empty else np.nan,
        "avg_daily_buy_turnover": float(buy_turnover.mean()) if not buy_turnover.empty else np.nan,
        "avg_daily_sell_turnover": float(sell_turnover.mean()) if not sell_turnover.empty else np.nan,
        "avg_blocked_buy_turnover": float(blocked_buy_turnover.mean()) if not blocked_buy_turnover.empty else np.nan,
        "avg_blocked_sell_turnover": float(blocked_sell_turnover.mean()) if not blocked_sell_turnover.empty else np.nan,
    }
    out.update(prefix_dict("strategy", performance_metrics(strategy_returns, strategy_equity)))
    out.update(prefix_dict("benchmark", performance_metrics(benchmark_returns, benchmark_equity)))
    out.update(prefix_dict("relative", relative_performance_metrics(strategy_returns, benchmark_returns)))
    return out


def add_deltas(summary: pd.DataFrame, baseline_name: str) -> pd.DataFrame:
    out = summary.copy()
    delta_columns = [
        "strategy_cagr",
        "strategy_sharpe",
        "strategy_max_drawdown",
        "relative_excess_cagr",
        "relative_information_ratio",
        "avg_eligible_names",
        "avg_target_names",
        "avg_actual_names",
        "avg_daily_buy_turnover",
        "avg_daily_sell_turnover",
    ]
    baseline = out.loc[out["variant"] == baseline_name].set_index("period")
    for column in delta_columns:
        if column not in out.columns or column not in baseline.columns:
            continue
        baseline_values = out["period"].map(baseline[column])
        out[f"{column}_delta_vs_{baseline_name}"] = out[column] - baseline_values
    return out


def display_columns() -> list[str]:
    return [
        "variant",
        "loaded_symbols",
        "avg_eligible_names",
        "avg_eligible_names_delta_vs_current_static",
        "strategy_cagr",
        "strategy_cagr_delta_vs_current_static",
        "strategy_sharpe",
        "strategy_sharpe_delta_vs_current_static",
        "strategy_max_drawdown",
        "relative_excess_cagr",
        "relative_information_ratio",
        "avg_actual_names",
        "avg_daily_buy_turnover",
        "avg_daily_sell_turnover",
    ]


def slice_series(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series.copy()
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out.dropna()


def slice_frame(frame: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    out = frame.copy()
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


def prefix_dict(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


if __name__ == "__main__":
    raise SystemExit(main())
