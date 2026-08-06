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

from cn_multifactor.config import load_config
from cn_multifactor.backtest import performance_metrics, relative_performance_metrics
from cn_multifactor.pipeline import execute_backtest


PRICE_WEIGHTS = {
    "mom_12_1": 0.20,
    "mom_3_1": 0.18,
    "trend_120": 0.15,
    "trend_250": 0.10,
    "low_vol_60": 0.14,
    "short_reversal_20": 0.10,
    "liquidity_amount": 0.08,
    "turnover_cooldown": 0.05,
}

FUNDAMENTAL_WEIGHTS = {
    "roe_ttm": 0.22,
    "gross_margin_ttm": 0.16,
    "earnings_yield": 0.22,
    "bp": 0.16,
    "asset_growth": -0.12,
    "accruals": -0.12,
}


def blend_weights(
    price_weights: dict[str, float],
    fundamental_weights: dict[str, float],
    price_scale: float,
    fundamental_scale: float,
) -> dict[str, float]:
    out = {name: float(weight) * float(price_scale) for name, weight in price_weights.items()}
    for name, weight in fundamental_weights.items():
        out[name] = float(weight) * float(fundamental_scale)
    return out


FACTOR_SET_ALIASES = {
    "price": PRICE_WEIGHTS,
    "quality": {"roe_ttm": 0.45, "gross_margin_ttm": 0.35, "accruals": -0.20},
    "value": {"earnings_yield": 0.55, "bp": 0.45},
    "growth": {"asset_growth": -0.50, "accruals": -0.25, "roe_ttm": 0.25},
    "fundamental": FUNDAMENTAL_WEIGHTS,
    "all": blend_weights(PRICE_WEIGHTS, FUNDAMENTAL_WEIGHTS, price_scale=0.70, fundamental_scale=0.30),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare price and fundamental factor-set backtests.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.fundamental.yml"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic prices and indicators.")
    parser.add_argument("--out-dir", default="outputs/factor_set_comparison")
    parser.add_argument(
        "--sets",
        default="price,quality,value,growth,fundamental,all",
        help="Comma-separated set names. Built-ins: price, quality, value, growth, fundamental, all.",
    )
    parser.add_argument("--overlay-disabled", action="store_true", help="Disable market overlay for every variant.")
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config = load_config(args.config)
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    set_names = parse_set_names(args.sets)
    print(f"Running {len(set_names)} factor-set variants ...")
    for set_name in set_names:
        config = make_set_config(base_config, set_name, out_dir)
        run = execute_backtest(
            config,
            synthetic=args.synthetic,
            output_dir=out_dir / set_name,
            overlay_enabled=False if args.overlay_disabled else None,
        )
        variant_rows = summarize_run(set_name, config, run, args)
        rows.extend(variant_rows)
        validation_row = next(row for row in variant_rows if row["period"] == "validation")
        print(
            f"{set_name}: "
            f"validation CAGR={validation_row.get('strategy_cagr'):.4f}, "
            f"Sharpe={validation_row.get('strategy_sharpe'):.4f}, "
            f"IR={validation_row.get('relative_information_ratio'):.4f}"
        )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    validation = sort_period(summary, "validation")
    full = sort_period(summary, "full")
    train = sort_period(summary, "train")
    paths = {
        "top_validation": out_dir / "top_validation.csv",
        "top_full": out_dir / "top_full.csv",
        "top_train": out_dir / "top_train.csv",
    }
    validation.head(args.top_k).to_csv(paths["top_validation"], index=False)
    full.head(args.top_k).to_csv(paths["top_full"], index=False)
    train.head(args.top_k).to_csv(paths["top_train"], index=False)

    print(f"\nSummary: {summary_path}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    print("\nTop validation factor sets:")
    print(validation.head(args.top_k)[display_columns()].to_string(index=False))
    return 0


def parse_set_names(raw: str) -> list[str]:
    names = [part.strip().lower() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("Expected at least one factor set.")
    unknown = [name for name in names if name not in FACTOR_SET_ALIASES]
    if unknown:
        raise ValueError(f"Unknown factor sets: {unknown}. Available: {sorted(FACTOR_SET_ALIASES)}")
    return names


def make_set_config(base_config: dict[str, Any], set_name: str, out_dir: Path) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["factor_weights"] = dict(FACTOR_SET_ALIASES[set_name])
    config.setdefault("output", {})["dir"] = str(out_dir / set_name)
    return config


def summarize_run(set_name: str, config: dict[str, Any], run: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    periods = [
        ("train", args.train_start, args.train_end),
        ("validation", args.test_start, args.test_end),
        ("full", args.train_start, args.test_end),
    ]
    rows = []
    for period, start, end in periods:
        row: dict[str, Any] = {
            "factor_set": set_name,
            "period": period,
            "factor_count": len(config.get("factor_weights", {})),
            "factors": ",".join(config.get("factor_weights", {}).keys()),
            "weighting": str(config.get("strategy", {}).get("weighting", "equal")),
            "top_n": int(config.get("strategy", {}).get("top_n", 0)),
            "max_weight": float(config.get("strategy", {}).get("max_weight", 0.0)),
        }
        row.update(period_metrics(run["result"], start, end))
        rows.append(row)
    return rows


def period_metrics(result: dict[str, Any], start: str | None, end: str | None) -> dict[str, Any]:
    strategy_returns = slice_series(result["returns"], start, end)
    benchmark_returns = slice_series(result["benchmark_returns"], start, end)
    weights = slice_frame(result["weights"], start, end)
    buy_turnover = slice_series(result["buy_turnover"], start, end)
    sell_turnover = slice_series(result["sell_turnover"], start, end)
    blocked_buy_turnover = slice_series(result["blocked_buy_turnover"], start, end)
    blocked_sell_turnover = slice_series(result["blocked_sell_turnover"], start, end)
    strategy_equity = (1.0 + strategy_returns.fillna(0.0)).cumprod()
    benchmark_equity = (1.0 + benchmark_returns.fillna(0.0)).cumprod()

    out: dict[str, Any] = {
        "start": strategy_returns.index.min().date().isoformat() if not strategy_returns.empty else start,
        "end": strategy_returns.index.max().date().isoformat() if not strategy_returns.empty else end,
        "strategy_avg_daily_buy_turnover": float(buy_turnover.mean()) if not buy_turnover.empty else np.nan,
        "strategy_avg_daily_sell_turnover": float(sell_turnover.mean()) if not sell_turnover.empty else np.nan,
        "strategy_avg_blocked_buy_turnover": float(blocked_buy_turnover.mean()) if not blocked_buy_turnover.empty else np.nan,
        "strategy_avg_blocked_sell_turnover": float(blocked_sell_turnover.mean()) if not blocked_sell_turnover.empty else np.nan,
        "strategy_avg_gross_exposure": float(weights.sum(axis=1).mean()) if not weights.empty else np.nan,
    }
    out.update(prefix_dict("strategy", performance_metrics(strategy_returns, strategy_equity)))
    out.update(prefix_dict("benchmark", performance_metrics(benchmark_returns, benchmark_equity)))
    out.update(prefix_dict("relative", relative_performance_metrics(strategy_returns, benchmark_returns)))
    return out


def sort_period(summary: pd.DataFrame, period: str) -> pd.DataFrame:
    frame = summary.loc[summary["period"] == period].copy()
    return frame.sort_values(
        ["relative_information_ratio", "strategy_sharpe", "relative_excess_cagr", "strategy_max_drawdown"],
        ascending=[False, False, False, False],
    )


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


def display_columns() -> list[str]:
    return [
        "factor_set",
        "period",
        "factor_count",
        "start",
        "end",
        "strategy_cagr",
        "strategy_sharpe",
        "strategy_max_drawdown",
        "relative_excess_cagr",
        "relative_information_ratio",
        "relative_beta_to_benchmark",
        "strategy_avg_daily_buy_turnover",
        "strategy_avg_daily_sell_turnover",
        "strategy_avg_blocked_buy_turnover",
        "strategy_avg_blocked_sell_turnover",
    ]


if __name__ == "__main__":
    raise SystemExit(main())
