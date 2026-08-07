from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.attribution import load_configured_benchmark_weights
from cn_multifactor.backtest import performance_metrics, relative_performance_metrics, run_backtest
from cn_multifactor.config import load_config
from cn_multifactor.data import load_fundamental_factor_frames, load_indicator_series, load_market_data
from cn_multifactor.exposure import compute_group_exposure, load_metadata
from cn_multifactor.factors import build_eligibility_mask, build_factor_score, build_tradeability_masks, compute_price_factor_frames
from cn_multifactor.strategy import build_long_only_weights, build_market_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share portfolio parameter grid.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", default="outputs/parameter_grid")
    parser.add_argument("--top-n", default="10,15,20,30")
    parser.add_argument("--weightings", default=None, help="Comma-separated weightings. Defaults to config strategy.weighting.")
    parser.add_argument("--turnover-buffers", default=None, help="Comma-separated turnover score buffers. Defaults to config strategy.turnover_buffer.")
    parser.add_argument("--max-turnovers", default=None, help="Comma-separated one-way turnover limits, or none. Defaults to config strategy.max_turnover.")
    parser.add_argument("--max-weight", default="0.05,0.08,0.10")
    parser.add_argument("--industry-caps", default="0.20,0.30,0.40")
    parser.add_argument("--board-caps", default="0.50,0.60,0.80")
    parser.add_argument("--industry-active-limits", default=None, help="Comma-separated active industry overweight limits, or none.")
    parser.add_argument("--board-active-limits", default=None, help="Comma-separated active board overweight limits, or none.")
    parser.add_argument(
        "--style-limit-sets",
        default=None,
        help="Semicolon-separated style limit sets, e.g. none;mom_12_1=0.60,low_vol_60=0.60.",
    )
    parser.add_argument("--skip-unconstrained", action="store_true")
    parser.add_argument("--relax-if-short", action="store_true")
    parser.add_argument("--train-start", default="2016-01-01")
    parser.add_argument("--train-end", default="2021-12-31")
    parser.add_argument("--test-start", default="2022-01-01")
    parser.add_argument("--test-end", default=None)
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    prepared = prepare_signals(config, args.synthetic)
    variants = build_variants(
        base_config=config,
        weighting_values=parse_string_list(args.weightings) if args.weightings else [str(config["strategy"].get("weighting", "equal"))],
        turnover_buffer_values=parse_float_list(args.turnover_buffers) if args.turnover_buffers else [float(config["strategy"].get("turnover_buffer", 0.0))],
        max_turnover_values=parse_optional_float_list(args.max_turnovers) if args.max_turnovers else [optional_float(config["strategy"].get("max_turnover"))],
        top_n_values=parse_int_list(args.top_n),
        max_weight_values=parse_float_list(args.max_weight),
        industry_caps=parse_float_list(args.industry_caps),
        board_caps=parse_float_list(args.board_caps),
        industry_active_limits=parse_optional_float_list(args.industry_active_limits)
        if args.industry_active_limits
        else [optional_float(config.get("portfolio_constraints", {}).get("industry_active_weight_limit"))],
        board_active_limits=parse_optional_float_list(args.board_active_limits)
        if args.board_active_limits
        else [optional_float(config.get("portfolio_constraints", {}).get("board_active_weight_limit"))],
        style_limit_sets=parse_style_limit_sets(args.style_limit_sets)
        if args.style_limit_sets
        else [dict(config.get("portfolio_constraints", {}).get("style_exposure_limits", {}) or {})],
        include_unconstrained=not args.skip_unconstrained,
        relax_if_short=args.relax_if_short,
    )

    rows: list[dict[str, Any]] = []
    print(f"Prepared signals once. Running {len(variants)} portfolio variants ...")
    for idx, variant in enumerate(variants, start=1):
        if idx == 1 or idx % 20 == 0 or idx == len(variants):
            print(f"Variant {idx}/{len(variants)}: {variant['name']}")
        rows.extend(run_variant(variant, prepared, args))

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary_path = out_dir / "summary.csv"
    summary.to_csv(summary_path, index=False)

    validation = sort_period(summary, "validation")
    full = sort_period(summary, "full")
    train = sort_period(summary, "train")
    validation_mdd30 = validation.loc[validation["strategy_max_drawdown"] >= -0.30].copy()
    paths = {
        "top_validation": out_dir / "top_validation.csv",
        "top_validation_mdd30": out_dir / "top_validation_mdd30.csv",
        "top_full": out_dir / "top_full.csv",
        "top_train": out_dir / "top_train.csv",
    }
    validation.head(args.top_k).to_csv(paths["top_validation"], index=False)
    validation_mdd30.head(args.top_k).to_csv(paths["top_validation_mdd30"], index=False)
    full.head(args.top_k).to_csv(paths["top_full"], index=False)
    train.head(args.top_k).to_csv(paths["top_train"], index=False)
    manifest = build_parameter_grid_manifest(
        args=args,
        variants=variants,
        summary=summary,
        summary_path=summary_path,
        output_paths=paths,
        benchmark_weights_source=prepared["benchmark_weights_source"],
    )
    manifest_path = save_parameter_grid_manifest(manifest, out_dir)

    print(f"\nSummary: {summary_path}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    print(f"manifest: {manifest_path}")
    print("\nTop validation variants:")
    print(validation.head(args.top_k)[display_columns()].to_string(index=False))
    return 0


def prepare_signals(config: dict, synthetic: bool) -> dict[str, Any]:
    market_data = load_market_data(config, synthetic=synthetic)
    indicators = load_indicator_series(config, market_data.close.index, synthetic=synthetic)
    price_factors = compute_price_factor_frames(market_data)
    fundamental_factors = load_fundamental_factor_frames(config, market_data.close.index, market_data.tickers)
    factor_frames = {**price_factors, **fundamental_factors}
    eligible = build_eligibility_mask(market_data, config)
    tradeability = build_tradeability_masks(market_data, config)
    score, normalized = build_factor_score(factor_frames, config.get("factor_weights", {}), eligible=eligible)
    overlay = build_market_overlay(market_data.close, indicators, config)
    metadata = load_metadata(config)
    benchmark_weights, benchmark_weights_source = load_configured_benchmark_weights(
        config,
        index=market_data.close.index,
        columns=market_data.close.columns,
    )
    return {
        "market_data": market_data,
        "benchmark": str(config["strategy"].get("benchmark", "000300.SH")).upper(),
        "score": score,
        "normalized_factors": normalized,
        "eligible": eligible,
        "tradeability": tradeability,
        "overlay": overlay,
        "metadata": metadata,
        "benchmark_weights": benchmark_weights,
        "benchmark_weights_source": benchmark_weights_source,
    }


def build_variants(
    base_config: dict,
    weighting_values: list[str],
    turnover_buffer_values: list[float],
    max_turnover_values: list[float | None],
    top_n_values: list[int],
    max_weight_values: list[float],
    industry_caps: list[float],
    board_caps: list[float],
    industry_active_limits: list[float | None],
    board_active_limits: list[float | None],
    style_limit_sets: list[dict[str, float]],
    include_unconstrained: bool,
    relax_if_short: bool,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for weighting, turnover_buffer, max_turnover, top_n, max_weight in product(
        weighting_values,
        turnover_buffer_values,
        max_turnover_values,
        top_n_values,
        max_weight_values,
    ):
        if include_unconstrained:
            config = make_variant_config(base_config, weighting, turnover_buffer, max_turnover, top_n, max_weight, None, None, None, None, {}, False, relax_if_short)
            variants.append({"name": variant_name(config), "config": config})
        for industry_cap, board_cap, industry_active_limit, board_active_limit, style_limit_set in product(
            industry_caps,
            board_caps,
            industry_active_limits,
            board_active_limits,
            style_limit_sets,
        ):
            config = make_variant_config(
                base_config,
                weighting,
                turnover_buffer,
                max_turnover,
                top_n,
                max_weight,
                industry_cap,
                board_cap,
                industry_active_limit,
                board_active_limit,
                style_limit_set,
                True,
                relax_if_short,
            )
            variants.append({"name": variant_name(config), "config": config})
    return variants


def make_variant_config(
    base_config: dict,
    weighting: str,
    turnover_buffer: float,
    max_turnover: float | None,
    top_n: int,
    max_weight: float,
    industry_cap: float | None,
    board_cap: float | None,
    industry_active_limit: float | None,
    board_active_limit: float | None,
    style_limits: dict[str, float],
    enabled: bool,
    relax_if_short: bool,
) -> dict:
    config = deepcopy(base_config)
    config.setdefault("strategy", {})["weighting"] = str(weighting).lower()
    config.setdefault("strategy", {})["turnover_buffer"] = float(turnover_buffer)
    config.setdefault("strategy", {})["max_turnover"] = optional_float(max_turnover)
    config.setdefault("strategy", {})["top_n"] = int(top_n)
    config.setdefault("strategy", {})["max_weight"] = float(max_weight)
    config["portfolio_constraints"] = {
        "enabled": bool(enabled),
        "industry_max_weight": industry_cap,
        "board_max_weight": board_cap,
        "industry_active_weight_limit": optional_float(industry_active_limit),
        "board_active_weight_limit": optional_float(board_active_limit),
        "style_exposure_limits": dict(style_limits),
        "relax_if_short": bool(relax_if_short),
    }
    return config


def run_variant(variant: dict[str, Any], prepared: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    config = variant["config"]
    constraints = config.get("portfolio_constraints", {})
    metadata = prepared["metadata"] if constraints.get("enabled", False) else None
    weights = build_long_only_weights(
        prepared["score"],
        prepared["eligible"],
        prepared["overlay"],
        config,
        metadata=metadata,
        style_factors=prepared["normalized_factors"],
        benchmark_weights=prepared["benchmark_weights"],
    )
    result = run_backtest(
        close=prepared["market_data"].close,
        target_weights=weights,
        benchmark=prepared["benchmark"],
        commission_bps=float(config["strategy"].get("commission_bps", 3.0)),
        stamp_duty_bps=float(config["strategy"].get("stamp_duty_bps", 5.0)),
        buyable=prepared["tradeability"]["buyable"],
        sellable=prepared["tradeability"]["sellable"],
    )
    periods = [
        ("train", args.train_start, args.train_end),
        ("validation", args.test_start, args.test_end),
        ("full", args.train_start, args.test_end),
    ]
    rows = []
    for period, start, end in periods:
        row = {
            "name": variant["name"],
            "period": period,
            "weighting": str(config["strategy"].get("weighting", "equal")),
            "turnover_buffer": float(config["strategy"].get("turnover_buffer", 0.0)),
            "max_turnover": optional_float(config["strategy"].get("max_turnover")),
            "top_n": int(config["strategy"]["top_n"]),
            "max_weight": float(config["strategy"]["max_weight"]),
            "constraints_enabled": bool(constraints.get("enabled", False)),
            "industry_max_weight": constraints.get("industry_max_weight"),
            "board_max_weight": constraints.get("board_max_weight"),
            "industry_active_weight_limit": optional_float(constraints.get("industry_active_weight_limit")),
            "board_active_weight_limit": optional_float(constraints.get("board_active_weight_limit")),
            "style_exposure_limits": format_style_limits(constraints.get("style_exposure_limits", {})),
            "relax_if_short": bool(constraints.get("relax_if_short", False)),
        }
        row.update(period_metrics(result, prepared["metadata"], start, end))
        rows.append(row)
    return rows


def period_metrics(result: dict[str, Any], metadata: pd.DataFrame, start: str | None, end: str | None) -> dict[str, Any]:
    strategy_returns = slice_series(result["returns"], start, end)
    benchmark_returns = slice_series(result["benchmark_returns"], start, end)
    weights = slice_frame(result["weights"], start, end)
    buy_turnover = slice_series(result["buy_turnover"], start, end)
    sell_turnover = slice_series(result["sell_turnover"], start, end)
    blocked_buy_turnover = slice_series(result["blocked_buy_turnover"], start, end)
    blocked_sell_turnover = slice_series(result["blocked_sell_turnover"], start, end)
    strategy_equity = (1.0 + strategy_returns.fillna(0.0)).cumprod()
    benchmark_equity = (1.0 + benchmark_returns.fillna(0.0)).cumprod()
    row: dict[str, Any] = {
        "start": strategy_returns.index.min().date().isoformat() if not strategy_returns.empty else start,
        "end": strategy_returns.index.max().date().isoformat() if not strategy_returns.empty else end,
        "avg_gross_exposure": float(weights.sum(axis=1).mean()) if not weights.empty else np.nan,
        "avg_daily_buy_turnover": float(buy_turnover.mean()) if not buy_turnover.empty else np.nan,
        "avg_daily_sell_turnover": float(sell_turnover.mean()) if not sell_turnover.empty else np.nan,
        "avg_blocked_buy_turnover": float(blocked_buy_turnover.mean()) if not blocked_buy_turnover.empty else np.nan,
        "avg_blocked_sell_turnover": float(blocked_sell_turnover.mean()) if not blocked_sell_turnover.empty else np.nan,
    }
    row.update(prefix_dict("strategy", performance_metrics(strategy_returns, strategy_equity)))
    row.update(prefix_dict("benchmark", performance_metrics(benchmark_returns, benchmark_equity)))
    row.update(prefix_dict("relative", relative_performance_metrics(strategy_returns, benchmark_returns)))
    row.update(exposure_metrics(weights, metadata))
    return row


def exposure_metrics(weights: pd.DataFrame, metadata: pd.DataFrame) -> dict[str, float]:
    if weights.empty or metadata.empty:
        return {
            "avg_effective_names": np.nan,
            "latest_effective_names": np.nan,
            "avg_max_industry_weight": np.nan,
            "latest_max_industry_weight": np.nan,
            "avg_max_board_weight": np.nan,
            "latest_max_board_weight": np.nan,
        }
    abs_weights = weights.abs()
    gross = abs_weights.sum(axis=1)
    normalized = abs_weights.div(gross.replace(0, np.nan), axis=0)
    hhi = (normalized**2).sum(axis=1).replace(0, np.nan)
    out = {
        "avg_effective_names": float((1.0 / hhi).mean()),
        "latest_effective_names": float((1.0 / hhi).iloc[-1]),
    }
    for group_col, prefix in [("industry", "industry"), ("board", "board")]:
        exposure = compute_group_exposure(weights, metadata, group_col)
        max_by_date = exposure.max(axis=1)
        out[f"avg_max_{prefix}_weight"] = float(max_by_date.mean()) if not max_by_date.empty else np.nan
        out[f"latest_max_{prefix}_weight"] = float(max_by_date.iloc[-1]) if not max_by_date.empty else np.nan
    return out


def variant_name(config: dict) -> str:
    strategy = config["strategy"]
    constraints = config.get("portfolio_constraints", {})
    prefix = "constrained" if constraints.get("enabled", False) else "unconstrained"
    return (
        f"{prefix}_{strategy.get('weighting', 'equal')}_top{int(strategy['top_n'])}"
        f"_buffer{format_param(strategy.get('turnover_buffer', 0.0))}"
        f"_turnover{format_param(strategy.get('max_turnover'))}"
        f"_max{format_param(strategy['max_weight'])}"
        f"_industry{format_param(constraints.get('industry_max_weight'))}"
        f"_industryActive{format_param(constraints.get('industry_active_weight_limit'))}"
        f"_board{format_param(constraints.get('board_max_weight'))}"
        f"_boardActive{format_param(constraints.get('board_active_weight_limit'))}"
        f"_style{format_style_limits_for_name(constraints.get('style_exposure_limits', {}))}"
    )


def sort_period(summary: pd.DataFrame, period: str) -> pd.DataFrame:
    frame = summary.loc[summary["period"] == period].copy()
    return frame.sort_values(
        ["relative_information_ratio", "strategy_sharpe", "relative_excess_cagr", "strategy_max_drawdown"],
        ascending=[False, False, False, False],
    )


def display_columns() -> list[str]:
    return [
        "name",
        "weighting",
        "turnover_buffer",
        "max_turnover",
        "top_n",
        "max_weight",
        "industry_max_weight",
        "industry_active_weight_limit",
        "board_max_weight",
        "board_active_weight_limit",
        "style_exposure_limits",
        "strategy_cagr",
        "strategy_sharpe",
        "strategy_max_drawdown",
        "relative_excess_cagr",
        "relative_information_ratio",
        "relative_beta_to_benchmark",
        "avg_daily_buy_turnover",
        "avg_daily_sell_turnover",
        "avg_effective_names",
        "avg_max_industry_weight",
        "avg_max_board_weight",
    ]


def build_parameter_grid_manifest(
    args: argparse.Namespace,
    variants: list[dict[str, Any]],
    summary: pd.DataFrame,
    summary_path: Path,
    output_paths: dict[str, Path],
    benchmark_weights_source: str,
) -> dict[str, Any]:
    periods = sorted(summary["period"].dropna().astype(str).unique().tolist()) if "period" in summary else []
    return {
        "config": str(args.config),
        "synthetic": bool(args.synthetic),
        "out_dir": str(args.out_dir),
        "variant_count": int(len(variants)),
        "row_count": int(len(summary)),
        "periods": periods,
        "top_k": int(args.top_k),
        "train_start": args.train_start,
        "train_end": args.train_end,
        "test_start": args.test_start,
        "test_end": args.test_end,
        "benchmark_weights_source": benchmark_weights_source,
        "output_files": {"summary": str(summary_path), **{name: str(path) for name, path in output_paths.items()}},
        "variant_names": [str(variant["name"]) for variant in variants],
    }


def save_parameter_grid_manifest(manifest: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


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


def parse_int_list(raw: str) -> list[int]:
    values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("Expected at least one integer.")
    return values


def parse_float_list(raw: str) -> list[float]:
    values = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("Expected at least one float.")
    return values


def parse_optional_float_list(raw: str) -> list[float | None]:
    values = [optional_float(value.strip()) for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("Expected at least one float or none.")
    return values


def parse_style_limit_sets(raw: str) -> list[dict[str, float]]:
    sets: list[dict[str, float]] = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        if part.lower() in {"none", "null", "na"}:
            sets.append({})
            continue
        style_limits: dict[str, float] = {}
        for item in part.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Expected style limit as name=value, got {item!r}.")
            name, value = item.split("=", 1)
            style_limits[name.strip()] = float(value.strip())
        sets.append(style_limits)
    if not sets:
        raise ValueError("Expected at least one style limit set.")
    return sets


def parse_string_list(raw: str) -> list[str]:
    values = [value.strip().lower() for value in raw.split(",") if value.strip()]
    if not values:
        raise ValueError("Expected at least one string.")
    return values


def prefix_dict(prefix: str, values: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def optional_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null", "na"}:
        return None
    return float(value)


def format_param(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "none"
    return str(value).replace(".", "p")


def format_style_limits(value: object) -> str:
    if not value:
        return "none"
    limits = dict(value)
    return ",".join(f"{name}={limits[name]}" for name in sorted(limits))


def format_style_limits_for_name(value: object) -> str:
    return format_style_limits(value).replace(",", "-").replace("=", "").replace(".", "p")


if __name__ == "__main__":
    raise SystemExit(main())
