from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .attribution import load_configured_benchmark_weights
from .backtest import run_backtest
from .data import load_fundamental_factor_frames, load_indicator_series, load_market_data
from .exposure import load_metadata
from .factors import build_eligibility_mask, build_factor_score, build_tradeability_masks, compute_price_factor_frames
from .reporting import save_backtest_outputs
from .strategy import build_long_only_weights, build_market_overlay


def execute_backtest(
    config: dict,
    synthetic: bool = False,
    output_dir: str | Path | None = None,
    overlay_enabled: bool | None = None,
) -> dict:
    run_config = deepcopy(config)
    if output_dir is not None:
        run_config.setdefault("output", {})["dir"] = str(output_dir)
    if overlay_enabled is not None:
        run_config.setdefault("market_overlay", {})["enabled"] = bool(overlay_enabled)

    market_data = load_market_data(run_config, synthetic=synthetic)
    indicators = load_indicator_series(run_config, market_data.close.index, synthetic=synthetic)
    price_factors = compute_price_factor_frames(market_data)
    fundamental_factors = load_fundamental_factor_frames(run_config, market_data.close.index, market_data.tickers)
    factor_frames = {**price_factors, **fundamental_factors}

    eligible = build_eligibility_mask(market_data, run_config)
    tradeability = build_tradeability_masks(market_data, run_config)
    score, normalized = build_factor_score(factor_frames, run_config.get("factor_weights", {}), eligible=eligible)
    overlay = build_market_overlay(market_data.close, indicators, run_config)
    metadata = load_metadata(run_config) if run_config.get("portfolio_constraints", {}).get("enabled", False) else None
    benchmark_weights, benchmark_weights_source = load_configured_benchmark_weights(
        run_config,
        index=market_data.close.index,
        columns=market_data.close.columns,
    )
    weights = build_long_only_weights(
        score,
        eligible,
        overlay,
        run_config,
        metadata=metadata,
        style_factors=normalized,
        benchmark_weights=benchmark_weights,
    )
    result = run_backtest(
        close=market_data.close,
        target_weights=weights,
        benchmark=str(run_config["strategy"].get("benchmark", "000300.SH")).upper(),
        commission_bps=float(run_config["strategy"].get("commission_bps", 3.0)),
        stamp_duty_bps=float(run_config["strategy"].get("stamp_duty_bps", 5.0)),
        buyable=tradeability["buyable"],
        sellable=tradeability["sellable"],
    )
    paths = save_backtest_outputs(run_config, result, score, overlay)
    return {
        "config": run_config,
        "market_data": market_data,
        "indicators": indicators,
        "factor_frames": factor_frames,
        "normalized_factors": normalized,
        "eligible": eligible,
        "tradeability": tradeability,
        "score": score,
        "overlay": overlay,
        "target_weights": weights,
        "benchmark_weights": benchmark_weights,
        "benchmark_weights_source": benchmark_weights_source,
        "result": result,
        "paths": paths,
    }
