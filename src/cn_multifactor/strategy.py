from __future__ import annotations

import numpy as np
import pandas as pd

from .exposure import metadata_value
from .factors import time_series_zscore
from .optimizer import optimize_linear_weights


def build_market_overlay(close: pd.DataFrame, indicators: dict[str, pd.Series], config: dict) -> pd.Series:
    overlay_cfg = config.get("market_overlay", {})
    strategy_cfg = config.get("strategy", {})
    index = close.index
    if not overlay_cfg.get("enabled", True):
        return pd.Series(1.0, index=index, name="market_overlay")

    benchmark = str(strategy_cfg.get("benchmark", "000300.SH")).upper()
    market = close[benchmark] if benchmark in close.columns else close.mean(axis=1)
    ma_window = int(overlay_cfg.get("benchmark_ma_window", 250))
    trend_ma = market.rolling(ma_window, min_periods=max(60, ma_window // 2)).mean()
    uptrend = market >= trend_ma

    bull = float(overlay_cfg.get("bull_exposure", 1.0))
    bear = float(overlay_cfg.get("bear_exposure", 0.35))
    overlay = pd.Series(np.where(uptrend, bull, bear), index=index, name="market_overlay")

    index_returns = market.pct_change(fill_method=None)
    index_vol = index_returns.rolling(60, min_periods=40).std() * np.sqrt(252)
    vol_z = time_series_zscore(index_vol, int(overlay_cfg.get("index_vol_z_window", 252)))
    high_vol = vol_z >= float(overlay_cfg.get("high_index_vol_z", 1.5))
    overlay = overlay.mask(high_vol, overlay * float(overlay_cfg.get("high_index_vol_multiplier", 0.75)))

    northbound = indicators.get("northbound_flow")
    if northbound is not None:
        nb_z = time_series_zscore(northbound.reindex(index).ffill(), int(overlay_cfg.get("northbound_z_window", 120)))
        weak = nb_z <= float(overlay_cfg.get("weak_northbound_z", -1.0))
        overlay = overlay.mask(weak, overlay * float(overlay_cfg.get("weak_northbound_multiplier", 0.9)))

    margin = indicators.get("margin_balance")
    if margin is not None:
        margin_z = time_series_zscore(margin.reindex(index).ffill(), int(overlay_cfg.get("margin_z_window", 120)))
        hot = margin_z >= float(overlay_cfg.get("overheated_margin_z", 1.5))
        overlay = overlay.mask(hot, overlay * float(overlay_cfg.get("overheated_margin_multiplier", 0.9)))

    return overlay.clip(
        lower=float(overlay_cfg.get("min_exposure", 0.0)),
        upper=float(overlay_cfg.get("max_exposure", 1.0)),
    ).fillna(bear)


def get_rebalance_dates(index: pd.Index, frequency: str) -> pd.DatetimeIndex:
    frequency = frequency.lower()
    series = pd.Series(index=index, data=index)
    if frequency in {"daily", "d"}:
        return pd.DatetimeIndex(index)
    if frequency in {"weekly", "w"}:
        periods = series.dt.to_period("W")
    elif frequency in {"monthly", "m"}:
        periods = series.dt.to_period("M")
    elif frequency in {"quarterly", "q"}:
        periods = series.dt.to_period("Q")
    else:
        raise ValueError(f"Unsupported rebalance frequency: {frequency}")
    return pd.DatetimeIndex(series.groupby(periods).tail(1).values)


def build_long_only_weights(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
    exposure: pd.Series,
    config: dict,
    metadata: pd.DataFrame | None = None,
    style_factors: dict[str, pd.DataFrame] | None = None,
    benchmark_weights: pd.DataFrame | None = None,
) -> pd.DataFrame:
    strategy_cfg = config["strategy"]
    top_n = int(strategy_cfg.get("top_n", 20))
    max_weight = float(strategy_cfg.get("max_weight", 0.08))
    weighting = str(strategy_cfg.get("weighting", "equal")).lower()
    rebalance = str(strategy_cfg.get("rebalance", "monthly"))
    turnover_buffer = float(strategy_cfg.get("turnover_buffer", 0.0))
    max_turnover = strategy_cfg.get("max_turnover")
    max_turnover = None if max_turnover is None else float(max_turnover)

    weights = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    previous_raw_target = pd.Series(0.0, index=score.columns)
    for date in get_rebalance_dates(score.index, rebalance):
        weights.loc[date, :] = 0.0
        valid = score.loc[date].where(eligible.loc[date]).dropna()
        if valid.empty:
            continue
        if weighting == "optimized":
            reference_group_weights = build_reference_group_weights(
                valid.index,
                metadata,
                date=date,
                benchmark_weights=benchmark_weights,
            )
            current_style_exposures, reference_style_exposures = build_style_exposure_inputs(
                date=date,
                symbols=valid.index,
                style_factors=style_factors,
                style_limits=config.get("portfolio_constraints", {}).get("style_exposure_limits", {}),
            )
            scaled = optimize_linear_weights(
                scores=valid,
                top_n=top_n,
                max_weight=max_weight,
                constraints=config.get("portfolio_constraints", {}),
                metadata=metadata,
                budget=1.0,
                previous_weights=previous_raw_target,
                turnover_buffer=turnover_buffer,
                max_turnover=max_turnover,
                reference_group_weights=reference_group_weights,
                style_exposures=current_style_exposures,
                reference_style_exposures=reference_style_exposures,
            )
        else:
            selected = select_symbols(valid, top_n, config, metadata)
            if selected.empty:
                continue
            raw = make_raw_weights(selected, weighting)
            scaled = cap_and_normalize(raw, max_weight=max_weight)
        if scaled.empty:
            continue
        weights.loc[date, scaled.index] = scaled * float(exposure.loc[date])
        previous_raw_target = pd.Series(0.0, index=score.columns)
        previous_raw_target.loc[scaled.index] = scaled
    return weights.ffill().fillna(0.0)


def select_symbols(
    valid_scores: pd.Series,
    top_n: int,
    config: dict,
    metadata: pd.DataFrame | None = None,
) -> pd.Series:
    constraints = config.get("portfolio_constraints", {})
    ranked = valid_scores.sort_values(ascending=False)
    if not constraints.get("enabled", False) or metadata is None or metadata.empty:
        return ranked.head(top_n)
    if str(config["strategy"].get("weighting", "equal")).lower() != "equal":
        return ranked.head(top_n)

    selected: list[str] = []
    industry_counts: dict[str, int] = {}
    board_counts: dict[str, int] = {}
    slot_weight = 1.0 / max(top_n, 1)
    industry_cap = constraints.get("industry_max_weight")
    board_cap = constraints.get("board_max_weight")
    for symbol in ranked.index:
        industry = metadata_value(metadata, symbol, "industry")
        board = metadata_value(metadata, symbol, "board")
        if would_breach_count_cap(industry_counts, industry, slot_weight, industry_cap):
            continue
        if would_breach_count_cap(board_counts, board, slot_weight, board_cap):
            continue
        selected.append(symbol)
        industry_counts[industry] = industry_counts.get(industry, 0) + 1
        board_counts[board] = board_counts.get(board, 0) + 1
        if len(selected) >= top_n:
            break

    if len(selected) < top_n and constraints.get("relax_if_short", False):
        selected.extend([symbol for symbol in ranked.index if symbol not in selected][: top_n - len(selected)])
    return ranked.loc[selected]


def would_breach_count_cap(counts: dict[str, int], group: str, slot_weight: float, cap: float | None) -> bool:
    if cap is None:
        return False
    return (counts.get(group, 0) + 1) * slot_weight > float(cap) + 1e-12


def build_reference_group_weights(
    symbols: pd.Index,
    metadata: pd.DataFrame | None,
    date: pd.Timestamp | None = None,
    benchmark_weights: pd.DataFrame | None = None,
) -> dict[str, pd.Series]:
    if metadata is None or metadata.empty or len(symbols) == 0:
        return {}
    benchmark_reference = build_benchmark_group_weights(date, metadata, benchmark_weights)
    if benchmark_reference:
        return benchmark_reference
    reference: dict[str, pd.Series] = {}
    for group_col in ["industry", "board"]:
        groups = pd.Series(
            [metadata_value(metadata, str(symbol), group_col) for symbol in symbols],
            index=symbols,
            dtype=object,
        )
        reference[group_col] = groups.value_counts(normalize=True).sort_index().astype(float)
    return reference


def build_benchmark_group_weights(
    date: pd.Timestamp | None,
    metadata: pd.DataFrame | None,
    benchmark_weights: pd.DataFrame | None,
) -> dict[str, pd.Series]:
    if date is None or metadata is None or metadata.empty or benchmark_weights is None or benchmark_weights.empty:
        return {}
    if date not in benchmark_weights.index:
        return {}
    row = pd.to_numeric(benchmark_weights.loc[date], errors="coerce").dropna().clip(lower=0.0)
    row = row[row > 0.0]
    total = float(row.sum())
    if total <= 1e-12:
        return {}
    row = row / total
    reference: dict[str, pd.Series] = {}
    for group_col in ["industry", "board"]:
        group_weights: dict[str, float] = {}
        for symbol, weight in row.items():
            group = metadata_value(metadata, str(symbol), group_col)
            group_weights[group] = group_weights.get(group, 0.0) + float(weight)
        if group_weights:
            reference[group_col] = pd.Series(group_weights, dtype=float).sort_index()
    return reference


def build_style_exposure_inputs(
    date: pd.Timestamp,
    symbols: pd.Index,
    style_factors: dict[str, pd.DataFrame] | None,
    style_limits: dict,
) -> tuple[dict[str, pd.Series], pd.Series]:
    if not style_limits or not style_factors or len(symbols) == 0:
        return {}, pd.Series(dtype=float)
    exposures: dict[str, pd.Series] = {}
    references: dict[str, float] = {}
    for style_name in style_limits:
        frame = style_factors.get(style_name)
        if frame is None or date not in frame.index:
            continue
        values = frame.loc[date].reindex(symbols).dropna().astype(float)
        if values.empty:
            continue
        exposures[style_name] = values
        references[style_name] = float(values.mean())
    return exposures, pd.Series(references, dtype=float)


def make_raw_weights(selected_scores: pd.Series, weighting: str) -> pd.Series:
    if weighting == "score":
        shifted = selected_scores - selected_scores.min()
        raw = shifted + 1e-6
        if raw.sum() > 0:
            return raw / raw.sum()
    return pd.Series(1.0 / len(selected_scores), index=selected_scores.index)


def cap_and_normalize(raw: pd.Series, max_weight: float, max_iter: int = 10) -> pd.Series:
    weights = raw.clip(lower=0.0)
    if weights.sum() <= 0:
        return weights
    weights = weights / weights.sum()
    capped = pd.Series(0.0, index=weights.index)
    remaining = weights.copy()
    remaining_budget = 1.0
    for _ in range(max_iter):
        if remaining.empty or remaining_budget <= 0:
            break
        proposed = remaining / remaining.sum() * remaining_budget
        over = proposed > max_weight
        if not over.any():
            capped.loc[proposed.index] = proposed
            break
        capped.loc[proposed[over].index] = max_weight
        remaining_budget = 1.0 - capped.sum()
        remaining = proposed[~over]
    total = capped.sum()
    return capped / total if total > 1.0 else capped
