from __future__ import annotations

import pandas as pd

from .exposure import metadata_value


def optimize_linear_weights(
    scores: pd.Series,
    top_n: int,
    max_weight: float,
    constraints: dict,
    metadata: pd.DataFrame | None = None,
    budget: float = 1.0,
    previous_weights: pd.Series | None = None,
    turnover_buffer: float = 0.0,
    max_turnover: float | None = None,
    reference_group_weights: dict[str, pd.Series] | None = None,
    style_exposures: dict[str, pd.Series] | None = None,
    reference_style_exposures: pd.Series | None = None,
) -> pd.Series:
    ranked = apply_turnover_buffer(scores.dropna(), previous_weights, turnover_buffer).sort_values(ascending=False)
    if ranked.empty or budget <= 0:
        return pd.Series(dtype=float)

    industry_cap = constraints.get("industry_max_weight") if constraints.get("enabled", False) else None
    board_cap = constraints.get("board_max_weight") if constraints.get("enabled", False) else None
    industry_active_limit = constraints.get("industry_active_weight_limit") if constraints.get("enabled", False) else None
    board_active_limit = constraints.get("board_active_weight_limit") if constraints.get("enabled", False) else None
    reference_group_weights = reference_group_weights or {}
    industry_reference = reference_group_weights.get("industry", pd.Series(dtype=float))
    board_reference = reference_group_weights.get("board", pd.Series(dtype=float))
    style_limits = constraints.get("style_exposure_limits", {}) if constraints.get("enabled", False) else {}
    style_exposures = style_exposures or {}
    reference_style_exposures = reference_style_exposures if reference_style_exposures is not None else pd.Series(dtype=float)
    industry_weights: dict[str, float] = {}
    board_weights: dict[str, float] = {}
    style_weighted_sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    remaining = float(budget)

    for symbol in ranked.index:
        if len(weights) >= top_n:
            break
        industry = group_value(metadata, symbol, "industry")
        board = group_value(metadata, symbol, "board")
        capacity = float(max_weight)
        capacity = min(capacity, remaining)
        capacity = min(
            capacity,
            group_remaining_capacity(
                industry_weights,
                industry,
                absolute_cap=industry_cap,
                active_limit=industry_active_limit,
                reference_weights=industry_reference,
            ),
        )
        capacity = min(
            capacity,
            group_remaining_capacity(
                board_weights,
                board,
                absolute_cap=board_cap,
                active_limit=board_active_limit,
                reference_weights=board_reference,
            ),
        )
        capacity = min(
            capacity,
            style_remaining_capacity(
                style_weighted_sums=style_weighted_sums,
                symbol=symbol,
                style_exposures=style_exposures,
                style_limits=style_limits,
                reference_style_exposures=reference_style_exposures,
                budget=budget,
            ),
        )
        if capacity <= 1e-12:
            continue
        weights[symbol] = capacity
        industry_weights[industry] = industry_weights.get(industry, 0.0) + capacity
        board_weights[board] = board_weights.get(board, 0.0) + capacity
        update_style_weighted_sums(style_weighted_sums, symbol, capacity, style_exposures, style_limits)
        remaining -= capacity
        if remaining <= 1e-12:
            break

    out = pd.Series(weights, dtype=float)
    if out.empty and constraints.get("relax_if_short", False):
        fallback = ranked.head(top_n)
        raw = pd.Series(1.0 / len(fallback), index=fallback.index)
        out = cap_without_group_constraints(raw, max_weight=max_weight, budget=budget)
    return apply_turnover_limit(out, previous_weights, max_turnover)


def apply_turnover_buffer(
    scores: pd.Series,
    previous_weights: pd.Series | None,
    turnover_buffer: float,
) -> pd.Series:
    if previous_weights is None or turnover_buffer <= 0 or scores.empty:
        return scores
    held = previous_weights.reindex(scores.index).fillna(0.0) > 1e-12
    adjusted = scores.copy()
    adjusted.loc[held] = adjusted.loc[held] + float(turnover_buffer)
    return adjusted


def apply_turnover_limit(
    desired_weights: pd.Series,
    previous_weights: pd.Series | None,
    max_turnover: float | None,
) -> pd.Series:
    if previous_weights is None or max_turnover is None:
        return desired_weights
    max_turnover = float(max_turnover)
    if max_turnover < 0:
        raise ValueError("max_turnover must be non-negative.")
    if max_turnover >= 1.0:
        return desired_weights

    universe = desired_weights.index.union(previous_weights.index)
    previous = previous_weights.reindex(universe).fillna(0.0).clip(lower=0.0)
    desired = desired_weights.reindex(universe).fillna(0.0).clip(lower=0.0)
    if previous.sum() <= 1e-12:
        return desired_weights

    delta = desired - previous
    buy_turnover = float(delta.clip(lower=0.0).sum())
    sell_turnover = float((-delta.clip(upper=0.0)).sum())
    one_way_turnover = max(buy_turnover, sell_turnover)
    if one_way_turnover <= max_turnover + 1e-12:
        return desired_weights

    scale = max_turnover / one_way_turnover if one_way_turnover > 0 else 1.0
    limited = previous + delta * scale
    limited = limited.mask(limited.abs() < 1e-12, 0.0)
    limited = limited[limited > 0.0]
    return limited.astype(float)


def group_value(metadata: pd.DataFrame | None, symbol: str, column: str) -> str:
    if metadata is None or metadata.empty:
        return "Unknown"
    return metadata_value(metadata, symbol, column)


def group_remaining_capacity(
    weights: dict[str, float],
    group: str,
    absolute_cap: float | None,
    active_limit: float | None = None,
    reference_weights: pd.Series | None = None,
) -> float:
    cap = group_cap(group, absolute_cap, active_limit, reference_weights)
    if cap is None:
        return float("inf")
    return max(float(cap) - weights.get(group, 0.0), 0.0)


def group_cap(
    group: str,
    absolute_cap: float | None,
    active_limit: float | None = None,
    reference_weights: pd.Series | None = None,
) -> float | None:
    caps: list[float] = []
    if absolute_cap is not None:
        caps.append(float(absolute_cap))
    if active_limit is not None:
        reference = 0.0
        if reference_weights is not None and group in reference_weights.index:
            reference = float(reference_weights.loc[group])
        caps.append(reference + float(active_limit))
    if not caps:
        return None
    return max(min(caps), 0.0)


def style_remaining_capacity(
    style_weighted_sums: dict[str, float],
    symbol: str,
    style_exposures: dict[str, pd.Series],
    style_limits: dict,
    reference_style_exposures: pd.Series,
    budget: float,
) -> float:
    if not style_limits:
        return float("inf")
    capacity = float("inf")
    for style_name, raw_limit in style_limits.items():
        if raw_limit is None or style_name not in style_exposures:
            continue
        limit = float(raw_limit)
        if limit < 0:
            raise ValueError(f"style_exposure_limits.{style_name} must be non-negative.")
        exposure = style_value(style_exposures[style_name], symbol)
        if pd.isna(exposure) or abs(exposure) <= 1e-12:
            continue
        reference = style_value(reference_style_exposures, style_name)
        reference = 0.0 if pd.isna(reference) else reference
        lower = (reference - limit) * float(budget)
        upper = (reference + limit) * float(budget)
        current = style_weighted_sums.get(style_name, 0.0)
        if exposure > 0:
            capacity = min(capacity, (upper - current) / exposure)
        else:
            capacity = min(capacity, (lower - current) / exposure)
    return max(capacity, 0.0)


def update_style_weighted_sums(
    style_weighted_sums: dict[str, float],
    symbol: str,
    weight: float,
    style_exposures: dict[str, pd.Series],
    style_limits: dict,
) -> None:
    for style_name in style_limits:
        if style_name not in style_exposures:
            continue
        exposure = style_value(style_exposures[style_name], symbol)
        if pd.isna(exposure):
            continue
        style_weighted_sums[style_name] = style_weighted_sums.get(style_name, 0.0) + float(weight) * exposure


def style_value(values: pd.Series, key: str) -> float:
    if key not in values.index:
        return float("nan")
    return float(values.loc[key])


def cap_without_group_constraints(raw: pd.Series, max_weight: float, budget: float) -> pd.Series:
    weights = raw.clip(lower=0.0)
    if weights.sum() <= 0:
        return weights
    weights = weights / weights.sum() * budget
    capped = weights.clip(upper=max_weight)
    remaining = budget - capped.sum()
    while remaining > 1e-12:
        room = max_weight - capped
        room = room[room > 1e-12]
        if room.empty:
            break
        allocation = room / room.sum() * remaining
        allocation = allocation.clip(upper=room)
        capped.loc[allocation.index] += allocation
        remaining = budget - capped.sum()
    return capped
