from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MarketData
from .pandas_utils import fill_bool_frame
from .universe import infer_board, load_universe_membership


def compute_price_factor_frames(market_data: MarketData) -> dict[str, pd.DataFrame]:
    close = market_data.close
    returns = close.pct_change(fill_method=None)
    amount = market_data.amount
    turnover_proxy = market_data.volume / market_data.volume.rolling(252, min_periods=120).mean()
    return {
        "mom_12_1": close.shift(21) / close.shift(252) - 1.0,
        "mom_3_1": close.shift(21) / close.shift(63) - 1.0,
        "short_reversal_20": -1.0 * (close / close.shift(20) - 1.0),
        "trend_120": close / close.rolling(120, min_periods=80).mean() - 1.0,
        "trend_250": close / close.rolling(250, min_periods=160).mean() - 1.0,
        "low_vol_60": -1.0 * returns.rolling(60, min_periods=40).std() * np.sqrt(252),
        "liquidity_amount": np.log(amount.rolling(60, min_periods=40).mean().replace(0, np.nan)),
        "turnover_cooldown": -1.0 * turnover_proxy.rolling(20, min_periods=10).mean(),
    }


def build_tradeability_masks(market_data: MarketData, config: dict) -> dict[str, pd.DataFrame]:
    strategy_cfg = config["strategy"]
    close = market_data.close
    pre_close = market_data.pre_close.where(market_data.pre_close.notna(), close.shift(1))
    limit_up_pct = float(strategy_cfg.get("limit_up_pct", 0.10))
    limit_down_pct = float(strategy_cfg.get("limit_down_pct", 0.10))
    buffer = float(strategy_cfg.get("limit_buffer", 0.003))

    active = (market_data.volume > 0) & (~market_data.paused) & (~market_data.is_st)
    estimated_limit_up = pre_close * (1.0 + build_limit_pct_frame(close.index, close.columns, strategy_cfg, default_pct=limit_up_pct))
    estimated_limit_down = pre_close * (1.0 - build_limit_pct_frame(close.index, close.columns, strategy_cfg, default_pct=limit_down_pct))
    limit_up = market_data.limit_up.where(market_data.limit_up.notna(), estimated_limit_up)
    limit_down = market_data.limit_down.where(market_data.limit_down.notna(), estimated_limit_down)
    near_limit_up = close >= limit_up * (1.0 - buffer)
    near_limit_down = close <= limit_down * (1.0 + buffer)
    buyable = active & (~near_limit_up) & (~near_limit_down)
    sellable = active & (~near_limit_down)
    return {
        "active": fill_bool_frame(active),
        "buyable": fill_bool_frame(buyable),
        "sellable": fill_bool_frame(sellable),
        "near_limit_up": fill_bool_frame(near_limit_up),
        "near_limit_down": fill_bool_frame(near_limit_down),
    }


def build_limit_pct_frame(index: pd.Index, columns: pd.Index, strategy_cfg: dict, default_pct: float) -> pd.DataFrame:
    pct = pd.DataFrame(float(default_pct), index=index, columns=columns)
    board_pcts = strategy_cfg.get("limit_pct_by_board", {}) or {}
    effective_dates = strategy_cfg.get("limit_pct_effective_dates", {}) or {}
    for symbol in columns:
        board = infer_board(symbol)
        if board not in board_pcts:
            continue
        board_pct = float(board_pcts[board])
        effective = effective_dates.get(board)
        if effective:
            mask = pct.index >= pd.Timestamp(effective)
            pct.loc[mask, symbol] = board_pct
        else:
            pct.loc[:, symbol] = board_pct
    return pct


def build_eligibility_mask(market_data: MarketData, config: dict) -> pd.DataFrame:
    return build_eligibility_components(market_data, config)["eligible"]


def build_eligibility_components(market_data: MarketData, config: dict) -> dict[str, pd.DataFrame | dict[str, pd.DataFrame] | pd.Index]:
    strategy_cfg = config["strategy"]
    close = market_data.close
    min_price = float(strategy_cfg.get("min_price", 2.0))
    min_history = int(strategy_cfg.get("min_history_days", 252))
    min_amount_pct = float(strategy_cfg.get("min_amount_percentile", 0.2))

    tradeability = build_tradeability_masks(market_data, config)
    price_ok = close >= min_price
    history_ok = close.notna().rolling(min_history, min_periods=min_history).sum() >= min_history
    amount_rank = market_data.amount.rolling(60, min_periods=40).mean().rank(axis=1, pct=True)
    amount_ok = amount_rank >= min_amount_pct
    eligible = price_ok & history_ok & amount_ok & tradeability["buyable"]
    membership = load_universe_membership(config, close.index, close.columns)
    if membership is not None:
        eligible = eligible & membership

    excluded = {str(x).upper() for x in strategy_cfg.get("exclude_symbols", [])}
    excluded.add(str(strategy_cfg.get("benchmark", "000300.SH")).upper())
    excluded_mask = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)
    for symbol in excluded:
        if symbol in excluded_mask.columns:
            excluded_mask[symbol] = True
    eligible = eligible & (~excluded_mask)
    return {
        "price_ok": fill_bool_frame(price_ok),
        "history_ok": fill_bool_frame(history_ok),
        "amount_ok": fill_bool_frame(amount_ok),
        "tradeability": tradeability,
        "membership": fill_bool_frame(membership) if membership is not None else None,
        "excluded": excluded_mask,
        "eligible": fill_bool_frame(eligible),
        "excluded_symbols": pd.Index(sorted(excluded)),
    }


def cross_sectional_zscore(frame: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    mean = frame.mean(axis=1, skipna=True)
    std = frame.std(axis=1, skipna=True).replace(0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return z.clip(lower=-clip, upper=clip) if clip else z


def time_series_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=max(40, window // 2)).mean()
    std = series.rolling(window, min_periods=max(40, window // 2)).std().replace(0, np.nan)
    return (series - mean) / std


def build_factor_score(
    factor_frames: dict[str, pd.DataFrame],
    factor_weights: dict[str, float],
    eligible: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    normalized: dict[str, pd.DataFrame] = {}
    score: pd.DataFrame | None = None
    for name, raw_weight in factor_weights.items():
        weight = float(raw_weight)
        if weight == 0 or name not in factor_frames:
            continue
        frame = factor_frames[name].copy()
        if eligible is not None:
            frame = frame.where(eligible)
        z = cross_sectional_zscore(frame)
        normalized[name] = z
        contribution = z * weight
        score = contribution if score is None else score.add(contribution, fill_value=0.0)
    if score is None:
        raise ValueError("No usable factor frames matched factor_weights.")
    if eligible is not None:
        score = score.where(eligible)
    return score, normalized
