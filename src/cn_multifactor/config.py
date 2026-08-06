from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "source": "csv",
        "start": "2016-01-01",
        "end": None,
        "csv_dir": "data/prices",
        "fundamentals_file": "data/fundamentals/fundamentals.csv",
        "fundamentals_date_column": "Date",
        "fundamentals_ticker_column": "Ticker",
        "fundamentals_announce_date_column": "AnnounceDate",
        "fundamentals_lag_days": 1,
        "metadata_file": "data/metadata/a_share_sample_metadata.csv",
        "daily_status_file": None,
        "allow_missing_prices": False,
    },
    "universe": {
        "file": None,
        "symbol_column": "symbol",
        "tickers": [],
        "max_symbols": None,
        "pit_file": None,
        "pit_format": "auto",
        "pit_date_column": "Date",
        "pit_start_column": "StartDate",
        "pit_end_column": "EndDate",
    },
    "strategy": {
        "benchmark": "000300.SH",
        "rebalance": "monthly",
        "top_n": 20,
        "weighting": "equal",
        "turnover_buffer": 0.0,
        "max_turnover": None,
        "min_price": 2.0,
        "min_history_days": 252,
        "min_amount_percentile": 0.2,
        "max_weight": 0.08,
        "commission_bps": 3.0,
        "stamp_duty_bps": 5.0,
        "limit_up_pct": 0.10,
        "limit_down_pct": 0.10,
        "limit_pct_by_board": {"STAR": 0.20, "ChiNext": 0.20, "BSE": 0.30},
        "limit_pct_effective_dates": {"STAR": "2019-07-22", "ChiNext": "2020-08-24", "BSE": "2021-11-15"},
        "limit_buffer": 0.003,
        "exclude_symbols": [],
    },
    "factor_weights": {
        "mom_12_1": 0.20,
        "mom_3_1": 0.18,
        "trend_120": 0.15,
        "trend_250": 0.10,
        "low_vol_60": 0.14,
        "short_reversal_20": 0.10,
        "liquidity_amount": 0.08,
        "turnover_cooldown": 0.05,
    },
    "market_overlay": {
        "enabled": True,
        "benchmark_ma_window": 250,
        "bull_exposure": 1.0,
        "bear_exposure": 0.35,
        "min_exposure": 0.0,
        "max_exposure": 1.0,
        "index_vol_z_window": 252,
        "high_index_vol_z": 1.5,
        "high_index_vol_multiplier": 0.75,
        "northbound_z_window": 120,
        "weak_northbound_z": -1.0,
        "weak_northbound_multiplier": 0.9,
        "margin_z_window": 120,
        "overheated_margin_z": 1.5,
        "overheated_margin_multiplier": 0.9,
    },
    "portfolio_constraints": {
        "enabled": True,
        "industry_max_weight": 0.30,
        "industry_active_weight_limit": None,
        "board_max_weight": 0.60,
        "board_active_weight_limit": None,
        "style_exposure_limits": {},
        "relax_if_short": False,
    },
    "indicators": {
        "northbound_flow_csv": "data/indicators/northbound_flow.csv",
        "margin_balance_csv": "data/indicators/margin_balance.csv",
    },
    "attribution": {
        "benchmark_weights_file": None,
        "benchmark_fallback": "equal_weight_eligible",
        "benchmark_lag_days": 1,
        "benchmark_normalize": True,
        "benchmark_fill_method": "none",
    },
    "output": {"dir": "outputs/latest"},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    extends = user_config.pop("extends", None)
    if extends:
        parent = Path(extends)
        if not parent.is_absolute():
            parent = path.parent / parent
        config = deep_merge(load_config(parent), user_config)
    else:
        config = deep_merge(DEFAULT_CONFIG, user_config)
    config["_config_path"] = str(path.resolve())
    config["_project_root"] = str(path.resolve().parents[1])
    return config


def resolve_path(config: dict[str, Any], value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_project_root"]) / path
