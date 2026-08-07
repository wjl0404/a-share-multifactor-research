from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .data import (
    FUNDAMENTAL_ANNOUNCE_DATE_ALIASES,
    FUNDAMENTAL_DATE_ALIASES,
    FUNDAMENTAL_TICKER_ALIASES,
    find_configured_or_alias_column,
    normalize_daily_status_frame,
    normalize_fundamental_factor_name,
    read_price_csv,
    find_symbol_csv,
)
from .factors import build_eligibility_components
from .pandas_utils import fill_bool_frame, fill_bool_series, fill_numeric_series
from .universe import normalize_symbol


PRICE_FACTOR_NAMES = {
    "mom_12_1",
    "mom_3_1",
    "short_reversal_20",
    "trend_120",
    "trend_250",
    "low_vol_60",
    "liquidity_amount",
    "turnover_cooldown",
}


def audit_price_coverage(
    price_dir: str | Path,
    symbols: Iterable[str],
    start: str | None = None,
    end: str | None = None,
    reference_symbol: str | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    price_dir = Path(price_dir)
    expected = [normalize_symbol(symbol) for symbol in symbols if normalize_symbol(symbol)]
    expected = list(dict.fromkeys(expected))

    frames: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, object]] = []
    missing_files: list[str] = []
    for symbol in expected:
        path = find_symbol_csv(price_dir, symbol)
        if path is None:
            missing_files.append(symbol)
            rows.append(
                {
                    "symbol": symbol,
                    "file_exists": False,
                    "path": None,
                    "row_count": 0,
                    "first_date": None,
                    "last_date": None,
                    "date_count": 0,
                    "coverage_ratio": 0.0,
                    "missing_dates": pd.NA,
                    "zero_volume_days": pd.NA,
                    "paused_days": pd.NA,
                }
            )
            continue

        frame = read_price_csv(path, start=start, end=end)
        frames[symbol] = frame
        rows.append(
            {
                "symbol": symbol,
                "file_exists": True,
                "path": str(path),
                "row_count": int(len(frame)),
                "first_date": frame.index.min().date().isoformat() if not frame.empty else None,
                "last_date": frame.index.max().date().isoformat() if not frame.empty else None,
                "date_count": int(frame.index.nunique()),
                "coverage_ratio": pd.NA,
                "missing_dates": pd.NA,
                "zero_volume_days": int((pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0) <= 0).sum()) if not frame.empty else 0,
                "paused_days": int(fill_bool_series(frame["paused"]).sum()) if not frame.empty else 0,
            }
        )

    reference_dates = build_reference_dates(frames, reference_symbol=normalize_symbol(reference_symbol) if reference_symbol else None)
    reference_count = int(len(reference_dates))
    reference_set = set(reference_dates)
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames.get(symbol)
        if frame is None or reference_count == 0:
            if row["file_exists"]:
                row["coverage_ratio"] = 1.0 if reference_count == 0 else 0.0
                row["missing_dates"] = 0 if reference_count == 0 else reference_count
            continue
        symbol_dates = set(pd.DatetimeIndex(frame.index).unique())
        present = len(reference_set & symbol_dates)
        row["coverage_ratio"] = present / reference_count if reference_count else pd.NA
        row["missing_dates"] = reference_count - present

    detail = pd.DataFrame(rows).sort_values(["file_exists", "coverage_ratio", "symbol"], ascending=[False, True, True])
    summary = {
        "expected_symbols": len(expected),
        "price_files_found": int(detail["file_exists"].sum()) if not detail.empty else 0,
        "price_files_missing": int((~detail["file_exists"]).sum()) if not detail.empty else 0,
        "loaded_symbols": int(detail.loc[detail["file_exists"], "symbol"].nunique()) if not detail.empty else 0,
        "reference_date_count": reference_count,
        "avg_symbol_coverage_ratio": float(detail.loc[detail["file_exists"], "coverage_ratio"].mean()) if not detail.empty and detail["file_exists"].any() else float("nan"),
        "median_symbol_coverage_ratio": float(detail.loc[detail["file_exists"], "coverage_ratio"].median()) if not detail.empty and detail["file_exists"].any() else float("nan"),
        "min_symbol_coverage_ratio": float(detail.loc[detail["file_exists"], "coverage_ratio"].min()) if not detail.empty and detail["file_exists"].any() else float("nan"),
        "symbols_below_90pct_coverage": int((detail["coverage_ratio"].fillna(0.0) < 0.90).sum()) if not detail.empty else 0,
        "symbols_below_75pct_coverage": int((detail["coverage_ratio"].fillna(0.0) < 0.75).sum()) if not detail.empty else 0,
        "symbols_with_zero_volume_days": int((fill_numeric_series(detail["zero_volume_days"]) > 0).sum()) if not detail.empty else 0,
        "symbols_with_paused_days": int((fill_numeric_series(detail["paused_days"]) > 0).sum()) if not detail.empty else 0,
    }
    return summary, detail, reference_dates


def build_reference_dates(frames: dict[str, pd.DataFrame], reference_symbol: str | None = None) -> pd.DatetimeIndex:
    if reference_symbol and reference_symbol in frames and not frames[reference_symbol].empty:
        return pd.DatetimeIndex(frames[reference_symbol].index).sort_values().unique()
    if not frames:
        return pd.DatetimeIndex([])
    all_dates = pd.Index([])
    for frame in frames.values():
        if frame.empty:
            continue
        all_dates = all_dates.append(pd.Index(frame.index))
    return pd.DatetimeIndex(all_dates).sort_values().unique()


def audit_daily_status_coverage(
    path: str | Path,
    expected_symbols: Iterable[str] | None = None,
    reference_dates: Iterable[pd.Timestamp] | None = None,
) -> dict[str, object]:
    frame = normalize_daily_status_frame(pd.read_csv(path, dtype=str))
    if frame.empty:
        return {
            "status_rows": 0,
            "status_unique_dates": 0,
            "status_unique_symbols": 0,
            "status_symbol_overlap_ratio": pd.NA,
            "status_date_overlap_ratio": pd.NA,
        }

    status_dates = pd.DatetimeIndex(pd.to_datetime(frame["Date"], errors="coerce")).dropna().unique()
    status_symbols = pd.Index([normalize_symbol(symbol) for symbol in frame["code"].tolist()]).unique()
    expected_list = [normalize_symbol(symbol) for symbol in (expected_symbols or []) if normalize_symbol(symbol)]
    expected_unique = pd.Index(expected_list).unique()
    reference_values = list(reference_dates) if reference_dates is not None else []
    reference_index = pd.DatetimeIndex(pd.to_datetime(reference_values, errors="coerce")).dropna().unique()

    symbol_overlap = len(set(status_symbols) & set(expected_unique)) / len(expected_unique) if len(expected_unique) else pd.NA
    date_overlap = len(set(status_dates) & set(reference_index)) / len(reference_index) if len(reference_index) else pd.NA
    return {
        "status_rows": int(len(frame)),
        "status_unique_dates": int(len(status_dates)),
        "status_unique_symbols": int(len(status_symbols)),
        "status_symbol_overlap_ratio": symbol_overlap,
        "status_date_overlap_ratio": date_overlap,
    }


def audit_fundamentals_file(
    path: str | Path,
    data_config: dict | None = None,
    expected_symbols: Iterable[str] | None = None,
    factor_weights: dict[str, float] | None = None,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fundamentals CSV does not exist: {path}")
    data_cfg = data_config or {}
    frame = pd.read_csv(path, dtype=str)
    expected = [normalize_symbol(symbol) for symbol in (expected_symbols or []) if normalize_symbol(symbol)]
    expected = list(dict.fromkeys(expected))

    if frame.empty:
        summary = empty_fundamentals_summary(path, expected)
        return summary, pd.DataFrame(), pd.DataFrame()

    date_col = find_configured_or_alias_column(
        frame,
        configured=data_cfg.get("fundamentals_date_column", "Date"),
        aliases=FUNDAMENTAL_DATE_ALIASES,
        required=True,
    )
    ticker_col = find_configured_or_alias_column(
        frame,
        configured=data_cfg.get("fundamentals_ticker_column", "Ticker"),
        aliases=FUNDAMENTAL_TICKER_ALIASES,
        required=True,
    )
    announce_col = find_configured_or_alias_column(
        frame,
        configured=data_cfg.get("fundamentals_announce_date_column", "AnnounceDate"),
        aliases=FUNDAMENTAL_ANNOUNCE_DATE_ALIASES,
        required=False,
    )

    report_date = pd.to_datetime(frame[date_col], errors="coerce")
    tickers = frame[ticker_col].map(normalize_symbol)
    announce_date = pd.to_datetime(frame[announce_col], errors="coerce") if announce_col is not None else pd.Series(pd.NaT, index=frame.index)
    valid_id = report_date.notna() & tickers.notna() & (tickers != "")
    valid_frame = frame.loc[valid_id].copy()
    valid_report_date = report_date.loc[valid_id]
    valid_tickers = tickers.loc[valid_id]
    valid_announce_date = announce_date.loc[valid_id]

    id_columns = {date_col, ticker_col, announce_col}
    factor_specs: list[tuple[str, str, pd.Series]] = []
    used_factor_names: set[str] = set()
    for column in frame.columns:
        if column in id_columns:
            continue
        factor_name = normalize_fundamental_factor_name(column)
        if not factor_name or factor_name in {"Date", "Ticker", "AnnounceDate"}:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if not values.notna().any():
            continue
        if factor_name in used_factor_names:
            factor_name = f"{factor_name}__{column}"
        used_factor_names.add(factor_name)
        factor_specs.append((factor_name, str(column), values))

    expected_set = set(expected)
    symbol_set = set(valid_tickers.unique())
    weights = factor_weights or {}
    configured_fundamental_factors = [
        name for name, weight in weights.items() if float(weight) != 0.0 and name not in PRICE_FACTOR_NAMES
    ]
    factor_names = [name for name, _, _ in factor_specs]
    missing_configured = [name for name in configured_fundamental_factors if name not in factor_names]

    duplicate_rows = 0
    if valid_id.any():
        duplicate_rows = int(
            pd.DataFrame(
                {
                    "Date": valid_report_date,
                    "Ticker": valid_tickers,
                    "AnnounceDate": valid_announce_date,
                }
            ).duplicated(["Date", "Ticker", "AnnounceDate"]).sum()
        )

    missing_announce_rows = int(valid_announce_date.isna().sum()) if valid_id.any() else 0
    announce_before_report_rows = int(((valid_announce_date.notna()) & (valid_announce_date < valid_report_date)).sum())
    summary = {
        "fundamentals_file": str(path),
        "rows": int(len(frame)),
        "valid_rows": int(valid_id.sum()),
        "invalid_report_date_rows": int(report_date.isna().sum()),
        "invalid_ticker_rows": int((tickers.isna() | (tickers == "")).sum()),
        "duplicate_date_ticker_announce_rows": duplicate_rows,
        "announce_column_present": announce_col is not None,
        "rows_missing_announce_date": missing_announce_rows,
        "missing_announce_date_ratio": missing_announce_rows / int(valid_id.sum()) if int(valid_id.sum()) else pd.NA,
        "rows_using_report_date_fallback": missing_announce_rows,
        "announce_before_report_date_rows": announce_before_report_rows,
        "announce_before_report_date_ratio": announce_before_report_rows / int(valid_id.sum()) if int(valid_id.sum()) else pd.NA,
        "unique_symbols": int(len(symbol_set)),
        "expected_symbols": int(len(expected)),
        "expected_symbol_overlap_ratio": len(symbol_set & expected_set) / len(expected_set) if expected_set else pd.NA,
        "missing_expected_symbols": ";".join(sorted(expected_set - symbol_set)),
        "first_report_date": valid_report_date.min().date().isoformat() if not valid_report_date.empty else None,
        "last_report_date": valid_report_date.max().date().isoformat() if not valid_report_date.empty else None,
        "first_announce_date": valid_announce_date.dropna().min().date().isoformat() if valid_announce_date.notna().any() else None,
        "last_announce_date": valid_announce_date.dropna().max().date().isoformat() if valid_announce_date.notna().any() else None,
        "numeric_factor_columns": len(factor_specs),
        "configured_fundamental_factors": len(configured_fundamental_factors),
        "configured_fundamental_factors_present": len([name for name in configured_fundamental_factors if name in factor_names]),
        "configured_fundamental_factors_missing": len(missing_configured),
        "missing_configured_fundamental_factor_names": ";".join(missing_configured),
    }

    factor_detail = build_fundamentals_factor_detail(
        factor_specs=factor_specs,
        valid_id=valid_id,
        report_date=report_date,
        announce_date=announce_date,
        tickers=tickers,
        expected_symbols=expected,
        factor_weights=weights,
    )
    symbol_detail = build_fundamentals_symbol_detail(
        factor_specs=factor_specs,
        valid_id=valid_id,
        report_date=report_date,
        announce_date=announce_date,
        tickers=tickers,
    )
    return summary, factor_detail, symbol_detail


def empty_fundamentals_summary(path: Path, expected_symbols: list[str]) -> dict[str, object]:
    return {
        "fundamentals_file": str(path),
        "rows": 0,
        "valid_rows": 0,
        "invalid_report_date_rows": 0,
        "invalid_ticker_rows": 0,
        "duplicate_date_ticker_announce_rows": 0,
        "announce_column_present": False,
        "rows_missing_announce_date": 0,
        "missing_announce_date_ratio": pd.NA,
        "rows_using_report_date_fallback": 0,
        "announce_before_report_date_rows": 0,
        "announce_before_report_date_ratio": pd.NA,
        "unique_symbols": 0,
        "expected_symbols": len(expected_symbols),
        "expected_symbol_overlap_ratio": pd.NA,
        "missing_expected_symbols": ";".join(expected_symbols),
        "first_report_date": None,
        "last_report_date": None,
        "first_announce_date": None,
        "last_announce_date": None,
        "numeric_factor_columns": 0,
        "configured_fundamental_factors": 0,
        "configured_fundamental_factors_present": 0,
        "configured_fundamental_factors_missing": 0,
        "missing_configured_fundamental_factor_names": "",
    }


def build_fundamentals_factor_detail(
    factor_specs: list[tuple[str, str, pd.Series]],
    valid_id: pd.Series,
    report_date: pd.Series,
    announce_date: pd.Series,
    tickers: pd.Series,
    expected_symbols: list[str],
    factor_weights: dict[str, float],
) -> pd.DataFrame:
    expected_set = set(expected_symbols)
    valid_rows = int(valid_id.sum())
    rows: list[dict[str, object]] = []
    for factor_name, source_column, values in factor_specs:
        valid_values = values.loc[valid_id]
        value_mask = valid_values.notna()
        value_tickers = tickers.loc[valid_id].loc[value_mask]
        value_report_dates = report_date.loc[valid_id].loc[value_mask]
        value_announce_dates = announce_date.loc[valid_id].loc[value_mask]
        unique_symbols = set(value_tickers.unique())
        rows.append(
            {
                "factor": factor_name,
                "source_column": source_column,
                "configured_weight": float(factor_weights.get(factor_name, 0.0)),
                "valid_rows": valid_rows,
                "non_null_rows": int(value_mask.sum()),
                "row_coverage_ratio": int(value_mask.sum()) / valid_rows if valid_rows else pd.NA,
                "unique_symbols": int(len(unique_symbols)),
                "expected_symbol_coverage_ratio": len(unique_symbols & expected_set) / len(expected_set) if expected_set else pd.NA,
                "first_report_date": value_report_dates.min().date().isoformat() if not value_report_dates.empty else None,
                "last_report_date": value_report_dates.max().date().isoformat() if not value_report_dates.empty else None,
                "first_announce_date": value_announce_dates.dropna().min().date().isoformat() if value_announce_dates.notna().any() else None,
                "last_announce_date": value_announce_dates.dropna().max().date().isoformat() if value_announce_dates.notna().any() else None,
                "min_value": float(valid_values.min(skipna=True)) if valid_values.notna().any() else pd.NA,
                "max_value": float(valid_values.max(skipna=True)) if valid_values.notna().any() else pd.NA,
            }
        )
    columns = [
        "factor",
        "source_column",
        "configured_weight",
        "valid_rows",
        "non_null_rows",
        "row_coverage_ratio",
        "unique_symbols",
        "expected_symbol_coverage_ratio",
        "first_report_date",
        "last_report_date",
        "first_announce_date",
        "last_announce_date",
        "min_value",
        "max_value",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["configured_weight", "row_coverage_ratio", "factor"],
        ascending=[False, True, True],
    )


def build_fundamentals_symbol_detail(
    factor_specs: list[tuple[str, str, pd.Series]],
    valid_id: pd.Series,
    report_date: pd.Series,
    announce_date: pd.Series,
    tickers: pd.Series,
) -> pd.DataFrame:
    if not bool(valid_id.any()):
        return pd.DataFrame()
    base = pd.DataFrame(
        {
            "Ticker": tickers.loc[valid_id],
            "ReportDate": report_date.loc[valid_id],
            "AnnounceDate": announce_date.loc[valid_id],
        }
    )
    for factor_name, _, values in factor_specs:
        base[factor_name] = values.loc[valid_id]

    rows: list[dict[str, object]] = []
    factor_names = [name for name, _, _ in factor_specs]
    for symbol, group in base.groupby("Ticker"):
        factor_cells = group[factor_names].notna().sum().sum() if factor_names else 0
        possible_cells = len(group) * len(factor_names)
        rows.append(
            {
                "symbol": symbol,
                "rows": int(len(group)),
                "first_report_date": group["ReportDate"].min().date().isoformat(),
                "last_report_date": group["ReportDate"].max().date().isoformat(),
                "first_announce_date": group["AnnounceDate"].dropna().min().date().isoformat() if group["AnnounceDate"].notna().any() else None,
                "last_announce_date": group["AnnounceDate"].dropna().max().date().isoformat() if group["AnnounceDate"].notna().any() else None,
                "missing_announce_rows": int(group["AnnounceDate"].isna().sum()),
                "factor_cell_coverage_ratio": factor_cells / possible_cells if possible_cells else pd.NA,
            }
        )
    return pd.DataFrame(rows).sort_values(["factor_cell_coverage_ratio", "symbol"])


def audit_eligibility_funnel(market_data, config: dict) -> tuple[dict[str, object], pd.DataFrame]:
    components = build_eligibility_components(market_data, config)
    close = market_data.close
    total_symbols = int(close.shape[1])
    tradeability = components["tradeability"]
    membership = components["membership"]
    excluded = components["excluded"]
    eligible = components["eligible"]

    detail = pd.DataFrame(index=close.index)
    detail["total_symbols"] = total_symbols
    detail["price_ok"] = components["price_ok"].sum(axis=1)
    detail["history_ok"] = components["history_ok"].sum(axis=1)
    detail["amount_ok"] = components["amount_ok"].sum(axis=1)
    detail["active"] = tradeability["active"].sum(axis=1)
    detail["buyable"] = tradeability["buyable"].sum(axis=1)
    detail["sellable"] = tradeability["sellable"].sum(axis=1)
    detail["near_limit_up"] = tradeability["near_limit_up"].sum(axis=1)
    detail["near_limit_down"] = tradeability["near_limit_down"].sum(axis=1)
    detail["pit_member"] = membership.sum(axis=1) if membership is not None else total_symbols
    detail["excluded"] = excluded.sum(axis=1)
    detail["eligible"] = eligible.sum(axis=1)
    detail["blocked_by_price"] = total_symbols - detail["price_ok"]
    detail["blocked_by_history"] = total_symbols - detail["history_ok"]
    detail["blocked_by_amount"] = total_symbols - detail["amount_ok"]
    detail["blocked_by_tradeability"] = total_symbols - detail["buyable"]
    detail["blocked_by_pit"] = total_symbols - detail["pit_member"]
    detail["blocked_by_exclusion"] = detail["excluded"]
    detail.index = detail.index.map(lambda value: pd.Timestamp(value).date().isoformat())
    detail.index.name = "Date"

    summary = {
        "universe_symbols": total_symbols,
        "dates": int(len(detail)),
        "avg_price_ok": float(detail["price_ok"].mean()) if not detail.empty else pd.NA,
        "avg_history_ok": float(detail["history_ok"].mean()) if not detail.empty else pd.NA,
        "avg_amount_ok": float(detail["amount_ok"].mean()) if not detail.empty else pd.NA,
        "avg_active": float(detail["active"].mean()) if not detail.empty else pd.NA,
        "avg_buyable": float(detail["buyable"].mean()) if not detail.empty else pd.NA,
        "avg_sellable": float(detail["sellable"].mean()) if not detail.empty else pd.NA,
        "avg_pit_member": float(detail["pit_member"].mean()) if not detail.empty else pd.NA,
        "avg_excluded": float(detail["excluded"].mean()) if not detail.empty else pd.NA,
        "avg_eligible": float(detail["eligible"].mean()) if not detail.empty else pd.NA,
        "latest_eligible": int(detail["eligible"].iloc[-1]) if not detail.empty else 0,
        "min_eligible": int(detail["eligible"].min()) if not detail.empty else 0,
        "max_eligible": int(detail["eligible"].max()) if not detail.empty else 0,
        "latest_pit_member": int(detail["pit_member"].iloc[-1]) if not detail.empty else 0,
        "avg_blocked_by_price": float(detail["blocked_by_price"].mean()) if not detail.empty else pd.NA,
        "avg_blocked_by_history": float(detail["blocked_by_history"].mean()) if not detail.empty else pd.NA,
        "avg_blocked_by_amount": float(detail["blocked_by_amount"].mean()) if not detail.empty else pd.NA,
        "avg_blocked_by_tradeability": float(detail["blocked_by_tradeability"].mean()) if not detail.empty else pd.NA,
        "avg_blocked_by_pit": float(detail["blocked_by_pit"].mean()) if not detail.empty else pd.NA,
        "avg_blocked_by_exclusion": float(detail["blocked_by_exclusion"].mean()) if not detail.empty else pd.NA,
    }
    return summary, detail.reset_index()


def audit_factor_coverage(
    factor_frames: dict[str, pd.DataFrame],
    factor_weights: dict[str, float],
    eligible: pd.DataFrame | None = None,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    active_factors = [name for name, weight in factor_weights.items() if float(weight) != 0.0]
    available_factors = [name for name in active_factors if name in factor_frames]
    missing_factors = [name for name in active_factors if name not in factor_frames]
    candidate_mask = build_candidate_mask(factor_frames, eligible)
    total_candidate_observations = int(candidate_mask.sum().sum()) if not candidate_mask.empty else 0

    daily = pd.DataFrame(index=candidate_mask.index)
    daily["eligible_symbols"] = candidate_mask.sum(axis=1) if not candidate_mask.empty else pd.Series(dtype=float)
    usable_counts = pd.DataFrame(0, index=candidate_mask.index, columns=candidate_mask.columns)
    complete_mask = candidate_mask.copy()
    if not available_factors:
        complete_mask.loc[:, :] = False

    factor_rows: list[dict[str, object]] = []
    for factor_name in active_factors:
        weight = float(factor_weights[factor_name])
        denominator_by_date = candidate_mask.sum(axis=1)
        if factor_name not in factor_frames:
            factor_rows.append(
                {
                    "factor": factor_name,
                    "status": "missing",
                    "weight": weight,
                    "candidate_observations": total_candidate_observations,
                    "available_observations": 0,
                    "coverage_ratio": 0.0 if total_candidate_observations else pd.NA,
                    "avg_daily_eligible_coverage": pd.NA,
                    "latest_eligible_coverage": pd.NA,
                    "min_daily_eligible_coverage": pd.NA,
                    "first_valid_date": None,
                    "last_valid_date": None,
                }
            )
            continue

        frame = factor_frames[factor_name].reindex(index=candidate_mask.index, columns=candidate_mask.columns)
        factor_available = frame.notna() & candidate_mask
        usable_counts = usable_counts.add(factor_available.astype(int), fill_value=0).astype(int)
        complete_mask = complete_mask & factor_available
        available_by_date = factor_available.sum(axis=1)
        daily_coverage = available_by_date.div(denominator_by_date.replace(0, pd.NA))
        valid_dates = factor_available.index[factor_available.any(axis=1)]
        available_observations = int(factor_available.sum().sum())
        factor_rows.append(
            {
                "factor": factor_name,
                "status": "available",
                "weight": weight,
                "candidate_observations": total_candidate_observations,
                "available_observations": available_observations,
                "coverage_ratio": available_observations / total_candidate_observations if total_candidate_observations else pd.NA,
                "avg_daily_eligible_coverage": float(daily_coverage.mean(skipna=True)) if daily_coverage.notna().any() else pd.NA,
                "latest_eligible_coverage": latest_non_missing(daily_coverage),
                "min_daily_eligible_coverage": float(daily_coverage.min(skipna=True)) if daily_coverage.notna().any() else pd.NA,
                "first_valid_date": pd.Timestamp(valid_dates[0]).date().isoformat() if len(valid_dates) else None,
                "last_valid_date": pd.Timestamp(valid_dates[-1]).date().isoformat() if len(valid_dates) else None,
            }
        )

    daily["scored_symbols"] = ((usable_counts > 0) & candidate_mask).sum(axis=1) if not candidate_mask.empty else pd.Series(dtype=float)
    daily["complete_factor_symbols"] = complete_mask.sum(axis=1) if not candidate_mask.empty else pd.Series(dtype=float)
    daily["zero_usable_factor_symbols"] = daily["eligible_symbols"] - daily["scored_symbols"]
    daily["avg_usable_factors_per_eligible"] = usable_counts.where(candidate_mask).sum(axis=1).div(
        daily["eligible_symbols"].replace(0, pd.NA)
    )
    factor_count = len(available_factors)
    daily["avg_factor_coverage_ratio"] = (
        daily["avg_usable_factors_per_eligible"] / factor_count if factor_count else pd.NA
    )
    daily.index = daily.index.map(lambda value: pd.Timestamp(value).date().isoformat())
    daily.index.name = "Date"

    factor_detail = pd.DataFrame(factor_rows)
    available_detail = factor_detail.loc[factor_detail["status"] == "available"] if not factor_detail.empty else pd.DataFrame()
    worst_factor = None
    if not available_detail.empty and available_detail["coverage_ratio"].notna().any():
        worst_factor = str(available_detail.sort_values("coverage_ratio").iloc[0]["factor"])

    summary = {
        "configured_factors": len(active_factors),
        "available_factors": len(available_factors),
        "missing_factors": len(missing_factors),
        "missing_factor_names": ";".join(missing_factors),
        "dates": int(len(daily)),
        "universe_symbols": int(candidate_mask.shape[1]) if not candidate_mask.empty else 0,
        "candidate_observations": total_candidate_observations,
        "avg_eligible_symbols": float(daily["eligible_symbols"].mean()) if not daily.empty else pd.NA,
        "avg_scored_symbols": float(daily["scored_symbols"].mean()) if not daily.empty else pd.NA,
        "avg_complete_factor_symbols": float(daily["complete_factor_symbols"].mean()) if not daily.empty else pd.NA,
        "latest_scored_symbols": int(daily["scored_symbols"].iloc[-1]) if not daily.empty else 0,
        "latest_complete_factor_symbols": int(daily["complete_factor_symbols"].iloc[-1]) if not daily.empty else 0,
        "avg_zero_usable_factor_symbols": float(daily["zero_usable_factor_symbols"].mean()) if not daily.empty else pd.NA,
        "avg_factor_coverage_ratio": float(daily["avg_factor_coverage_ratio"].mean(skipna=True))
        if not daily.empty and daily["avg_factor_coverage_ratio"].notna().any()
        else pd.NA,
        "min_factor_coverage_ratio": float(available_detail["coverage_ratio"].min(skipna=True))
        if not available_detail.empty and available_detail["coverage_ratio"].notna().any()
        else pd.NA,
        "worst_factor": worst_factor,
    }
    return summary, factor_detail, daily.reset_index()


def build_candidate_mask(factor_frames: dict[str, pd.DataFrame], eligible: pd.DataFrame | None) -> pd.DataFrame:
    if eligible is not None:
        return fill_bool_frame(eligible)
    if not factor_frames:
        return pd.DataFrame()
    index = pd.Index([])
    columns = pd.Index([])
    for frame in factor_frames.values():
        index = index.union(frame.index)
        columns = columns.union(frame.columns)
    return pd.DataFrame(True, index=pd.DatetimeIndex(index).sort_values(), columns=columns.sort_values())


def latest_non_missing(series: pd.Series) -> float | object:
    values = series.dropna()
    return float(values.iloc[-1]) if not values.empty else pd.NA
