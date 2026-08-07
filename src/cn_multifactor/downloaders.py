from __future__ import annotations

from pathlib import Path
from time import sleep
from typing import Iterable, Sequence

import re

import pandas as pd

from .data import (
    clean_normalized_daily_status,
    find_symbol_csv,
    normalize_daily_status_frame,
    normalize_fundamentals_frame,
    read_price_csv,
)
from .pandas_utils import fill_bool_frame, fill_bool_series
from .universe import infer_board, normalize_symbol, unique_symbols


INDEX_SOURCE_SYMBOLS = {
    "csi300": "000300",
    "csi500": "000905",
    "csi1000": "000852",
}

INDEX_PRICE_SYMBOLS = {
    "000300.SH": "sh000300",
    "000905.SH": "sh000905",
    "000852.SH": "sh000852",
    "000001.SH": "sh000001",
    "399001.SZ": "sz399001",
    "399006.SZ": "sz399006",
}

STANDARD_DAILY_STATUS_COLUMNS = ["Date", "code", "LimitUp", "LimitDown", "IsST", "Paused"]

FUNDAMENTAL_FACTOR_ALIASES = {
    "roe_ttm": ["净资产收益率", "净资产收益率(%)", "加权净资产收益率", "加权净资产收益率(%)", "roe", "roe_ttm"],
    "gross_margin_ttm": ["销售毛利率", "销售毛利率(%)", "毛利率", "gross_margin", "gross_margin_ttm"],
    "net_margin": ["销售净利率", "销售净利率(%)", "净利率", "net_margin"],
    "revenue_growth": ["主营业务收入增长率", "主营业务收入增长率(%)", "营业收入增长率", "营业收入增长率(%)", "revenue_growth"],
    "net_profit_growth": ["净利润增长率", "净利润增长率(%)", "归属母公司股东的净利润增长率", "归母净利润增长率", "net_profit_growth"],
    "asset_growth": ["总资产增长率", "总资产增长率(%)", "资产总计增长率", "asset_growth"],
    "debt_to_assets": ["资产负债率", "资产负债率(%)", "debt_to_assets"],
    "eps": ["基本每股收益", "每股收益", "摊薄每股收益", "摊薄每股收益(元)", "eps"],
    "book_value_per_share": ["每股净资产", "每股净资产_调整后", "每股净资产_调整后(元)", "book_value_per_share"],
    "operating_cash_flow_ps": ["每股经营性现金流", "每股经营性现金流(元)", "operating_cash_flow_ps"],
}

DISCLOSURE_DEFAULT_CATEGORIES = ["年报", "半年报", "一季报", "三季报"]

VALUATION_FACTOR_ALIASES = {
    "pe": ["pe", "市盈率", "市盈率_静", "市盈率(静)", "静态市盈率"],
    "pe_ttm": ["pe_ttm", "市盈率ttm", "市盈率_ttm", "市盈率(TTM)", "TTM(滚动)市盈率"],
    "pb": ["pb", "市净率"],
    "ps": ["ps", "市销率", "市销率_静", "静态市销率"],
    "ps_ttm": ["ps_ttm", "市销率ttm", "市销率_ttm", "市销率(TTM)"],
    "dividend_yield": ["dv_ratio", "股息率", "静态股息率", "dividend_yield"],
    "dividend_yield_ttm": ["dv_ttm", "股息率ttm", "股息率_ttm", "股息率(TTM)", "dividend_yield_ttm"],
    "total_market_cap": ["total_mv", "总市值", "总市值(元)", "总市值_元", "market_cap", "total_market_cap"],
    "float_market_cap": ["流通市值", "流通市值(元)", "float_mv", "float_market_cap"],
}


def require_akshare():
    try:
        import akshare as ak
    except ImportError as exc:
        raise ImportError(
            "AkShare is required for live A-share downloads. "
            "Install it with: pip install akshare"
        ) from exc
    return ak


def download_index_constituents(source: str) -> pd.DataFrame:
    ak = require_akshare()
    source_key = source.lower()
    symbol = INDEX_SOURCE_SYMBOLS.get(source_key, source)
    frame = ak.index_stock_cons(symbol=symbol)
    symbol_col = find_column(frame, ["品种代码", "成分券代码", "代码", "symbol", "Symbol"])
    name_col = find_column(frame, ["品种名称", "成分券名称", "名称", "name", "Name"], required=False)
    out = pd.DataFrame({"symbol": frame[symbol_col].map(normalize_symbol)})
    if name_col:
        out["name"] = frame[name_col].astype(str)
    return out.dropna(subset=["symbol"]).drop_duplicates("symbol").sort_values("symbol")


def download_index_weights(source: str, normalize: bool = True) -> pd.DataFrame:
    ak = require_akshare()
    source_key = source.lower()
    symbol = INDEX_SOURCE_SYMBOLS.get(source_key, source)
    raw = ak.index_stock_cons_weight_csindex(symbol=symbol)
    return normalize_index_weight_frame(raw, normalize=normalize)


def normalize_index_weight_frame(frame: pd.DataFrame, normalize: bool = True) -> pd.DataFrame:
    date_col = find_column(frame, ["日期", "Date", "date", "trade_date"])
    symbol_col = find_column(frame, ["成分券代码", "品种代码", "代码", "symbol", "Symbol", "code", "Code"])
    weight_col = find_column(frame, ["权重", "weight", "Weight", "index_weight", "IndexWeight", "w", "W"])
    name_col = find_column(frame, ["成分券名称", "品种名称", "名称", "name", "Name"], required=False)
    index_col = find_column(frame, ["指数代码", "index_code", "IndexCode"], required=False)

    weights = pd.to_numeric(frame[weight_col], errors="coerce")
    weight_sum_by_date = weights.groupby(pd.to_datetime(frame[date_col], errors="coerce")).transform("sum")
    if str(weight_col) == "权重" or weight_sum_by_date.dropna().gt(1.5).any():
        weights = weights / 100.0

    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "symbol": frame[symbol_col].map(normalize_symbol),
            "weight": weights,
        }
    )
    if index_col:
        out["index_code"] = frame[index_col].astype(str)
    if name_col:
        out["name"] = frame[name_col].astype(str)

    out = out.dropna(subset=["Date", "symbol", "weight"])
    out["weight"] = out["weight"].clip(lower=0.0)
    if normalize:
        row_sum = out.groupby("Date")["weight"].transform("sum").replace(0.0, pd.NA)
        out["weight"] = out["weight"].div(row_sum).fillna(0.0)
    return out.sort_values(["Date", "symbol"]).reset_index(drop=True)


def download_price_history(
    symbol: str,
    start: str,
    end: str,
    adjust: str = "qfq",
) -> pd.DataFrame:
    ak = require_akshare()
    clean = normalize_symbol(symbol)
    start_date = compact_date(start)
    end_date = compact_date(end)
    if clean in INDEX_PRICE_SYMBOLS:
        raw = ak.stock_zh_index_daily_em(symbol=INDEX_PRICE_SYMBOLS[clean])
        out = normalize_index_history(raw)
    else:
        raw = ak.stock_zh_a_hist(
            symbol=clean.split(".")[0],
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
        out = normalize_stock_history(raw)
    out = out.loc[(out["Date"] >= pd.Timestamp(start)) & (out["Date"] <= pd.Timestamp(end))]
    return out.sort_values("Date")


def download_prices_to_csv(
    symbols: Iterable[str],
    out_dir: str | Path,
    start: str,
    end: str,
    adjust: str = "qfq",
    sleep_seconds: float = 0.0,
) -> dict[str, Path]:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for symbol in unique_symbols(symbols):
        frame = download_price_history(symbol, start=start, end=end, adjust=adjust)
        file_path = path / f"{symbol}.csv"
        frame.to_csv(file_path, index=False)
        saved[symbol] = file_path
        if sleep_seconds > 0:
            sleep(sleep_seconds)
    return saved


def download_limit_pool_daily_status(
    date: str,
    symbols: Iterable[str] | None = None,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    ak = require_akshare()
    date_value = pd.Timestamp(date)
    date_key = date_value.strftime("%Y%m%d")
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    for func_name, side in [("stock_zt_pool_em", "up"), ("stock_zt_pool_dtgc_em", "down")]:
        func = getattr(ak, func_name, None)
        if func is None:
            message = f"AkShare does not expose {func_name}."
            if fail_fast:
                raise AttributeError(message)
            errors.append(message)
            continue
        try:
            raw = func(date=date_key)
        except Exception as exc:
            message = f"{func_name}({date_key}) failed: {exc}"
            if fail_fast:
                raise RuntimeError(message) from exc
            errors.append(message)
            continue
        frames.append(normalize_limit_pool_frame(raw, date=date_value, side=side, symbols=symbols))
    return combine_daily_status_frames(frames), errors


def download_current_st_daily_status(
    date: str | None = None,
    symbols: Iterable[str] | None = None,
) -> pd.DataFrame:
    ak = require_akshare()
    raw = ak.stock_zh_a_st_em()
    date_value = pd.Timestamp(date).normalize() if date else pd.Timestamp.today().normalize()
    return normalize_daily_status_snapshot(raw, date=date_value, symbols=symbols, is_st=True)


def download_spot_daily_status(
    date: str | None = None,
    symbols: Iterable[str] | None = None,
    include_normal_days: bool = False,
) -> pd.DataFrame:
    ak = require_akshare()
    raw = ak.stock_zh_a_spot_em()
    date_value = pd.Timestamp(date).normalize() if date else pd.Timestamp.today().normalize()
    work = raw.copy()
    name_col = find_column(work, ["名称", "股票简称", "name", "Name"], required=False)
    volume_col = find_column(work, ["成交量", "volume", "Volume"], required=False)
    if name_col is not None and "IsST" not in work.columns:
        work["IsST"] = work[name_col].map(is_st_name)
    if volume_col is not None and "Paused" not in work.columns:
        work["Paused"] = pd.to_numeric(work[volume_col], errors="coerce").fillna(0.0) <= 0.0
    normalized = normalize_daily_status_snapshot(work, date=date_value, symbols=symbols)
    if include_normal_days:
        return normalized
    flags = fill_bool_frame(normalized[["IsST", "Paused"]]).any(axis=1)
    return normalized.loc[flags].reset_index(drop=True)


def download_daily_status_to_csv(
    symbols: Iterable[str],
    out_path: str | Path,
    start: str,
    end: str,
    price_dir: str | Path | None = None,
    include_price_derived: bool = True,
    include_limit_pools: bool = False,
    include_current_st: bool = False,
    include_spot: bool = False,
    include_normal_days: bool = False,
    sleep_seconds: float = 0.0,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    clean_symbols = unique_symbols(symbols)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    status_dates = status_download_dates(start=start, end=end, price_dir=price_dir, symbols=clean_symbols)

    if include_price_derived:
        if price_dir is None:
            raise ValueError("price_dir is required when include_price_derived=True.")
        frames.append(
            derive_daily_status_from_price_csvs(
                price_dir=price_dir,
                symbols=clean_symbols,
                start=start,
                end=end,
                include_normal_days=include_normal_days,
            )
        )

    if include_limit_pools:
        for date in status_dates:
            frame, date_errors = download_limit_pool_daily_status(date=str(date.date()), symbols=clean_symbols, fail_fast=fail_fast)
            frames.append(frame)
            errors.extend(date_errors)
            if sleep_seconds > 0:
                sleep(sleep_seconds)

    if include_current_st:
        frames.append(download_current_st_daily_status(date=end, symbols=clean_symbols))

    if include_spot:
        frames.append(download_spot_daily_status(date=end, symbols=clean_symbols, include_normal_days=include_normal_days))

    normalized = combine_daily_status_frames(frames)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(path, index=False)
    return normalized, errors


def normalize_limit_pool_frame(
    frame: pd.DataFrame,
    date: str | pd.Timestamp,
    side: str,
    symbols: Iterable[str] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return empty_daily_status_frame()
    target = "LimitUp" if side == "up" else "LimitDown"
    price_aliases = ["涨停价", "最新价", "最新", "收盘价", "close", "Close"] if side == "up" else ["跌停价", "最新价", "最新", "收盘价", "close", "Close"]
    price_col = find_column(frame, [target, *price_aliases], required=False)
    if price_col is None:
        return empty_daily_status_frame()
    work = frame.copy()
    work[target] = pd.to_numeric(work[price_col], errors="coerce")
    return normalize_daily_status_snapshot(work, date=date, symbols=symbols)


def normalize_daily_status_snapshot(
    frame: pd.DataFrame,
    date: str | pd.Timestamp,
    symbols: Iterable[str] | None = None,
    is_st: bool | None = None,
    paused: bool | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return empty_daily_status_frame()
    work = frame.copy()
    if find_column(work, ["Date", "date", "trade_date", "TradeDate", "日期"], required=False) is None:
        work["Date"] = pd.Timestamp(date).strftime("%Y-%m-%d")
    symbol_col = find_column(work, ["symbol", "Symbol", "ticker", "Ticker", "code", "Code", "代码", "股票代码", "证券代码"], required=False)
    if symbol_col is None:
        raise ValueError(f"Daily status snapshot needs a symbol/code column; available: {list(work.columns)}")
    if symbol_col not in {"symbol", "Symbol", "ticker", "Ticker", "code", "Code", "股票代码", "证券代码"}:
        work["code"] = work[symbol_col]
    name_col = find_column(work, ["名称", "股票简称", "name", "Name"], required=False)
    if is_st is not None:
        work["IsST"] = is_st
    elif name_col is not None and find_column(work, ["IsST", "is_st", "isst", "ST", "是否ST", "风险警示"], required=False) is None:
        work["IsST"] = work[name_col].map(is_st_name)
    if paused is not None:
        work["Paused"] = paused
    normalized = normalize_daily_status_frame(work)
    return filter_daily_status_symbols(normalized, symbols)


def derive_daily_status_from_price_csvs(
    price_dir: str | Path,
    symbols: Iterable[str],
    start: str | None = None,
    end: str | None = None,
    include_normal_days: bool = False,
) -> pd.DataFrame:
    price_path = Path(price_dir)
    rows: list[dict[str, object]] = []
    frames: dict[str, pd.DataFrame] = {}
    for symbol in unique_symbols(symbols):
        path = find_symbol_csv(price_path, symbol)
        if path is None:
            continue
        frame = read_price_csv(path, start=start, end=end)
        if not frame.empty:
            frames[symbol] = frame
    if not frames:
        return empty_daily_status_frame()

    calendar = pd.Index(sorted(set().union(*[set(frame.index) for frame in frames.values()])))
    if start:
        calendar = calendar[calendar >= pd.Timestamp(start)]
    if end:
        calendar = calendar[calendar <= pd.Timestamp(end)]

    for symbol, frame in frames.items():
        symbol_dates = pd.Index(frame.index)
        if symbol_dates.empty:
            continue
        active_calendar = calendar[(calendar >= symbol_dates.min()) & (calendar <= symbol_dates.max())]
        paused_by_volume = frame["volume"].reindex(active_calendar).fillna(0.0) <= 0.0
        missing_trade = ~active_calendar.isin(symbol_dates)
        paused = pd.Series(missing_trade, index=active_calendar) | paused_by_volume.astype(bool)
        if "paused" in frame.columns:
            paused = paused | fill_bool_series(frame["paused"].reindex(active_calendar))
        for date, is_paused in paused.items():
            if include_normal_days or bool(is_paused):
                rows.append({"Date": date, "code": symbol, "Paused": bool(is_paused)})
    if not rows:
        return empty_daily_status_frame()
    return clean_normalized_daily_status(pd.DataFrame(rows))


def status_download_dates(
    start: str,
    end: str,
    price_dir: str | Path | None = None,
    symbols: Sequence[str] | None = None,
) -> list[pd.Timestamp]:
    if price_dir is not None and symbols:
        dates: set[pd.Timestamp] = set()
        price_path = Path(price_dir)
        for symbol in symbols:
            path = find_symbol_csv(price_path, symbol)
            if path is None:
                continue
            frame = read_price_csv(path, start=start, end=end)
            dates.update(pd.Timestamp(date).normalize() for date in frame.index)
        if dates:
            return sorted(dates)
    return [pd.Timestamp(date) for date in pd.bdate_range(start=start, end=end)]


def combine_daily_status_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    if not usable:
        return empty_daily_status_frame()
    combined = clean_normalized_daily_status(pd.concat(usable, ignore_index=True))
    if combined.empty:
        return combined
    combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
    rows = []
    for (date, symbol), group in combined.groupby(["Date", "code"], sort=True):
        row = {"Date": date, "code": symbol}
        for column in ["LimitUp", "LimitDown", "IsST", "Paused"]:
            values = group[column].dropna()
            row[column] = values.iloc[-1] if not values.empty else pd.NA
        rows.append(row)
    return clean_normalized_daily_status(pd.DataFrame(rows))


def filter_daily_status_symbols(frame: pd.DataFrame, symbols: Iterable[str] | None) -> pd.DataFrame:
    if symbols is None:
        return frame
    wanted = set(unique_symbols(symbols))
    if not wanted or frame.empty:
        return frame
    return frame.loc[frame["code"].isin(wanted)].reset_index(drop=True)


def empty_daily_status_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=STANDARD_DAILY_STATUS_COLUMNS)


def is_st_name(value: object) -> bool:
    text = str(value).upper().replace(" ", "")
    return "ST" in text or "风险警示" in text


def download_symbol_fundamentals(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    factor_columns: Iterable[str] | None = None,
    include_announcements: bool = True,
    disclosure_categories: Iterable[str] | None = None,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    ak = require_akshare()
    clean = normalize_symbol(symbol)
    code = clean.split(".")[0]
    errors: list[str] = []

    try:
        raw_financials = call_financial_indicator_api(ak, code)
    except Exception as exc:
        message = f"financial indicator download failed for {clean}: {exc}"
        if fail_fast:
            raise RuntimeError(message) from exc
        return empty_fundamentals_frame(factor_columns), [message]

    financials = normalize_financial_indicator_frame(raw_financials, symbol=clean, factor_columns=factor_columns)
    if financials.empty:
        return financials, errors

    if include_announcements:
        try:
            announcements = download_disclosure_reports(
                ak,
                symbol=clean,
                start=start,
                end=end,
                categories=disclosure_categories or DISCLOSURE_DEFAULT_CATEGORIES,
            )
            financials = merge_fundamentals_with_announcements(financials, announcements)
        except Exception as exc:
            message = f"announcement download failed for {clean}: {exc}"
            if fail_fast:
                raise RuntimeError(message) from exc
            errors.append(message)

    financials["Date"] = pd.to_datetime(financials["Date"], errors="coerce")
    if start:
        financials = financials.loc[financials["Date"] >= pd.Timestamp(start)]
    if end:
        financials = financials.loc[financials["Date"] <= pd.Timestamp(end)]
    financials["Date"] = financials["Date"].dt.strftime("%Y-%m-%d")
    if "AnnounceDate" in financials.columns:
        financials["AnnounceDate"] = pd.to_datetime(financials["AnnounceDate"], errors="coerce").dt.strftime("%Y-%m-%d")
    return financials.reset_index(drop=True), errors


def download_fundamentals_to_csv(
    symbols: Iterable[str],
    out_path: str | Path,
    start: str | None = None,
    end: str | None = None,
    factor_columns: Iterable[str] | None = None,
    include_announcements: bool = True,
    disclosure_categories: Iterable[str] | None = None,
    sleep_seconds: float = 0.0,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    selected_factors = [str(column).strip() for column in factor_columns or [] if str(column).strip()] or None
    for symbol in unique_symbols(symbols):
        frame, symbol_errors = download_symbol_fundamentals(
            symbol=symbol,
            start=start,
            end=end,
            factor_columns=selected_factors,
            include_announcements=include_announcements,
            disclosure_categories=disclosure_categories,
            fail_fast=fail_fast,
        )
        if not frame.empty:
            frames.append(frame)
        errors.extend(symbol_errors)
        if sleep_seconds > 0:
            sleep(sleep_seconds)

    if frames:
        out = normalize_fundamentals_frame(pd.concat(frames, ignore_index=True), factor_columns=selected_factors)
    else:
        out = empty_fundamentals_frame(selected_factors)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out, errors


def call_financial_indicator_api(ak, code: str) -> pd.DataFrame:
    candidates = ["stock_financial_analysis_indicator", "stock_financial_analysis_indicator_em"]
    for func_name in candidates:
        func = getattr(ak, func_name, None)
        if func is None:
            continue
        errors: list[Exception] = []
        for kwargs in [{"symbol": code}, {"stock": code}]:
            try:
                return func(**kwargs)
            except TypeError as exc:
                errors.append(exc)
                continue
        if errors:
            raise errors[-1]
    raise AttributeError("AkShare does not expose stock_financial_analysis_indicator.")


def download_disclosure_reports(
    ak,
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    categories: Iterable[str] = DISCLOSURE_DEFAULT_CATEGORIES,
) -> pd.DataFrame:
    clean = normalize_symbol(symbol)
    code = clean.split(".")[0]
    frames: list[pd.DataFrame] = []
    start_key = compact_date(start or "1990-01-01")
    end_key = compact_date(end or pd.Timestamp.today().date().isoformat())
    for category in categories:
        raw = call_disclosure_report_api(ak, code=code, category=str(category), start_date=start_key, end_date=end_key)
        normalized = normalize_disclosure_report_frame(raw, symbol=clean)
        if not normalized.empty:
            frames.append(normalized)
    if not frames:
        return pd.DataFrame(columns=["Date", "Ticker", "AnnounceDate"])
    combined = pd.concat(frames, ignore_index=True)
    combined["AnnounceDate"] = pd.to_datetime(combined["AnnounceDate"], errors="coerce")
    return (
        combined.dropna(subset=["Date", "Ticker", "AnnounceDate"])
        .sort_values(["Date", "Ticker", "AnnounceDate"])
        .drop_duplicates(["Date", "Ticker"], keep="first")
        .reset_index(drop=True)
    )


def call_disclosure_report_api(ak, code: str, category: str, start_date: str, end_date: str) -> pd.DataFrame:
    func = getattr(ak, "stock_zh_a_disclosure_report_cninfo", None)
    if func is None:
        raise AttributeError("AkShare does not expose stock_zh_a_disclosure_report_cninfo.")
    attempts = [
        {"symbol": code, "market": "沪深京", "category": category, "start_date": start_date, "end_date": end_date},
        {"symbol": code, "market": "沪深", "category": category, "start_date": start_date, "end_date": end_date},
        {"symbol": code, "category": category, "start_date": start_date, "end_date": end_date},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        try:
            return func(**kwargs)
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError("Could not call stock_zh_a_disclosure_report_cninfo.")


def normalize_financial_indicator_frame(
    frame: pd.DataFrame,
    symbol: str,
    factor_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return empty_fundamentals_frame(factor_columns)
    date_col = find_column(frame, ["Date", "date", "日期", "报告期", "报告日期"], required=True)
    selected = {str(column).strip() for column in factor_columns or [] if str(column).strip()}
    work = pd.DataFrame(
        {
            "Date": parse_report_date_series(frame[date_col]),
            "Ticker": normalize_symbol(symbol),
            "AnnounceDate": pd.NaT,
        }
    )
    factor_names: list[str] = []
    for column in frame.columns:
        if column == date_col:
            continue
        factor_name = canonical_fundamental_factor_name(column)
        if not factor_name:
            continue
        if selected and factor_name not in selected and str(column).strip() not in selected:
            continue
        values = clean_numeric_series(frame[column])
        if is_percent_factor_column(column):
            values = values / 100.0
        work[factor_name] = values
        factor_names.append(factor_name)

    if not factor_names:
        return empty_fundamentals_frame(factor_columns)
    return normalize_fundamentals_frame(work, factor_columns=sorted(set(factor_names)))


def normalize_disclosure_report_frame(frame: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "AnnounceDate"])
    date_col = find_column(frame, ["公告时间", "公告日期", "披露日期", "AnnounceDate", "announcement_date", "date", "Date"], required=True)
    title_col = find_column(frame, ["公告标题", "标题", "title", "Title"], required=True)
    symbol_col = find_column(frame, ["代码", "股票代码", "证券代码", "symbol", "Symbol", "code", "Code"], required=False)

    if symbol_col is not None:
        tickers = frame[symbol_col].map(normalize_symbol)
    else:
        tickers = pd.Series(normalize_symbol(symbol), index=frame.index)
    out = pd.DataFrame(
        {
            "Date": frame[title_col].map(parse_report_period_from_title),
            "Ticker": tickers,
            "AnnounceDate": pd.to_datetime(frame[date_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["Date", "Ticker", "AnnounceDate"])
    out = out.loc[out["Ticker"] != ""]
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["AnnounceDate"] = out["AnnounceDate"].dt.strftime("%Y-%m-%d")
    return out.sort_values(["Date", "Ticker", "AnnounceDate"]).drop_duplicates(["Date", "Ticker"], keep="first").reset_index(drop=True)


def merge_fundamentals_with_announcements(financials: pd.DataFrame, announcements: pd.DataFrame) -> pd.DataFrame:
    if financials.empty or announcements.empty:
        return financials
    left = financials.copy()
    left["Date"] = pd.to_datetime(left["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    right = announcements.copy()
    right["Date"] = pd.to_datetime(right["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    right["AnnounceDate"] = pd.to_datetime(right["AnnounceDate"], errors="coerce").dt.strftime("%Y-%m-%d")
    merged = left.merge(right[["Date", "Ticker", "AnnounceDate"]], on=["Date", "Ticker"], how="left", suffixes=("", "_matched"))
    raw = pd.to_datetime(merged.get("AnnounceDate"), errors="coerce")
    matched = pd.to_datetime(merged.get("AnnounceDate_matched"), errors="coerce")
    merged["AnnounceDate"] = raw.fillna(matched).dt.strftime("%Y-%m-%d")
    return merged.drop(columns=[column for column in ["AnnounceDate_matched"] if column in merged.columns])


def parse_report_period_from_title(title: object) -> pd.Timestamp | pd.NaT:
    text = str(title)
    match = re.search(r"(20\d{2}|19\d{2})", text)
    if match is None:
        return pd.NaT
    year = int(match.group(1))
    if re.search(r"(第一季度|一季报|1季度|第1季度)", text):
        return pd.Timestamp(year=year, month=3, day=31)
    if re.search(r"(半年度|半年报|中期报告)", text):
        return pd.Timestamp(year=year, month=6, day=30)
    if re.search(r"(第三季度|三季报|3季度|第3季度)", text):
        return pd.Timestamp(year=year, month=9, day=30)
    if re.search(r"(年度报告|年报)", text):
        return pd.Timestamp(year=year, month=12, day=31)
    return pd.NaT


def parse_report_date_series(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, errors="coerce")
    compact = text.str.extract(r"^(\d{8})$", expand=False)
    compact_parsed = pd.to_datetime(compact, format="%Y%m%d", errors="coerce")
    return parsed.fillna(compact_parsed)


def clean_numeric_series(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
    text = text.replace({"": pd.NA, "--": pd.NA, "nan": pd.NA, "None": pd.NA})
    return pd.to_numeric(text, errors="coerce")


def canonical_fundamental_factor_name(column: object) -> str:
    normalized = normalize_factor_key(column)
    for factor, aliases in FUNDAMENTAL_FACTOR_ALIASES.items():
        if normalized == normalize_factor_key(factor):
            return factor
        for alias in aliases:
            if normalized == normalize_factor_key(alias):
                return factor
    return ""


def normalize_factor_key(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", str(value)).lower()


def is_percent_factor_column(column: object) -> bool:
    text = str(column)
    return "%" in text or "率" in text or "增长" in text


def empty_fundamentals_frame(factor_columns: Iterable[str] | None = None) -> pd.DataFrame:
    factors = [str(column).strip() for column in factor_columns or [] if str(column).strip()]
    return pd.DataFrame(columns=["Date", "Ticker", "AnnounceDate", *factors])


def download_symbol_valuation(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    factor_columns: Iterable[str] | None = None,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    ak = require_akshare()
    clean = normalize_symbol(symbol)
    code = clean.split(".")[0]
    try:
        raw = call_valuation_api(ak, code)
    except Exception as exc:
        message = f"valuation download failed for {clean}: {exc}"
        if fail_fast:
            raise RuntimeError(message) from exc
        return empty_fundamentals_frame(factor_columns), [message]

    normalized = normalize_valuation_frame(raw, symbol=clean, factor_columns=factor_columns)
    if normalized.empty:
        return normalized, []
    normalized["Date"] = pd.to_datetime(normalized["Date"], errors="coerce")
    if start:
        normalized = normalized.loc[normalized["Date"] >= pd.Timestamp(start)]
    if end:
        normalized = normalized.loc[normalized["Date"] <= pd.Timestamp(end)]
    normalized["Date"] = normalized["Date"].dt.strftime("%Y-%m-%d")
    normalized["AnnounceDate"] = pd.to_datetime(normalized["AnnounceDate"], errors="coerce").dt.strftime("%Y-%m-%d")
    return normalized.reset_index(drop=True), []


def download_valuation_to_csv(
    symbols: Iterable[str],
    out_path: str | Path,
    start: str | None = None,
    end: str | None = None,
    factor_columns: Iterable[str] | None = None,
    sleep_seconds: float = 0.0,
    fail_fast: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    selected_factors = [str(column).strip() for column in factor_columns or [] if str(column).strip()] or None
    for symbol in unique_symbols(symbols):
        frame, symbol_errors = download_symbol_valuation(
            symbol=symbol,
            start=start,
            end=end,
            factor_columns=selected_factors,
            fail_fast=fail_fast,
        )
        if not frame.empty:
            frames.append(frame)
        errors.extend(symbol_errors)
        if sleep_seconds > 0:
            sleep(sleep_seconds)

    if frames:
        out = normalize_fundamentals_frame(pd.concat(frames, ignore_index=True), factor_columns=selected_factors)
    else:
        out = empty_fundamentals_frame(selected_factors)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out, errors


def call_valuation_api(ak, code: str) -> pd.DataFrame:
    candidates = ["stock_a_lg_indicator", "stock_a_indicator_lg"]
    for func_name in candidates:
        func = getattr(ak, func_name, None)
        if func is None:
            continue
        errors: list[Exception] = []
        for kwargs in [{"symbol": code}, {"stock": code}]:
            try:
                return func(**kwargs)
            except TypeError as exc:
                errors.append(exc)
                continue
        if errors:
            raise errors[-1]
    raise AttributeError("AkShare does not expose stock_a_lg_indicator.")


def normalize_valuation_frame(
    frame: pd.DataFrame,
    symbol: str | None = None,
    factor_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return empty_fundamentals_frame(factor_columns)
    date_col = find_column(frame, ["Date", "date", "trade_date", "TradeDate", "日期"], required=True)
    symbol_col = find_column(frame, ["symbol", "Symbol", "ticker", "Ticker", "code", "Code", "股票代码", "证券代码"], required=False)
    if symbol_col is None and not symbol:
        raise ValueError("Valuation data needs a symbol/code column or an explicit symbol argument.")
    selected = {str(column).strip() for column in factor_columns or [] if str(column).strip()}
    needed_source_factors = set(selected)
    if "earnings_yield" in selected:
        needed_source_factors.update({"pe_ttm", "pe"})
    if "bp" in selected:
        needed_source_factors.add("pb")
    tickers = frame[symbol_col].map(normalize_symbol) if symbol_col is not None else pd.Series(normalize_symbol(symbol), index=frame.index)
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "Ticker": tickers,
        }
    )
    out["AnnounceDate"] = out["Date"]
    factor_names: list[str] = []
    for column in frame.columns:
        if column in {date_col, symbol_col}:
            continue
        factor_name = canonical_valuation_factor_name(column)
        if not factor_name:
            continue
        if selected and factor_name not in needed_source_factors and str(column).strip() not in selected:
            continue
        values = clean_numeric_series(frame[column])
        if factor_name in {"dividend_yield", "dividend_yield_ttm"}:
            values = normalize_possible_percent_ratio(values)
        out[factor_name] = values
        factor_names.append(factor_name)

    if "earnings_yield" not in out.columns and (not selected or "earnings_yield" in selected):
        pe_source = out["pe_ttm"] if "pe_ttm" in out.columns else out.get("pe")
        if pe_source is not None:
            out["earnings_yield"] = reciprocal_positive(pe_source)
            factor_names.append("earnings_yield")
    if "bp" not in out.columns and (not selected or "bp" in selected):
        if "pb" in out.columns:
            out["bp"] = reciprocal_positive(out["pb"])
            factor_names.append("bp")

    factor_names = sorted(set(factor_names))
    if selected:
        factor_names = [name for name in sorted(selected) if name in out.columns]
    if not factor_names:
        return empty_fundamentals_frame(factor_columns)
    return normalize_fundamentals_frame(out, factor_columns=factor_names)


def merge_fundamentals_and_valuation(
    fundamentals: pd.DataFrame,
    valuation: pd.DataFrame,
    factor_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    selected_factors = [str(column).strip() for column in factor_columns or [] if str(column).strip()] or None
    if fundamentals is not None and not fundamentals.empty:
        frames.append(normalize_fundamentals_frame(fundamentals))
    if valuation is not None and not valuation.empty:
        frames.append(normalize_fundamentals_frame(valuation))
    if not frames:
        return empty_fundamentals_frame(selected_factors)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return normalize_fundamentals_frame(combined, factor_columns=selected_factors)


def merge_fundamentals_and_valuation_csv(
    fundamentals_path: str | Path,
    valuation_path: str | Path,
    out_path: str | Path,
    factor_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    fundamentals = pd.read_csv(fundamentals_path, dtype=str)
    valuation = pd.read_csv(valuation_path, dtype=str)
    combined = merge_fundamentals_and_valuation(fundamentals, valuation, factor_columns=factor_columns)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    return combined


def canonical_valuation_factor_name(column: object) -> str:
    normalized = normalize_factor_key(column)
    for factor, aliases in VALUATION_FACTOR_ALIASES.items():
        if normalized == normalize_factor_key(factor):
            return factor
        for alias in aliases:
            if normalized == normalize_factor_key(alias):
                return factor
    return ""


def normalize_possible_percent_ratio(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    non_missing = numeric.dropna()
    if non_missing.empty:
        return numeric
    if non_missing.abs().quantile(0.75) > 1.0:
        return numeric / 100.0
    return numeric


def reciprocal_positive(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return 1.0 / numeric.where(numeric > 0.0)


def download_metadata(symbols: Iterable[str], sleep_seconds: float = 0.0) -> pd.DataFrame:
    ak = require_akshare()
    rows = []
    for symbol in unique_symbols(symbols):
        code = symbol.split(".")[0]
        row = {"symbol": symbol, "name": "", "industry": "Unknown", "board": infer_board(symbol)}
        try:
            info = ak.stock_individual_info_em(symbol=code)
            item_col = find_column(info, ["item", "项目"], required=False)
            value_col = find_column(info, ["value", "值"], required=False)
            if item_col and value_col:
                mapping = dict(zip(info[item_col].astype(str), info[value_col].astype(str)))
                row["name"] = mapping.get("股票简称", mapping.get("名称", ""))
                row["industry"] = mapping.get("行业", mapping.get("所属行业", "Unknown"))
        except Exception as exc:
            row["metadata_error"] = str(exc)
        rows.append(row)
        if sleep_seconds > 0:
            sleep(sleep_seconds)
    return pd.DataFrame(rows)


def normalize_stock_history(frame: pd.DataFrame) -> pd.DataFrame:
    columns = {str(col): str(col) for col in frame.columns}
    date_col = find_column(frame, ["日期", "date", "Date"])
    open_col = find_column(frame, ["开盘", "open", "Open"])
    close_col = find_column(frame, ["收盘", "close", "Close"])
    high_col = find_column(frame, ["最高", "high", "High"])
    low_col = find_column(frame, ["最低", "low", "Low"])
    volume_col = find_column(frame, ["成交量", "volume", "Volume"])
    amount_col = find_column(frame, ["成交额", "amount", "Amount"], required=False)

    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "Open": pd.to_numeric(frame[open_col], errors="coerce"),
            "High": pd.to_numeric(frame[high_col], errors="coerce"),
            "Low": pd.to_numeric(frame[low_col], errors="coerce"),
            "Close": pd.to_numeric(frame[close_col], errors="coerce"),
            "Volume": pd.to_numeric(frame[volume_col], errors="coerce"),
        }
    )
    out["Amount"] = pd.to_numeric(frame[amount_col], errors="coerce") if amount_col else out["Close"] * out["Volume"]
    out["PreClose"] = out["Close"].shift(1)
    out["LimitUp"] = pd.NA
    out["LimitDown"] = pd.NA
    out["IsST"] = False
    out["Paused"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0) <= 0.0
    return out.dropna(subset=["Date", "Open", "High", "Low", "Close"])


def normalize_index_history(frame: pd.DataFrame) -> pd.DataFrame:
    date_col = find_column(frame, ["date", "日期", "Date"])
    open_col = find_column(frame, ["open", "开盘", "Open"])
    close_col = find_column(frame, ["close", "收盘", "Close"])
    high_col = find_column(frame, ["high", "最高", "High"])
    low_col = find_column(frame, ["low", "最低", "Low"])
    volume_col = find_column(frame, ["volume", "成交量", "Volume"], required=False)
    amount_col = find_column(frame, ["amount", "成交额", "Amount"], required=False)
    close = pd.to_numeric(frame[close_col], errors="coerce")
    volume = pd.to_numeric(frame[volume_col], errors="coerce") if volume_col else 0.0
    amount = pd.to_numeric(frame[amount_col], errors="coerce") if amount_col else close * volume
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "Open": pd.to_numeric(frame[open_col], errors="coerce"),
            "High": pd.to_numeric(frame[high_col], errors="coerce"),
            "Low": pd.to_numeric(frame[low_col], errors="coerce"),
            "Close": close,
            "Volume": volume,
            "Amount": amount,
            "PreClose": close.shift(1),
            "LimitUp": pd.NA,
            "LimitDown": pd.NA,
            "IsST": False,
            "Paused": False,
        }
    )
    return out.dropna(subset=["Date", "Open", "High", "Low", "Close"])


def find_column(frame: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    by_lower = {str(col).lower(): str(col) for col in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    if required:
        raise ValueError(f"Could not find any of columns {candidates}; available: {list(frame.columns)}")
    return None


def compact_date(value: str) -> str:
    return pd.Timestamp(value).strftime("%Y%m%d")
