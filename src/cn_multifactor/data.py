from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .config import resolve_path
from .pandas_utils import fill_bool_frame, fill_bool_series
from .universe import load_universe_symbols, normalize_symbol, unique_symbols


DAILY_STATUS_SPECS = {
    "LimitUp": (["LimitUp", "limit_up", "limitup", "涨停价", "涨停"], "numeric"),
    "LimitDown": (["LimitDown", "limit_down", "limitdown", "跌停价", "跌停"], "numeric"),
    "IsST": (["IsST", "is_st", "isst", "ST", "是否ST", "风险警示"], "bool"),
    "Paused": (["Paused", "paused", "suspended", "停牌", "是否停牌"], "bool"),
}

FUNDAMENTAL_DATE_ALIASES = ["Date", "date", "report_date", "ReportDate", "报告期", "报告日期"]
FUNDAMENTAL_TICKER_ALIASES = ["Ticker", "ticker", "symbol", "Symbol", "code", "Code", "股票代码", "证券代码"]
FUNDAMENTAL_ANNOUNCE_DATE_ALIASES = [
    "AnnounceDate",
    "announce_date",
    "announcement_date",
    "AnnouncementDate",
    "publish_date",
    "disclosure_date",
    "公告日期",
    "公告日",
    "披露日期",
]


@dataclass
class MarketData:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    amount: pd.DataFrame
    pre_close: pd.DataFrame
    limit_up: pd.DataFrame
    limit_down: pd.DataFrame
    is_st: pd.DataFrame
    paused: pd.DataFrame

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def align(self) -> "MarketData":
        index = self.close.index
        columns = self.close.columns
        raw_close = self.close.reindex(index=index, columns=columns)
        close = raw_close.ffill()
        missing_trade = raw_close.isna() & close.notna()
        open_ = self.open.reindex(index=index, columns=columns).where(~missing_trade, close)
        high = self.high.reindex(index=index, columns=columns).where(~missing_trade, close)
        low = self.low.reindex(index=index, columns=columns).where(~missing_trade, close)
        volume = self.volume.reindex(index=index, columns=columns).where(~missing_trade, 0.0)
        amount = self.amount.reindex(index=index, columns=columns).where(~missing_trade, 0.0)
        paused = fill_bool_frame(self.paused.reindex(index=index, columns=columns)) | missing_trade
        return MarketData(
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            amount=amount,
            pre_close=self.pre_close.reindex(index=index, columns=columns).where(~missing_trade, close.shift(1)),
            limit_up=self.limit_up.reindex(index=index, columns=columns),
            limit_down=self.limit_down.reindex(index=index, columns=columns),
            is_st=fill_bool_frame(self.is_st.reindex(index=index, columns=columns)),
            paused=fill_bool_frame(paused),
        )


def load_market_data(config: dict, synthetic: bool = False) -> MarketData:
    data_cfg = config["data"]
    strategy_cfg = config["strategy"]
    tickers = load_universe_symbols(config)
    benchmark = normalize_symbol(strategy_cfg.get("benchmark", "000300.SH"))
    symbols = unique_symbols([*tickers, benchmark])
    start = data_cfg.get("start")
    end = data_cfg.get("end")

    if synthetic:
        return make_synthetic_market_data(symbols, start=start, end=end)

    source = str(data_cfg.get("source", "csv")).lower()
    if source != "csv":
        raise ValueError(f"Unsupported data.source: {source}. Current scaffold supports csv and synthetic.")
    csv_dir = resolve_path(config, data_cfg.get("csv_dir"))
    market_data = load_price_csvs(
        csv_dir=csv_dir,
        symbols=symbols,
        start=start,
        end=end,
        allow_missing=bool(data_cfg.get("allow_missing_prices", False)),
        required_symbols=[benchmark],
    )
    daily_status_path = resolve_path(config, data_cfg.get("daily_status_file"))
    if daily_status_path is not None:
        if not daily_status_path.exists():
            raise FileNotFoundError(f"Daily status CSV does not exist: {daily_status_path}")
        market_data = apply_daily_status_overrides(market_data, daily_status_path)
    return market_data


def load_price_csvs(
    csv_dir: Path | None,
    symbols: list[str],
    start: str | None = None,
    end: str | None = None,
    allow_missing: bool = False,
    required_symbols: list[str] | None = None,
) -> MarketData:
    if csv_dir is None:
        raise ValueError("CSV data source needs data.csv_dir.")
    if not csv_dir.exists():
        raise FileNotFoundError(f"Price CSV directory does not exist: {csv_dir}. Use --synthetic for a smoke test.")

    frames: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for symbol in symbols:
        path = find_symbol_csv(csv_dir, symbol)
        if path is None:
            missing.append(symbol)
            continue
        frames[symbol] = read_price_csv(path, start=start, end=end)

    if missing:
        required = {normalize_symbol(symbol) for symbol in (required_symbols or [])}
        missing_required = [symbol for symbol in missing if normalize_symbol(symbol) in required]
        if missing_required or not allow_missing:
            raise FileNotFoundError("Missing price CSV files for: " + ", ".join(missing))
        print("Warning: skipping missing price CSV files for: " + ", ".join(missing))
    if not frames:
        raise FileNotFoundError(f"No price CSV files were loaded from {csv_dir}.")
    return frames_to_market_data(frames)


def find_symbol_csv(csv_dir: Path, symbol: str) -> Path | None:
    clean = normalize_symbol(symbol)
    raw = clean.replace(".", "")
    candidates = [f"{clean}.csv", f"{raw}.csv", f"{clean.lower()}.csv", f"{raw.lower()}.csv"]
    for name in candidates:
        path = csv_dir / name
        if path.exists():
            return path
    return None


def read_price_csv(path: Path, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col]).set_index(date_col).sort_index()
    frame = frame.rename(columns={col: normalize_column(col) for col in frame.columns})

    if "adj_close" in frame.columns and "close" in frame.columns:
        ratio = pd.to_numeric(frame["adj_close"], errors="coerce") / pd.to_numeric(frame["close"], errors="coerce").replace(0, np.nan)
        for column in ["open", "high", "low", "close"]:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce") * ratio
        frame["close"] = frame["adj_close"]

    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if "amount" not in frame.columns:
        frame["amount"] = pd.to_numeric(frame["close"], errors="coerce") * pd.to_numeric(frame["volume"], errors="coerce")
    if "pre_close" not in frame.columns:
        frame["pre_close"] = pd.to_numeric(frame["close"], errors="coerce").shift(1)
    if "limit_up" not in frame.columns:
        frame["limit_up"] = np.nan
    if "limit_down" not in frame.columns:
        frame["limit_down"] = np.nan
    if "is_st" not in frame.columns:
        frame["is_st"] = False
    if "paused" not in frame.columns:
        frame["paused"] = False

    out = frame[
        [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "pre_close",
            "limit_up",
            "limit_down",
            "is_st",
            "paused",
        ]
    ].copy()
    for column in ["open", "high", "low", "close", "volume", "amount", "pre_close", "limit_up", "limit_down"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["is_st"] = parse_bool_series(out["is_st"])
    out["paused"] = parse_bool_series(out["paused"])
    if start:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


def normalize_column(column: object) -> str:
    clean = str(column).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "adjclose": "adj_close",
        "adj_close": "adj_close",
        "preclose": "pre_close",
        "pre_close": "pre_close",
        "limitup": "limit_up",
        "limit_up": "limit_up",
        "limitdown": "limit_down",
        "limit_down": "limit_down",
        "isst": "is_st",
        "is_st": "is_st",
    }
    return aliases.get(clean, clean)


def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return fill_bool_series(series)
    text = series.astype(str).str.lower().str.strip()
    return text.isin({"1", "true", "yes", "y", "st"})


def parse_optional_bool_series(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.lower().str.strip()
    true_values = {"1", "true", "yes", "y", "st", "停牌", "是"}
    false_values = {"0", "false", "no", "n", "正常", "否"}
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out.loc[text.isin(true_values)] = True
    out.loc[text.isin(false_values)] = False
    return out


def frames_to_market_data(frames: dict[str, pd.DataFrame]) -> MarketData:
    fields = {}
    for field in ["open", "high", "low", "close", "volume", "amount", "pre_close", "limit_up", "limit_down", "is_st", "paused"]:
        fields[field] = pd.concat({symbol: frame[field] for symbol, frame in frames.items()}, axis=1).sort_index()
    return MarketData(**fields).align()


def apply_daily_status_overrides(market_data: MarketData, path: Path) -> MarketData:
    overrides = read_daily_status_csv(path, index=market_data.close.index, columns=market_data.close.columns)
    return MarketData(
        open=market_data.open,
        high=market_data.high,
        low=market_data.low,
        close=market_data.close,
        volume=market_data.volume,
        amount=market_data.amount,
        pre_close=market_data.pre_close,
        limit_up=overlay_frame(market_data.limit_up, overrides.get("limit_up")),
        limit_down=overlay_frame(market_data.limit_down, overrides.get("limit_down")),
        is_st=overlay_bool_frame(market_data.is_st, overrides.get("is_st")),
        paused=overlay_bool_frame(market_data.paused, overrides.get("paused")),
    ).align()


def read_daily_status_csv(path: Path, index: pd.Index, columns: pd.Index) -> dict[str, pd.DataFrame]:
    frame = normalize_daily_status_frame(pd.read_csv(path, dtype=str))
    if frame.empty:
        return {}
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date", "code"])
    frame = frame.loc[frame["code"] != ""]

    specs = {
        "limit_up": ("LimitUp", "numeric"),
        "limit_down": ("LimitDown", "numeric"),
        "is_st": ("IsST", "bool"),
        "paused": ("Paused", "bool"),
    }
    out: dict[str, pd.DataFrame] = {}
    for name, (column, kind) in specs.items():
        if column not in frame.columns:
            continue
        if kind == "numeric":
            values = pd.to_numeric(frame[column], errors="coerce")
        else:
            values = parse_optional_bool_series(frame[column])
        pivot = (
            frame.assign(_value=values)
            .dropna(subset=["_value"])
            .pivot_table(index="Date", columns="code", values="_value", aggfunc="last")
            .sort_index()
        )
        out[name] = pivot.reindex(index=index, columns=columns)
    return out


def normalize_daily_status_csv(input_path: Path, output_path: Path) -> pd.DataFrame:
    normalized = normalize_daily_status_frame(pd.read_csv(input_path, dtype=str))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    return normalized


def normalize_fundamentals_csv(
    input_path: Path,
    output_path: Path,
    date_column: str | None = None,
    ticker_column: str | None = None,
    announce_date_column: str | None = None,
    factor_columns: list[str] | None = None,
) -> pd.DataFrame:
    normalized = normalize_fundamentals_frame(
        pd.read_csv(input_path, dtype=str),
        date_column=date_column,
        ticker_column=ticker_column,
        announce_date_column=announce_date_column,
        factor_columns=factor_columns,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    return normalized


def normalize_daily_status_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["Date", "code", "LimitUp", "LimitDown", "IsST", "Paused"])
    date_col = find_column(frame, ["Date", "date", "trade_date", "TradeDate", "日期"])
    symbol_col = find_column(frame, ["symbol", "Symbol", "ticker", "Ticker", "code", "Code", "股票代码", "证券代码"], required=False)
    if symbol_col is not None:
        return normalize_long_daily_status_frame(frame, date_col=date_col, symbol_col=symbol_col)
    return normalize_wide_daily_status_frame(frame, date_col=date_col)


def normalize_long_daily_status_frame(frame: pd.DataFrame, date_col: str, symbol_col: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "code": frame[symbol_col].map(normalize_symbol),
        }
    )
    for target, (candidates, kind) in DAILY_STATUS_SPECS.items():
        value_col = find_column(frame, candidates, required=False)
        if value_col is None:
            continue
        out[target] = normalize_status_values(frame[value_col], kind)
    return clean_normalized_daily_status(out)


def normalize_wide_daily_status_frame(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    value_columns = [column for column in frame.columns if column != date_col]
    rows = []
    for row_index, date in dates.items():
        row_values: dict[str, dict[str, object]] = {}
        for column in value_columns:
            parsed = parse_wide_status_column(str(column))
            if parsed is None:
                continue
            symbol, target = parsed
            value = frame.at[row_index, column]
            row_values.setdefault(symbol, {})[target] = value
        for symbol, values in row_values.items():
            rows.append({"Date": date, "code": symbol, **values})
    if not rows:
        raise ValueError("Wide daily status CSV needs columns like 000001_LimitUp or Paused_300750.")
    out = pd.DataFrame(rows)
    for target, (_, kind) in DAILY_STATUS_SPECS.items():
        if target in out.columns:
            out[target] = normalize_status_values(out[target], kind)
    return clean_normalized_daily_status(out)


def parse_wide_status_column(column: str) -> tuple[str, str] | None:
    normalized = normalize_status_column_key(column)
    for target, (aliases, _) in DAILY_STATUS_SPECS.items():
        for alias in aliases:
            alias_key = normalize_status_column_key(alias)
            for match in re.finditer(re.escape(alias_key), normalized):
                before = normalized[: match.start()]
                after = normalized[match.end() :]
                symbol = extract_symbol_from_wide_parts(before, after)
                if symbol:
                    return symbol, target
    return None


def extract_symbol_from_wide_parts(before: str, after: str) -> str:
    for part in [before, after]:
        for candidate in re.findall(r"(?:SH|SZ)?\d{6}(?:SH|SZ)?", part.upper()):
            if candidate.startswith(("SH", "SZ")):
                candidate = f"{candidate[2:]}.{candidate[:2]}"
            elif candidate.endswith(("SH", "SZ")) and "." not in candidate:
                candidate = f"{candidate[:6]}.{candidate[6:]}"
            symbol = normalize_symbol(candidate)
            if symbol:
                return symbol
    return ""


def normalize_status_column_key(value: object) -> str:
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", str(value)).lower()


def normalize_status_values(series: pd.Series, kind: str) -> pd.Series:
    if kind == "numeric":
        return pd.to_numeric(series, errors="coerce")
    return parse_optional_bool_series(series)


def clean_normalized_daily_status(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["code"] = out["code"].map(normalize_symbol)
    out = out.dropna(subset=["Date", "code"])
    out = out.loc[out["code"] != ""]
    ordered = ["Date", "code", "LimitUp", "LimitDown", "IsST", "Paused"]
    for column in ordered:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[ordered].dropna(subset=["LimitUp", "LimitDown", "IsST", "Paused"], how="all")
    out = out.sort_values(["Date", "code"]).drop_duplicates(["Date", "code"], keep="last")
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    return out.reset_index(drop=True)


def normalize_fundamentals_frame(
    frame: pd.DataFrame,
    date_column: str | None = None,
    ticker_column: str | None = None,
    announce_date_column: str | None = None,
    factor_columns: list[str] | None = None,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "AnnounceDate"])

    date_col = find_configured_or_alias_column(frame, date_column, FUNDAMENTAL_DATE_ALIASES, required=True)
    ticker_col = find_configured_or_alias_column(frame, ticker_column, FUNDAMENTAL_TICKER_ALIASES, required=True)
    announce_col = find_configured_or_alias_column(
        frame,
        announce_date_column,
        FUNDAMENTAL_ANNOUNCE_DATE_ALIASES,
        required=False,
    )

    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "Ticker": frame[ticker_col].map(normalize_symbol),
        }
    )
    if announce_col is not None:
        out["AnnounceDate"] = pd.to_datetime(frame[announce_col], errors="coerce")
    else:
        out["AnnounceDate"] = pd.NaT

    id_columns = {date_col, ticker_col, announce_col}
    candidates = factor_columns if factor_columns is not None else [column for column in frame.columns if column not in id_columns]
    factor_names: list[str] = []
    for column in candidates:
        if column not in frame.columns or column in id_columns:
            continue
        factor_name = normalize_fundamental_factor_name(column)
        if not factor_name or factor_name in {"Date", "Ticker", "AnnounceDate"}:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if not values.notna().any():
            continue
        out[factor_name] = values
        factor_names.append(factor_name)

    if not factor_names:
        raise ValueError("No numeric fundamental factor columns found.")

    out = out.dropna(subset=["Date", "Ticker"])
    out = out.loc[out["Ticker"] != ""]
    out = out.dropna(subset=factor_names, how="all")
    if out.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "AnnounceDate", *factor_names])

    out = out.sort_values(["Date", "Ticker", "AnnounceDate"]).drop_duplicates(
        ["Date", "Ticker", "AnnounceDate"],
        keep="last",
    )
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out["AnnounceDate"] = out["AnnounceDate"].dt.strftime("%Y-%m-%d")
    return out[["Date", "Ticker", "AnnounceDate", *factor_names]].reset_index(drop=True)


def normalize_fundamental_factor_name(column: object) -> str:
    return str(column).strip().replace(" ", "_").replace("-", "_")


def overlay_frame(base: pd.DataFrame, override: pd.DataFrame | None) -> pd.DataFrame:
    if override is None:
        return base
    aligned = override.reindex(index=base.index, columns=base.columns)
    return aligned.combine_first(base)


def overlay_bool_frame(base: pd.DataFrame, override: pd.DataFrame | None) -> pd.DataFrame:
    if override is None:
        return fill_bool_frame(base)
    aligned = override.reindex(index=base.index, columns=base.columns)
    return fill_bool_frame(aligned.combine_first(base))


def find_column(frame: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    if required:
        raise ValueError(f"Could not find any of columns {candidates}; available: {list(frame.columns)}")
    return None


def load_indicator_series(config: dict, index: pd.Index, synthetic: bool = False) -> dict[str, pd.Series]:
    if synthetic:
        return make_synthetic_indicators(index)
    indicator_cfg = config.get("indicators", {})
    specs = {
        "northbound_flow": indicator_cfg.get("northbound_flow_csv"),
        "margin_balance": indicator_cfg.get("margin_balance_csv"),
    }
    out: dict[str, pd.Series] = {}
    for name, raw_path in specs.items():
        path = resolve_path(config, raw_path)
        if path is not None and path.exists():
            out[name] = read_indicator_csv(path, index)
    return out


def read_indicator_csv(path: Path, index: pd.Index) -> pd.Series:
    frame = pd.read_csv(path)
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col]).set_index(date_col).sort_index()
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    numeric_cols = [column for column in numeric.columns if numeric[column].notna().any()]
    if not numeric_cols:
        raise ValueError(f"No numeric indicator column found in {path}")
    return numeric[numeric_cols[0]].reindex(index).ffill()


def load_fundamental_factor_frames(config: dict, index: pd.Index, tickers: list[str]) -> dict[str, pd.DataFrame]:
    data_cfg = config.get("data", {})
    path = resolve_path(config, data_cfg.get("fundamentals_file"))
    if path is None or not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str)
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
    lag_days = int(data_cfg.get("fundamentals_lag_days", 0) or 0)
    if lag_days < 0:
        raise ValueError("data.fundamentals_lag_days must be >= 0.")

    frame["_ReportDate"] = pd.to_datetime(frame[date_col], errors="coerce")
    if announce_col is not None:
        raw_available_date = pd.to_datetime(frame[announce_col], errors="coerce").fillna(frame["_ReportDate"])
    else:
        raw_available_date = frame["_ReportDate"]
    frame["_AvailableDate"] = map_dates_to_trading_calendar(raw_available_date, index=index, lag_days=lag_days)
    frame["Ticker"] = frame[ticker_col].map(normalize_symbol)
    frame = frame.dropna(subset=["_ReportDate", "_AvailableDate", "Ticker"]).sort_values(
        ["_AvailableDate", "Ticker", "_ReportDate"]
    )

    factor_frames: dict[str, pd.DataFrame] = {}
    excluded_columns = {date_col, ticker_col, announce_col, "_ReportDate", "_AvailableDate", "Ticker"}
    for column in frame.columns:
        if column in excluded_columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if not values.notna().any():
            continue
        pivot = (
            frame.assign(_value=values)
            .pivot_table(index="_AvailableDate", columns="Ticker", values="_value", aggfunc="last")
            .sort_index()
        )
        factor_frames[column] = pivot.reindex(index).ffill().reindex(columns=tickers)
    return factor_frames


def find_configured_or_alias_column(
    frame: pd.DataFrame,
    configured: str | None,
    aliases: list[str],
    required: bool,
) -> str | None:
    candidates = []
    if configured:
        candidates.append(configured)
    candidates.extend(alias for alias in aliases if alias not in candidates)
    return find_column(frame, candidates, required=required)


def map_dates_to_trading_calendar(dates: pd.Series, index: pd.Index, lag_days: int = 0) -> pd.Series:
    calendar = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().drop_duplicates()
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    parsed = pd.to_datetime(dates, errors="coerce")
    valid_dates = parsed.dropna()
    if valid_dates.empty or calendar.empty:
        return out

    positions = pd.Series(calendar.searchsorted(valid_dates, side="left"), index=valid_dates.index, dtype=int)
    positions = positions + int(lag_days)
    valid_positions = positions.loc[(positions >= 0) & (positions < len(calendar))]
    if valid_positions.empty:
        return out
    out.loc[valid_positions.index] = calendar.take(valid_positions.to_numpy(dtype=int))
    return out


def make_synthetic_market_data(symbols: list[str], start: str | None, end: str | None, seed: int = 2026) -> MarketData:
    start_ts = pd.Timestamp(start or "2016-01-01")
    end_ts = pd.Timestamp(end or pd.Timestamp.today().normalize())
    index = pd.bdate_range(start_ts, end_ts)
    rng = np.random.default_rng(seed)
    n = len(index)

    market_ret = 0.00022 + 0.00035 * np.sin(np.linspace(0, 16 * np.pi, n)) + rng.normal(0.0, 0.012, n)
    frames: dict[str, pd.DataFrame] = {}
    for i, symbol in enumerate(symbols):
        beta = 1.0 if symbol == "000300.SH" else rng.normal(1.0, 0.28)
        drift = 0.00003 * (i % 7)
        idio = rng.normal(0.0, 0.018 + 0.0015 * (i % 5), n)
        returns = np.clip(beta * market_ret + drift + idio, -0.095, 0.095)
        close = 20.0 * (1.0 + 0.08 * i) * np.cumprod(1.0 + returns)
        open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.003, n))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.002, 0.004, n)))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.002, 0.004, n)))
        volume = rng.lognormal(mean=15.2 - 0.02 * i, sigma=0.35, size=n)
        amount = close * volume
        pre_close = pd.Series(close, index=index).shift(1)
        limit_up = pre_close * 1.10
        limit_down = pre_close * 0.90
        paused = pd.Series(rng.random(n) < 0.002, index=index)
        frames[symbol] = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "amount": amount,
                "pre_close": pre_close,
                "limit_up": limit_up,
                "limit_down": limit_down,
                "is_st": False,
                "paused": paused,
            },
            index=index,
        )
    return frames_to_market_data(frames)


def make_synthetic_indicators(index: pd.Index, seed: int = 88) -> dict[str, pd.Series]:
    rng = np.random.default_rng(seed)
    n = len(index)
    cycle = np.sin(np.linspace(0, 9 * np.pi, n))
    northbound = 30.0 * cycle + rng.normal(0, 18, n)
    margin = 1000.0 + np.cumsum(rng.normal(0.2, 5.0, n)) + 60.0 * np.maximum(cycle, 0)
    return {
        "northbound_flow": pd.Series(northbound, index=index, name="northbound_flow"),
        "margin_balance": pd.Series(margin, index=index, name="margin_balance"),
    }
