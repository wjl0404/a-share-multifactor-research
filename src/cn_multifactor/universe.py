from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import resolve_path
from .pandas_utils import fill_bool_frame

SYMBOL_COLUMN_ALIASES = ["symbol", "ticker", "code", "Symbol", "Ticker", "Code", "股票代码", "证券代码"]
DATE_COLUMN_ALIASES = ["Date", "date", "trade_date", "TradeDate", "日期"]
START_COLUMN_ALIASES = ["StartDate", "start_date", "start", "from", "entry_date", "include_date", "纳入日期", "开始日期"]
END_COLUMN_ALIASES = ["EndDate", "end_date", "end", "to", "exit_date", "exclude_date", "剔除日期", "结束日期"]


def normalize_symbol(symbol: object) -> str:
    clean = str(symbol).strip().upper()
    if clean in {"", "NAN", "NONE"}:
        return ""
    clean = clean.replace("/", "-")
    if "." not in clean and len(clean) == 6:
        suffix = "SH" if clean.startswith(("5", "6", "9")) else "SZ"
        clean = f"{clean}.{suffix}"
    return clean


def unique_symbols(symbols: Iterable[object]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for symbol in symbols:
        clean = normalize_symbol(symbol)
        if clean and clean not in seen:
            out.append(clean)
            seen.add(clean)
    return out


def infer_board(symbol: object) -> str:
    code = normalize_symbol(symbol).split(".")[0]
    if code.startswith("688"):
        return "STAR"
    if code.startswith(("300", "301")):
        return "ChiNext"
    if code.startswith(("430", "830", "831", "832", "833", "834", "835", "836", "837", "838", "839", "870", "871", "872", "873", "920")):
        return "BSE"
    return "Main"


def load_universe_symbols(config: dict) -> list[str]:
    universe_cfg = config.get("universe", {})
    symbols: list[str] = []
    file_value = universe_cfg.get("file")
    if file_value:
        path = resolve_path(config, file_value)
        if path is None:
            raise ValueError("universe.file could not be resolved.")
        symbols.extend(load_universe_file(path, universe_cfg.get("symbol_column")))
    symbols.extend(universe_cfg.get("tickers", []))
    pit_file_value = universe_cfg.get("pit_file")
    if pit_file_value:
        path = resolve_path(config, pit_file_value)
        if path is None:
            raise ValueError("universe.pit_file could not be resolved.")
        symbols.extend(load_universe_symbols_from_pit_file(path, universe_cfg.get("symbol_column")))
    symbols = unique_symbols(symbols)
    max_symbols = universe_cfg.get("max_symbols")
    if max_symbols is not None:
        symbols = symbols[: int(max_symbols)]
    return symbols


def load_universe_file(path: str | Path, symbol_column: str | None = None) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Universe file does not exist: {path}")
    frame = pd.read_csv(path)
    if symbol_column and symbol_column in frame.columns:
        column = symbol_column
    else:
        matches = [candidate for candidate in ["symbol", "ticker", "code", "Symbol", "Ticker"] if candidate in frame.columns]
        if not matches:
            raise ValueError(f"{path} needs a symbol/ticker/code column.")
        column = matches[0]
    return unique_symbols(frame[column].dropna().tolist())


def load_universe_symbols_from_pit_file(path: str | Path, symbol_column: str | None = None) -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Point-in-time universe file does not exist: {path}")
    frame = pd.read_csv(path, dtype=str)
    column = find_configured_or_alias_column(frame, symbol_column, SYMBOL_COLUMN_ALIASES, required=True)
    return unique_symbols(frame[column].dropna().tolist())


def load_universe_membership(config: dict, index: pd.Index, columns: pd.Index | list[str]) -> pd.DataFrame | None:
    universe_cfg = config.get("universe", {})
    file_value = universe_cfg.get("pit_file")
    if not file_value:
        return None
    path = resolve_path(config, file_value)
    if path is None:
        raise ValueError("universe.pit_file could not be resolved.")
    return read_universe_membership_csv(
        path=path,
        index=index,
        columns=pd.Index(columns),
        fmt=universe_cfg.get("pit_format", "auto"),
        symbol_column=universe_cfg.get("symbol_column"),
        date_column=universe_cfg.get("pit_date_column"),
        start_column=universe_cfg.get("pit_start_column"),
        end_column=universe_cfg.get("pit_end_column"),
    )


def normalize_universe_pit_frame(
    frame: pd.DataFrame,
    fmt: str | None = "auto",
    symbol_column: str | None = None,
    date_column: str | None = None,
    start_column: str | None = None,
    end_column: str | None = None,
) -> pd.DataFrame:
    if frame.empty:
        if str(fmt or "auto").strip().lower() == "interval":
            return pd.DataFrame(columns=["symbol", "StartDate", "EndDate"])
        return pd.DataFrame(columns=["Date", "symbol"])

    requested_fmt = str(fmt or "auto").strip().lower()
    symbol_col = find_configured_or_alias_column(frame, symbol_column, SYMBOL_COLUMN_ALIASES, required=True)
    if requested_fmt == "auto":
        maybe_start = find_configured_or_alias_column(frame, start_column, START_COLUMN_ALIASES, required=False)
        if maybe_start is not None:
            requested_fmt = "interval"
        else:
            requested_fmt = "snapshot"

    if requested_fmt == "snapshot":
        date_col = find_configured_or_alias_column(frame, date_column, DATE_COLUMN_ALIASES, required=True)
        out = pd.DataFrame(
            {
                "Date": pd.to_datetime(frame[date_col], errors="coerce"),
                "symbol": frame[symbol_col].map(normalize_symbol),
            }
        )
        out = out.dropna(subset=["Date"])
        out = out.loc[out["symbol"] != ""]
        out = out.sort_values(["Date", "symbol"]).drop_duplicates(["Date", "symbol"], keep="last")
        out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
        return out.reset_index(drop=True)

    if requested_fmt == "interval":
        start_col = find_configured_or_alias_column(frame, start_column, START_COLUMN_ALIASES, required=True)
        end_col = find_configured_or_alias_column(frame, end_column, END_COLUMN_ALIASES, required=False)
        out = pd.DataFrame(
            {
                "symbol": frame[symbol_col].map(normalize_symbol),
                "StartDate": pd.to_datetime(frame[start_col], errors="coerce"),
            }
        )
        if end_col is not None:
            out["EndDate"] = pd.to_datetime(frame[end_col], errors="coerce")
        else:
            out["EndDate"] = pd.NaT
        out = out.dropna(subset=["StartDate"])
        out = out.loc[out["symbol"] != ""]
        out = out.sort_values(["symbol", "StartDate", "EndDate"]).drop_duplicates(
            ["symbol", "StartDate", "EndDate"],
            keep="last",
        )
        out["StartDate"] = out["StartDate"].dt.strftime("%Y-%m-%d")
        out["EndDate"] = out["EndDate"].dt.strftime("%Y-%m-%d")
        return out.reset_index(drop=True)

    raise ValueError("universe.pit_format must be one of: auto, snapshot, interval.")


def normalize_universe_pit_csv(
    input_path: str | Path,
    output_path: str | Path,
    fmt: str | None = "auto",
    symbol_column: str | None = None,
    date_column: str | None = None,
    start_column: str | None = None,
    end_column: str | None = None,
) -> pd.DataFrame:
    frame = pd.read_csv(input_path, dtype=str)
    normalized = normalize_universe_pit_frame(
        frame,
        fmt=fmt,
        symbol_column=symbol_column,
        date_column=date_column,
        start_column=start_column,
        end_column=end_column,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    return normalized


def read_universe_membership_csv(
    path: str | Path,
    index: pd.Index,
    columns: pd.Index | list[str],
    fmt: str | None = "auto",
    symbol_column: str | None = None,
    date_column: str | None = None,
    start_column: str | None = None,
    end_column: str | None = None,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Point-in-time universe file does not exist: {path}")
    frame = pd.read_csv(path, dtype=str)
    if frame.empty:
        return pd.DataFrame(False, index=index, columns=columns)

    columns_index = pd.Index(columns)
    symbol_col = find_configured_or_alias_column(frame, symbol_column, SYMBOL_COLUMN_ALIASES, required=True)
    requested_fmt = str(fmt or "auto").strip().lower()
    if requested_fmt == "auto":
        maybe_start = find_configured_or_alias_column(frame, start_column, START_COLUMN_ALIASES, required=False)
        if maybe_start is not None:
            requested_fmt = "interval"
        else:
            requested_fmt = "snapshot"

    if requested_fmt == "snapshot":
        date_col = find_configured_or_alias_column(frame, date_column, DATE_COLUMN_ALIASES, required=True)
        return normalize_universe_snapshot_frame(frame, index, columns_index, date_col, symbol_col)
    if requested_fmt == "interval":
        start_col = find_configured_or_alias_column(frame, start_column, START_COLUMN_ALIASES, required=True)
        end_col = find_configured_or_alias_column(frame, end_column, END_COLUMN_ALIASES, required=False)
        return normalize_universe_interval_frame(frame, index, columns_index, start_col, end_col, symbol_col)
    raise ValueError("universe.pit_format must be one of: auto, snapshot, interval.")


def normalize_universe_snapshot_frame(
    frame: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    date_column: str,
    symbol_column: str,
) -> pd.DataFrame:
    calendar = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().drop_duplicates()
    out_index = pd.DatetimeIndex(pd.to_datetime(index))
    if calendar.empty:
        return pd.DataFrame(False, index=index, columns=columns)

    working = pd.DataFrame(
        {
            "_Date": pd.to_datetime(frame[date_column], errors="coerce"),
            "_Symbol": frame[symbol_column].map(normalize_symbol),
        }
    ).dropna(subset=["_Date"])
    working = working.loc[working["_Symbol"] != ""]
    if working.empty:
        return pd.DataFrame(False, index=index, columns=columns)

    working["_EffectiveDate"] = map_dates_to_calendar_start(working["_Date"], calendar)
    working = working.dropna(subset=["_EffectiveDate"])
    if working.empty:
        return pd.DataFrame(False, index=index, columns=columns)

    snapshot_dates = pd.DatetimeIndex(working["_EffectiveDate"].drop_duplicates()).sort_values()
    snapshots = pd.DataFrame(np.nan, index=snapshot_dates, columns=columns, dtype=object)
    available_columns = set(columns)
    for effective_date, group in working.groupby("_EffectiveDate"):
        snapshots.loc[effective_date, :] = False
        members = [symbol for symbol in unique_symbols(group["_Symbol"]) if symbol in available_columns]
        if members:
            snapshots.loc[effective_date, members] = True

    membership = fill_bool_frame(snapshots.reindex(out_index).ffill())
    membership.index = index
    return membership.reindex(columns=columns, fill_value=False)


def normalize_universe_interval_frame(
    frame: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    start_column: str,
    end_column: str | None,
    symbol_column: str,
) -> pd.DataFrame:
    calendar = pd.DatetimeIndex(pd.to_datetime(index)).sort_values().drop_duplicates()
    out = pd.DataFrame(False, index=index, columns=columns)
    if calendar.empty:
        return out

    working = pd.DataFrame(
        {
            "_Symbol": frame[symbol_column].map(normalize_symbol),
            "_StartDate": pd.to_datetime(frame[start_column], errors="coerce"),
        }
    )
    if end_column is not None:
        working["_EndDate"] = pd.to_datetime(frame[end_column], errors="coerce")
    else:
        working["_EndDate"] = pd.NaT
    working = working.dropna(subset=["_StartDate"])
    working = working.loc[working["_Symbol"].isin(set(columns))]
    if working.empty:
        return out

    starts = map_dates_to_calendar_start(working["_StartDate"], calendar)
    ends = map_dates_to_calendar_end(working["_EndDate"], calendar).fillna(calendar[-1])
    for row_index, row in working.iterrows():
        start = starts.loc[row_index]
        end = ends.loc[row_index]
        if pd.isna(start) or pd.isna(end) or start > end:
            continue
        mask = (out.index >= start) & (out.index <= end)
        out.loc[mask, row["_Symbol"]] = True
    return fill_bool_frame(out)


def map_dates_to_calendar_start(dates: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    parsed = pd.to_datetime(dates, errors="coerce")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    valid = parsed.dropna()
    if valid.empty or calendar.empty:
        return out
    positions = pd.Series(calendar.searchsorted(valid, side="left"), index=valid.index, dtype=int)
    valid_positions = positions.loc[positions < len(calendar)]
    if not valid_positions.empty:
        out.loc[valid_positions.index] = calendar.take(valid_positions.to_numpy(dtype=int))
    return out


def map_dates_to_calendar_end(dates: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    parsed = pd.to_datetime(dates, errors="coerce")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    valid = parsed.dropna()
    if valid.empty or calendar.empty:
        return out
    positions = pd.Series(calendar.searchsorted(valid, side="right") - 1, index=valid.index, dtype=int)
    valid_positions = positions.loc[positions >= 0]
    if not valid_positions.empty:
        out.loc[valid_positions.index] = calendar.take(valid_positions.to_numpy(dtype=int))
    return out


def find_configured_or_alias_column(
    frame: pd.DataFrame,
    configured: str | None,
    aliases: list[str],
    required: bool = True,
) -> str | None:
    candidates = []
    if configured:
        candidates.append(configured)
    candidates.extend(alias for alias in aliases if alias not in candidates)
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    if required:
        raise ValueError(f"Could not find any of columns {candidates}; available: {list(frame.columns)}")
    return None
