from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve_path
from .universe import normalize_symbol


def infer_board(symbol: str) -> str:
    clean = normalize_symbol(symbol)
    code = clean.split(".")[0]
    if code.startswith("688"):
        return "STAR"
    if code.startswith("300"):
        return "ChiNext"
    if code.startswith(("600", "601", "603", "605", "000", "001", "002")):
        return "Main"
    if code.startswith(("430", "830", "831", "832", "833", "834", "835", "836", "837", "838", "839", "870", "871", "872", "873", "920")):
        return "BSE"
    return "Unknown"


def load_metadata(config: dict) -> pd.DataFrame:
    path = resolve_path(config, config.get("data", {}).get("metadata_file"))
    if path is None or not path.exists():
        return pd.DataFrame(columns=["symbol", "name", "industry", "board"]).set_index("symbol")
    frame = pd.read_csv(path)
    if "symbol" not in frame.columns:
        raise ValueError(f"{path} needs a symbol column.")
    frame["symbol"] = frame["symbol"].map(normalize_symbol)
    if "name" not in frame.columns:
        frame["name"] = ""
    if "industry" not in frame.columns:
        frame["industry"] = "Unknown"
    if "board" not in frame.columns:
        frame["board"] = frame["symbol"].map(infer_board)
    frame["industry"] = frame["industry"].fillna("Unknown").replace("", "Unknown")
    frame["board"] = frame["board"].fillna("Unknown").replace("", "Unknown")
    return frame.drop_duplicates("symbol").set_index("symbol", drop=False)


def metadata_value(metadata: pd.DataFrame, symbol: str, column: str) -> str:
    if symbol not in metadata.index or column not in metadata.columns:
        return "Unknown"
    value = metadata.at[symbol, column]
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"
    return str(value)


def compute_group_exposure(weights: pd.DataFrame, metadata: pd.DataFrame, group_col: str) -> pd.DataFrame:
    groups = metadata[group_col].reindex(weights.columns).fillna("Unknown")
    exposures = {}
    for group in sorted(groups.dropna().unique()):
        cols = groups.index[groups == group]
        exposures[str(group)] = weights[cols].sum(axis=1)
    return pd.DataFrame(exposures, index=weights.index)


def compute_style_exposure(weights: pd.DataFrame, style_factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    exposures = {}
    gross = weights.abs().sum(axis=1).replace(0, pd.NA)
    for style_name, frame in style_factors.items():
        aligned = frame.reindex(index=weights.index, columns=weights.columns)
        weighted_sum = (weights * aligned).sum(axis=1, min_count=1)
        exposures[style_name] = pd.to_numeric(weighted_sum.div(gross), errors="coerce")
    return pd.DataFrame(exposures, index=weights.index)


def compute_concentration(weights: pd.DataFrame) -> pd.DataFrame:
    abs_weights = weights.abs()
    gross = abs_weights.sum(axis=1)
    normalized = abs_weights.div(gross.replace(0, pd.NA), axis=0)
    hhi = (normalized**2).sum(axis=1)
    return pd.DataFrame(
        {
            "gross_exposure": gross,
            "hhi": hhi,
            "effective_names": 1.0 / hhi.replace(0, pd.NA),
            "top5_weight": normalized.apply(lambda row: row.sort_values(ascending=False).head(5).sum(), axis=1),
            "max_single_weight": abs_weights.max(axis=1),
        },
        index=weights.index,
    )
