from __future__ import annotations

import pandas as pd


def fill_bool_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.mask(frame.isna(), False).astype(bool)


def fill_bool_series(series: pd.Series) -> pd.Series:
    return series.mask(series.isna(), False).astype(bool)


def fill_numeric_series(series: pd.Series, value: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(value)
