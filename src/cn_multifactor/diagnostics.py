from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def compute_factor_diagnostics(
    factor_frames: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    eligible: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    horizon_days: int = 21,
    quantile: float = 0.20,
    min_obs: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    forward_returns = close.shift(-horizon_days) / close - 1.0
    rows = []
    for factor_name, factor in factor_frames.items():
        for date in rebalance_dates:
            if date not in factor.index or date not in forward_returns.index:
                continue
            frame = pd.DataFrame(
                {
                    "factor": factor.loc[date],
                    "forward_return": forward_returns.loc[date],
                    "eligible": eligible.loc[date],
                }
            )
            frame = frame.loc[frame["eligible"]].dropna(subset=["factor", "forward_return"])
            if len(frame) < min_obs:
                continue
            ic = frame["factor"].rank().corr(frame["forward_return"].rank())
            sorted_frame = frame.sort_values("factor")
            bucket_size = max(int(np.floor(len(sorted_frame) * quantile)), 1)
            if len(sorted_frame) < bucket_size * 2:
                continue
            bottom = sorted_frame.head(bucket_size)["forward_return"].mean()
            top = sorted_frame.tail(bucket_size)["forward_return"].mean()
            rows.append(
                {
                    "date": date,
                    "factor": factor_name,
                    "n": len(frame),
                    "rank_ic": ic,
                    "top_forward_return": top,
                    "bottom_forward_return": bottom,
                    "top_bottom_spread": top - bottom,
                }
            )
    observations = pd.DataFrame(rows)
    if observations.empty:
        return observations, pd.DataFrame()
    return observations, summarize_factor_observations(observations)


def summarize_factor_observations(observations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for factor, group in observations.groupby("factor"):
        ic = group["rank_ic"].dropna()
        spread = group["top_bottom_spread"].dropna()
        rows.append(
            {
                "factor": factor,
                "start": group["date"].min().date().isoformat() if "date" in group and not group.empty else None,
                "end": group["date"].max().date().isoformat() if "date" in group and not group.empty else None,
                "observations": int(len(group)),
                "avg_n": float(group["n"].mean()),
                "mean_rank_ic": float(ic.mean()) if not ic.empty else np.nan,
                "median_rank_ic": float(ic.median()) if not ic.empty else np.nan,
                "rank_ic_std": float(ic.std(ddof=1)) if len(ic) >= 2 else np.nan,
                "rank_ic_tstat": t_stat(ic),
                "rank_ic_hit_rate": float((ic > 0).mean()) if not ic.empty else np.nan,
                "mean_top_bottom_spread": float(spread.mean()) if not spread.empty else np.nan,
                "median_top_bottom_spread": float(spread.median()) if not spread.empty else np.nan,
                "top_bottom_spread_std": float(spread.std(ddof=1)) if len(spread) >= 2 else np.nan,
                "spread_tstat": t_stat(spread),
                "spread_hit_rate": float((spread > 0).mean()) if not spread.empty else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_rank_ic", ascending=False)


def t_stat(series: pd.Series) -> float:
    series = series.dropna()
    if len(series) < 2:
        return np.nan
    std = series.std(ddof=1)
    if std == 0 or np.isnan(std):
        return np.nan
    return float(series.mean() / std * np.sqrt(len(series)))


def summarize_factor_observations_by_period(
    observations: pd.DataFrame,
    periods: list[tuple[str, str | None, str | None]],
) -> pd.DataFrame:
    if observations.empty:
        return pd.DataFrame()
    rows = []
    for period_name, start, end in periods:
        sliced = slice_observations(observations, start=start, end=end)
        if sliced.empty:
            continue
        summary = summarize_factor_observations(sliced)
        if summary.empty:
            continue
        summary.insert(0, "period", period_name)
        rows.append(summary)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_factor_diagnostic_tables(
    period_summary: pd.DataFrame,
    top_k: int = 12,
    train_period: str = "train",
    validation_period: str = "validation",
    min_ic_drop: float = 0.05,
    min_hit_rate_drop: float = 0.10,
    min_validation_observations: int = 12,
) -> dict[str, pd.DataFrame]:
    if period_summary.empty:
        return {}
    tables: dict[str, pd.DataFrame] = {}
    for period in ["train", "validation", "full"]:
        period_frame = period_summary.loc[period_summary["period"] == period].copy()
        if period_frame.empty:
            continue
        tables[f"top_{period}"] = sort_factor_summary(period_frame).head(top_k).reset_index(drop=True)

    stability = summarize_factor_stability(
        period_summary=period_summary,
        train_period=train_period,
        validation_period=validation_period,
        min_ic_drop=min_ic_drop,
        min_hit_rate_drop=min_hit_rate_drop,
        min_validation_observations=min_validation_observations,
    )
    if not stability.empty:
        tables["unstable_factors"] = stability
    return tables


def summarize_factor_stability(
    period_summary: pd.DataFrame,
    train_period: str = "train",
    validation_period: str = "validation",
    min_ic_drop: float = 0.05,
    min_hit_rate_drop: float = 0.10,
    min_validation_observations: int = 12,
) -> pd.DataFrame:
    if period_summary.empty:
        return pd.DataFrame()
    train = period_summary.loc[period_summary["period"] == train_period].set_index("factor")
    validation = period_summary.loc[period_summary["period"] == validation_period].set_index("factor")
    common = train.index.intersection(validation.index)
    if common.empty:
        return pd.DataFrame()

    rows = []
    for factor in common:
        train_row = train.loc[factor]
        validation_row = validation.loc[factor]
        train_ic = as_float(train_row.get("mean_rank_ic"))
        validation_ic = as_float(validation_row.get("mean_rank_ic"))
        train_spread = as_float(train_row.get("mean_top_bottom_spread"))
        validation_spread = as_float(validation_row.get("mean_top_bottom_spread"))
        train_hit = as_float(train_row.get("rank_ic_hit_rate"))
        validation_hit = as_float(validation_row.get("rank_ic_hit_rate"))
        validation_observations = as_float(validation_row.get("observations"))

        rank_ic_sign_flip = signs_flip(train_ic, validation_ic)
        spread_sign_flip = signs_flip(train_spread, validation_spread)
        train_strong_validation_weak = (
            pd.notna(train_ic)
            and pd.notna(validation_ic)
            and pd.notna(as_float(train_row.get("rank_ic_tstat")))
            and train_ic > 0.0
            and as_float(train_row.get("rank_ic_tstat")) > 1.0
            and validation_ic <= 0.0
        )
        validation_ic_drop = pd.notna(train_ic) and pd.notna(validation_ic) and validation_ic <= train_ic - min_ic_drop
        validation_hit_rate_drop = (
            pd.notna(train_hit)
            and pd.notna(validation_hit)
            and validation_hit <= train_hit - min_hit_rate_drop
        )
        low_validation_observations = (
            pd.notna(validation_observations)
            and validation_observations < int(min_validation_observations)
        )
        risk_score = int(rank_ic_sign_flip) + int(spread_sign_flip) + int(train_strong_validation_weak)
        risk_score += int(validation_ic_drop) + int(validation_hit_rate_drop) + int(low_validation_observations)

        rows.append(
            {
                "factor": factor,
                "risk_score": risk_score,
                "train_observations": int(train_row.get("observations", 0)),
                "validation_observations": int(validation_row.get("observations", 0)),
                "train_mean_rank_ic": train_ic,
                "validation_mean_rank_ic": validation_ic,
                "rank_ic_delta_validation_minus_train": validation_ic - train_ic if pd.notna(train_ic) and pd.notna(validation_ic) else np.nan,
                "train_rank_ic_tstat": as_float(train_row.get("rank_ic_tstat")),
                "validation_rank_ic_tstat": as_float(validation_row.get("rank_ic_tstat")),
                "train_rank_ic_hit_rate": train_hit,
                "validation_rank_ic_hit_rate": validation_hit,
                "rank_ic_hit_rate_delta_validation_minus_train": validation_hit - train_hit if pd.notna(train_hit) and pd.notna(validation_hit) else np.nan,
                "train_mean_top_bottom_spread": train_spread,
                "validation_mean_top_bottom_spread": validation_spread,
                "top_bottom_spread_delta_validation_minus_train": validation_spread - train_spread
                if pd.notna(train_spread) and pd.notna(validation_spread)
                else np.nan,
                "train_spread_tstat": as_float(train_row.get("spread_tstat")),
                "validation_spread_tstat": as_float(validation_row.get("spread_tstat")),
                "rank_ic_sign_flip": rank_ic_sign_flip,
                "top_bottom_spread_sign_flip": spread_sign_flip,
                "train_strong_validation_weak": train_strong_validation_weak,
                "validation_ic_drop": validation_ic_drop,
                "validation_hit_rate_drop": validation_hit_rate_drop,
                "low_validation_observations": low_validation_observations,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["risk_score", "train_mean_rank_ic", "rank_ic_delta_validation_minus_train"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def sort_factor_summary(summary: pd.DataFrame) -> pd.DataFrame:
    return summary.sort_values(
        ["mean_rank_ic", "rank_ic_tstat", "mean_top_bottom_spread", "spread_tstat"],
        ascending=[False, False, False, False],
    )


def as_float(value: object) -> float:
    return float(value) if pd.notna(value) else np.nan


def signs_flip(left: float, right: float) -> bool:
    return pd.notna(left) and pd.notna(right) and ((left > 0.0 and right < 0.0) or (left < 0.0 and right > 0.0))


def slice_observations(observations: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    out = observations.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    if start:
        out = out.loc[out["date"] >= pd.Timestamp(start)]
    if end:
        out = out.loc[out["date"] <= pd.Timestamp(end)]
    return out


def save_factor_diagnostics(
    observations: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: str | Path,
    period_summary: pd.DataFrame | None = None,
    diagnostic_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    observations_path = path / "factor_observations.csv"
    summary_path = path / "factor_summary.csv"
    observations.to_csv(observations_path, index=False)
    summary.to_csv(summary_path, index=False)
    paths = {"observations": observations_path, "summary": summary_path}
    if period_summary is not None:
        period_summary_path = path / "factor_period_summary.csv"
        period_summary.to_csv(period_summary_path, index=False)
        paths["period_summary"] = period_summary_path
    for name, table in (diagnostic_tables or {}).items():
        table_path = path / f"{name}.csv"
        table.to_csv(table_path, index=False)
        paths[name] = table_path
    return paths
