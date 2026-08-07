from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve_path
from .exposure import compute_group_exposure
from .pandas_utils import fill_bool_frame
from .universe import normalize_symbol


def compute_return_attribution(
    close: pd.DataFrame,
    weights: pd.DataFrame,
    metadata: pd.DataFrame,
    style_factors: dict[str, pd.DataFrame] | None = None,
    benchmark_weights: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    returns = close.pct_change(fill_method=None).fillna(0.0)
    aligned_weights = weights.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
    position_contribution = aligned_weights * returns
    industry_contribution = group_contribution(position_contribution, metadata, "industry")
    board_contribution = group_contribution(position_contribution, metadata, "board")
    industry_exposure = compute_group_exposure(aligned_weights, metadata, "industry")
    board_exposure = compute_group_exposure(aligned_weights, metadata, "board")

    outputs = {
        "daily_position_contribution": position_contribution,
        "daily_industry_contribution": industry_contribution,
        "daily_board_contribution": board_contribution,
        "cumulative_industry_contribution": industry_contribution.cumsum(),
        "cumulative_board_contribution": board_contribution.cumsum(),
        "average_industry_exposure": summarize_exposure(industry_exposure),
        "average_board_exposure": summarize_exposure(board_exposure),
        "industry_contribution_summary": summarize_contribution(industry_contribution, industry_exposure),
        "board_contribution_summary": summarize_contribution(board_contribution, board_exposure),
    }
    if style_factors:
        style_outputs = compute_style_return_attribution(returns, aligned_weights, style_factors)
        enrich_symbol_summary_outputs(style_outputs, metadata)
        outputs.update(style_outputs)
    if benchmark_weights is not None:
        aligned_benchmark = benchmark_weights.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
        outputs.update(prefix_outputs("relative_industry", compute_relative_group_attribution(returns, aligned_weights, aligned_benchmark, metadata, "industry")))
        outputs.update(prefix_outputs("relative_board", compute_relative_group_attribution(returns, aligned_weights, aligned_benchmark, metadata, "board")))
        if style_factors:
            relative_style_outputs = compute_relative_style_attribution(returns, aligned_weights, aligned_benchmark, style_factors)
            enrich_symbol_summary_outputs(relative_style_outputs, metadata)
            outputs.update(prefix_outputs("relative_style", relative_style_outputs))
    return outputs


def group_contribution(contribution: pd.DataFrame, metadata: pd.DataFrame, group_col: str) -> pd.DataFrame:
    groups = metadata[group_col].reindex(contribution.columns).fillna("Unknown")
    out = {}
    for group in sorted(groups.dropna().unique()):
        columns = groups.index[groups == group]
        out[str(group)] = contribution[columns].sum(axis=1)
    return pd.DataFrame(out, index=contribution.index)


def build_equal_weight_benchmark(
    eligible: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    lag_days: int = 1,
) -> pd.DataFrame:
    universe = fill_bool_frame(eligible.reindex(index=index, columns=columns))
    if lag_days:
        universe = fill_bool_frame(universe.shift(lag_days))
    counts = universe.sum(axis=1).replace(0, np.nan)
    return universe.astype(float).div(counts, axis=0).fillna(0.0)


def load_or_build_benchmark_weights(
    config: dict,
    index: pd.Index,
    columns: pd.Index,
    eligible: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, str]:
    configured, source = load_configured_benchmark_weights(config, index=index, columns=columns)
    if configured is not None:
        return configured, source

    attribution_cfg = config.get("attribution", {})
    fallback = str(attribution_cfg.get("benchmark_fallback", "equal_weight_eligible")).lower()
    if fallback in {"none", "null", "off", "disabled"}:
        return None, "none"
    if fallback != "equal_weight_eligible":
        raise ValueError(f"Unsupported attribution.benchmark_fallback: {fallback}")
    if eligible is None:
        raise ValueError("equal_weight_eligible benchmark fallback needs eligible weights universe.")
    lag_days = int(attribution_cfg.get("benchmark_lag_days", 1))
    weights = build_equal_weight_benchmark(eligible=eligible, index=index, columns=columns, lag_days=lag_days)
    return weights, f"equal_weight_eligible_lag{lag_days}"


def load_configured_benchmark_weights(
    config: dict,
    index: pd.Index,
    columns: pd.Index,
) -> tuple[pd.DataFrame | None, str]:
    attribution_cfg = config.get("attribution", {})
    raw_path = attribution_cfg.get("benchmark_weights_file")
    if not raw_path:
        return None, "none"
    normalize = bool(attribution_cfg.get("benchmark_normalize", True))
    fill_method = attribution_cfg.get("benchmark_fill_method", "none")
    path = resolve_path(config, raw_path)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Benchmark weights CSV does not exist: {path}")
    weights = read_benchmark_weights_csv(path, index=index, columns=columns, normalize=normalize, fill_method=fill_method)
    return weights, f"csv:{path}"


def read_benchmark_weights_csv(
    path: Path,
    index: pd.Index,
    columns: pd.Index,
    normalize: bool = True,
    fill_method: str | None = "none",
) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    if frame.empty:
        return pd.DataFrame(0.0, index=index, columns=columns)
    date_col = find_column(frame, ["Date", "date", "trade_date", "TradeDate"]) or frame.columns[0]
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    frame = frame.dropna(subset=[date_col])

    symbol_col = find_column(frame, ["symbol", "Symbol", "ticker", "Ticker", "code", "Code"])
    weight_col = find_column(frame, ["weight", "Weight", "index_weight", "IndexWeight", "w", "W"])
    if symbol_col and weight_col:
        frame[symbol_col] = frame[symbol_col].map(normalize_symbol)
        frame[weight_col] = pd.to_numeric(frame[weight_col], errors="coerce")
        weights = frame.pivot_table(index=date_col, columns=symbol_col, values=weight_col, aggfunc="last").sort_index()
    else:
        weights = frame.set_index(date_col).sort_index()
        weights = weights.rename(columns={column: normalize_symbol(str(column)) for column in weights.columns})
        weights = weights.apply(pd.to_numeric, errors="coerce")

    weights = align_benchmark_weights(weights, index=index, columns=columns, fill_method=fill_method)
    weights = weights.clip(lower=0.0)
    if normalize:
        row_sum = weights.sum(axis=1).replace(0, np.nan)
        weights = weights.div(row_sum, axis=0).fillna(0.0)
    return weights


def align_benchmark_weights(
    weights: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    fill_method: str | None = "none",
) -> pd.DataFrame:
    fill_key = str(fill_method or "none").lower()
    if fill_key not in {"none", "null", "off", "disabled", "ffill"}:
        raise ValueError(f"Unsupported benchmark fill method: {fill_method}")
    target_index = pd.DatetimeIndex(index)
    aligned = weights.reindex(columns=columns)
    if fill_key == "ffill":
        aligned = aligned.reindex(aligned.index.union(target_index)).sort_index().ffill()
    return aligned.reindex(index=target_index, columns=columns).fillna(0.0)


def find_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    lowered = {str(column).lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return str(lowered[candidate.lower()])
    return None


def compute_relative_group_attribution(
    returns: pd.DataFrame,
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    metadata: pd.DataFrame,
    group_col: str,
) -> dict[str, pd.DataFrame]:
    groups = metadata[group_col].reindex(returns.columns).fillna("Unknown")
    group_names = sorted(groups.dropna().unique())
    allocation = {}
    selection = {}
    interaction = {}
    active = {}
    portfolio_exposure = {}
    benchmark_exposure = {}
    portfolio_group_return = {}
    benchmark_group_return = {}

    for group in group_names:
        columns = groups.index[groups == group]
        p_weights = portfolio_weights[columns]
        b_weights = benchmark_weights[columns]
        group_returns = returns[columns]
        p_exposure = p_weights.sum(axis=1)
        b_exposure = b_weights.sum(axis=1)
        p_contribution = (p_weights * group_returns).sum(axis=1)
        b_contribution = (b_weights * group_returns).sum(axis=1)
        p_return = safe_divide(p_contribution, p_exposure)
        b_return = safe_divide(b_contribution, b_exposure)

        allocation[str(group)] = (p_exposure - b_exposure) * b_return.fillna(0.0)
        selection[str(group)] = b_exposure * (p_return.fillna(0.0) - b_return.fillna(0.0))
        interaction[str(group)] = (p_exposure - b_exposure) * (p_return.fillna(0.0) - b_return.fillna(0.0))
        active[str(group)] = p_contribution - b_contribution
        portfolio_exposure[str(group)] = p_exposure
        benchmark_exposure[str(group)] = b_exposure
        portfolio_group_return[str(group)] = p_return
        benchmark_group_return[str(group)] = b_return

    allocation_frame = pd.DataFrame(allocation, index=returns.index)
    selection_frame = pd.DataFrame(selection, index=returns.index)
    interaction_frame = pd.DataFrame(interaction, index=returns.index)
    active_frame = pd.DataFrame(active, index=returns.index)
    portfolio_exposure_frame = pd.DataFrame(portfolio_exposure, index=returns.index)
    benchmark_exposure_frame = pd.DataFrame(benchmark_exposure, index=returns.index)
    portfolio_return_frame = pd.DataFrame(portfolio_group_return, index=returns.index)
    benchmark_return_frame = pd.DataFrame(benchmark_group_return, index=returns.index)

    return {
        "daily_allocation": allocation_frame,
        "daily_selection": selection_frame,
        "daily_interaction": interaction_frame,
        "daily_active": active_frame,
        "cumulative_allocation": allocation_frame.cumsum(),
        "cumulative_selection": selection_frame.cumsum(),
        "cumulative_interaction": interaction_frame.cumsum(),
        "cumulative_active": active_frame.cumsum(),
        "portfolio_exposure": portfolio_exposure_frame,
        "benchmark_exposure": benchmark_exposure_frame,
        "portfolio_group_return": portfolio_return_frame,
        "benchmark_group_return": benchmark_return_frame,
        "summary": summarize_relative_group_attribution(
            allocation_frame,
            selection_frame,
            interaction_frame,
            active_frame,
            portfolio_exposure_frame,
            benchmark_exposure_frame,
        ),
    }


def summarize_relative_group_attribution(
    allocation: pd.DataFrame,
    selection: pd.DataFrame,
    interaction: pd.DataFrame,
    active: pd.DataFrame,
    portfolio_exposure: pd.DataFrame,
    benchmark_exposure: pd.DataFrame,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "total_allocation": allocation.sum(),
            "total_selection": selection.sum(),
            "total_interaction": interaction.sum(),
            "total_active": active.sum(),
            "average_portfolio_weight": portfolio_exposure.mean(),
            "average_benchmark_weight": benchmark_exposure.mean(),
            "average_active_weight": (portfolio_exposure - benchmark_exposure).mean(),
            "latest_portfolio_weight": portfolio_exposure.iloc[-1],
            "latest_benchmark_weight": benchmark_exposure.iloc[-1],
        }
    ).sort_values("total_active", ascending=False)


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.abs() > 1e-12))


def prefix_outputs(prefix: str, outputs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {f"{prefix}_{name}": frame for name, frame in outputs.items()}


def summarize_exposure(exposure: pd.DataFrame) -> pd.DataFrame:
    latest = exposure.iloc[-1] if not exposure.empty else pd.Series(dtype=float)
    summary = pd.DataFrame(
        {
            "latest_weight": latest,
            "average_weight": exposure.mean(),
            "max_weight": exposure.max(),
            "min_weight": exposure.min(),
        }
    )
    return summary.sort_values("latest_weight", ascending=False)


def summarize_contribution(contribution: pd.DataFrame, exposure: pd.DataFrame) -> pd.DataFrame:
    total = contribution.sum()
    average_daily = contribution.mean()
    active_days = (exposure.abs() > 1e-12).sum()
    average_when_held = contribution.where(exposure.abs() > 1e-12).mean()
    summary = pd.DataFrame(
        {
            "total_contribution": total,
            "average_daily_contribution": average_daily,
            "average_contribution_when_held": average_when_held,
            "active_days": active_days,
            "average_weight": exposure.mean(),
            "latest_weight": exposure.iloc[-1],
        }
    )
    return summary.sort_values("total_contribution", ascending=False)


def compute_style_return_attribution(
    returns: pd.DataFrame,
    weights: pd.DataFrame,
    style_factors: dict[str, pd.DataFrame],
    min_obs: int | None = None,
) -> dict[str, pd.DataFrame]:
    style_names = list(style_factors)
    min_obs = min_obs or max(len(style_names) + 2, 8)
    factor_return_rows = []
    exposure_rows = []
    contribution_rows = []
    residual_contribution_rows = []
    model_rows = []

    for date in returns.index:
        exposure_frame = style_exposure_frame(style_factors, date, returns.columns)
        row_returns = returns.loc[date].reindex(exposure_frame.index)
        regression_frame = exposure_frame.copy()
        regression_frame["return"] = row_returns
        regression_frame = regression_frame.dropna()
        if len(regression_frame) < min_obs:
            factor_return_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            exposure_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            contribution_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            residual_contribution_rows.append(pd.Series(0.0, index=returns.columns, name=date))
            model_rows.append(empty_style_model_row(date))
            continue

        y = regression_frame["return"].to_numpy(dtype=float)
        x = regression_frame[style_names].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(regression_frame)), x])
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        intercept = float(coefficients[0])
        factor_returns = pd.Series(coefficients[1:], index=style_names, dtype=float, name=date)

        day_weights = weights.loc[date].reindex(regression_frame.index).fillna(0.0)
        portfolio_style_exposure = regression_frame[style_names].mul(day_weights, axis=0).sum()
        style_contribution = portfolio_style_exposure * factor_returns
        fitted = pd.Series(design @ coefficients, index=regression_frame.index)
        residual = regression_frame["return"] - fitted
        residual_by_symbol = (day_weights * residual).reindex(returns.columns).fillna(0.0)
        residual_contribution = float(residual_by_symbol.sum())
        gross_exposure = float(day_weights.sum())
        intercept_contribution = gross_exposure * intercept
        style_total = float(style_contribution.sum())
        modeled_gross_return = intercept_contribution + style_total + residual_contribution
        actual_gross_return = float((weights.loc[date].reindex(returns.columns).fillna(0.0) * returns.loc[date]).sum())
        modeled_universe_gross_return = float((day_weights * regression_frame["return"]).sum())
        uncovered_contribution = actual_gross_return - modeled_universe_gross_return
        attributed_gross_return = modeled_gross_return + uncovered_contribution

        factor_return_rows.append(factor_returns)
        exposure_rows.append(portfolio_style_exposure.rename(date))
        contribution_rows.append(style_contribution.rename(date))
        residual_contribution_rows.append(residual_by_symbol.rename(date))
        model_rows.append(
            pd.Series(
                {
                    "intercept_return": intercept,
                    "intercept_contribution": intercept_contribution,
                    "style_contribution": style_total,
                    "residual_contribution": residual_contribution,
                    "modeled_gross_return": modeled_gross_return,
                    "modeled_universe_gross_return": modeled_universe_gross_return,
                    "uncovered_contribution": uncovered_contribution,
                    "attributed_gross_return": attributed_gross_return,
                    "actual_gross_return": actual_gross_return,
                    "attribution_gap": actual_gross_return - attributed_gross_return,
                    "model_error": modeled_universe_gross_return - modeled_gross_return,
                    "regression_observations": len(regression_frame),
                },
                name=date,
            )
        )

    factor_returns = pd.DataFrame(factor_return_rows, index=returns.index)
    style_exposure = pd.DataFrame(exposure_rows, index=returns.index)
    style_contribution = pd.DataFrame(contribution_rows, index=returns.index)
    residual_contribution = pd.DataFrame(residual_contribution_rows, index=returns.index).reindex(columns=returns.columns)
    style_model = pd.DataFrame(model_rows, index=returns.index)
    return {
        "daily_style_factor_returns": factor_returns,
        "daily_style_exposure": style_exposure,
        "daily_style_contribution": style_contribution,
        "cumulative_style_contribution": style_contribution.cumsum(),
        "style_contribution_summary": summarize_style_contribution(style_contribution, style_exposure, factor_returns),
        "daily_style_residual_contribution": residual_contribution,
        "cumulative_style_residual_contribution": residual_contribution.cumsum(),
        "style_residual_contribution_summary": summarize_symbol_contribution(residual_contribution),
        "daily_style_model_attribution": style_model,
    }


def compute_relative_style_attribution(
    returns: pd.DataFrame,
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    style_factors: dict[str, pd.DataFrame],
    min_obs: int | None = None,
) -> dict[str, pd.DataFrame]:
    style_names = list(style_factors)
    min_obs = min_obs or max(len(style_names) + 2, 8)
    factor_return_rows = []
    portfolio_exposure_rows = []
    benchmark_exposure_rows = []
    active_exposure_rows = []
    contribution_rows = []
    residual_contribution_rows = []
    model_rows = []

    for date in returns.index:
        exposure_frame = style_exposure_frame(style_factors, date, returns.columns)
        row_returns = returns.loc[date].reindex(exposure_frame.index)
        regression_frame = exposure_frame.copy()
        regression_frame["return"] = row_returns
        regression_frame = regression_frame.dropna()
        if len(regression_frame) < min_obs:
            factor_return_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            portfolio_exposure_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            benchmark_exposure_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            active_exposure_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            contribution_rows.append(pd.Series(index=style_names, dtype=float, name=date))
            residual_contribution_rows.append(pd.Series(0.0, index=returns.columns, name=date))
            model_rows.append(empty_relative_style_model_row(date))
            continue

        y = regression_frame["return"].to_numpy(dtype=float)
        x = regression_frame[style_names].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(regression_frame)), x])
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        intercept = float(coefficients[0])
        factor_returns = pd.Series(coefficients[1:], index=style_names, dtype=float, name=date)

        day_portfolio = portfolio_weights.loc[date].reindex(regression_frame.index).fillna(0.0)
        day_benchmark = benchmark_weights.loc[date].reindex(regression_frame.index).fillna(0.0)
        active_weights = day_portfolio - day_benchmark
        portfolio_style_exposure = regression_frame[style_names].mul(day_portfolio, axis=0).sum()
        benchmark_style_exposure = regression_frame[style_names].mul(day_benchmark, axis=0).sum()
        active_style_exposure = portfolio_style_exposure - benchmark_style_exposure
        style_contribution = active_style_exposure * factor_returns
        fitted = pd.Series(design @ coefficients, index=regression_frame.index)
        residual = regression_frame["return"] - fitted
        residual_by_symbol = (active_weights * residual).reindex(returns.columns).fillna(0.0)
        residual_contribution = float(residual_by_symbol.sum())
        active_gross_exposure = float(active_weights.sum())
        intercept_contribution = active_gross_exposure * intercept
        style_total = float(style_contribution.sum())
        modeled_active_return = intercept_contribution + style_total + residual_contribution
        full_active_weights = portfolio_weights.loc[date].reindex(returns.columns).fillna(0.0)
        full_active_weights = full_active_weights - benchmark_weights.loc[date].reindex(returns.columns).fillna(0.0)
        actual_active_return = float((full_active_weights * returns.loc[date]).sum())
        modeled_universe_active_return = float((active_weights * regression_frame["return"]).sum())
        uncovered_active_return = actual_active_return - modeled_universe_active_return
        attributed_active_return = modeled_active_return + uncovered_active_return

        factor_return_rows.append(factor_returns)
        portfolio_exposure_rows.append(portfolio_style_exposure.rename(date))
        benchmark_exposure_rows.append(benchmark_style_exposure.rename(date))
        active_exposure_rows.append(active_style_exposure.rename(date))
        contribution_rows.append(style_contribution.rename(date))
        residual_contribution_rows.append(residual_by_symbol.rename(date))
        model_rows.append(
            pd.Series(
                {
                    "intercept_return": intercept,
                    "intercept_contribution": intercept_contribution,
                    "style_contribution": style_total,
                    "residual_contribution": residual_contribution,
                    "modeled_active_return": modeled_active_return,
                    "modeled_universe_active_return": modeled_universe_active_return,
                    "uncovered_active_return": uncovered_active_return,
                    "attributed_active_return": attributed_active_return,
                    "actual_active_return": actual_active_return,
                    "attribution_gap": actual_active_return - attributed_active_return,
                    "model_error": modeled_universe_active_return - modeled_active_return,
                    "regression_observations": len(regression_frame),
                },
                name=date,
            )
        )

    factor_returns = pd.DataFrame(factor_return_rows, index=returns.index)
    portfolio_exposure = pd.DataFrame(portfolio_exposure_rows, index=returns.index)
    benchmark_exposure = pd.DataFrame(benchmark_exposure_rows, index=returns.index)
    active_exposure = pd.DataFrame(active_exposure_rows, index=returns.index)
    style_contribution = pd.DataFrame(contribution_rows, index=returns.index)
    residual_contribution = pd.DataFrame(residual_contribution_rows, index=returns.index).reindex(columns=returns.columns)
    style_model = pd.DataFrame(model_rows, index=returns.index)
    return {
        "daily_factor_returns": factor_returns,
        "portfolio_exposure": portfolio_exposure,
        "benchmark_exposure": benchmark_exposure,
        "active_exposure": active_exposure,
        "daily_contribution": style_contribution,
        "cumulative_contribution": style_contribution.cumsum(),
        "daily_residual_contribution": residual_contribution,
        "cumulative_residual_contribution": residual_contribution.cumsum(),
        "residual_contribution_summary": summarize_symbol_contribution(residual_contribution),
        "summary": summarize_relative_style_contribution(
            style_contribution,
            portfolio_exposure,
            benchmark_exposure,
            factor_returns,
        ),
        "daily_model_attribution": style_model,
    }


def style_exposure_frame(style_factors: dict[str, pd.DataFrame], date: pd.Timestamp, columns: pd.Index) -> pd.DataFrame:
    values = {}
    for style_name, frame in style_factors.items():
        if date not in frame.index:
            values[style_name] = pd.Series(index=columns, dtype=float)
        else:
            values[style_name] = frame.loc[date].reindex(columns)
    return pd.DataFrame(values, index=columns)


def summarize_style_contribution(
    contribution: pd.DataFrame,
    exposure: pd.DataFrame,
    factor_returns: pd.DataFrame,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "total_contribution": contribution.sum(),
            "average_daily_contribution": contribution.mean(),
            "average_exposure": exposure.mean(),
            "latest_exposure": exposure.iloc[-1],
            "average_factor_return": factor_returns.mean(),
            "factor_return_vol": factor_returns.std(ddof=0),
        }
    ).sort_values("total_contribution", ascending=False)


def summarize_relative_style_contribution(
    contribution: pd.DataFrame,
    portfolio_exposure: pd.DataFrame,
    benchmark_exposure: pd.DataFrame,
    factor_returns: pd.DataFrame,
) -> pd.DataFrame:
    active_exposure = portfolio_exposure - benchmark_exposure
    return pd.DataFrame(
        {
            "total_contribution": contribution.sum(),
            "average_daily_contribution": contribution.mean(),
            "average_portfolio_exposure": portfolio_exposure.mean(),
            "average_benchmark_exposure": benchmark_exposure.mean(),
            "average_active_exposure": active_exposure.mean(),
            "latest_portfolio_exposure": portfolio_exposure.iloc[-1],
            "latest_benchmark_exposure": benchmark_exposure.iloc[-1],
            "latest_active_exposure": active_exposure.iloc[-1],
            "average_factor_return": factor_returns.mean(),
            "factor_return_vol": factor_returns.std(ddof=0),
        }
    ).sort_values("total_contribution", ascending=False)


def summarize_symbol_contribution(contribution: pd.DataFrame) -> pd.DataFrame:
    if contribution.empty:
        return pd.DataFrame(
            columns=[
                "total_contribution",
                "average_daily_contribution",
                "average_contribution_when_active",
                "active_days",
                "latest_contribution",
            ]
        )
    active = contribution.abs() > 1e-12
    return pd.DataFrame(
        {
            "total_contribution": contribution.sum(),
            "average_daily_contribution": contribution.mean(),
            "average_contribution_when_active": contribution.where(active).mean(),
            "active_days": active.sum(),
            "latest_contribution": contribution.iloc[-1],
        }
    ).sort_values("total_contribution", ascending=False)


def enrich_symbol_summary_outputs(outputs: dict[str, pd.DataFrame], metadata: pd.DataFrame) -> None:
    for key in ["style_residual_contribution_summary", "residual_contribution_summary"]:
        if key in outputs:
            outputs[key] = add_symbol_metadata(outputs[key], metadata)


def add_symbol_metadata(summary: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or metadata.empty:
        return summary
    out = summary.copy()
    available = [column for column in ["name", "industry", "board"] if column in metadata.columns]
    if not available:
        return out
    symbol_metadata = metadata.reindex(out.index)[available]
    return pd.concat([symbol_metadata, out], axis=1)


def empty_style_model_row(date: pd.Timestamp) -> pd.Series:
    return pd.Series(
        {
            "intercept_return": np.nan,
            "intercept_contribution": np.nan,
            "style_contribution": np.nan,
            "residual_contribution": np.nan,
            "modeled_gross_return": np.nan,
            "modeled_universe_gross_return": np.nan,
            "uncovered_contribution": np.nan,
            "attributed_gross_return": np.nan,
            "actual_gross_return": np.nan,
            "attribution_gap": np.nan,
            "model_error": np.nan,
            "regression_observations": 0,
        },
        name=date,
    )


def empty_relative_style_model_row(date: pd.Timestamp) -> pd.Series:
    return pd.Series(
        {
            "intercept_return": np.nan,
            "intercept_contribution": np.nan,
            "style_contribution": np.nan,
            "residual_contribution": np.nan,
            "modeled_active_return": np.nan,
            "modeled_universe_active_return": np.nan,
            "uncovered_active_return": np.nan,
            "attributed_active_return": np.nan,
            "actual_active_return": np.nan,
            "attribution_gap": np.nan,
            "model_error": np.nan,
            "regression_observations": 0,
        },
        name=date,
    )


def save_attribution_outputs(outputs: dict[str, pd.DataFrame], out_dir: str | Path) -> dict[str, Path]:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for name, frame in outputs.items():
        file_path = path / f"{name}.csv"
        frame.to_csv(file_path, index=True, index_label=attribution_index_label(name, frame))
        saved[name] = file_path
    return saved


def attribution_index_label(name: str, frame: pd.DataFrame) -> str:
    if frame.index.name is not None:
        return str(frame.index.name)
    if name.endswith("residual_contribution_summary"):
        return "symbol"
    if name in {"style_contribution_summary", "relative_style_summary"}:
        return "factor"
    if name.startswith("average_") or name.endswith("_summary"):
        return "group"
    return "Date"
