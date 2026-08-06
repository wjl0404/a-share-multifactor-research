from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(
    close: pd.DataFrame,
    target_weights: pd.DataFrame,
    benchmark: str,
    commission_bps: float = 3.0,
    stamp_duty_bps: float = 5.0,
    buyable: pd.DataFrame | None = None,
    sellable: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | pd.Series | dict[str, float]]:
    returns = close.pct_change(fill_method=None).fillna(0.0)
    target_weights = target_weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    weights, blocked_buy_turnover, blocked_sell_turnover = build_executed_weights(
        target_weights=target_weights,
        buyable=buyable,
        sellable=sellable,
    )

    gross_returns = (weights * returns).sum(axis=1)

    delta = weights.diff().fillna(weights)
    buy_turnover = delta.clip(lower=0.0).sum(axis=1)
    sell_turnover = (-delta.clip(upper=0.0)).sum(axis=1)
    costs = buy_turnover * float(commission_bps) / 10000.0
    costs += sell_turnover * (float(commission_bps) + float(stamp_duty_bps)) / 10000.0
    net_returns = gross_returns - costs
    equity = (1.0 + net_returns).cumprod()

    benchmark = benchmark.upper()
    benchmark_returns = returns[benchmark] if benchmark in returns.columns else returns.mean(axis=1)
    benchmark_equity = (1.0 + benchmark_returns).cumprod()

    metrics = {
        "strategy": performance_metrics(net_returns, equity),
        "benchmark": performance_metrics(benchmark_returns, benchmark_equity),
        "relative": relative_performance_metrics(net_returns, benchmark_returns),
    }
    metrics["strategy"]["avg_daily_buy_turnover"] = float(buy_turnover.mean())
    metrics["strategy"]["avg_daily_sell_turnover"] = float(sell_turnover.mean())
    metrics["strategy"]["avg_blocked_buy_turnover"] = float(blocked_buy_turnover.mean())
    metrics["strategy"]["avg_blocked_sell_turnover"] = float(blocked_sell_turnover.mean())
    metrics["strategy"]["avg_gross_exposure"] = float(weights.sum(axis=1).mean())

    return {
        "returns": net_returns.rename("strategy_return"),
        "equity": equity.rename("strategy_equity"),
        "benchmark_returns": benchmark_returns.rename("benchmark_return"),
        "benchmark_equity": benchmark_equity.rename("benchmark_equity"),
        "weights": weights,
        "target_weights": target_weights,
        "buy_turnover": buy_turnover.rename("buy_turnover"),
        "sell_turnover": sell_turnover.rename("sell_turnover"),
        "blocked_buy_turnover": blocked_buy_turnover.rename("blocked_buy_turnover"),
        "blocked_sell_turnover": blocked_sell_turnover.rename("blocked_sell_turnover"),
        "costs": costs.rename("costs"),
        "metrics": metrics,
    }


def build_executed_weights(
    target_weights: pd.DataFrame,
    buyable: pd.DataFrame | None = None,
    sellable: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    desired = target_weights.shift(1).fillna(0.0)
    if buyable is None and sellable is None:
        zero = pd.Series(0.0, index=target_weights.index)
        return desired, zero, zero

    buyable = normalize_trade_mask(buyable, target_weights, default=True)
    sellable = normalize_trade_mask(sellable, target_weights, default=True)
    actual = pd.DataFrame(0.0, index=target_weights.index, columns=target_weights.columns)
    blocked_buy_turnover = pd.Series(0.0, index=target_weights.index)
    blocked_sell_turnover = pd.Series(0.0, index=target_weights.index)
    previous = pd.Series(0.0, index=target_weights.columns)

    for date in target_weights.index:
        wanted = desired.loc[date]
        delta = wanted - previous
        buy_delta = delta.clip(lower=0.0)
        sell_delta = delta.clip(upper=0.0)
        allowed_buy = buyable.loc[date]
        allowed_sell = sellable.loc[date]
        executed_delta = delta.copy()
        executed_delta.loc[(buy_delta > 0) & (~allowed_buy)] = 0.0
        executed_delta.loc[(sell_delta < 0) & (~allowed_sell)] = 0.0
        blocked_buy_turnover.loc[date] = float(buy_delta.loc[~allowed_buy].sum())
        blocked_sell_turnover.loc[date] = float((-sell_delta.loc[~allowed_sell]).sum())
        current = (previous + executed_delta).clip(lower=0.0)
        actual.loc[date] = current
        previous = current
    return actual, blocked_buy_turnover, blocked_sell_turnover


def normalize_trade_mask(mask: pd.DataFrame | None, target_weights: pd.DataFrame, default: bool) -> pd.DataFrame:
    if mask is None:
        return pd.DataFrame(default, index=target_weights.index, columns=target_weights.columns)
    return mask.reindex(index=target_weights.index, columns=target_weights.columns).fillna(default).astype(bool)


def performance_metrics(returns: pd.Series, equity: pd.Series) -> dict[str, float]:
    returns = returns.dropna()
    equity = equity.reindex(returns.index).dropna()
    if returns.empty or equity.empty:
        return {}
    years = max(len(returns) / 252.0, 1.0 / 252.0)
    ending = float(equity.iloc[-1])
    cagr = ending ** (1.0 / years) - 1.0 if ending > 0 else np.nan
    vol = float(returns.std(ddof=0) * np.sqrt(252))
    sharpe = float(returns.mean() / returns.std(ddof=0) * np.sqrt(252)) if returns.std(ddof=0) > 0 else np.nan
    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    return {
        "total_return": ending - 1.0,
        "cagr": float(cagr),
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": float(cagr / abs(max_drawdown)) if max_drawdown < 0 else np.nan,
        "win_rate": float((returns > 0).mean()),
    }


def relative_performance_metrics(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> dict[str, float]:
    aligned = pd.concat([strategy_returns.rename("strategy"), benchmark_returns.rename("benchmark")], axis=1).dropna()
    if aligned.empty:
        return {}
    active = aligned["strategy"] - aligned["benchmark"]
    strategy_equity = (1.0 + aligned["strategy"]).cumprod()
    benchmark_equity = (1.0 + aligned["benchmark"]).cumprod()
    strategy_metrics = performance_metrics(aligned["strategy"], strategy_equity)
    benchmark_metrics = performance_metrics(aligned["benchmark"], benchmark_equity)
    active_std = active.std(ddof=0)
    benchmark_var = aligned["benchmark"].var(ddof=0)
    beta = float(aligned["strategy"].cov(aligned["benchmark"], ddof=0) / benchmark_var) if benchmark_var > 0 else np.nan
    return {
        "active_total_return": float(strategy_equity.iloc[-1] / benchmark_equity.iloc[-1] - 1.0),
        "excess_cagr": float(strategy_metrics.get("cagr", np.nan) - benchmark_metrics.get("cagr", np.nan)),
        "tracking_error": float(active_std * np.sqrt(252)),
        "information_ratio": float(active.mean() / active_std * np.sqrt(252)) if active_std > 0 else np.nan,
        "beta_to_benchmark": beta,
        "annualized_alpha_zero_rf": float((aligned["strategy"] - beta * aligned["benchmark"]).mean() * 252) if not np.isnan(beta) else np.nan,
        "correlation": float(aligned["strategy"].corr(aligned["benchmark"])),
    }
