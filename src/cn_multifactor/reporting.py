from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import resolve_path


def save_backtest_outputs(config: dict, result: dict, score: pd.DataFrame, overlay: pd.Series) -> dict[str, Path]:
    out_dir = resolve_path(config, config.get("output", {}).get("dir", "outputs/latest"))
    if out_dir is None:
        raise ValueError("output.dir is required")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "metrics.csv"
    flatten_metrics(result["metrics"]).to_csv(metrics_path)

    curve = pd.concat(
        [
            result["equity"],
            result["benchmark_equity"],
            result["returns"],
            result["benchmark_returns"],
            result["buy_turnover"],
            result["sell_turnover"],
            result["blocked_buy_turnover"],
            result["blocked_sell_turnover"],
            result["costs"],
            overlay.rename("market_overlay"),
        ],
        axis=1,
    )
    daily_path = out_dir / "daily_backtest.csv"
    curve.to_csv(daily_path, index_label="Date")

    latest_weights = result["weights"].iloc[-1].sort_values(ascending=False)
    latest_weights = latest_weights[latest_weights.abs() > 1e-9]
    weights_path = out_dir / "latest_weights.csv"
    latest_weights.rename("weight").to_csv(weights_path, index_label="Ticker")

    latest_scores = score.iloc[-1].sort_values(ascending=False)
    scores_path = out_dir / "latest_scores.csv"
    latest_scores.rename("score").to_csv(scores_path, index_label="Ticker")

    plot_path = out_dir / "equity_curve.png"
    save_equity_plot(curve, plot_path)
    return {
        "metrics": metrics_path,
        "daily_backtest": daily_path,
        "latest_weights": weights_path,
        "latest_scores": scores_path,
        "equity_curve": plot_path,
    }


def flatten_metrics(metrics: dict) -> pd.DataFrame:
    rows = []
    for sleeve, values in metrics.items():
        for metric, value in values.items():
            rows.append({"sleeve": sleeve, "metric": metric, "value": value})
    return pd.DataFrame(rows).set_index(["sleeve", "metric"])


def save_equity_plot(curve: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    curve[["strategy_equity", "benchmark_equity"]].plot(ax=ax)
    ax.set_title("A-Share Strategy vs Benchmark")
    ax.set_xlabel("")
    ax.set_ylabel("Growth of 1")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
