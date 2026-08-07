from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.attribution import compute_return_attribution, load_or_build_benchmark_weights, save_attribution_outputs
from cn_multifactor.config import load_config
from cn_multifactor.exposure import load_metadata
from cn_multifactor.pipeline import execute_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share industry, board, style, and relative attribution.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", default="outputs/attribution")
    parser.add_argument("--benchmark-weights-file", default=None, help="Optional benchmark constituent weights CSV for relative attribution.")
    parser.add_argument("--benchmark-fill-method", choices=["none", "ffill"], default=None, help="Optional fill method for sparse benchmark weights.")
    parser.add_argument("--no-benchmark-fallback", action="store_true", help="Disable equal-weight eligible benchmark fallback when no weights file is set.")
    return parser.parse_args()


def build_model_reconciliation_summary(outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    specs = [
        ("style", "daily_style_model_attribution", "actual_gross_return", "attributed_gross_return"),
        ("relative_style", "relative_style_daily_model_attribution", "actual_active_return", "attributed_active_return"),
    ]
    for model_name, key, actual_col, attributed_col in specs:
        frame = outputs.get(key)
        if frame is None or frame.empty or "attribution_gap" not in frame.columns:
            continue
        gap = pd.to_numeric(frame["attribution_gap"], errors="coerce").dropna()
        if gap.empty:
            continue
        actual = pd.to_numeric(frame.get(actual_col), errors="coerce") if actual_col in frame else pd.Series(dtype=float)
        attributed = pd.to_numeric(frame.get(attributed_col), errors="coerce") if attributed_col in frame else pd.Series(dtype=float)
        rows.append(
            {
                "model": model_name,
                "observations": int(gap.count()),
                "max_abs_attribution_gap": float(gap.abs().max()),
                "mean_abs_attribution_gap": float(gap.abs().mean()),
                "latest_attribution_gap": float(gap.iloc[-1]),
                "latest_actual_return": float(actual.dropna().iloc[-1]) if not actual.dropna().empty else pd.NA,
                "latest_attributed_return": float(attributed.dropna().iloc[-1]) if not attributed.dropna().empty else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def save_model_reconciliation_summary(summary: pd.DataFrame, out_dir: Path) -> Path | None:
    if summary.empty:
        return None
    path = out_dir / "model_reconciliation_summary.csv"
    summary.to_csv(path, index=False)
    return path


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.benchmark_weights_file:
        config.setdefault("attribution", {})["benchmark_weights_file"] = args.benchmark_weights_file
    if args.benchmark_fill_method:
        config.setdefault("attribution", {})["benchmark_fill_method"] = args.benchmark_fill_method
    if args.no_benchmark_fallback:
        config.setdefault("attribution", {})["benchmark_fallback"] = "none"
    run = execute_backtest(config, synthetic=args.synthetic, output_dir=PROJECT_ROOT / args.out_dir / "backtest")
    metadata = load_metadata(config)
    if metadata.empty:
        raise FileNotFoundError("No metadata loaded. Set data.metadata_file or add a metadata CSV.")
    benchmark_weights, benchmark_source = load_or_build_benchmark_weights(
        config=config,
        index=run["market_data"].close.index,
        columns=run["market_data"].close.columns,
        eligible=run["eligible"],
    )
    outputs = compute_return_attribution(
        close=run["market_data"].close,
        weights=run["result"]["weights"],
        metadata=metadata,
        style_factors=run["normalized_factors"],
        benchmark_weights=benchmark_weights,
    )
    out_dir = PROJECT_ROOT / args.out_dir
    paths = save_attribution_outputs(outputs, out_dir)
    reconciliation = build_model_reconciliation_summary(outputs)
    reconciliation_path = save_model_reconciliation_summary(reconciliation, out_dir)
    if reconciliation_path is not None:
        paths["model_reconciliation_summary"] = reconciliation_path
    print("Attribution complete.")
    print(f"Benchmark weights: {benchmark_source}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    print("\nIndustry contribution summary:")
    print(outputs["industry_contribution_summary"].to_string())
    print("\nBoard contribution summary:")
    print(outputs["board_contribution_summary"].to_string())
    if "style_contribution_summary" in outputs:
        print("\nStyle contribution summary:")
        print(outputs["style_contribution_summary"].to_string())
    if "relative_industry_summary" in outputs:
        print("\nRelative industry attribution summary:")
        print(outputs["relative_industry_summary"].to_string())
    if "relative_style_summary" in outputs:
        print("\nRelative style attribution summary:")
        print(outputs["relative_style_summary"].to_string())
    if not reconciliation.empty:
        print("\nModel attribution reconciliation:")
        print(reconciliation.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
