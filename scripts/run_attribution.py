from __future__ import annotations

import argparse
import sys
from pathlib import Path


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
    paths = save_attribution_outputs(outputs, PROJECT_ROOT / args.out_dir)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
