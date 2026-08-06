from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config
from cn_multifactor.exposure import compute_concentration, compute_group_exposure, compute_style_exposure, load_metadata
from cn_multifactor.pipeline import execute_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share industry and board exposure diagnostics.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", default="outputs/exposure_diagnostics")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    run = execute_backtest(config, synthetic=args.synthetic, output_dir=PROJECT_ROOT / args.out_dir / "backtest")
    metadata = load_metadata(config)
    if metadata.empty:
        raise FileNotFoundError("No metadata loaded. Set data.metadata_file or add a metadata CSV.")
    weights = run["target_weights"]
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    industry = compute_group_exposure(weights, metadata, "industry")
    board = compute_group_exposure(weights, metadata, "board")
    style = compute_style_exposure(weights, run["normalized_factors"])
    concentration = compute_concentration(weights)
    latest = weights.iloc[-1]
    latest = latest[latest.abs() > 1e-9].sort_values(ascending=False).rename("weight").to_frame()
    latest["industry"] = metadata["industry"].reindex(latest.index)
    latest["board"] = metadata["board"].reindex(latest.index)
    latest["score"] = run["score"].iloc[-1].reindex(latest.index)

    paths = {
        "historical_industry_exposure": out_dir / "historical_industry_exposure.csv",
        "historical_board_exposure": out_dir / "historical_board_exposure.csv",
        "historical_style_exposure": out_dir / "historical_style_exposure.csv",
        "concentration": out_dir / "concentration.csv",
        "latest_positions": out_dir / "latest_positions.csv",
    }
    industry.to_csv(paths["historical_industry_exposure"], index_label="Date")
    board.to_csv(paths["historical_board_exposure"], index_label="Date")
    style.to_csv(paths["historical_style_exposure"], index_label="Date")
    concentration.to_csv(paths["concentration"], index_label="Date")
    latest.to_csv(paths["latest_positions"], index_label="Ticker")

    print("Exposure diagnostics complete.")
    for name, path in paths.items():
        print(f"{name}: {path}")
    print("\nLatest positions:")
    print(latest.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
