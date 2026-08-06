from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.config import load_config
from cn_multifactor.pipeline import execute_backtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A-share multi-factor backtest.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "a_share_multifactor.example.yml"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic prices and indicators.")
    parser.add_argument("--out-dir", default=None, help="Optional output directory override.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    output_dir = PROJECT_ROOT / args.out_dir if args.out_dir else None
    run = execute_backtest(config, synthetic=args.synthetic, output_dir=output_dir)
    result = run["result"]
    print("Backtest complete.")
    for sleeve, metrics in result["metrics"].items():
        print(f"\n[{sleeve}]")
        for key, value in metrics.items():
            print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")
    print("\nOutputs:")
    for name, path in run["paths"].items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
