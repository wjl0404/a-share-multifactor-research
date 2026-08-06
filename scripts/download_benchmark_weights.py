from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.downloaders import download_index_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download latest CSI index constituent weights via AkShare.")
    parser.add_argument("--source", default="csi300", help="csi300, csi500, csi1000, or a CSI index code such as 000300.")
    parser.add_argument("--out", default="data/benchmarks/csi300_current_weights.csv")
    parser.add_argument("--no-normalize", action="store_true", help="Keep downloaded decimal weights instead of normalizing each date to 1.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = download_index_weights(args.source, normalize=not args.no_normalize)
    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Benchmark weight rows: {len(frame)}")
    if not frame.empty:
        print(f"Dates: {frame['Date'].min().date()} to {frame['Date'].max().date()}")
        print(f"Weight sum by date:")
        print(frame.groupby("Date")["weight"].sum().to_string())
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
