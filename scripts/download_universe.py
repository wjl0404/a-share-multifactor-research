from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cn_multifactor.downloaders import download_index_constituents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download A-share index constituents via AkShare.")
    parser.add_argument("--source", default="csi300", help="csi300, csi500, csi1000, or an AkShare index code.")
    parser.add_argument("--out", default="data/universes/csi300_current.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = download_index_constituents(args.source)
    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"Universe rows: {len(frame)}")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
