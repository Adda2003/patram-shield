#!/usr/bin/env python3
"""Generate the deterministic 90-document PatramSafe-India-90 benchmark dataset."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from patram_shield.benchmarks.synthetic_gen import generate_patram_safe_india_90


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "patram_safe_india_90",
        help="Destination folder for images and manifest.jsonl",
    )
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    manifest = generate_patram_safe_india_90(args.output_dir, seed=args.seed)
    by_type = Counter(m["doc_type"] for m in manifest)
    by_split = Counter(m["split"] for m in manifest)
    by_cat = Counter(m["category"] for m in manifest)

    print(f"Generated {len(manifest)} synthetic documents in {args.output_dir}")
    print(f"  By type    : {dict(by_type)}")
    print(f"  By split   : {dict(by_split)}")
    print(f"  By category: {dict(by_cat)}")


if __name__ == "__main__":
    main()
