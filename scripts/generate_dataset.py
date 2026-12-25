#!/usr/bin/env python3
"""Generate the deterministic PatramSafe-India-480 synthetic benchmark dataset (bundled OFL fonts, zero real PII)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from patram_shield.benchmarks.synthetic_gen import generate_patram_safe_india_480


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "patram_safe_india_480",
        help="Target output directory for PatramSafe-India-480 images and manifest.jsonl",
    )
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    manifest = generate_patram_safe_india_480(args.output_dir, seed=args.seed)
    n_cal = sum(1 for r in manifest if r["split"] == "cal")
    n_test = sum(1 for r in manifest if r["split"] == "test")
    print(f"Generated {len(manifest)} documents ({n_cal} cal / {n_test} test) in {args.output_dir}")


if __name__ == "__main__":
    main()
