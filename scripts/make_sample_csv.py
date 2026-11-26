"""Generate a small labelled pixel CSV for local experiments.

Usage:
    python3 scripts/make_sample_csv.py samples/mnist_tiny.csv --n 200 --seed 1

The output is synthetic but well-formed: label 0..9 in the first column,
pixel values 0..255 in the remaining columns.
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", help="output CSV path")
    parser.add_argument("--n", type=int, default=200, help="sample count")
    parser.add_argument("--pixels", type=int, default=64,
                        help="pixel column count")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    labels = rng.integers(0, 10, size=args.n)
    # Give each class a slightly different mean so the data is learnable.
    base = (labels[:, None] * 7 + rng.normal(0, 18,
            size=(args.n, args.pixels)))
    pixels = np.clip(128 + base, 0, 255).round().astype(np.int64)
    table = np.column_stack([labels, pixels])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savetxt(args.out, table, delimiter=",", fmt="%d")
    print(f"wrote {args.n} rows x {args.pixels + 1} cols -> {args.out}")


if __name__ == "__main__":
    main()
