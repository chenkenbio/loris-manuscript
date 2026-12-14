#!/usr/bin/env python3
r"""Average N per-model MPRA score TSVs into one ensemble prediction TSV.

Each input is a per-variant score TSV from ``score_mpra_variants.py`` (a key column
[``variant_id`` for OpenSplice, ``id`` for MFASS] + ``score`` [+ diagnostic columns]).
This averages the ``score`` column across the N models on the ``--key-col`` key
(inner-joined, so every model must have scored the same variant set) and writes an
ensemble TSV with the same key column.

The mean of signed alt-minus-ref deltas is itself a valid inclusion-oriented score,
so the ensemble TSV feeds the eval skill unchanged (``--score-sign inclusion``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-tsv", nargs="+", required=True, help="N per-model score TSVs")
    p.add_argument("--out-tsv", required=True, help="output ensemble TSV")
    p.add_argument("--score-col", default="score", help="column to average (default: score)")
    p.add_argument("--key-col", default="variant_id",
                   help="key column to join on + emit (default: variant_id; MFASS: id)")
    return p.parse_args()


def main() -> None:
    """Average the score column across models on variant_id and write the ensemble."""
    args = parse_args()
    t0 = time.time()

    merged: pl.DataFrame | None = None
    for i, path in enumerate(args.in_tsv):
        df = pl.read_csv(path, separator="\t", comment_prefix="#",
                         columns=[args.key_col, args.score_col])
        df = df.rename({args.score_col: f"s{i}"})
        merged = df if merged is None else merged.join(df, on=args.key_col, how="inner")

    assert merged is not None
    score_cols = [f"s{i}" for i in range(len(args.in_tsv))]
    ens = merged.select(
        args.key_col,
        pl.mean_horizontal(score_cols).alias("score"),
    )

    # Clean TSV (no '#' header) so the MPRA eval skill's plain pl.read_csv accepts it.
    out_path = Path(args.out_tsv).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ens.write_csv(out_path, separator="\t")

    members = ", ".join(Path(p).name for p in args.in_tsv)
    print(f"wrote {out_path} ({ens.height} rows, {len(args.in_tsv)} models: {members}, "
          f"{time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
