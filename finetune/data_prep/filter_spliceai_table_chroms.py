#!/usr/bin/env python3
"""Filter an 8-column SpliceAI table to chromosomes present in a genome HDF5."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import h5py
import polars as pl

logger = logging.getLogger("filter_spliceai_table_chroms")

COLS = ["gene", "paralog", "chrom", "strand", "start", "end", "jn_start", "jn_end"]


def expand_path(path: str | Path) -> Path:
    """Expand ``~`` and environment variables in a filesystem path."""
    return Path(os.path.expandvars(os.path.expanduser(str(path))))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", required=True, type=expand_path,
                   help="Input headerless 8-column SpliceAI table.")
    p.add_argument("--genome-h5", required=True, type=expand_path,
                   help="Genome HDF5 whose top-level keys are valid chromosomes.")
    p.add_argument("--out", required=True, type=expand_path,
                   help="Filtered output table.")
    p.add_argument("--dropped-out", required=True, type=expand_path,
                   help="Headered TSV of rows dropped because chrom is absent.")
    return p.parse_args()


def main() -> None:
    """Filter table rows and write kept/dropped outputs."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    t0 = time.time()
    logger.info("cwd=%s", os.getcwd())
    logger.info("table=%s genome_h5=%s", args.table, args.genome_h5)

    with h5py.File(args.genome_h5) as h5:
        chroms = set(h5.keys())
    logger.info("loaded %d chromosome keys", len(chroms))

    df = pl.read_csv(args.table, separator="\t", has_header=False, new_columns=COLS)
    keep = df.filter(pl.col("chrom").is_in(chroms))
    dropped = df.filter(~pl.col("chrom").is_in(chroms))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    keep.select(COLS).write_csv(args.out, separator="\t", include_header=False)
    dropped.select(COLS).write_csv(args.dropped_out, separator="\t")

    logger.info("kept %d/%d rows -> %s", keep.height, df.height, args.out)
    logger.info("dropped %d rows -> %s", dropped.height, args.dropped_out)
    if dropped.height:
        counts = dropped.group_by("chrom").len().sort("chrom")
        logger.info("dropped chrom counts: %s", counts.rows())
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
