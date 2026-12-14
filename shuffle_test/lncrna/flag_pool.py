#!/usr/bin/env python3
"""csh016 pool: the builder's kept lncRNA exons minus any exon overlapping a CDS.

Reads the skill builder's manifest (``build_lncrna_exon_set.py -n 0``: every examined
internal, constitutive lncRNA exon), keeps ``status == "kept"`` and flags each exon against
every ``CDS`` feature of the GENCODE annotation GTF (v50lift37, GRCh37): ``cds_overlap`` =
``same`` (a CDS on the exon's strand), ``opposite`` (a CDS on the other strand only) or
``none``. Exons with any overlap are dropped, so both cohort versions (full / CPC2-free)
hold no annotated coding sequence on either strand.

Writes ``--out`` (builder columns + ``cds_overlap``, overlaps removed) and logs the counts
per CPC2 label (``coding_potential``: ``coding_like`` / ``noncoding``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

LOGGER = logging.getLogger("flag_pool")
HOME = os.path.expanduser("~")
GTF = f"{HOME}/db/gencode/annotations/GRCh37/gencode.v50lift37.annotation.gtf.gz"
MIN_LEN, MAX_LEN = 100, 5000  # exon length window [MIN_LEN, MAX_LEN)


def read_cds(gtf: str | Path) -> pl.DataFrame:
    """Every ``CDS`` feature of a GENCODE GTF as 0-based half-open ``chrom, start, end, strand``."""

    df = pl.read_csv(gtf, separator="\t", has_header=False, comment_prefix="#",
                     quote_char=None, columns=[0, 2, 3, 4, 6],
                     new_columns=["chrom", "feature", "start1", "end1", "strand"])
    return (df.filter(pl.col("feature") == "CDS")
            .select("chrom", (pl.col("start1") - 1).alias("start"),
                    pl.col("end1").alias("end"), "strand"))


def merge(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge half-open intervals into sorted, disjoint blocks ``(block_starts, block_ends)``."""

    order = np.argsort(starts, kind="stable")
    s, e = starts[order], ends[order]
    new = np.r_[True, s[1:] > np.maximum.accumulate(e)[:-1]]
    first = np.flatnonzero(new)
    return s[first], np.maximum.reduceat(e, first)


def overlaps(starts: np.ndarray, ends: np.ndarray, blocks: tuple[np.ndarray, np.ndarray]
             ) -> np.ndarray:
    """Whether each ``[start, end)`` overlaps any merged block (sorted, disjoint)."""

    b_start, b_end = blocks
    if b_start.size == 0:
        return np.zeros(starts.shape[0], dtype=bool)
    idx = np.searchsorted(b_start, ends, side="left") - 1  # last block starting before end
    return (idx >= 0) & (b_end[np.clip(idx, 0, None)] > starts)


def flag_cds(exons: pl.DataFrame, cds: pl.DataFrame) -> pl.DataFrame:
    """Add ``cds_overlap`` (``same`` > ``opposite`` > ``none``) to every exon."""

    blocks = {(c, s): merge(g["start"].to_numpy(), g["end"].to_numpy())
              for (c, s), g in cds.group_by(["chrom", "strand"])}
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    parts = []
    for (chrom, strand), g in exons.group_by(["chrom", "strand"]):
        start, end = g["exon_start"].to_numpy(), g["exon_end"].to_numpy()
        other = "-" if strand == "+" else "+"
        same = overlaps(start, end, blocks.get((chrom, strand), empty))
        opp = overlaps(start, end, blocks.get((chrom, other), empty))
        label = np.where(same, "same", np.where(opp, "opposite", "none"))
        parts.append(g.with_columns(pl.Series("cds_overlap", label)))
    order = exons["exon_id"].to_list()  # keep the builder's (seeded) row order
    return (pl.concat(parts).with_columns(
        pl.col("exon_id").replace_strict({e: i for i, e in enumerate(order)}).alias("_r"))
        .sort("_r").drop("_r"))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True,
                        help="build_lncrna_exon_set.py manifest (every examined exon)")
    parser.add_argument("--gtf", default=GTF, help=f"GENCODE annotation GTF (default {GTF})")
    parser.add_argument("--out", required=True, help="output pool TSV (overlaps removed)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    manifest = pl.read_csv(os.path.expanduser(args.manifest), separator="\t",
                           infer_schema_length=0)  # all strings: write back unchanged
    LOGGER.info("manifest: %d examined, status %s", manifest.height,
                dict(manifest["status"].value_counts().iter_rows()))
    kept = (manifest.filter(pl.col("status") == "kept")
            .with_columns(pl.col("exon_start", "exon_end", "exon_len").cast(pl.Int64)))
    bad = kept.filter((pl.col("exon_len") < MIN_LEN) | (pl.col("exon_len") >= MAX_LEN)
                      | (pl.col("exon_end") - pl.col("exon_start") != pl.col("exon_len")))
    assert bad.height == 0, f"{bad.height} kept exons outside [{MIN_LEN}, {MAX_LEN}):\n{bad}"
    assert kept["exon_id"].n_unique() == kept.height, "duplicate exon ids"

    cds = read_cds(os.path.expanduser(args.gtf))
    LOGGER.info("CDS features: %d (%s)", cds.height, args.gtf)
    flagged = flag_cds(kept, cds)
    with pl.Config(tbl_rows=-1):
        LOGGER.info("CDS overlap x CPC2 label:\n%s",
                    flagged.group_by("cds_overlap", "coding_potential").len()
                    .sort("cds_overlap", "coding_potential"))
    pool = flagged.filter(pl.col("cds_overlap") == "none")
    assert pool.height > 0 and (pool["cds_overlap"] == "none").all()
    LOGGER.info("pool: %d of %d kept exons have no CDS overlap; CPC2 %s; %d genes",
                pool.height, kept.height,
                dict(pool["coding_potential"].value_counts().iter_rows()),
                pool["gene_id"].n_unique())
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    pool.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows) in %.1fs", out, pool.height, time.time() - t0)


if __name__ == "__main__":
    main()
