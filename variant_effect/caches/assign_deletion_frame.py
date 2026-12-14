#!/usr/bin/env python3
r"""Classify OpenSplice deletions by how they sit relative to codons (csp001 §E).

For each deletion (0-based deleted bases ``[del_start, del_start + del_len)``, both
strands) the GENCODE v46 ORF track gives a transcript-oriented codon position per base.
Classification is **outcome-based**: a deletion inside a repeat can be placed at several
positions that yield the same alt sequence, so every equivalent placement (left/right
rolling) is considered.

``frame_class``:

* ``aligned`` -- in-frame (del_len % 3 == 0), every placement is clean CDS, and at least
  one placement starts at codon position 1 (removes whole codons: p.del).
* ``straddling`` -- in-frame, every placement is clean CDS, none starts at codon
  position 1 (fuses two partial codons into a junction codon: p.delins).
* ``frameshift`` -- del_len % 3 != 0 (Δ1), every placement is clean CDS.
* ``noncoding`` -- the literal span carries no CDS bit.
* ``other`` -- partial CDS, isoform-ambiguous phase, stop codon, or a shift leaving CDS.

A placement is clean CDS when each base has exactly one phase bit, no stop bit, and
phases step 1->2->3->1 in transcript order. ``first_phase`` is the transcript-5′ codon
position (1/2/3) of the literal placement (null when it is not clean CDS); ``n_equiv``
is the number of equivalent placements.

Output: ``--out`` parquet with ``variant_key, frame_class, first_phase, n_equiv``.
Needs the torch env (``loris_core`` importable).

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

LOGGER = logging.getLogger("assign_deletion_frame")

GENOME_H5 = "~/db/gencode/GRCh38/GRCh38.primary_assembly.genome.fa.h5"
ORF_H5 = "/data1/Documents/cisplice/cisplice-data/data/ORF/gencode.v46.ORF.GRCh38.h5"
FRAME_CLASSES = ("aligned", "straddling", "frameshift", "noncoding", "other")


def equivalent_starts(seq: np.ndarray, start: int, length: int) -> list[int]:
    """Return every start giving the same alt sequence as deleting ``[start, start+length)``.

    Parameters
    ----------
    seq
        Integer-coded window (``N`` = 0 never matches).
    start, length
        Literal deletion start (window index) and length.

    Returns
    -------
    list[int]
        Sorted equivalent starts, including ``start``.
    """
    lo = 0
    while start - lo - 1 >= 0 and seq[start - lo - 1] != 0 \
            and seq[start - lo - 1] == seq[start - lo - 1 + length]:
        lo += 1
    hi = 0
    while start + hi + length < seq.size and seq[start + hi] != 0 \
            and seq[start + hi] == seq[start + hi + length]:
        hi += 1
    return list(range(start - lo, start + hi + 1))


def five_prime_phase(labels: np.ndarray, stop: np.ndarray, start: int, length: int,
                     strand: str) -> int | None:
    """Return the 0-based transcript-5′ codon position of a clean-CDS placement, else None."""
    sub = labels[start:start + length]
    if (sub.sum(axis=1) != 1).any() or stop[start:start + length].any():
        return None
    phase = sub.argmax(axis=1)
    if strand == "-":
        phase = phase[::-1]
    if length > 1 and not np.all(np.diff(phase) % 3 == 1):
        return None
    return int(phase[0])


def classify_deletion(seq: np.ndarray, labels: np.ndarray, stop: np.ndarray, start: int,
                      length: int, strand: str) -> tuple[str, int | None, int]:
    """Classify one deletion from local window arrays.

    Parameters
    ----------
    seq
        Integer-coded plus-strand window, shape ``(W,)``.
    labels
        ORF codon-position multi-hot for ``strand`` in genomic order, shape ``(W, 3)``.
    stop
        Stop-codon flags, shape ``(W,)`` or ``(W, 1)``.
    start, length
        Literal deletion start (window index) and length.
    strand
        ``"+"`` or ``"-"``.

    Returns
    -------
    tuple[str, int | None, int]
        ``(frame_class, first_phase, n_equiv)``; ``first_phase`` is 1-based.
    """
    stop = np.asarray(stop).reshape(-1)
    starts = equivalent_starts(seq, start, length)
    phases = [five_prime_phase(labels, stop, s, length, strand) for s in starts]
    literal = phases[starts.index(start)]
    first_phase = None if literal is None else literal + 1
    if all(p is not None for p in phases):
        if length % 3:
            frame_class = "frameshift"
        else:
            frame_class = "aligned" if 0 in phases else "straddling"
    elif labels[start:start + length].sum() == 0 and not stop[start:start + length].any():
        frame_class = "noncoding"
    else:
        frame_class = "other"
    return frame_class, first_phase, len(starts)


def classify_table(table: pl.DataFrame, genome_h5: str, orf_h5: str, flank: int) -> pl.DataFrame:
    """Fetch one sequence + ORF window per deletion and classify it."""
    from loris_core._io import GenomeH5, ORFTrackH5  # torch env only

    genome = GenomeH5(os.path.expandvars(os.path.expanduser(genome_h5)))
    orf = ORFTrackH5(orf_h5)
    rows = []
    n_edge = 0
    for i, r in enumerate(table.iter_rows(named=True)):
        s, length, chrom, strand = r["del_start"], r["del_len"], r["chrom"], r["strand"]
        lo, hi = s - flank, s + length + flank
        seq = np.asarray(genome.fetch(chrom, lo, hi))
        labels, stop = orf.fetch(chrom, lo, hi, strand, return_stop_codon=True)
        frame_class, first_phase, n_equiv = classify_deletion(seq, labels, stop, flank,
                                                              length, strand)
        n_edge += n_equiv > flank
        rows.append((r["variant_id"], frame_class, first_phase, n_equiv))
        if (i + 1) % 50_000 == 0:
            LOGGER.info("classified %s / %s", f"{i + 1:,}", f"{table.height:,}")
    if n_edge:
        LOGGER.warning("%d deletions have more equivalent placements than --flank=%d; "
                       "their rolling may be truncated", n_edge, flank)
    return pl.DataFrame(rows, schema={"variant_key": pl.String, "frame_class": pl.String,
                                      "first_phase": pl.Int8, "n_equiv": pl.Int32},
                        orient="row")


def log_counts(frame: pl.DataFrame, table: pl.DataFrame) -> None:
    """Log outcome classes, literal-vs-outcome cross-tab, and the n_equiv distribution."""
    joined = frame.join(table.select(pl.col("variant_id").alias("variant_key"), "del_len"),
                        on="variant_key")
    with pl.Config(tbl_rows=100, tbl_cols=20):
        LOGGER.info("frame_class x del_len:\n%s",
                    joined.sort("del_len").pivot(on="del_len", index="frame_class",
                                                 values="n_equiv", aggregate_function="len"))
        literal = pl.when(pl.col("first_phase").is_null()).then(pl.lit("not_cds")) \
            .when(pl.col("first_phase") == 1).then(pl.lit("aligned")) \
            .otherwise(pl.lit("straddling"))
        LOGGER.info("in-frame literal (first_phase) vs outcome:\n%s",
                    joined.filter(pl.col("del_len") % 3 == 0)
                    .group_by("del_len", literal.alias("literal"), "frame_class").len()
                    .sort("del_len", "literal", "frame_class"))
        LOGGER.info("n_equiv among clean-CDS classes:\n%s",
                    joined.filter(pl.col("frame_class").is_in(["aligned", "straddling",
                                                               "frameshift"]))
                    .group_by("n_equiv").len().sort("n_equiv"))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partitioned", required=True,
                   help="opensplice.mpra.partitioned.parquet (chrom, strand, del_start, "
                        "del_len, variant_id)")
    p.add_argument("--out", required=True, help="output deletion_frame.parquet")
    p.add_argument("--genome-h5", default=GENOME_H5)
    p.add_argument("--orf-h5", default=ORF_H5)
    p.add_argument("--flank", type=int, default=100, help="window bp each side")
    return p.parse_args()


def main() -> None:
    """Classify every deletion and write the frame table."""
    args = parse_args()
    out = Path(os.path.expandvars(os.path.expanduser(args.out)))
    out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    started = time.monotonic()
    LOGGER.info("command=%s", shlex.join(sys.argv))
    LOGGER.info("cwd=%s", Path.cwd())
    table = (pl.read_parquet(os.path.expandvars(os.path.expanduser(args.partitioned)),
                             columns=["variant_id", "chrom", "strand", "del_start", "del_len"])
             .filter(pl.col("del_len") > 0))
    if table["variant_id"].n_unique() != table.height:
        raise ValueError("duplicate variant_id among deletions")
    LOGGER.info("%s deletions", f"{table.height:,}")
    frame = classify_table(table, args.genome_h5, args.orf_h5, args.flank)
    frame.write_parquet(out)
    log_counts(frame, table)
    LOGGER.info("wrote %s (%s rows); run time %.1fs", out, f"{frame.height:,}",
                time.monotonic() - started)


if __name__ == "__main__":
    main()
