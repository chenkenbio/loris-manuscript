#!/usr/bin/env python3
"""Scorer inputs of the FAS exon-6 1 nt / 3 nt deletions and the OpenSplice scorer gate.

* ``data/scores/inputs/fas_del1v3.tsv``: the 124 FAS 1 nt / 3 nt deletions (every start,
  ``FAS_TABLE``: 63 x 1 nt + 61 x 3 nt) in the columns of csp001's
  ``score_mpra_variants.py``: ``variant_id, chrom, pos_hg38, ref, alt`` (VCF-anchored, the
  anchor is the base before the deleted block), ``strand = "+"`` and the transcript-oriented
  ``dist = variant - site`` to the exon's annotated sites, ``dist_to_acceptor = pos_hg38 -
  ACCEPTOR`` (the first exon base) and ``dist_to_donor = pos_hg38 - DONOR`` (the last), the
  Vex-seq / OpenSplice convention of that scorer. Plus ``k``, ``p`` (first deleted exon
  position, 1-based), ``seq_group`` and ``psi``, which the scorer ignores.
* ``data/scores/inputs/opensplice_gate.tsv``: ``N_GATE`` random (seed 0) + strand exonic
  OpenSplice 1 nt / 3 nt deletions, to check that ``score.sh`` reproduces
  ``eval_opensplice_del`` ``predictions.parquet`` (csp001 ``spliceai.base.m1``).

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

import polars as pl

LOGGER = logging.getLogger("make_inputs")
HERE = Path(__file__).resolve().parent
ANALYSIS = Path(os.path.expanduser("~/Documents/cisplice/cisplice"))
FAS_TABLE = Path(os.path.expanduser(
    "~/Documents/cisplice/cisplice-data/data/DANGO/fas_indel.GRCh38.tsv"))
OPENSPLICE = (ANALYSIS / "analysis/spliceai-pangolin_FT/mpra-eval/eval_opensplice_del/inputs"
              / "opensplice.mpra.partitioned.parquet")
CHROM = "chr10"
ACCEPTOR, DONOR = 89_010_753, 89_010_815  # FAS exon 6, hg38 1-based first / last base (+)
EXON_LEN = DONOR - ACCEPTOR + 1  # 63
LENGTHS = (1, 3)
N_GATE = 50
COLS = ["variant_id", "chrom", "pos_hg38", "ref", "alt", "strand", "dist_to_acceptor",
        "dist_to_donor"]


def fas_deletions(table: Path = FAS_TABLE) -> pl.DataFrame:
    """The FAS exon-6 deletions of ``LENGTHS`` (every start) as scorer rows.

    Parameters
    ----------
    table
        ``fas_indel.GRCh38.tsv`` (DANGO; names ``Del_k<k>_<p>-<p+k-1>``).

    Returns
    -------
    pl.DataFrame
        ``COLS`` + k, p, seq_group, psi.
    """

    df = (
        pl.read_csv(table, separator="\t")
        .filter(pl.col("class") == "deletion")
        .with_columns(pl.col("id").str.extract(r"^Del_k(\d+)_", 1).cast(pl.Int64).alias("k"),
                      pl.col("id").str.extract(r"_(\d+)-\d+$", 1).cast(pl.Int64).alias("p"))
        .filter(pl.col("k").is_in(LENGTHS))
        .with_columns(pl.lit("+").alias("strand"),
                      (pl.col("pos_hg38") - ACCEPTOR).alias("dist_to_acceptor"),
                      (pl.col("pos_hg38") - DONOR).alias("dist_to_donor"))
        .select(*COLS, "k", "p", "seq_group", "psi")
        .sort("k", "p")
    )
    assert (df["chrom"] == CHROM).all() and df["variant_id"].is_unique().all()
    # every start: p = 1 .. 63 - k + 1; the anchor is the base before exon position p
    for k in LENGTHS:
        assert df.filter(pl.col("k") == k)["p"].to_list() == list(range(1, EXON_LEN - k + 2)), k
    assert (df["pos_hg38"] == ACCEPTOR - 2 + df["p"]).all(), "anchor != base before p"
    assert (df["ref"].str.len_chars() == df["k"] + 1).all()
    assert (df["alt"] == df["ref"].str.slice(0, 1)).all()
    return df


def opensplice_gate(n: int = N_GATE, path: Path = OPENSPLICE) -> pl.DataFrame:
    """``n`` random (seed 0) + strand exonic OpenSplice 1 nt / 3 nt deletions.

    OpenSplice's ``position`` (the column csp001 scored them with) is renamed ``pos_hg38``,
    the column the FAS table uses, so one ``score.sh`` call shape serves both (equal in
    every row of the table).
    """

    df = pl.read_parquet(path, columns=["variant_id", "chrom", "position", "pos_hg38", "ref",
                                        "alt", "strand", "dist_to_acceptor", "dist_to_donor",
                                        "partition", "del_len"])
    assert (df["position"] == df["pos_hg38"]).all()
    pool = df.filter(pl.col("del_len").is_in(LENGTHS) & (pl.col("partition") == "exonic")
                     & (pl.col("strand") == "+"))
    LOGGER.info("gate pool: %s + strand exonic 1 / 3 nt deletions", f"{pool.height:,}")
    return pool.sample(n, seed=0).select(*COLS, "del_len").sort("variant_id")


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--outdir", default=str(HERE / "data/scores/inputs"),
                        help="output directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    out = Path(os.path.expanduser(args.outdir))
    out.mkdir(parents=True, exist_ok=True)
    fas = fas_deletions()
    LOGGER.info("FAS deletions per length:\n%s", fas.group_by("k").len().sort("k"))
    fas.write_csv(out / "fas_del1v3.tsv", separator="\t")
    gate = opensplice_gate()
    LOGGER.info("gate per length:\n%s", gate.group_by("del_len").len().sort("del_len"))
    gate.write_csv(out / "opensplice_gate.tsv", separator="\t")
    LOGGER.info("wrote %s, %s; done in %.1fs", out / "fas_del1v3.tsv",
                out / "opensplice_gate.tsv", time.time() - t0)


if __name__ == "__main__":
    main()
