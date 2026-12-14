#!/usr/bin/env python3
"""csp059: scorer input of all 7,918 FAS exon-6 variants (exact-site readout).

``inputs/fas.refined.GRCh38.tsv``: every row of the DANGO FAS table (189 substitutions,
1,985 deletions, 5,744 insertions; ``extended_fig_del1v3_fas/make_inputs.FAS_TABLE``) in the
columns of the lab scorers (``score_mpra_variants.py`` and the csp043 insertion wrapper):
``variant_id, chrom, pos_hg38, ref, alt`` (VCF-anchored), ``strand = "+"`` and the
transcript-oriented ``dist = variant - site`` to the exon's annotated sites
(``dist_to_acceptor = pos_hg38 - ACCEPTOR``, the first exon base; ``dist_to_donor = pos_hg38
- DONOR``, the last), the convention of ``make_inputs.fas_deletions`` (imported read-only),
whose 124 1 / 3 nt deletions must come out identical here. Plus ``class`` and ``psi``, which
the scorers ignore.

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # release copy: make_inputs.py copied here (was ../../extended_fig_del1v3_fas)
from make_inputs import ACCEPTOR, CHROM, COLS, DONOR, FAS_TABLE, fas_deletions  # noqa: E402

LOGGER = logging.getLogger("make_fas_input")
N_EXPECTED = {"substitution": 189, "deletion": 1_985, "insertion": 5_744}


def fas_variants(table: Path = FAS_TABLE) -> pl.DataFrame:
    """All FAS exon-6 variants as scorer rows.

    Parameters
    ----------
    table
        ``fas_indel.GRCh38.tsv`` (DANGO).

    Returns
    -------
    pl.DataFrame
        ``COLS`` + class, psi, one row per variant, in table order.
    """

    df = (
        pl.read_csv(table, separator="\t", infer_schema_length=100_000)
        .with_columns(pl.lit("+").alias("strand"),
                      (pl.col("pos_hg38") - ACCEPTOR).alias("dist_to_acceptor"),
                      (pl.col("pos_hg38") - DONOR).alias("dist_to_donor"))
        .select(*COLS, "class", "psi")
    )
    assert (df["chrom"] == CHROM).all() and df["variant_id"].is_unique().all()
    n = dict(df.group_by("class").len().iter_rows())
    assert n == N_EXPECTED, n
    lr, la = df["ref"].str.len_chars(), df["alt"].str.len_chars()
    sub, dele, ins = (df["class"] == c for c in ("substitution", "deletion", "insertion"))
    assert ((lr == 1) & (la == 1)).filter(sub).all()
    assert ((la == 1) & (lr > 1)).filter(dele).all()
    assert ((lr == 1) & (la > 1)).filter(ins).all()
    # VCF anchor: ALT (deletions) / REF (insertions) is the first base of the other allele
    assert (df["alt"] == df["ref"].str.slice(0, 1)).filter(dele).all()
    assert (df["ref"] == df["alt"].str.slice(0, 1)).filter(ins).all()
    return df


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=str(HERE / "inputs" / "fas.refined.GRCh38.tsv"))
    args = parser.parse_args()
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(f"{out}.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    df = fas_variants()
    # gate: the 124 csp049 fas_del rows (1 / 3 nt) are the same scorer rows here
    ref = fas_deletions().select(COLS)
    mine = df.join(ref.select("variant_id"), on="variant_id").select(COLS).sort("variant_id")
    assert mine.equals(ref.sort("variant_id")), "1 / 3 nt deletion rows differ from make_inputs"
    LOGGER.info("gate: the %d make_inputs 1 / 3 nt deletion rows are identical -> PASS",
                ref.height)
    df.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows: %s)", out, df.height,
                dict(df.group_by("class").len().sort("class").iter_rows()))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
