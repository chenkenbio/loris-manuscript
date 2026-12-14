#!/usr/bin/env python3
"""Rebuild a margin-M plain-span shuffle manifest from a cohort manifest.

Keeps the ``status == "kept"`` rows in their order and replaces the shuffle span with
:func:`loris.shuffle.plain_region` at ``--margin`` (default 3): ``region_start = M``,
``region_len = 3 * floor((L - 2M) / 3)``, ``n_shuffle_codons = region_len / 3``. Every other
column is copied as text, so the output differs from the input only in those three columns.

* lncRNA (csh018 / csh020): ``data/cohort/manifest.tsv`` (csh016, margin 20) ->
  ``manifest.margin3.plain.tsv``. The analysis made this file ad hoc; this script rebuilds it
  byte for byte.
* mRNA (csh017 / csh019), ``--cds-region-start``: ``manifests/manifest.margin3.tsv`` ->
  ``manifest.margin3.plain.tsv``, with the old codon-aligned ``region_start`` kept as a last
  column ``cds_region_start`` (step 1 of ``mrna/run_csh015_perms.sh``).

``--expect PATH`` asserts that the output is byte-identical to a stored manifest.

Usage::

    python make_plain_manifest.py data/cohort/manifest.tsv -o <scratch>/manifest.margin3.plain.tsv \
        --expect data/cohort/manifest.margin3.plain.tsv

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import filecmp
import logging
import os
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # release repo root (loris)
from loris.shuffle import plain_region  # noqa: E402

logger = logging.getLogger("make_plain_manifest")


def plain_manifest(src: str, margin: int, cds_region_start: bool) -> pl.DataFrame:
    """Return the kept rows of ``src`` with the plain-span columns at ``margin``.

    Parameters
    ----------
    src : str
        Cohort manifest TSV (``build_exon_set.py`` columns, ``status`` / ``exon_len`` /
        ``region_start`` / ``region_len`` / ``n_shuffle_codons`` among them).
    margin : int
        Unshuffled bases kept at each exon end.
    cds_region_start : bool
        Also keep the input ``region_start`` as a last column ``cds_region_start`` (mRNA).

    Returns
    -------
    pl.DataFrame
        All columns as text, kept rows in input order.
    """
    kept = pl.read_csv(src, separator="\t", infer_schema_length=0).filter(pl.col("status") == "kept")
    regs = [plain_region(int(n), margin) for n in kept["exon_len"]]
    assert all(r.status == "kept" for r in regs), "an exon is too short for the plain span"
    cols = [pl.Series("region_start", [str(r.region_start) for r in regs]),
            pl.Series("region_len", [str(r.region_len) for r in regs]),
            pl.Series("n_shuffle_codons", [str(r.n_shuffle_codons) for r in regs])]
    if cds_region_start:
        cols.insert(0, pl.col("region_start").alias("cds_region_start"))
    return kept.with_columns(cols)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", help="cohort manifest TSV")
    p.add_argument("-o", "--out", required=True, help="output plain-span manifest TSV")
    p.add_argument("--margin", type=int, default=3, help="unshuffled bases at each exon end (default 3)")
    p.add_argument("--cds-region-start", action="store_true",
                   help="keep the input region_start as cds_region_start (mRNA cohort)")
    p.add_argument("--expect", default=None, help="stored manifest the output must equal byte for byte")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    logger.info("cmd: %s", " ".join(sys.argv))
    logger.info("cwd: %s", os.getcwd())

    out = plain_manifest(os.path.expanduser(args.manifest), args.margin, args.cds_region_start)
    dst = os.path.expanduser(args.out)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(dst, separator="\t")
    logger.info("wrote %s: %d kept exons, margin %d", dst, out.height, args.margin)
    if args.expect:
        same = filecmp.cmp(dst, os.path.expanduser(args.expect), shallow=False)
        assert same, f"{dst} differs from {args.expect}"
        logger.info("byte-identical to %s", args.expect)
    logger.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
