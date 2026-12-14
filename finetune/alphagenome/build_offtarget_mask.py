#!/usr/bin/env python3
r"""csp027 -- build the training-only off-target label mask (all-gene sites - lncRNA sites).

Inside lncRNA training windows, annotated splice sites of *other* genes on the same strand
(mostly mRNA) are labelled "none" by :class:`loris_core.datasets.splice_bed.SpliceSiteBedDataset`
(it only labels the window's own gene). This mask lists every GENCODE site (any gene type)
whose ``(chrom, start, strand)`` is **not** a lncRNA-BED site, as stranded 1-bp intervals
``chrom, start, end, strand`` (0-based half-open, sorted, gzip), the format read by
``SpliceSiteBedDataset(mask_bed_path=...)`` / ``finetune --mask-bed``. Masked positions
become ``-100`` (ignore), so real sites are neither positives nor negatives. Since the mask
excludes every lncRNA-BED site, it never blanks a lncRNA positive.

Site identity = ``(chrom, start, strand)``, regardless of gene name or donor/acceptor.

Usage::

    python analysis/alphagenome_ft/pipeline/build_offtarget_mask.py \
        --all-bed data/spliceai-data/hg38/gencode_v50_allgene_dataset.GRCh38.bed.gz \
        --lncrna-bed data/spliceai-data/hg38/gencode_v50_lncrna_dataset.GRCh38.bed.gz \
        --out analysis/alphagenome_ft/data/offtarget_mask.v50_allgene_minus_lncrna.GRCh38.bed.gz

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import shlex
import sys
import time
from collections import Counter
from pathlib import Path

logger = logging.getLogger("build_offtarget_mask")

Site = tuple[str, int, str]  # (chrom, start, strand)


def read_sites(path: str) -> tuple[set[Site], Counter]:
    """Read a splice BED into a set of ``(chrom, start, strand)`` keys.

    Parameters
    ----------
    path : str
        Splice BED (``chrom, start, end, gene, site_type, strand, paralog[, gene_type]``),
        plain or gzip; ``#`` lines are skipped.

    Returns
    -------
    sites : set of tuple
        Unique ``(chrom, start, strand)`` site keys.
    by_type : collections.Counter
        Unique site keys per ``gene_type`` (8th column; ``"NA"`` when absent). A site shared
        by several gene types is counted once per type.
    """
    sites: set[Site] = set()
    typed: set[tuple[Site, str]] = set()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            key = (f[0], int(f[1]), f[5])
            sites.add(key)
            typed.add((key, f[7] if len(f) > 7 else "NA"))
    return sites, Counter(t for _, t in typed)


def main() -> None:
    """Write the off-target mask and log the site counts."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all-bed", required=True, help="all-gene-type splice BED (build_splice_bed, no --gene-type)")
    p.add_argument("--lncrna-bed", required=True, help="training lncRNA splice BED (sites kept as labels)")
    p.add_argument("--out", required=True, help="output mask .bed.gz (chrom, start, end, strand)")
    args = p.parse_args()

    t0 = time.time()
    out = Path(os.path.expandvars(os.path.expanduser(args.out)))
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_name(out.name.removesuffix(".bed.gz") + f".build.{time.strftime('%Y%m%d-%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])
    logger.info("cmd: %s", shlex.join([sys.executable, *sys.argv]))
    logger.info("cwd: %s", Path.cwd())

    all_bed = os.path.expandvars(os.path.expanduser(args.all_bed))
    lnc_bed = os.path.expandvars(os.path.expanduser(args.lncrna_bed))
    all_sites, all_types = read_sites(all_bed)
    lnc_sites, _ = read_sites(lnc_bed)
    missing = lnc_sites - all_sites
    mask = all_sites - lnc_sites
    logger.info("all-gene sites (unique chrom,start,strand): %d  (%s)", len(all_sites), all_bed)
    logger.info("lncRNA-BED sites: %d  (%s); not in all-gene BED: %d", len(lnc_sites), lnc_bed, len(missing))
    logger.info("mask sites = all - lncRNA: %d", len(mask))

    # per gene_type breakdown of the masked sites (re-scan: a site may carry several types)
    mask_types: Counter = Counter()
    seen: set[tuple[Site, str]] = set()
    with gzip.open(all_bed, "rt") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            key, gt = (f[0], int(f[1]), f[5]), (f[7] if len(f) > 7 else "NA")
            if key in mask and (key, gt) not in seen:
                seen.add((key, gt))
                mask_types[gt] += 1
    for gt, n in mask_types.most_common(12):
        logger.info("  masked gene_type %-24s %8d sites (of %d)", gt, n, all_types[gt])

    with gzip.open(out, "wt") as handle:
        for chrom, start, strand in sorted(mask):
            handle.write(f"{chrom}\t{start}\t{start + 1}\t{strand}\n")
    logger.info("wrote %s (%d intervals) in %.1f s; log %s", out, len(mask), time.time() - t0, log_path)


if __name__ == "__main__":
    main()
