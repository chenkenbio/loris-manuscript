#!/usr/bin/env python3
"""Count genes / windows / sites per csp060 BED x split with the real ``SpliceSiteBedDataset`` rule.

* ``{gtex,lncrna}.chr3579``: ``splice_bed.TEST_CHROMS`` patched to ``("chr1",)`` (as in
  ``finetune_chr1test.py``), so the whole BED is the pool; splits ``val`` (400 reserved genes,
  split-seed 0) and ``train`` (the rest), plus ``pool`` = both.
* ``{gtex,lncrna}.chr1``: unpatched ``TEST_CHROMS``, split ``test`` (chr1 paralog-0 genes), the
  exact set ``predict_to_npz.py --split test`` scores.

Also asserts train and val genes are disjoint and that the chr3579 BEDs hold no chr1 rows.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import gzip
import logging
import os
import sys
import time
from pathlib import Path

import polars as pl

import loris_core.datasets.splice_bed as sb

LOGGER = logging.getLogger("csp060.count_splits")
DEFAULT_TEST = sb.TEST_CHROMS
GENOME = os.path.expanduser("~/db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5")  # not opened


def site_keys(bed: Path) -> dict[tuple[str, str, str, int], int]:
    """Return ``{(gene, chrom, strand, paralog): n_sites}`` for one BED.

    Parameters
    ----------
    bed : Path
        Splice-site ``bed.gz``.

    Returns
    -------
    dict[tuple[str, str, str, int], int]
        Site count per gene group.
    """
    out: dict[tuple[str, str, str, int], int] = {}
    with gzip.open(bed, "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            key = (f[3], f[0], f[5], int(f[6]))
            out[key] = out.get(key, 0) + 1
    return out


def count(bed: Path, split: str, num_val_genes: int, seed: int) -> tuple[dict, set]:
    """Count one split of one BED.

    Parameters
    ----------
    bed : Path
        Splice-site ``bed.gz``.
    split : str
        ``train``, ``val`` or ``test``.
    num_val_genes, seed : int
        ``SpliceSiteBedDataset`` split arguments.

    Returns
    -------
    tuple[dict, set]
        Row (genes, windows, sites) and the set of gene-group keys in the split.
    """
    ds = sb.SpliceSiteBedDataset(bed_path=bed, genome_h5=GENOME, split=split,
                                 seed=seed, num_val_genes=num_val_genes)
    idx = sorted({s.gene_idx for s in ds.samples})
    keys = {(ds.groups[i].gene, ds.groups[i].chrom, ds.groups[i].strand, ds.groups[i].paralog)
            for i in idx}
    sites = site_keys(bed)
    row = {"bed": bed.name, "split": split, "test_chroms": ",".join(sb.TEST_CHROMS),
           "genes": len(keys), "windows": len(ds),
           "sites": sum(sites[k] for k in keys),
           "chroms": ",".join(sorted({k[1] for k in keys}))}
    return row, keys


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-val-genes", type=int, default=400)
    p.add_argument("--split-seed", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s  cwd: %s", " ".join(sys.argv), os.getcwd())
    d = Path(os.path.expandvars(os.path.expanduser(args.data_dir)))

    rows = []
    for arm in ("gtex", "lncrna"):
        bed = d / f"{arm}.chr3579.GRCh37.bed.gz"
        assert all(k[1] in {"chr3", "chr5", "chr7", "chr9"} for k in site_keys(bed)), bed
        sb.TEST_CHROMS = ("chr1",)
        try:
            tr, ktr = count(bed, "train", args.num_val_genes, args.split_seed)
            va, kva = count(bed, "val", args.num_val_genes, args.split_seed)
        finally:
            sb.TEST_CHROMS = DEFAULT_TEST
        assert not ktr & kva, f"{bed}: train/val overlap {len(ktr & kva)}"
        pool = {**tr, "split": "pool", "genes": tr["genes"] + va["genes"],
                "windows": tr["windows"] + va["windows"], "sites": tr["sites"] + va["sites"]}
        rows += [pool, va, tr]
        te, _ = count(d / f"{arm}.chr1.GRCh37.bed.gz", "test", 1000, args.split_seed)
        assert te["chroms"] == "chr1", te
        rows.append(te)
    df = pl.DataFrame(rows)
    df.write_csv(args.out, separator="\t")
    with pl.Config(tbl_rows=-1, tbl_width_chars=200):
        LOGGER.info("wrote %s\n%s", args.out, df)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
