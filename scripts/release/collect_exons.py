#!/usr/bin/env python3
r"""Exon sets of Fig. 1 / Fig. 2 (``data/exons/``) and the shuffle chunk orders (``data/shuffle/``).

One step per call (``collect_release.sh`` runs them in parallel):

* ``shuffle_cohorts``: the block-shuffle cohorts (GRCh37, 0-based half-open, sense strand):
  591 mRNA exons (csh017 ``manifest.margin3.plain.tsv``, also the csh019 exact-site manifest) and
  571 lncRNA exons (``supp_lncRNA-shuffle-control`` cohort; 232 CPC2-free = ``coding_potential ==
  "noncoding"``). Manifests copied verbatim; BED6 per cohort (+ the CPC2-free subset), rows in
  manifest order (row i = ``exon_index`` i of ``perms.tsv.gz``). Gate: the sense-strand
  dinucleotides AG (2 nt before the exon) and GT (2 nt after) on the GRCh37 genome, counts
  asserted (mRNA 580 / 591 with both, lncRNA 571 / 571).
* ``periodicity``: the Fig. 1d length-matched exon sets (whole-exon S_3nt, n = 31,483 per biotype,
  GENCODE v50lift37 on GRCh37): BED6 per biotype + one TSV with every column of the matched table.
  Gates: rounded ``excess`` = the Fig. 1d plot data, per-biotype mean and Cliff's delta = the Fig. 1d
  summary, AG / GT flank fraction logged (coordinate check).
* ``perms``: csh017 stop-free chunk orders ``perms.tsv.gz`` copied verbatim (sha256); its
  ``exon_index`` / ``exon_id`` pairs = the mRNA manifest row order.

Usage (base env)::

    python collect_exons.py --step shuffle_cohorts --data-dir data

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import h5py
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu

from release_io import (ANALYSIS, MANUSCRIPT, HOME, copy_verbatim, expand, read_tsv_str, reread_equal,
                        setup_logging, sha256_of, write_tsv)

LOGGER = logging.getLogger("collect_exons")
GENOME_H5 = HOME / "db/gencode/GRCh37/GRCh37.primary_assembly.genome.fa.h5"  # uint8 N/A/C/G/T = 0..4
CSH017 = ANALYSIS / "analysis/shuffle-test/canonical-cohort/csh017.stopfree_plain_p3nt"
CSH019 = ANALYSIS / "analysis/shuffle-test/canonical-cohort/csh019.stopfree_plain_p3nt_exact"
MRNA_MANIFEST = CSH017 / "manifest.margin3.plain.tsv"
LNC_DIR = MANUSCRIPT / "figures/supp_lncRNA-shuffle-control/data/cohort"
LNC_MANIFEST = LNC_DIR / "manifest.margin3.plain.tsv"
CPC2FREE = LNC_DIR / "cpc2free.exons.tsv"
PERMS = CSH017 / "perms.tsv.gz"
PWM = MANUSCRIPT / "figures/fig1_pwm"
PERIODICITY = PWM / "data/compute/periodicity.exon_matched.whole.parquet"
FIG1D = PWM / "data/pwm_periodicity.exon_matched.violin.overlay.es.whole"
#: cohort -> (manifest, expected rows, expected exons with both AG and GT)
COHORTS = {"mrna": (MRNA_MANIFEST, 591, 580), "lncrna": (LNC_MANIFEST, 571, 571)}
N_MATCHED = 31483
COMP = str.maketrans("ACGTN", "TGCAN")


class Genome:
    """Plus-strand sequence slices from the GRCh37 HDF5 genome (one uint8 dataset per chromosome)."""

    def __init__(self, path: Path) -> None:
        self.h5 = h5py.File(path, "r")
        self.lut = np.frombuffer(b"NACGT", dtype=np.uint8)

    def seq(self, chrom: str, start: int, end: int) -> str:
        """Plus-strand ``[start, end)`` (0-based half-open) as an upper-case string."""
        return self.lut[self.h5[chrom][start:end]].tobytes().decode()


def flank_dinucs(g: Genome, chrom: str, strand: str, start: int, end: int) -> tuple[str, str]:
    """Sense-strand (acceptor, donor) dinucleotides of exon ``[start, end)``: 2 nt before / after."""
    left, right = g.seq(chrom, start - 2, start), g.seq(chrom, end, end + 2)
    if strand == "+":
        return left, right
    rc = lambda s: s.translate(COMP)[::-1]  # noqa: E731
    return rc(right), rc(left)


def ag_gt(df: pl.DataFrame, g: Genome, start0: str, end0: str) -> tuple[int, int, int]:
    """Counts of exons with an AG acceptor, a GT donor and both (``start0`` / ``end0``: 0-based half-open)."""
    acc, don = zip(*(flank_dinucs(g, r["chrom"], r["strand"], int(r[start0]), int(r[end0]))
                     for r in df.select("chrom", "strand", start0, end0).iter_rows(named=True)))
    a, d = np.array(acc) == "AG", np.array(don) == "GT"
    return int(a.sum()), int(d.sum()), int((a & d).sum())


def bed6(df: pl.DataFrame, start0: str, end0: str, name: str) -> pl.DataFrame:
    """BED6 frame (chrom, start, end, name, score 0, strand), rows in input order."""
    return df.select(pl.col("chrom"), pl.col(start0).cast(pl.String).alias("start"),
                     pl.col(end0).cast(pl.String).alias("end"), pl.col(name).alias("name"),
                     pl.lit("0").alias("score"), pl.col("strand"))


def write_bed(bed: pl.DataFrame, path: Path) -> None:
    """Write a header-less BED6 and re-read-check it."""
    write_tsv(bed, path, include_header=False)
    reread_equal(path, bed, has_header=False)


def shuffle_cohorts(out: Path) -> None:
    """Copy both shuffle manifests, write BED6 (+ CPC2-free) and assert the AG / GT counts."""
    assert sha256_of(CSH019 / "manifest.margin3.plain.tsv") == sha256_of(MRNA_MANIFEST), "csh019 manifest != csh017"
    g = Genome(GENOME_H5)
    for cohort, (src, n_rows, n_both) in COHORTS.items():
        m = read_tsv_str(src)
        assert m.height == n_rows and m["exon_id"].n_unique() == n_rows, f"{cohort}: {m.height} rows"
        assert (m["status"] == "kept").all(), f"{cohort}: non-kept rows"
        s, e = m["exon_start"].cast(pl.Int64), m["exon_end"].cast(pl.Int64)
        assert ((e - s) == m["exon_len"].cast(pl.Int64)).all(), f"{cohort}: exon_len != end - start"
        ids = pl.format("{}:{}-{}({})", "chrom", "exon_start", "exon_end", "strand")
        assert (m.select(ids).to_series() == m["exon_id"]).all(), f"{cohort}: exon_id != chrom:start-end(strand)"
        copy_verbatim(src, out / f"exons/shuffle_{cohort}.manifest.tsv")
        write_bed(bed6(m, "exon_start", "exon_end", "exon_id"), out / f"exons/shuffle_{cohort}.bed")
        a, d, both = ag_gt(m, g, "exon_start", "exon_end")
        LOGGER.info("%s cohort: %d exons; AG acceptor %d, GT donor %d, both %d (expected %d)", cohort, m.height,
                    a, d, both, n_both)
        assert both == n_both, f"{cohort}: {both} exons with AG...GT, expected {n_both}"
        if cohort == "lncrna":
            free = m.filter(pl.col("coding_potential") == "noncoding")
            ref = read_tsv_str(CPC2FREE)
            assert free.height == ref.height == 232, f"CPC2-free: {free.height} / {ref.height}"
            assert free["exon_id"].to_list() == ref["exon_id"].to_list(), "CPC2-free exons / order != cpc2free.exons.tsv"
            write_bed(bed6(free, "exon_start", "exon_end", "exon_id"), out / "exons/shuffle_lncrna_cpc2free.bed")
            LOGGER.info("lncrna CPC2-free subset: %d exons = cpc2free.exons.tsv (same order)", free.height)


def periodicity(out: Path) -> None:
    """Fig. 1d matched exons: BED6 per biotype + full table; gates vs the Fig. 1d plot data."""
    src = pl.read_parquet(PERIODICITY)
    assert (src["end"] - src["start"] + 1 == src["exon_len"]).all(), "exon_len != end - start + 1"
    name = pl.format("{}:{}-{}({})", "chrom", pl.col("start") - 1, "end", "strand")
    tab = src.select(name.alias("name"), pl.all())
    for b in ("mrna", "lncrna"):
        sub = tab.filter(pl.col("biotype") == b)
        assert sub.height == N_MATCHED and sub["name"].n_unique() == N_MATCHED, f"{b}: {sub.height} exons"
        write_bed(bed6(sub.with_columns(start0=pl.col("start") - 1), "start0", "end", "name"),
                  out / f"exons/periodicity_matched.{b}.bed")
    path = out / "exons/periodicity_matched.tsv"
    write_tsv(tab, path)
    back = reread_equal(path, tab)
    for c, t in tab.schema.items():  # every float re-reads bit-identical
        if t == pl.Float64:
            assert back[c].cast(pl.Float64).equals(tab[c]), f"{c}: float text does not round-trip"
    # gates vs Fig. 1d plot data (panel_periodicity_exon.py --whole: excess rounded to 6 decimals)
    fig = pl.read_csv(FIG1D / "scores.csv")
    mine = back.select("biotype", pl.col("exon_len").cast(pl.Int64), pl.col("excess").cast(pl.Float64).round(6))
    assert mine.equals(fig), "periodicity table != Fig. 1d scores.csv (biotype, exon_len, excess)"
    summ = pl.read_csv(FIG1D / "summary.csv")
    x = {b: back.filter(pl.col("biotype") == b)["excess"].cast(pl.Float64).to_numpy() for b in ("mrna", "lncrna")}
    u = mannwhitneyu(x["mrna"], x["lncrna"], alternative="two-sided")
    cliff = 2 * u.statistic / (len(x["mrna"]) * len(x["lncrna"])) - 1
    for b in ("mrna", "lncrna"):
        row = summ.filter(pl.col("biotype") == b)
        d_mean = abs(x[b].mean() - row["mean"][0])
        d_cliff = abs(cliff - row["cliff_delta"][0])
        LOGGER.info("Fig. 1d gate %s: n %d, mean excess %.6f (|d| %.1e), Cliff's delta %.4f (|d| %.1e)", b,
                    len(x[b]), x[b].mean(), d_mean, cliff, d_cliff)
        assert row["n"][0] == len(x[b]) and d_mean <= 1e-12 and d_cliff <= 1e-12, f"Fig. 1d summary differs ({b})"
    LOGGER.info("check: rounded excess of all %d rows = Fig. 1d scores.csv", fig.height)
    g = Genome(GENOME_H5)
    for b in ("mrna", "lncrna"):
        sub = tab.filter(pl.col("biotype") == b).with_columns(start0=pl.col("start") - 1)
        a, d, both = ag_gt(sub, g, "start0", "end")
        LOGGER.info("%s matched exons: AG acceptor %.4f, GT donor %.4f, both %.4f (coordinate check)", b,
                    a / sub.height, d / sub.height, both / sub.height)
        assert both / sub.height > 0.95, f"{b}: AG...GT fraction {both / sub.height:.3f}: coordinates off?"


def perms(out: Path) -> None:
    """Copy the csh017 chunk orders verbatim and check them against the mRNA manifest order."""
    assert sha256_of(CSH019 / "perms.tsv.gz") == sha256_of(PERMS), "csh019 perms != csh017"
    copy_verbatim(PERMS, out / "shuffle/perms.tsv.gz")
    p = read_tsv_str(out / "shuffle/perms.tsv.gz", columns=["exon_id", "exon_index", "k", "replicate"])
    assert p.height == 591 * 9 * 10, f"perms: {p.height} rows"
    pairs = p.select("exon_index", "exon_id").unique().sort(pl.col("exon_index").cast(pl.Int64))
    man = read_tsv_str(MRNA_MANIFEST)
    assert pairs["exon_index"].to_list() == [str(i) for i in range(591)], "exon_index != 0..590"
    assert pairs["exon_id"].to_list() == man["exon_id"].to_list(), "perms exon_index order != manifest rows"
    LOGGER.info("check: perms %d rows; exon_index i = manifest row i for all 591 exons", p.height)


def main() -> None:
    """CLI entry point: run one step."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--step", required=True, choices=["shuffle_cohorts", "periodicity", "perms"])
    p.add_argument("--data-dir", required=True, help="data/ folder")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    {"shuffle_cohorts": shuffle_cohorts, "periodicity": periodicity, "perms": perms}[args.step](expand(args.data_dir))
    LOGGER.info("%s DONE (%.1f s)", args.step, time.time() - t0)


if __name__ == "__main__":
    main()
