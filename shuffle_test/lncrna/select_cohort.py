#!/usr/bin/env python3
"""csh016 cohort: SpliceAI reference screen at the mRNA cohort's q10, then length-uniform sampling.

1. **Thresholds.** q10 of the reference (unshuffled) donor and acceptor P of the coding
   cohort (csh015, 591 exons) under the same weight (``spliceai.base.m1``).
2. **Screen.** A pool exon (``flag_pool.py``: constitutive internal lncRNA, no CDS overlap)
   passes if its reference donor P > the donor threshold **and** its acceptor P > the
   acceptor threshold (``--screen``: the scorer run with ``--n-shuffles 0``, one original
   row per exon).
3. **Sampling** (csh010's ``build_length_uniform_manifest.sample_bins`` rule): 100-nt bins
   ``exon_len // 100`` over ``[100, 5000)``; each bin's pool, sorted by ``(chrom,
   exon_start, exon_end, strand)``, is permuted by ``default_rng([seed, bin])`` and its first
   ``--per-bin`` passing exons are taken (all of them where the bin is sparse).

The CPC2-free version is the subset of the sampled exons outside CPC2-flagged genes
(``coding_potential == "noncoding"``, the builder's gene-level label), so both versions
share the same shuffles.

Outputs (``--outdir``): ``manifest.tsv`` (sampled exons in bin order, then shuffled order;
pool columns + ``ref_donor_p`` / ``ref_acceptor_p`` / ``len_bin``; the shuffle manifest),
``cpc2free.exons.tsv``, ``thresholds.tsv`` and ``bins.tsv`` (per bin: pool / passing /
sampled, all and CPC2-free).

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

LOGGER = logging.getLogger("select_cohort")
HOME = os.path.expanduser("~")
CODING = (f"{HOME}/Documents/cisplice/cisplice/analysis/shuffle-test/canonical-cohort/"
          "csh015.stopfree_plain/m20.spliceai_series/tracks/shuffle_scores.parquet")
MEMBER = "spliceai.base.m1"
EXPECTED = {"donor": 0.449, "acceptor": 0.648}  # csh015 q10, rounded (plan gate)
SITES = ("donor", "acceptor")


def reference_p(path: str | Path, member: str) -> pl.DataFrame:
    """One row per exon: ``exon_id, ref_donor_p, ref_acceptor_p`` of one weight (original rows)."""

    df = (pl.scan_parquet(path)
          .filter((pl.col("mode") == "original") & (pl.col("member") == member))
          .select("exon_id", pl.col("donor_score").alias("ref_donor_p"),
                  pl.col("acceptor_score").alias("ref_acceptor_p"))
          .collect())
    assert df.height > 0, f"no original rows of {member} in {path}"
    assert df["exon_id"].n_unique() == df.height, f"{path}: >1 original row per exon"
    return df


def thresholds(coding: pl.DataFrame, q: float) -> dict[str, float]:
    """``q`` quantile of the coding cohort's reference donor / acceptor P."""

    return {s: float(coding[f"ref_{s}_p"].quantile(q, "linear")) for s in SITES}


def sample_bins(pool: pl.DataFrame, min_len: int, max_len: int, bin_width: int,
                per_bin: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Take the first ``per_bin`` passing exons of every seeded, length-binned pool.

    Returns
    -------
    tuple
        ``(sampled, bins)``: the sampled rows (bin order, then shuffled order) and one
        summary row per bin.
    """

    pool = pool.with_columns((pl.col("exon_len") // bin_width).alias("len_bin"))
    sampled, bins = [], []
    for b in range(min_len // bin_width, -(-max_len // bin_width)):
        sub = pool.filter(pl.col("len_bin") == b).sort("chrom", "exon_start", "exon_end",
                                                       "strand")
        order = np.random.default_rng([seed, b]).permutation(sub.height)
        shuffled = sub[order.tolist()] if sub.height else sub
        take = shuffled.filter(pl.col("pass")).head(per_bin)
        sampled.append(take)
        free = pl.col("coding_potential") == "noncoding"
        bins.append({
            "bin": b, "len_lo": b * bin_width, "len_hi": (b + 1) * bin_width,
            "n_pool": sub.height, "n_pool_cpc2free": sub.filter(free).height,
            "n_pass": sub.filter(pl.col("pass")).height,
            "n_pass_cpc2free": sub.filter(pl.col("pass") & free).height,
            "n_sampled": take.height, "n_sampled_cpc2free": take.filter(free).height,
        })
    return pl.concat(sampled), pl.DataFrame(bins)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True, help="flag_pool.py output (pool.tsv)")
    parser.add_argument("--screen", required=True,
                        help="scorer parquet of the pool, --n-shuffles 0 (reference P only)")
    parser.add_argument("--coding", default=CODING,
                        help="csh015 scorer parquet holding --member (threshold source)")
    parser.add_argument("--member", default=MEMBER, help=f"model weight (default {MEMBER})")
    parser.add_argument("--quantile", type=float, default=0.1,
                        help="coding-cohort quantile used as the screen threshold (default 0.1)")
    parser.add_argument("--min-len", type=int, default=100, help="bin range start (nt)")
    parser.add_argument("--max-len", type=int, default=5000, help="bin range end (nt, open)")
    parser.add_argument("--bin-width", type=int, default=100, help="length-bin width (nt)")
    parser.add_argument("--per-bin", type=int, default=200, help="exons per bin (default 200)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the per-bin shuffles")
    parser.add_argument("--outdir", required=True, help="output dir (data/cohort)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    outdir = Path(os.path.expanduser(args.outdir))
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. thresholds from the coding cohort, same weight
    coding = reference_p(os.path.expanduser(args.coding), args.member)
    thr = thresholds(coding, args.quantile)
    LOGGER.info("thresholds (q%g of %d coding exons, %s): donor %.4f, acceptor %.4f",
                100 * args.quantile, coding.height, args.member, thr["donor"], thr["acceptor"])
    if args.quantile == 0.1:
        for s in SITES:
            assert abs(thr[s] - EXPECTED[s]) < 5e-4, (s, thr[s], EXPECTED[s])
    pl.DataFrame([{"site": s, "quantile": args.quantile, "threshold": thr[s],
                   "n_coding": coding.height, "member": args.member, "source": args.coding}
                  for s in SITES]).write_csv(outdir / "thresholds.tsv", separator="\t")

    # 2. screen the pool
    pool = pl.read_csv(os.path.expanduser(args.pool), separator="\t",
                       schema_overrides={"max_coding_prob": pl.Utf8})
    ref = reference_p(os.path.expanduser(args.screen), args.member)
    assert set(ref["exon_id"]) == set(pool["exon_id"]), \
        f"screen covers {ref.height} exons, pool {pool.height}"
    pool = pool.join(ref, on="exon_id", how="left", maintain_order="left").with_columns(
        ((pl.col("ref_donor_p") > thr["donor"])
         & (pl.col("ref_acceptor_p") > thr["acceptor"])).alias("pass"))
    with pl.Config(tbl_rows=-1):
        LOGGER.info("screen pass by CPC2 label:\n%s",
                    pool.group_by("coding_potential").agg(
                        pl.len().alias("n_pool"), pl.col("pass").sum().alias("n_pass"),
                        pl.col("ref_donor_p").median().alias("median_donor_p"),
                        pl.col("ref_acceptor_p").median().alias("median_acceptor_p"))
                    .sort("coding_potential"))

    # 3. length-uniform sample of the passing exons
    sampled, bins = sample_bins(pool, args.min_len, args.max_len, args.bin_width,
                                args.per_bin, args.seed)
    assert sampled.filter(~pl.col("pass")).height == 0
    assert (sampled["ref_donor_p"] > thr["donor"]).all()
    assert (sampled["ref_acceptor_p"] > thr["acceptor"]).all()
    assert sampled["exon_id"].n_unique() == sampled.height
    bins.write_csv(outdir / "bins.tsv", separator="\t")
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        LOGGER.info("bins:\n%s", bins)
    sampled.drop("pass").write_csv(outdir / "manifest.tsv", separator="\t")
    free = sampled.filter(pl.col("coding_potential") == "noncoding")
    free.select("exon_id", "gene_id", "gene_name", "exon_len", "len_bin").write_csv(
        outdir / "cpc2free.exons.tsv", separator="\t")
    for name, df in (("full", sampled), ("cpc2free", free)):
        LOGGER.info("%s: %d exons, %d genes, median L %s nt, median ref P donor %s / "
                    "acceptor %s", name, df.height, df["gene_id"].n_unique(),
                    df["exon_len"].median(), df["ref_donor_p"].median(),
                    df["ref_acceptor_p"].median())
    LOGGER.info("wrote %s/{manifest,cpc2free.exons,thresholds,bins}.tsv in %.1fs", outdir,
                time.time() - t0)


if __name__ == "__main__":
    main()
