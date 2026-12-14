#!/usr/bin/env python3
"""COMPUTE: length-match mRNA and lncRNA exons, then compare whole-exon S_3nt.

Reads ``<biotype>.periodicity.exon.parquet`` (``compute_periodicity_exon.py``; mRNA =
internal exons entirely CDS, lncRNA = internal exons). Matching: exons are binned by
length (``--bin`` = 10 nt: 36-39, 40-49, ...); in every bin both biotypes are
subsampled (seeded, without replacement) to the smaller of the two counts, so the two
sets have the same number of exons in every 10-nt bin (bins with one biotype only are
dropped). Checks: Kolmogorov-Smirnov test of exon length before / after.

Stats on ``excess`` (= S_3nt - its exact shuffled mean; length-normalized) of the
matched sets: per biotype the mean with a percentile bootstrap 95% CI (``--n-boot``),
and mRNA vs lncRNA the two-sided Mann-Whitney U test (``auc`` = U / (n_mRNA n_lncRNA),
Cliff's delta = 2 AUC - 1) and the max balanced accuracy over thresholds.

Outputs (``--outdir``, default ``data/compute/``):

* ``periodicity.exon_matched.parquet``: the matched exons of both biotypes (the
  ``compute_periodicity_exon.py`` columns + ``biotype``, ``len_bin``);
* ``periodicity.exon_matched.tsv``: per biotype ``n, n_all, len_q10, len_q50, len_q90,
  mean, ci_lo, ci_hi, score_mean, expected_mean, shuffle_mean`` (means of ``excess``
  unless named) and the shared ``mwu_u, mwu_p, auc, cliff_delta, max_ba, ks_d, ks_p``
  (KS on exon length, after matching);
* ``periodicity.exon_matched_len.tsv``: per bin ``n_mrna, n_lncrna`` (all exons) and
  ``n_matched``;
* ``periodicity.exon_matched.log``.

``--whole``: reads ``<biotype>.periodicity.exon.whole.parquet`` (``compute_periodicity_exon.py
--whole``: the whole exon scored) and writes ``periodicity.exon_matched.whole{.parquet,.tsv,
_len.tsv,.log}``; matching and stats unchanged.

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
from scipy.stats import ks_2samp, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_periodicity import boot_ci, setup_logging  # noqa: E402
from compute_site_pwm import pct  # noqa: E402
from compute_site_pwm import RUNS  # noqa: E402  release copy

LOGGER = logging.getLogger("compute_periodicity")  # setup_logging configures this logger
SRC = RUNS / "compute"
BIOTYPES = ("mrna", "lncrna")
NAME = "periodicity.exon_matched"


def match_bins(a: pl.DataFrame, b: pl.DataFrame, width: int,
               rng: np.random.Generator) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Subsample ``a`` and ``b`` to equal counts per ``exon_len // width`` bin.

    Each bin keeps ``min(n_a, n_b)`` rows of each table, drawn without replacement
    (input order kept). Both outputs get a ``len_bin`` column (bin start, nt).
    """

    a, b = (d.with_columns(len_bin=pl.col("exon_len") // width * width) for d in (a, b))
    counts = (a.group_by("len_bin").len("n_a")
              .join(b.group_by("len_bin").len("n_b"), on="len_bin").sort("len_bin"))
    keep_a, keep_b = [], []
    for lo, n_a, n_b in counts.iter_rows():
        k = min(n_a, n_b)
        for d, n, keep in ((a, n_a, keep_a), (b, n_b, keep_b)):
            sub = d.filter(pl.col("len_bin") == lo)
            keep.append(sub[np.sort(rng.choice(n, k, replace=False)).tolist()])
    return pl.concat(keep_a), pl.concat(keep_b)


def max_balanced_accuracy(pos: np.ndarray, neg: np.ndarray) -> float:
    """Max over thresholds t of (P(pos >= t) + P(neg < t)) / 2 (ties kept together)."""

    s = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # last index of each tie group
    tpr = np.cumsum(y)[last] / len(pos)
    fpr = np.cumsum(1 - y)[last] / len(neg)
    return float(max(0.5, ((tpr + 1 - fpr) / 2).max()))


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bin", type=int, default=10, help="exon-length bin width (nt)")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="seed (matching + bootstrap)")
    parser.add_argument("--src", default=str(SRC),
                        help="dir with <biotype>.periodicity.exon.parquet")
    parser.add_argument("--outdir", default=str(SRC))
    parser.add_argument("--whole", action="store_true",
                        help="whole-exon scores (<biotype>.periodicity.exon.whole.parquet); "
                        "outputs periodicity.exon_matched.whole*")
    args = parser.parse_args()
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    tag = ".whole" if args.whole else ""
    name = NAME + tag
    setup_logging(outdir / f"{name}.log")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    src = Path(os.path.expandvars(os.path.expanduser(args.src)))
    full = {b: pl.read_parquet(src / f"{b}.periodicity.exon{tag}.parquet") for b in BIOTYPES}
    ks0 = ks_2samp(full["mrna"]["exon_len"], full["lncrna"]["exon_len"])
    LOGGER.info("before matching: n mRNA %d, lncRNA %d; exon length KS D %.4f, P %.2g",
                full["mrna"].height, full["lncrna"].height, ks0.statistic, ks0.pvalue)
    rng = np.random.default_rng(args.seed)
    m, l = match_bins(full["mrna"], full["lncrna"], args.bin, rng)
    matched = {"mrna": m, "lncrna": l}
    ks = ks_2samp(m["exon_len"], l["exon_len"])
    for b in BIOTYPES:
        LOGGER.info("[%s] kept after %d-nt bin matching: %s; exon_len quantiles 10/50/90 "
                    "%s", b, args.bin, pct(matched[b].height, full[b].height),
                    [int(matched[b]["exon_len"].quantile(q)) for q in (0.1, 0.5, 0.9)])
    LOGGER.info("after matching: exon length KS D %.4f, P %.2g; mean exon_len mRNA %.1f, "
                "lncRNA %.1f", ks.statistic, ks.pvalue, m["exon_len"].mean(),
                l["exon_len"].mean())

    x, z = m["excess"].to_numpy(), l["excess"].to_numpy()
    res = mannwhitneyu(x, z, alternative="two-sided")
    auc = float(res.statistic) / (len(x) * len(z))
    test = {"mwu_u": float(res.statistic), "mwu_p": float(res.pvalue), "auc": auc,
            "cliff_delta": 2 * auc - 1, "max_ba": max_balanced_accuracy(x, z),
            "ks_d": float(ks.statistic), "ks_p": float(ks.pvalue)}
    LOGGER.info("mRNA vs lncRNA excess: MWU P %.2g, AUC %.4f, Cliff's delta %.4f, max "
                "balanced accuracy %.4f", test["mwu_p"], auc, test["cliff_delta"],
                test["max_ba"])
    rows = []
    for b in BIOTYPES:
        d = matched[b]
        ci_lo, ci_hi = boot_ci(d["excess"].to_numpy(), args.n_boot, rng)
        rows.append({"biotype": b, "n": d.height, "n_all": full[b].height,
                     **{f"len_q{q}": int(d["exon_len"].quantile(q / 100)) for q in (10, 50, 90)},
                     "mean": d["excess"].mean(), "ci_lo": ci_lo, "ci_hi": ci_hi,
                     "score_mean": d["score"].mean(), "expected_mean": d["expected"].mean(),
                     "shuffle_mean": d["score_shuf"].mean(), **test})
        LOGGER.info("[%s] excess mean %.4f [%.4f, %.4f]; score %.4f, expected %.4f, "
                    "score_shuf %.4f; vs own shuffle: max balanced accuracy %.4f", b,
                    rows[-1]["mean"], ci_lo, ci_hi, rows[-1]["score_mean"],
                    rows[-1]["expected_mean"], rows[-1]["shuffle_mean"],
                    max_balanced_accuracy(d["score"].to_numpy(), d["score_shuf"].to_numpy()))

    n_bin = {b: full[b].group_by(len_bin=pl.col("exon_len") // args.bin * args.bin)
             .len(f"n_{b}") for b in BIOTYPES}
    bins = (n_bin["mrna"].join(n_bin["lncrna"], on="len_bin", how="full", coalesce=True)
            .join(m.group_by("len_bin").len("n_matched"), on="len_bin", how="left")
            .fill_null(0).sort("len_bin"))
    LOGGER.info("bins with exons: %d, matched: %d", bins.height,
                (bins["n_matched"] > 0).sum())

    ppath = outdir / f"{name}.parquet"
    tpath = outdir / f"{name}.tsv"
    bpath = outdir / f"{name}_len.tsv"
    pl.concat([matched[b].select(pl.lit(b).alias("biotype"), pl.all()) for b in BIOTYPES]
              ).write_parquet(ppath)
    pl.DataFrame(rows).write_csv(tpath, separator="\t")
    bins.write_csv(bpath, separator="\t")
    LOGGER.info("wrote %s, %s, %s", ppath, tpath, bpath)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
