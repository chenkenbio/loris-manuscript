#!/usr/bin/env python3
"""COMPUTE: whole-exon 3-nt periodicity score vs exon length on the matched exons (Supp. Fig. 4).

Compute-only extract of the manuscript's ``fig1_pwm/supp_periodicity_score/supp_periodicity_score.py``
(``load``), run as ``--whole``; the plotting code is not copied.

Input: the length-matched exons (31,483 mRNA + 31,483 lncRNA) with their whole-exon scores:
the release deposit ``data/exons/periodicity_matched.tsv`` or
``compute_periodicity_exon_match.py --whole``'s ``periodicity.exon_matched.whole.parquet``.

* ``bins`` (a, b): exon-length deciles of the matched exons (same edges for both biotypes);
  per biotype x decile the mean raw score (``score``) and normalized score (``excess``) with
  bootstrap 95 % CIs (``N_BOOT`` draws, seed 0) and the mean shuffle expectation.
* ``rho`` (a, b): Spearman's ρ(exon length, score | excess | null = score_shuf − expected).
* ``lengths`` / ``summary`` (c): exon lengths per biotype, quantiles and the two-sample
  Kolmogorov-Smirnov test (asserted equal to ``ks_p`` of the compute summary when a
  ``.parquet`` input has its ``.tsv`` beside it).

Writes ``<outdir>/{bins,lengths,rho,summary}.csv`` and ``length_score.<ts>.log``.

Usage::

    python length_score.py --outdir runs/periodicity/fig1_pwm/length_score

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
from scipy.stats import ks_2samp, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_periodicity import boot_ci  # noqa: E402

LOGGER = logging.getLogger("length_score")
SRC = Path(__file__).resolve().parents[2] / "data" / "exons" / "periodicity_matched.tsv"
DIST_HUES: tuple[str, ...] = ("mrna", "lncrna")  # panel_periodicity.DIST_HUES
N_BINS = 10
N_BOOT = 1000


def load(n_boot: int = N_BOOT, seed: int = 0, src: Path = SRC) -> dict[str, pl.DataFrame]:
    """Matched exons (``src``) -> ``bins`` (per biotype x length decile, mean ± CI of score /
    excess), ``lengths`` (per exon), ``rho`` (per biotype x quantity, Spearman's rho with exon
    length) and ``summary`` (length quantiles, KS test)."""

    cols = ("biotype", "exon_len", "score", "score_shuf", "expected", "excess")
    df = (pl.read_csv(src, separator="\t", columns=list(cols)) if src.suffix == ".tsv"
          else pl.read_parquet(src)).select(*cols)
    edges = np.quantile(df["exon_len"].to_numpy(), np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1  # right-open bins; the longest exon falls in the last bin
    df = df.with_columns(
        bin=pl.Series(np.searchsorted(edges, df["exon_len"].to_numpy(), side="right")))
    rng = np.random.default_rng(seed)
    rows = []
    for b in DIST_HUES:
        for k in range(1, N_BINS + 1):
            g = df.filter((pl.col("biotype") == b) & (pl.col("bin") == k))
            row = {"biotype": b, "bin": k, "len_lo": int(edges[k - 1]),
                   "len_hi": int(edges[k]) - 1, "n": g.height,
                   "len_median": float(g["exon_len"].median()),
                   "expected": float(g["expected"].mean())}
            for col in ("score", "excess"):
                x = g[col].to_numpy()
                lo, hi = boot_ci(x, n_boot, rng)
                row |= {col: float(x.mean()), f"{col}_lo": lo, f"{col}_hi": hi}
            rows.append(row)
    rho = []
    for b in DIST_HUES:
        g = df.filter(pl.col("biotype") == b)
        for col, x in (("score", g["score"]), ("excess", g["excess"]),
                       ("null", g["score_shuf"] - g["expected"])):
            r = spearmanr(g["exon_len"].to_numpy(), x.to_numpy())
            rho.append({"biotype": b, "quantity": col, "rho": float(r.statistic),
                        "p": float(r.pvalue), "n": g.height})
    a, c = (df.filter(pl.col("biotype") == b)["exon_len"].to_numpy() for b in DIST_HUES)
    ks = ks_2samp(a, c)
    if src.suffix == ".parquet" and src.with_suffix(".tsv").exists():  # release: optional check
        upstream = pl.read_csv(src.with_suffix(".tsv"), separator="\t")
        assert abs(float(ks.pvalue) - upstream["ks_p"][0]) < 1e-6, (ks, upstream["ks_p"][0])
    summary = (df.group_by("biotype")
               .agg(n=pl.len(), len_q10=pl.col("exon_len").quantile(0.1),
                    len_median=pl.col("exon_len").median(),
                    len_q90=pl.col("exon_len").quantile(0.9))
               .with_columns(ks_d=pl.lit(float(ks.statistic)), ks_p=pl.lit(float(ks.pvalue)))
               .sort("biotype", descending=True))
    return {"bins": pl.DataFrame(rows), "lengths": df.select("biotype", "exon_len"),
            "rho": pl.DataFrame(rho), "summary": summary}


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default=str(SRC),
                        help="matched exons: periodicity_matched.tsv or "
                        "periodicity.exon_matched.whole.parquet")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            outdir / f"length_score.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    src = Path(os.path.expandvars(os.path.expanduser(args.src)))
    LOGGER.info("source: %s", src)
    data = load(src=src)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, tbl_rows=30, float_precision=4):
        LOGGER.info("rho:\n%s", data["rho"])
        LOGGER.info("summary:\n%s", data["summary"])
    for name, df in data.items():
        df.write_csv(outdir / f"{name}.csv")
        LOGGER.info("wrote %s (%d rows)", outdir / f"{name}.csv", df.height)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
