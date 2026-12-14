#!/usr/bin/env python3
"""SUMMARY: shuffle R_OF/IF (and the other scores) of every arm, and base vs fine-tune ΔR with
paired bootstrap CIs.

Reads ``compute_shuffle_bias.py``'s per-arm tables (exact-site readout; default
``data/compute_shuffle_bias.p3nt.exact/<arm>.tsv`` and ``<arm>.boot.tsv``). Every arm shares
the same exon resamples, so for a pair ``ΔR = R_FT − R_base`` the bootstrap distribution is the draw-wise difference; its 95 % CI
and two-sided bootstrap p (floored at 1 / n_boot) follow
``fig1_shuffling_test/panel_k_ladder.bias_pairs``. Pairs: the 5 lncRNA-FT pairs and the
SpliceAI mRNA-FT control, every score (``compute_shuffle_bias.SCORES``: RF_ge4 = R_OF/IF
headline, R43, R23, R453, R76), both the pooled-mean and the pooled-median ratio.

Writes ``<outdir>/scores.tsv`` (every arm x score x stat), ``<outdir>/pairs.tsv`` (pair x
score x stat) and a timestamped log (default outdir ``data/summary.p3nt.exact``); both
tables are also logged. ±3 readout retired 2026-11-19 (backup 884351a).

Release copy (loris-manuscript ``shuffle_test/metrics``): ``ARMS`` / ``PAIRS`` keep the released arms (no
SpliceAI2, no SpliceAI mRNA-FT arm); default indir / outdir ``runs/shuffle_metrics/
{compute_shuffle_bias,summary}``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # release copy: shuffle_data.OUT
from shuffle_data import OUT  # noqa: E402

LOGGER = logging.getLogger("summarize_shuffle_bias")

# Table order of the arms (run_all.sh computes the same list).
ARMS: tuple[str, ...] = (
    "spliceai.base", "spliceai.lncrna",
    "pangolin.base", "pangolin.lncrna",
    "alphagenome.S16384", "alphagenome.base.S16384", "alphagenome.lncrna.S16384",
    "sptransformer", "sptransformer.lncrna", "splicebert.base", "splicebert.lncrna",
)
# (pair, fine-tune kind, base arm, FT arm). The AlphaGenome pair is the checkpoint pair
# (alphagenome.base.S16384 = the genuine alphagenome.S16384 weights through our scorer).
PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("SpliceAI", "lncRNA-FT", "spliceai.base", "spliceai.lncrna"),
    ("Pangolin", "lncRNA-FT", "pangolin.base", "pangolin.lncrna"),
    ("AlphaGenome", "lncRNA-FT", "alphagenome.base.S16384", "alphagenome.lncrna.S16384"),
    ("SpliceBERT", "lncRNA-FT", "splicebert.base", "splicebert.lncrna"),
    ("SpliceTransformer", "lncRNA-FT", "sptransformer", "sptransformer.lncrna"),
)
STATS: tuple[str, ...] = ("mean", "median")


def pair_rows(scores: pl.DataFrame, boot: dict[str, pl.DataFrame]) -> list[dict]:
    """ΔR [paired bootstrap 95 % CI, two-sided p] of every pair x score x stat.

    Parameters
    ----------
    scores
        Per-arm table (arm, score, stat, R, ...).
    boot
        Per-arm bootstrap draws (draw, ``<score>_<stat>``), same draws for every arm.

    Returns
    -------
    list of dict
        One row per pair x score x stat.
    """
    r = {(a, sc, s): v for a, sc, s, v in scores.select("arm", "score", "stat", "R").iter_rows()}
    rows = []
    for pair, kind, base, ft in PAIRS:
        assert boot[base]["draw"].equals(boot[ft]["draw"]), f"{base} / {ft}: draws differ"
        for score in scores["score"].unique(maintain_order=True):
            for stat in STATS:
                col = f"{score}_{stat}"
                d = (boot[ft][col] - boot[base][col]).to_numpy()
                n_boot = d.shape[0]
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / n_boot)
                rb, rf = r[base, score, stat], r[ft, score, stat]
                rows.append({"pair": pair, "ft_kind": kind, "base": base, "ft": ft,
                             "score": score, "stat": stat, "R_base": rb, "R_ft": rf,
                             "dR": rf - rb, "dR_lo": float(lo), "dR_hi": float(hi),
                             "p_boot": float(p), "n_boot": n_boot})
    return rows


def main() -> None:
    """CLI entry point: per-arm tables -> scores.tsv + pairs.tsv."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--indir", default=str(OUT / "compute_shuffle_bias"))
    parser.add_argument("--outdir", default=str(OUT / "summary"))
    args = parser.parse_args()
    indir, outdir = (Path(os.path.expandvars(os.path.expanduser(p)))
                     for p in (args.indir, args.outdir))
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"summarize.{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s; indir: %s", os.getcwd(), indir)

    missing = [a for a in ARMS if not (indir / f"{a}.tsv").exists()]
    assert not missing, f"no per-arm tables for {missing} in {indir} (run compute first)"
    scores = pl.concat([pl.read_csv(indir / f"{a}.tsv", separator="\t") for a in ARMS])
    boot = {a: pl.read_csv(indir / f"{a}.boot.tsv", separator="\t") for a in ARMS}
    pairs = pl.DataFrame(pair_rows(scores, boot))
    scores.write_csv(outdir / "scores.tsv", separator="\t")
    pairs.write_csv(outdir / "pairs.tsv", separator="\t")

    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=3,
                   tbl_hide_dataframe_shape=True):
        LOGGER.info("scores:\n%s", scores.drop("n_boot"))
        LOGGER.info("pairs:\n%s", pairs.drop("n_boot"))
    LOGGER.info("wrote %s/{scores,pairs}.tsv in %.1fs", outdir, time.time() - t0)


if __name__ == "__main__":
    main()
