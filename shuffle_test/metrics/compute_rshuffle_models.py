#!/usr/bin/env python3
"""Supp.: pooled R_OF/IF and R₄/₃ of one model, mRNA (csh019) | lncRNA | CPC2-free (csh020).

R_OF/IF (fs_ge4, the figure score since 2026-11-07) = mean m(4, 5, 7, 8) / mean m(3, 6) and
R₄/₃ (the old R_shuffle) = mean m(4) / mean m(3), donors and acceptors pooled (exon x site
observations), 95 % exon-cluster bootstrap CI: ``panel_rshuffle_bars.pooled_r`` (Fig. 2b's
``ratios`` / ``boot_ratios``, ``N_BOOT``, ``SEED``). Gate (1e-9): both mRNA rows equal
``../fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact/<arm>.tsv`` (``RF_ge4`` / ``R43``).
The SpliceAI lncRNA / CPC2-free rows are gated the other way round: ``panel_rshuffle_bars.py``
runs after this script and asserts its bars equal them.

Sources, one weight per model (``../fig1_shuffling_test`` ``style.ARM_MEMBERS``), all read at
the exact annotated site (3 nt margin, leftover held in place):

* mRNA: ``../fig1_shuffling_test/data/ladder_violin_raw_<tag>_sites.p3nt.exact/per_exon.csv``
  (csh019, 591 exons, ``panel_k_ladder.py``; ``<tag>`` = the arm's first dot field)
* lncRNA: ``m<margin>.<run>/`` of ``style.runs_for_margin(--margin, "lncrna")`` (csh020 =
  ``data/scores/csh020.shuffle_p3nt_exact``, the csh018 run re-scored at the exact site, 571
  exons) via ``../fig1_shuffling_test/panel_k_ladder.load``; cpc2free = its exons listed in
  ``data/cohort/cpc2free.exons.tsv`` (232; data only, not drawn)

Checks: every ``manifest.tsv`` exon scored, ``N_ROWS`` rows each for the arm's weight. The
share of shuffle seeds per (exon, mode, replicate) equal to the SpliceAI run's is logged, not
asserted: unsharded runs draw SpliceAI's shuffles, the 12-shard SpliceAI2 run (its scorer's exon
index restarts per shard) draws its own; identical shuffles are not needed (user, 2026-10-30).

Outputs ``data/compute_rshuffle.p3nt.exact/<arm>.rf_ge4.tsv`` (R_OF/IF, Fig. 1e) and
``<arm>.tsv`` (R₄/₃): rows mrna | lncrna | cpc2free, columns ``arm, set, k_num, k_den, R, R_lo,
R_hi, m_num, m_den, n_exon, n_obs, n_boot``. ±3 readout retired 2026-11-19 (backup 884351a).

Release copy (loris-manuscript ``shuffle_test/metrics``): reads the release score tables (``shuffle_data``,
``--data-dir``): mRNA = ``ladder.load`` on ``scores.mrna`` (= the ED Fig. 2 ``per_exon.csv``),
lncRNA = ``scores.lncrna`` (cohort ``data/exons/shuffle_lncrna.manifest.tsv``, CPC2-free =
``data/exons/shuffle_lncrna_cpc2free.bed``); ``pooled_r`` copied in from
``panel_rshuffle_bars.py``; the mRNA gate reads ``--bias-dir`` (``compute_shuffle_bias.py``
outputs); SpliceAI2 is not released; default outdir ``runs/shuffle_metrics/compute_rshuffle``.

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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402  (pooled_r)
from ladder import load as load_ladder  # noqa: E402
from ladder import RF_IF, RF_OF  # noqa: E402
from shuffle_data import (ARM_MODELS, DEFAULT_MARGIN, OUT, add_data_arg,  # noqa: E402
                          add_margin_arg, cpc2free_exons, manifest, read_scores, runs_for_margin,
                          set_data_dir)

LOGGER = logging.getLogger("compute_rshuffle_models")

OUTDIR = OUT / "compute_rshuffle"
BIAS_DIR = OUT / "compute_shuffle_bias"  # compute_shuffle_bias.py outputs (the mRNA gate)
# arm -> its run dir m<margin>.<run>
RUNS: dict[str, str] = {
    "spliceai.base": "spliceai_base",
    "pangolin.base": "pangolin_base", "alphagenome.S16384": "alphagenome_S16384",
    "splicebert.base": "splicebert", "sptransformer": "sptransformer",
}
REF_ARM = "spliceai.base"  # the run whose shuffles every model must share
N_ROWS = 1 + 9 * 10  # original + k = 1-9 x 10 reps, per exon and weight
# output -> (compute_shuffle_bias score, numerator ks, denominator ks)
SCORES: dict[str, tuple[str, tuple[int, ...], tuple[int, ...]]] = {
    "rf_ge4": ("RF_ge4", RF_OF, RF_IF), "r43": ("R43", (4,), (3,)),
}


def pooled_r(per_exon: pl.DataFrame, num: tuple[int, ...] = RF_OF,
             den: tuple[int, ...] = RF_IF) -> dict[str, float]:
    """Pooled ``mean m(num) / mean m(den)`` [bootstrap CI] of one ``per_exon`` table (one arm).

    Release copy: ``panel_rshuffle_bars.pooled_r`` (a plotting script), copied verbatim.

    Parameters
    ----------
    per_exon
        ``panel_k_ladder`` per-exon table (``exon_id, site, block_size, magnitude``).
    num, den
        Block sizes averaged per exon x site into ``m_num`` / ``m_den``; default R_OF/IF
        (``RF_OF`` / ``RF_IF``), ``(4,), (3,)`` = R₄/₃.

    Returns
    -------
    dict
        ``R, R_lo, R_hi, m_num, m_den, n_exon, n_obs, n_boot``.
    """

    wide = (per_exon.filter(pl.col("block_size").is_in([*num, *den]))
            .with_columns(pl.format("m{}_{}", "block_size", "site").alias("key"))
            .pivot(on="key", index="exon_id", values="magnitude").sort("exon_id"))
    cols = {k: [f"m{k}_{s}" for s in ("donor", "acceptor")] for k in (*num, *den)}
    assert wide.select(sum(cols.values(), [])).null_count().sum_horizontal().item() == 0
    # per exon x site mean over the ks, (n_exon, 2) each
    m_num, m_den = (np.mean([wide.select(cols[k]).to_numpy() for k in ks], axis=0)
                    for ks in (num, den))
    n = wide.height
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    lo, hi = np.percentile(boot_ratios(m_num, m_den, idx)["R_mean"].to_numpy(), [2.5, 97.5])
    return {"R": ratios(m_num, m_den)["mean"], "R_lo": float(lo), "R_hi": float(hi),
            "m_num": float(m_num.mean()), "m_den": float(m_den.mean()),
            "n_exon": n, "n_obs": m_num.size, "n_boot": N_BOOT}


def run_rows(arm: str, margin: int = DEFAULT_MARGIN) -> pl.DataFrame:
    """``(exon_id, mode, replicate, seed)`` rows of ``arm``'s weight in its lncRNA run."""

    rows = read_scores(runs_for_margin(margin, "lncrna"), [ARM_MODELS[arm]])  # release table
    mode = pl.when(pl.col("k") == 0).then(pl.lit("original")).otherwise(pl.format("k{}", "k"))
    return rows.select("exon_id", mode.alias("mode"), "replicate", "seed")


def check_run(arm: str, exons: list[str], margin: int = DEFAULT_MARGIN) -> None:
    """Assert ``arm``'s run covers ``exons`` with ``N_ROWS`` rows each; log seeds = SpliceAI's."""

    rows = run_rows(arm, margin)
    per = rows.group_by("exon_id").len()
    assert set(per["exon_id"]) == set(exons), (arm, per.height, len(exons))
    assert (per["len"] == N_ROWS).all(), (arm, per["len"].unique().to_list())
    key = ["exon_id", "mode", "replicate"]
    ref = run_rows(REF_ARM, margin)
    both = rows.join(ref, on=key, how="left", suffix="_ref", nulls_equal=True)
    n_same = both.filter(pl.col("seed").eq_missing(pl.col("seed_ref"))).height
    LOGGER.info("%s: %d exons x %d rows; %d of %d shuffle seeds = %s's", arm, per.height,
                N_ROWS, n_same, rows.height, REF_ARM)


def compute(arm: str, margin: int = DEFAULT_MARGIN, bias_dir: Path = BIAS_DIR) -> dict[str, pl.DataFrame]:
    """Pooled R_OF/IF and R₄/₃ of ``arm`` on mRNA, lncRNA and CPC2-free lncRNA exons.

    Parameters
    ----------
    arm
        ``RUNS`` key (``../fig1_shuffling_test`` ``ARM_MEMBERS`` arm).
    margin
        Protected junction margin of the lncRNA run (``runs_for_margin``; only 3 is scored).

    Returns
    -------
    dict
        ``SCORES`` key -> one row per set (mrna, lncrna, cpc2free), ``pooled_r``'s columns.
    """

    exons = manifest("lncrna")["exon_id"].to_list()
    cpc2free = cpc2free_exons()
    check_run(arm, exons, margin)
    lnc = load_ladder([arm], margin=margin, value="raw",
                      src=runs_for_margin(margin, "lncrna"))["per_exon"]
    assert set(lnc["exon_id"]) == set(exons), (arm, lnc["exon_id"].n_unique())
    mrna = load_ladder([arm], margin=margin, value="raw")["per_exon"]  # = ladder.py per_exon.csv
    sets = {"mrna": mrna, "lncrna": lnc,
            "cpc2free": lnc.filter(pl.col("exon_id").is_in(cpc2free))}
    fig2b = pl.read_csv(Path(bias_dir) / f"{arm}.tsv", separator="\t")
    out = {}
    for name, (score, num, den) in SCORES.items():
        out[name] = pl.DataFrame([
            {"arm": arm, "set": s, "k_num": ",".join(map(str, num)),
             "k_den": ",".join(map(str, den)), **pooled_r(d, num, den)}
            for s, d in sets.items()])
        refs = {"mrna": fig2b.filter((pl.col("score") == score) & (pl.col("stat") == "mean"))}
        for key, ref in refs.items():
            got = out[name].filter(pl.col("set") == key.split()[0]).row(0, named=True)
            for c in ("R", "R_lo", "R_hi"):
                assert abs(got[c] - ref[c].item()) < 1e-9, (name, key, c, got[c], ref[c].item())
        LOGGER.info("%s: %s R / CI = %s", name, ", ".join(refs), score)
    return out


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=list(RUNS))
    parser.add_argument("--outdir", default=None,
                        help="default runs/shuffle_metrics/compute_rshuffle")
    parser.add_argument("--bias-dir", default=str(BIAS_DIR),
                        help="compute_shuffle_bias.py outputs <arm>.tsv (the mRNA gate)")
    add_margin_arg(parser)
    add_data_arg(parser)
    args = parser.parse_args()
    set_data_dir(args.data_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("lncRNA runs: %s", runs_for_margin(args.margin, "lncrna"))

    out = compute(args.arm, args.margin, Path(os.path.expanduser(args.bias_dir)))
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir or OUTDIR)))
    outdir.mkdir(parents=True, exist_ok=True)
    for name, table in out.items():
        with pl.Config(tbl_rows=-1, tbl_cols=-1):
            LOGGER.info("%s:\n%s", name, table)
        path = outdir / (f"{args.arm}.tsv" if name == "r43" else f"{args.arm}.{name}.tsv")
        table.write_csv(path, separator="\t")
        LOGGER.info("wrote %s", path)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
