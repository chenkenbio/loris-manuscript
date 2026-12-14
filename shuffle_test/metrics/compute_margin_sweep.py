#!/usr/bin/env python3
"""csh021: pooled R_PD/PP of SpliceAI base at one protected margin, one cohort, common set.

R_PD/PP (fs_ge4) = mean m(4, 5, 7, 8) / mean m(3, 6), donor and acceptor pooled (exon x site
observations), 95 % exon-cluster bootstrap CI: ``../supp_lncRNA-shuffle-control/
panel_rshuffle_bars.pooled_r`` on the ``../fig1_shuffling_test/panel_k_ladder.load`` per-exon
table (m(k) = per exon x site mean |ΔP| over the 10 shuffles). Only the exons of the common set
(``build_inputs.common_exons``: L ≥ 150 nt; mRNA 578, lncRNA 426) are used at every margin.

Runs (``spliceai.base.m1``, exact-site readout):

* margin 3: the existing runs ``style.runs_for_margin(3, cohort)`` (csh019 mRNA, csh020
  lncRNA), not re-scored. Gate (1e-9): on all exons they reproduce Fig. 1f's SpliceAI row
  (``../supp_lncRNA-shuffle-control/data/rshuffle_bars_mrna-lncrna.p3nt.exact/bars.csv``).
* margins 1 / 10 / 20 / 50: ``data/scores/csh021/<cohort>/margin<M>/`` (``run_sweep.sh``); checked
  to hold every common-set exon, 10 reps per (k, site), and the manifest's span.

Paired comparison with the standard 3 nt: ``dlog2R = log2 R(M) − log2 R(3)``, 95 % CI from one
exon bootstrap shared by both margins (the same exon resamples, both sites of an exon together;
``N_BOOT`` / ``SEED`` of ``compute_shuffle_bias``, so the draws are ``pooled_r``'s). Built from
the same per-exon tables as R, no re-scoring; 0 [0, 0] at M = 3 by construction.

Writes ``data/compute/<cohort>.m<M>.tsv`` (one row).

Release copy (loris-manuscript ``shuffle_test/metrics``): reads the release tables (``shuffle_data``,
``--data-dir``): margins 1 / 10 / 20 / 50 = ``scores.margin_sweep`` (manifests
``data/exons/margin_sweep/``), margin 3 = ``scores.mrna`` / ``scores.lncrna`` on the common set;
``build_inputs`` / ``style`` names from ``shuffle_data``; the margin-3 gate reads
``compute_rshuffle_models.py``'s ``spliceai.base.rf_ge4.tsv`` (``--rshuffle-dir``; = the Fig. 1g
bars); ``check_run`` checks the table's exons / rows (the scored span was checked at release
build); default outdir ``runs/shuffle_metrics/compute_margin_sweep``.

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
from shuffle_data import (MARGINS, OUT, add_data_arg, common_exons, manifest, read_scores,  # noqa: E402
                          run_dir, set_data_dir)  # (build_inputs names)
from ladder import load as load_ladder  # noqa: E402
from ladder import RF_IF, RF_OF  # noqa: E402
from compute_rshuffle_models import pooled_r  # noqa: E402  (panel_rshuffle_bars.pooled_r)
from compute_shuffle_bias import N_BOOT, SEED, boot_ratios  # noqa: E402
from shuffle_data import runs_for_margin  # noqa: E402  (style name)

LOGGER = logging.getLogger("compute_margin_sweep")

ARM = "spliceai.base"
FIG1F = OUT / "compute_rshuffle" / f"{ARM}.rf_ge4.tsv"  # compute_rshuffle_models.py (= Fig. 1g bars)
OUTDIR = OUT / "compute_margin_sweep"
N_REP = 10
REF_MARGIN = 3  # the standard protocol (Fig. 1f)


def site_means(per_exon: pl.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per exon x site ``m_num`` / ``m_den`` (``(n_exon, 2)``, exons sorted), as ``pooled_r``."""

    wide = (per_exon.filter(pl.col("block_size").is_in([*RF_OF, *RF_IF]))
            .with_columns(pl.format("m{}_{}", "block_size", "site").alias("key"))
            .pivot(on="key", index="exon_id", values="magnitude").sort("exon_id"))
    m_num, m_den = (np.mean([wide.select(f"m{k}_donor", f"m{k}_acceptor").to_numpy()
                             for k in ks], axis=0) for ks in (RF_OF, RF_IF))
    return wide["exon_id"].to_list(), m_num, m_den


def paired_dlog2r(per_exon: pl.DataFrame, ref: pl.DataFrame) -> dict[str, float]:
    """``log2 R(M) − log2 R(REF_MARGIN)`` [95 % CI], one exon bootstrap shared by both margins.

    Parameters
    ----------
    per_exon, ref
        ``panel_k_ladder`` per-exon tables of the same exons at margin M and at ``REF_MARGIN``.

    Returns
    -------
    dict
        ``ref_margin, dlog2R, dlog2R_lo, dlog2R_hi``.
    """

    ids, num, den = site_means(per_exon)
    ids_ref, num_ref, den_ref = site_means(ref)
    assert ids == ids_ref, "the two margins are not on the same exons"
    idx = np.random.default_rng(SEED).integers(0, len(ids), size=(N_BOOT, len(ids)))
    d = (np.log2(boot_ratios(num, den, idx)["R_mean"].to_numpy())
         - np.log2(boot_ratios(num_ref, den_ref, idx)["R_mean"].to_numpy()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    est = np.log2(num.mean() / den.mean()) - np.log2(num_ref.mean() / den_ref.mean())
    return {"ref_margin": REF_MARGIN, "dlog2R": float(est), "dlog2R_lo": float(lo),
            "dlog2R_hi": float(hi)}


def check_run(root: Path, margin: int) -> None:
    """Assert a csh021 table holds the manifest's exons, 1 + 9 x 10 rows each, and the manifest
    span is the margin's plain span (release copy: the scored span was checked at release build)."""

    man = manifest(root.cohort, margin)
    got = read_scores(root, ["spliceai.base"]).group_by("exon_id").len()
    assert got.height == man.height and set(got["exon_id"]) == set(man["exon_id"]), \
        f"{root}: {got.height} exons != manifest {man.height}"
    assert (got["len"] == 1 + 9 * N_REP).all(), f"{root}: not 1 + 9 x {N_REP} rows per exon"
    assert (man["region_start"] == margin).all()
    assert (man["region_len"] == 3 * ((man["exon_len"] - 2 * margin) // 3)).all()
    LOGGER.info("%s: %d exons, plain span (start %d)", root, man.height, margin)


def compute(cohort: str, margin: int) -> pl.DataFrame:
    """Pooled R_PD/PP of ``ARM`` on the common set at ``margin``.

    Parameters
    ----------
    cohort
        ``"mrna"`` or ``"lncrna"``.
    margin
        Protected bases at each exon end (nt).

    Returns
    -------
    pl.DataFrame
        One row: ``cohort, margin, arm, k_num, k_den, R, R_lo, R_hi, m_num, m_den, n_exon,
        n_obs, n_boot, ref_margin, dlog2R, dlog2R_lo, dlog2R_hi, src``.
    """

    exons = common_exons(cohort)["exon_id"].to_list()
    if margin == 3:
        root = runs_for_margin(3, cohort)
        full = pooled_r(load_ladder([ARM], margin=3, src=root)["per_exon"])
        ref = (pl.read_csv(FIG1F, separator="\t").filter((pl.col("arm") == ARM) & (pl.col("set") == cohort))
               .row(0, named=True))
        for c in ("R", "R_lo", "R_hi"):
            assert abs(full[c] - ref[c]) < 1e-9, (cohort, c, full[c], ref[c])
        LOGGER.info("gate: all %d exons reproduce Fig. 1f R = %.4f [%.4f, %.4f] (%s)",
                    full["n_exon"], full["R"], full["R_lo"], full["R_hi"], FIG1F)
    else:
        root = run_dir(cohort, margin)
        check_run(root, margin)
    per_exon = load_ladder([ARM], margin=margin, src=root, exons=exons)["per_exon"]
    assert per_exon["exon_id"].n_unique() == len(exons), "a common-set exon is missing"
    assert (per_exon["n_rep"] == N_REP).all(), "not 10 reps per (exon, site, k)"
    ref = per_exon if margin == REF_MARGIN else load_ladder(
        [ARM], margin=REF_MARGIN, src=runs_for_margin(REF_MARGIN, cohort), exons=exons)["per_exon"]
    row = {"cohort": cohort, "margin": margin, "arm": ARM,
           "k_num": ",".join(map(str, RF_OF)), "k_den": ",".join(map(str, RF_IF)),
           **pooled_r(per_exon), **paired_dlog2r(per_exon, ref), "src": str(root)}
    return pl.DataFrame([row])


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", required=True, choices=["mrna", "lncrna"])
    parser.add_argument("--margin", required=True, type=int, choices=MARGINS)
    parser.add_argument("--outdir", default=str(OUTDIR),
                        help="default runs/shuffle_metrics/compute_margin_sweep")
    add_data_arg(parser)
    args = parser.parse_args()
    set_data_dir(args.data_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    out = compute(args.cohort, args.margin)
    outdir = Path(os.path.expanduser(args.outdir))
    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / f"{args.cohort}.m{args.margin}.tsv"
    out.write_csv(dst, separator="\t")
    with pl.Config(tbl_cols=-1):
        LOGGER.info("wrote %s:\n%s", dst, out.drop("src"))
    r = out.row(0, named=True)
    LOGGER.info("%s margin %d nt (n = %d exons): R_PD/PP %.3f [%.3f, %.3f], log2 R %.3f; "
                "dlog2R vs %d nt %+.3f [%+.3f, %+.3f]", r["cohort"], r["margin"], r["n_exon"],
                r["R"], r["R_lo"], r["R_hi"], np.log2(r["R"]), r["ref_margin"], r["dlog2R"],
                r["dlog2R_lo"], r["dlog2R_hi"])
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
