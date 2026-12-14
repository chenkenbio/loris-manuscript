#!/usr/bin/env python3
r"""Compute-code fidelity of ``splice_site_accuracy/`` (ED Fig. 4): a finished ``compute_accuracy.py`` run vs the
deposit and the ED Fig. 4 plot data.

``compute_accuracy.py`` needs the per-member test-chromosome npz files (about 25 GB, GPU-scored by
``splice_site_accuracy/score_test.sh``; not deposited), so this check reads the output folder of a run
(``--compute-dir``: ``spliceai.{base,lncrna}.{mrna,lncrna}.{metrics,pr_curve}.tsv``) instead of running it.
Compared: every metric row (5 members + ensemble x donor / acceptor x AP / top-1L, with ``n_total`` / ``n_pos``)
and every PR-curve point vs ``data/accuracy/`` (same names), and the ensemble APs vs the ED Fig. 4 plot data
(``fig2_accuracy/data/supp_fig2_accuracy_pr.v2/auprc.csv``). Tolerance 1e-12 (same npz, same code: exact
reproduction expected). Fidelity rows: ``<fidelity-dir>/compute_accuracy.tsv`` (gated).

Usage (base env)::

    python check_compute_accuracy.py --compute-dir runs/splice_site_accuracy/compute --data-dir data \
        --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time

import polars as pl

from fidelity_rows import Fidelity
from release_io import MANUSCRIPT, expand, setup_logging

LOGGER = logging.getLogger("check_compute_accuracy")
ED4 = MANUSCRIPT / "figures/fig2_accuracy/data/supp_fig2_accuracy_pr.v2/auprc.csv"
STEMS = [f"spliceai.{arm}.{ts}" for arm in ("base", "lncrna") for ts in ("mrna", "lncrna")]
MKEY = ["model", "arm", "testset", "member", "class", "metric"]
TOL = 1e-12


def main() -> None:
    """CLI entry point: compare, write the fidelity rows."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compute-dir", required=True, help="output folder of a compute_accuracy.py run")
    p.add_argument("--data-dir", required=True, help="data/ folder (reads accuracy/)")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes compute_accuracy.tsv)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    comp, dep = expand(args.compute_dir), expand(args.data_dir) / "accuracy"
    fig = pl.read_csv(ED4)
    fid = Fidelity("compute_accuracy")
    for stem in STEMS:
        ours = pl.read_csv(comp / f"{stem}.metrics.tsv", separator="\t")
        ref = pl.read_csv(dep / f"{stem}.metrics.tsv", separator="\t")
        assert ours.columns == ref.columns and ours.height == ref.height, f"{stem}: metrics shape"
        j = ours.join(ref, on=MKEY, how="inner", suffix="_ref")
        assert j.height == ref.height, f"{stem}: {j.height} of {ref.height} metric rows matched"
        assert (j["n_total"] == j["n_total_ref"]).all() and (j["n_pos"] == j["n_pos_ref"]).all(), f"{stem}: n"
        for r in j.iter_rows(named=True):
            fid.add("metrics", r["model"], f"{r['testset']}.{r['class']}", r["metric"], r["n_total"], r["value"],
                    r["value_ref"], TOL, f"data/accuracy/{stem}.metrics.tsv", action="computed")
            if r["member"] == "ens" and r["metric"] == "auprc":
                f = fig.filter(pl.col("model") == r["model"], pl.col("testset") == r["testset"],
                               pl.col("class") == r["class"])
                fid.add("ed4_ap", r["model"], f"{r['testset']}.{r['class']}", "AP vs ED4 auprc.csv", r["n_total"],
                        r["value"], f["auprc"].item(), TOL, ED4, action="computed")
        oc = pl.read_csv(comp / f"{stem}.pr_curve.tsv", separator="\t")
        rc = pl.read_csv(dep / f"{stem}.pr_curve.tsv", separator="\t")
        for cls in ("donor", "acceptor"):
            o, r = oc.filter(pl.col("class") == cls), rc.filter(pl.col("class") == cls)
            assert o.height == r.height, f"{stem} {cls}: {o.height} curve points vs {r.height}"
            for c in ("recall", "precision"):
                fid.add("pr_curve", f"{stem}.ens", cls, f"max |{c} diff|", o.height, float((o[c] - r[c]).abs().max()),
                        0.0, TOL, f"data/accuracy/{stem}.pr_curve.tsv", action="computed")
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("check_compute_accuracy DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
