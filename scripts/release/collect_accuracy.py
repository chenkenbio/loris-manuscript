#!/usr/bin/env python3
r"""Test-chromosome splice-site accuracy of SpliceAI and SpliceAI-LORIS (``data/accuracy/``; ED Fig. 4).

Sources: ``fig2_accuracy/data/compute/<arm>.<testset>.{metrics,pr_curve}.tsv`` of the figure repository
(``splice_site_accuracy/compute_accuracy.py`` of this repository = its copy; arms ``base`` = SpliceAI,
``lncrna`` = SpliceAI-LORIS; test sets ``mrna`` = SpliceAI-GTEx, ``lncrna`` = GENCODE v50 lncRNA, chromosomes
1, 3, 5, 7, 9). Copied verbatim (sha256) to ``accuracy/<model>.<testset>.<kind>.tsv``, ``<model>`` = the model
handle used inside the files (``spliceai.base`` / ``spliceai.lncrna``).

Gates (fidelity rows, any failure exits non-zero):

* ensemble AP (``auprc``, model ``<handle>.ens``) of each test set x class = the ED Fig. 4 plot data
  (``supp_fig2_accuracy_pr.v2/auprc.csv``), with its ``n_total`` / ``n_pos``;
* positive-site counts = the ED Fig. 4 panel titles (22,003 / 22,345 mRNA, 37,035 / 37,885 lncRNA donors /
  acceptors) and the same in every row of a test set;
* every PR-curve point = the plot data ``curves.csv`` (same points, same order);
* relative AP change SpliceAI-LORIS vs SpliceAI = the v10 Results text (lncRNA donor / acceptor +14.1% /
  +16.4%, mRNA -1.3% / -2.5%; to its one decimal).

Usage (base env)::

    python collect_accuracy.py --data-dir data --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import polars as pl

from fidelity_rows import Fidelity
from release_io import MANUSCRIPT, copy_verbatim, expand, setup_logging

LOGGER = logging.getLogger("collect_accuracy")
SRC = MANUSCRIPT / "figures/fig2_accuracy/data/compute"
ED4 = MANUSCRIPT / "figures/fig2_accuracy/data/supp_fig2_accuracy_pr.v2"
#: source arm -> model handle (file prefix, = the files' ``model`` column without the member)
HANDLE = {"base": "spliceai.base", "lncrna": "spliceai.lncrna"}
TESTSETS = ("mrna", "lncrna")
CLASSES = ("donor", "acceptor")
#: ED Fig. 4 panel titles: positive sites per test set x class
N_POS = {("mrna", "donor"): 22003, ("mrna", "acceptor"): 22345,
         ("lncrna", "donor"): 37035, ("lncrna", "acceptor"): 37885}
N_TOTAL = {"mrna": 79949996, "lncrna": 327899999}
#: v10 Results: relative AP change of SpliceAI-LORIS vs SpliceAI (%), one decimal
TEXT_PCT = {("lncrna", "donor"): 14.1, ("lncrna", "acceptor"): 16.4,
            ("mrna", "donor"): -1.3, ("mrna", "acceptor"): -2.5}
METRIC_COLS = ["model", "arm", "testset", "member", "class", "metric", "value", "n_total", "n_pos"]
CURVE_COLS = ["model", "arm", "testset", "class", "recall", "precision"]


def collect(out: Path, fid: Fidelity) -> dict[tuple[str, str], tuple[pl.DataFrame, pl.DataFrame]]:
    """Copy the 8 tables; returns {(arm, testset): (metrics, pr_curve)} re-read from the copies."""
    tabs = {}
    for arm, handle in HANDLE.items():
        for ts in TESTSETS:
            pair = []
            for kind, cols in (("metrics", METRIC_COLS), ("pr_curve", CURVE_COLS)):
                src, dst = SRC / f"{arm}.{ts}.{kind}.tsv", out / f"{handle}.{ts}.{kind}.tsv"
                copy_verbatim(src, dst)
                t = pl.read_csv(dst, separator="\t")
                assert t.columns == cols, f"{dst.name}: columns {t.columns}"
                assert (t["arm"] == arm).all() and (t["testset"] == ts).all(), dst.name
                assert t["model"].str.starts_with(handle + ".").all(), f"{dst.name}: model != {handle}.*"
                pair.append(t)
            m = pair[0]
            assert m.height == 2 * 2 * 6, f"{arm}.{ts}: {m.height} metric rows (6 models x 2 classes x 2 metrics)"
            assert (m["n_total"] == N_TOTAL[ts]).all(), f"{arm}.{ts}: n_total"
            for cls in CLASSES:
                n = m.filter(pl.col("class") == cls)["n_pos"].unique().to_list()
                fid.add("n_pos", f"{handle}.ens", f"{ts}.{cls}", "positive sites (all rows) vs ED4 title",
                        len(n), float(n[0]) if len(n) == 1 else float("nan"), N_POS[(ts, cls)], 0.0, ED4 / "auprc.csv")
            tabs[(arm, ts)] = (m, pair[1])
    return tabs


def gate_ed4(tabs: dict, fid: Fidelity) -> None:
    """Ensemble AP / counts vs ``auprc.csv``, PR points vs ``curves.csv``, relative change vs the v10 text."""
    ap_fig = pl.read_csv(ED4 / "auprc.csv")
    cur_fig = pl.read_csv(ED4 / "curves.csv")
    assert ap_fig.height == len(HANDLE) * len(TESTSETS) * len(CLASSES), "auprc.csv rows"
    ens = {}
    for (arm, ts), (m, pr) in tabs.items():
        h = HANDLE[arm]
        for cls in CLASSES:
            r = m.filter(pl.col("member") == "ens", pl.col("class") == cls, pl.col("metric") == "auprc")
            assert r.height == 1
            f = ap_fig.filter(pl.col("model") == f"{h}.ens", pl.col("testset") == ts, pl.col("class") == cls)
            assert f.height == 1, f"auprc.csv: {f.height} rows for {h} {ts} {cls}"
            ens[(arm, ts, cls)] = r["value"][0]
            fid.add("ed4_ap", f"{h}.ens", f"{ts}.{cls}", "AP vs ED4 auprc.csv", r["n_total"][0], r["value"][0],
                    f["auprc"][0], 1e-15, ED4 / "auprc.csv")
            assert (r["n_total"][0], r["n_pos"][0]) == (f["n_total"][0], f["n_pos"][0]), f"{h} {ts} {cls}: n"
            ours = pr.filter(pl.col("class") == cls)
            fig = cur_fig.filter(pl.col("model") == f"{h}.ens", pl.col("testset") == ts, pl.col("class") == cls)
            assert ours.height == fig.height, f"{h} {ts} {cls}: {ours.height} curve points vs {fig.height}"
            for c in ("recall", "precision"):
                d = (ours[c] - fig[c]).abs().max()
                fid.add("ed4_pr_curve", f"{h}.ens", f"{ts}.{cls}", f"max |{c} - curves.csv|", ours.height, d, 0.0,
                        1e-15, ED4 / "curves.csv")
    for (ts, cls), pct in TEXT_PCT.items():
        lo, base = ens[("lncrna", ts, cls)], ens[("base", ts, cls)]
        fid.add("v10_text", "spliceai.lncrna.ens", f"{ts}.{cls}", "100 (AP_LORIS - AP_SpliceAI) / AP_SpliceAI",
                1, 100 * (lo - base) / base, pct, 0.05, ED4 / "auprc.csv")


def main() -> None:
    """CLI entry point: copy, gate, write the fidelity rows."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="data/ folder")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes accuracy.tsv)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    fid = Fidelity("accuracy")
    tabs = collect(expand(args.data_dir) / "accuracy", fid)
    gate_ed4(tabs, fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("accuracy DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
