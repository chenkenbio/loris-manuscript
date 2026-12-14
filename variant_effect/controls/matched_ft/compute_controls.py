#!/usr/bin/env python3
r"""Supplementary Table 1 and the per-member values of the SpliceAI control arms, from the release ``data/``.

Release re-implementation of the metric parts of ``compute_rigorous.py`` (``opensplice``, ``small``,
``fas``, ``members``, ``table``), which read the analysis caches through the manuscript figure modules;
this script reads only the deposit:

* ``predictions/<benchmark>.tsv.gz``: labels, SpliceAI (``spliceai.base``) and SpliceAI-LORIS
  (``spliceai.loris``);
* ``predictions/controls.<benchmark>.tsv.gz``: mRNA-FT (control) ``spliceai.mrna_ft``, lncRNA-FT
  (control) ``spliceai.lncrna_ft`` (members ``.m1`` .. ``.m5``) and joint-train (control)
  ``spliceai.joint``. The outputs keep the analysis handles (csp060 ``novmrnaFT`` / ``novlncFT``,
  ``jointbase``) so they compare 1:1 with the source tables.

Metrics (as the figure code: scipy ``spearmanr``, sklearn ``average_precision_score``):

* OpenSplice ρ_all: Spearman of the score vs ``delta_psi_pct`` over all 590,104 variants;
* Vex-seq ρ_all: Spearman vs ``delta_psi_pct``, 2,055 variants;
* FAS exon 6 ρ_all: Spearman vs ``psi``, 7,918 variants;
* MaPSy AP: |score| ranking the consistent ESMs (``esm_consistent``) among the 4,951 CAGI5 training
  SNVs (``fig2d_ed7_set``);
* MFASS AP: −score ranking the SDVs (``sdv``) among 27,733 SNVs.

Outputs (``--out-dir``): ``five_datasets.tsv`` (dataset, metric, model, value, n; the 5 ensembles in
the ids of ``compute_rigorous.py``), ``members.tsv`` (per benchmark: novmrnaFT / novlncFT ens + m1..m5,
d_ens, d_member_mean, separated, exact Mann–Whitney p), a timestamped log. The R_del row of the
source ``members.tsv`` and the R_del / log2(R_PD/PP) bars of Fig. 2c come from ``deletion_bias/`` and
``shuffle_test/`` (not computed here). LaTeX / CSV of Supplementary Table 1:
``table_five_datasets_tex.py --set v6_controls --tables-dir <out-dir> --out-dir <out-dir>``.

Usage (base env)::

    python compute_controls.py --data-dir data --out-dir runs/matched_ft

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import socket
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import average_precision_score

LOGGER = logging.getLogger("compute_controls")
ROOT = Path(__file__).resolve().parents[3]  # repository root
#: dataset -> (benchmark file stem, metric, n); compute_rigorous.DATASETS order
DATASETS: dict[str, tuple[str, str, int]] = {
    "OpenSplice": ("opensplice", "rho_all", 590_104), "Vex-seq": ("vexseq", "rho_all", 2_055),
    "FAS": ("fas", "rho_all", 7_918), "MaPSy": ("mapsy", "AP", 4_951), "MFASS": ("mfass", "AP", 27_733)}
#: model id (compute_rigorous) -> (deposit file, column); compute_rigorous's row order (COMP, then FAMS)
ENSEMBLES: dict[str, tuple[str, str]] = {
    "spliceai.base.ens": ("main", "spliceai.base"), "jointbase.ens": ("controls", "spliceai.joint"),
    "spliceai.lncrna.ens": ("main", "spliceai.loris"),
    "spliceai.novmrnaFT.ens": ("controls", "spliceai.mrna_ft"),
    "spliceai.novlncFT.ens": ("controls", "spliceai.lncrna_ft")}
FAMS = ("novmrnaFT", "novlncFT")
#: csp060 handle (members.tsv columns) -> release column of controls.<benchmark>.tsv.gz
FAM_COLUMN = {"novmrnaFT": "spliceai.mrna_ft", "novlncFT": "spliceai.lncrna_ft"}
MEMBERS = ("m1", "m2", "m3", "m4", "m5")
#: members.tsv row order of compute_rigorous (parts opensplice, small = Vex-seq / MaPSy / MFASS, fas)
MEMBER_ROWS = ("OpenSplice", "Vex-seq", "MaPSy", "MFASS", "FAS")


def load(data: Path, bench: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(release table, controls table) of ``bench``, same rows in the same order."""
    pred = data / "predictions"
    main = pl.read_csv(pred / f"{bench}.tsv.gz", separator="\t", infer_schema=False)
    ctrl = pl.read_csv(pred / f"controls.{bench}.tsv.gz", separator="\t", infer_schema=False)
    key = main.columns[0]
    assert ctrl.columns[0] == key and ctrl[key].equals(main[key]), f"{bench}: controls rows != the release table's"
    return main, ctrl


def metric(dataset: str, main: pl.DataFrame, x: np.ndarray) -> tuple[float, int]:
    """The Supplementary Table 1 metric of score ``x`` (ALT − REF, inclusion-positive) and its n."""
    assert np.isfinite(x).all(), dataset
    if dataset in ("OpenSplice", "Vex-seq", "FAS"):
        y = main["psi" if dataset == "FAS" else "delta_psi_pct"].cast(pl.Float64).to_numpy()
        return float(spearmanr(x, y).statistic), len(x)
    if dataset == "MFASS":
        return float(average_precision_score((main["sdv"] == "true").to_numpy(), -x)), len(x)
    sel = (main["fig2d_ed7_set"] == "true").to_numpy()
    y = (main["esm_consistent"] == "true").to_numpy()[sel]
    return float(average_precision_score(y, np.abs(x[sel]))), int(sel.sum())


def compute(data: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``five_datasets`` (long) and ``members`` (wide) tables."""
    five, members = [], {}
    for dataset, (bench, name, n_expected) in DATASETS.items():
        main, ctrl = load(data, bench)
        tables = {"main": main, "controls": ctrl}
        for model, (src, col) in ENSEMBLES.items():
            value, n = metric(dataset, main, tables[src][col].cast(pl.Float64).to_numpy())
            assert n == n_expected, (dataset, model, n)
            five.append({"dataset": dataset, "metric": name, "model": model, "value": value, "n": n})
            LOGGER.info("%-10s %-7s %-24s %.16f (n %d)", dataset, name, model, value, n)
        val = {(f, m): metric(dataset, main, ctrl[f"{FAM_COLUMN[f]}.{m}" if m != "ens" else FAM_COLUMN[f]]
                              .cast(pl.Float64).to_numpy())[0] for f in FAMS for m in ("ens", *MEMBERS)}
        a = np.array([val[(FAMS[0], m)] for m in MEMBERS])
        b = np.array([val[(FAMS[1], m)] for m in MEMBERS])
        members[dataset] = {
            "dataset": dataset, "metric": name,
            **{f"{f}.{m}": val[(f, m)] for f in FAMS for m in ("ens", *MEMBERS)},
            "d_ens": val[(FAMS[0], "ens")] - val[(FAMS[1], "ens")], "d_member_mean": float(a.mean() - b.mean()),
            "separated": bool(a.max() < b.min() or a.min() > b.max()),
            "mwu_p": float(mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue)}
    return pl.DataFrame(five), pl.DataFrame([members[d] for d in MEMBER_ROWS])


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(ROOT / "data"), help="release data/ folder (default: %(default)s)")
    p.add_argument("--out-dir", default=str(ROOT / "runs/matched_ft"), help="output folder (default: %(default)s)")
    args = p.parse_args()
    data = Path(os.path.expandvars(os.path.expanduser(args.data_dir)))
    out = Path(os.path.expandvars(os.path.expanduser(args.out_dir)))
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(
                            out / f"compute_controls.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", shlex.join(sys.argv))
    LOGGER.info("cwd: %s  host: %s  data: %s", os.getcwd(), socket.gethostname(), data)
    five, members = compute(data)
    five.write_csv(out / "five_datasets.tsv", separator="\t")
    members.write_csv(out / "members.tsv", separator="\t")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=6):
        LOGGER.info("five_datasets:\n%s", five.pivot(on="model", index=["dataset", "metric"], values="value"))
        LOGGER.info("members:\n%s", members.select("dataset", "metric", "novmrnaFT.ens", "novlncFT.ens", "d_ens",
                                                   "separated", "mwu_p"))
    LOGGER.info("wrote %s/{five_datasets,members}.tsv (%.1f s)", out, time.time() - t0)


if __name__ == "__main__":
    main()
