#!/usr/bin/env python3
r"""Compute-code fidelity of ``variant_effect/controls/matched_ft/`` (Supplementary Table 1, Fig. 2c perf).

Reads a finished run (``--compute-dir``) of::

    python variant_effect/controls/matched_ft/compute_controls.py --data-dir data --out-dir <dir>
    python variant_effect/controls/matched_ft/table_five_datasets_tex.py --set v6_controls \
        --tables-dir <dir> --out-dir <dir>

and compares it with the csp060 / manuscript files it must reproduce:

* ``five_datasets.tsv`` vs csp060 ``tables/five_datasets.tsv`` (5 benchmarks x 5 ensembles; n equal);
* ``members.tsv`` vs csp060 ``tables/members.tsv`` (every value of the 5 benchmark rows);
* ``data/five_datasets.v6_controls/table.csv`` vs the Supplementary Table 1 plot data
  (``extended_fig_training_arms/data/five_datasets.v6_controls/table.csv``) and the ``.tex`` lines;
* the ``perf`` bars of Fig. 2c (``bias_perf_bars.v8_hbar/bars.csv``) vs the OpenSplice ρ_all.

Tolerance 1e-12 (same values, same metric code). SpliceAI and SpliceAI-LORIS on MFASS are logged, not
gated: the release MFASS table re-scored those cells on GRCh37 for every row (``fidelity.tsv``
action ``replaced``); the manuscript values used GRCh38 scores for 27,642 rows. Fidelity rows:
``<fidelity-dir>/compute_controls.tsv``.

Usage (base env)::

    python check_compute_controls.py --compute-dir runs/matched_ft --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import polars as pl

from collect_controls import CSP060, write_fidelity
from collect_predictions import Fidelity
from release_io import MANUSCRIPT, expand, rel_source, setup_logging

LOGGER = logging.getLogger("check_compute_controls")
TA = MANUSCRIPT / "figures/extended_fig_training_arms"
FIVE = CSP060 / "tables/five_datasets.tsv"
MEMBERS = CSP060 / "tables/members.tsv"
TABLE = TA / "data/five_datasets.v6_controls/table.csv"
TEX = TA / "five_datasets.v6_controls.tex"
BARS = TA / "data/bias_perf_bars.v8_hbar/bars.csv"
REPLACED = {("MFASS", "spliceai.base.ens"), ("MFASS", "spliceai.lncrna.ens")}  # release cells re-scored
TOL = 1e-12


class Rows(Fidelity):
    """``Fidelity`` rows with an explicit action (``computed`` / ``replaced``; replaced = logged only) and
    check ids prefixed by ``prefix`` (distinct from the collect checks in the merged ``fidelity.tsv``)."""

    def __init__(self, benchmark: str, prefix: str) -> None:
        super().__init__(benchmark)
        self.prefix = prefix

    def put(self, check: str, arm: str, metric: str, n: int, ours: float, figure: float, source: Path,
            replaced: bool = False) -> None:
        """One comparison row."""
        d = abs(ours - figure)
        self.rows.append({"benchmark": self.benchmark, "check": self.prefix + check, "arm": arm, "column": arm,
                          "action": "replaced" if replaced else "computed", "metric": metric, "n": str(n),
                          "ours": repr(float(ours)), "figure": repr(float(figure)), "abs_diff": repr(float(d)),
                          "tolerance": repr(TOL), "gated": str(not replaced).lower(), "metric_before": None,
                          "metric_after": None, "source_csv": rel_source(source)})
        LOGGER.info("fidelity %-13s %-24s %-24s ours %.16f figure %.16f |d| %.2e%s", check, arm, metric, ours,
                    figure, d, "" if d <= TOL else "  (replaced cell: logged)" if replaced else "  FAIL")


def main() -> None:
    """CLI entry point: compare, write the fidelity rows."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compute-dir", required=True, help="output folder of compute_controls.py + the tex step")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes compute_controls.tsv)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    comp = expand(args.compute_dir)
    fid = Rows("controls", "compute_controls_")

    ours = pl.read_csv(comp / "five_datasets.tsv", separator="\t")
    ref = pl.read_csv(FIVE, separator="\t")
    j = ours.join(ref, on=["dataset", "metric", "model"], how="left", suffix="_ref", maintain_order="left")
    assert j.height == 25 and j["value_ref"].null_count() == 0 and (j["n"] == j["n_ref"]).all(), j
    for r in j.iter_rows(named=True):
        fid.put("supp_table1", r["model"], f"{r['dataset']} {r['metric']}", r["n"], r["value"], r["value_ref"], FIVE,
                (r["dataset"], r["model"]) in REPLACED)

    ours = pl.read_csv(comp / "members.tsv", separator="\t")
    ref = pl.read_csv(MEMBERS, separator="\t").filter(pl.col("dataset") != "R_del")
    assert ours.columns == ref.columns and ours["dataset"].equals(ref["dataset"]), (ours.columns, ref.columns)
    for o, r in zip(ours.iter_rows(named=True), ref.iter_rows(named=True)):
        for c in ours.columns[2:]:
            fid.put("members", c, f"{o['dataset']} {o['metric']}", 5, float(o[c]), float(r[c]), MEMBERS)

    ours = pl.read_csv(comp / "data/five_datasets.v6_controls/table.csv")
    ref = pl.read_csv(TABLE)
    assert ours.select("model", "label").equals(ref.select("model", "label")), "table.csv rows"
    for o, r in zip(ours.iter_rows(named=True), ref.iter_rows(named=True)):
        for c in ours.columns[2:]:
            fid.put("table_csv", o["model"], c, 0, o[c], r[c], TABLE, (c, o["model"]) in REPLACED)
    ours_tex = (comp / "five_datasets.v6_controls.tex").read_text().splitlines()[1:]  # line 1: generator comment
    ref_tex = TEX.read_text().splitlines()[1:]
    assert len(ours_tex) == len(ref_tex), "tex line count"
    diff = [(a, b) for a, b in zip(ours_tex, ref_tex) if a != b]
    replaced_rows = ("SpliceAI &", "SpliceAI-LORIS &")  # rows holding a replaced MFASS cell
    other = [d for d in diff if not d[1].startswith(replaced_rows)]
    for a, b in diff:
        LOGGER.info("tex line differs:\n  ours   %s\n  stored %s", a, b)
    fid.put("tex", "-", "lines differing (rows without a replaced cell)", len(ref_tex), len(other), 0, TEX)
    fid.put("tex", "-", "lines differing (SpliceAI / LORIS rows)", len(ref_tex), len(diff) - len(other), 0, TEX,
            replaced=True)

    five = pl.read_csv(comp / "five_datasets.tsv", separator="\t").filter(pl.col("dataset") == "OpenSplice")
    bars = pl.read_csv(BARS).filter(pl.col("metric") == "perf").join(five, on="model", how="left", suffix="_ours")
    assert bars.height == 5 and bars["value_ours"].null_count() == 0, bars
    for r in bars.iter_rows(named=True):
        fid.put("perf_bars", r["model"], "OpenSplice rho_all (bars.csv perf)", r["n"], r["value_ours"], r["value"],
                BARS)
    write_fidelity(fid, expand(args.fidelity_dir) / "compute_controls.tsv")
    LOGGER.info("check_compute_controls DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
