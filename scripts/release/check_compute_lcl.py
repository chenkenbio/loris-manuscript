#!/usr/bin/env python3
r"""Compute-code fidelity of ``lcl/`` (ED Fig. 9a-e): run the release scripts on ``data/`` and compare.

1. ``lcl/compute_pr.py`` (``--rows ascertainable``, 2,000 paired bootstrap resamples over the 396,627 variant
   records, seed 0) on ``data/lcl/lcl427_benchmark.tsv.gz``: APs, 95% CIs, LORIS - SpliceAI differences with
   their CIs and raw bootstrap p, site / record / variant counts and PR-curve points vs the analysis output
   ``fig2_lcl_variants/data/compute_ascertainable/{auprc,counts,pr_curves}.tsv`` (pooled + per site type) and the
   ED Fig. 9a plot data ``fig2_lcl_pr_loris_spliceai.v2/{auprc,counts,curves}.csv`` (pooled). The figure's Holm
   p (over LORIS vs SpliceAI and vs SpliceAI2; SpliceAI2 is not released) is compared with the raw p in rows that
   are logged, not gated.
2. ``lcl/null_ranks.py --eps 1e-3`` and ``--eps 1e-4`` (the four example cases): ΔP null ranks and null-set sizes
   vs the rank panels' ``ranks.csv``; REF / ALT, rank and bar length vs their ``bars.csv``; ΔP ranks, the
   logit-scale ranks and Δlogit at both eps vs the analysis rank table the panels read
   (``data/results/case_studies/robust/candidates.tsv``, ``*_e3`` / ``*_e4`` columns).

Tolerance 5e-7 for values the sources store at 6 decimals, 5e-6 for the 5-decimal REF / ALT of ``bars.csv``,
and for the bar length (computed there from the 6-decimal rank) the rounding error propagated through -log10:
5e-7 / (rank_pct ln 10). Fidelity rows: ``<fidelity-dir>/compute_lcl.tsv``
(gated: non-zero exit on any mismatch).

Usage (base env, ~2 min)::

    python check_compute_lcl.py --data-dir data --work-dir runs/check_compute_lcl --fidelity-dir <dir>

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import math
import subprocess
import sys
import time
from pathlib import Path

import polars as pl

from fidelity_rows import Fidelity
from release_io import MANUSCRIPT, expand, setup_logging

LOGGER = logging.getLogger("check_compute_lcl")
ROOT = Path(__file__).resolve().parents[2]
LCL = MANUSCRIPT / "figures/fig2_lcl_variants/data"
COMPUTE = LCL / "compute_ascertainable"
PR_PLOT = LCL / "fig2_lcl_pr_loris_spliceai.v2"
CASES = LCL / "fig2_lcl_cases_2x2"
RANK_TABLE = LCL / "results/case_studies/robust/candidates.tsv"
EPS = {"e3": "1e-3", "e4": "1e-4"}
KEY = ["layout", "direction", "site_type"]
AP_COLS = ["auprc", "ci_lo", "ci_hi", "fresp_minus", "diff_ci_lo", "diff_ci_hi", "p_boot"]
COUNT_COLS = ["n_pos_sites", "n_pos_variants", "n_pos_variant_ids", "n_neg_sites", "n_neg_variants",
              "n_neg_variant_ids"]
#: model key of the released compute_pr outputs -> score column prefix
PREFIX = {"loris": "loris", "base": "spliceai"}
#: model values in the figure repository's tables -> released model key
FIG_MODEL = {"cisplice": "loris", "base": "base"}
TOL6, TOL5 = 5e-7, 5e-6


def run(cmd: list[str]) -> None:
    """Run one release script (its own log goes beside its outputs); raise on failure."""
    LOGGER.info("run: %s", " ".join(cmd))
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=ROOT)
    LOGGER.info("done (%.1f s)", time.time() - t0)


def pooled(path: Path) -> pl.DataFrame:
    """A pooled-task plot table (no ``layout`` column) with ``layout = pooled``."""
    return pl.read_csv(path).with_columns(layout=pl.lit("pooled"))


def fig_model(df: pl.DataFrame) -> pl.DataFrame:
    """A figure-repository table with its ``model`` values renamed to the released keys."""
    return df.with_columns(pl.col("model").replace(FIG_MODEL))


def check_pr(out: Path, fid: Fidelity) -> None:
    """compute_pr outputs vs compute_ascertainable/ and the ED Fig. 9a plot data."""
    ours = pl.read_csv(out / "auprc.tsv", separator="\t")
    ref = fig_model(pl.read_csv(COMPUTE / "auprc.tsv", separator="\t")).filter(pl.col("model").is_in(list(PREFIX)))
    plot = fig_model(pooled(PR_PLOT / "auprc.csv"))
    assert ours.height == ref.height == 12, f"auprc rows {ours.height} / {ref.height}"
    for src, tab in ((COMPUTE / "auprc.tsv", ref), (PR_PLOT / "auprc.csv", plot)):
        j = ours.join(tab, on=[*KEY, "model"], how="inner", suffix="_ref")
        assert j.height == tab.height, f"{src.name}: {j.height} of {tab.height} rows matched"
        for r in j.iter_rows(named=True):
            task = ".".join(r[k] for k in KEY)
            for c in AP_COLS:
                if r[f"{c}_ref"] is None:  # LORIS rows: no difference columns
                    assert r[c] is None, (task, c)
                    continue
                fid.add(f"pr_{'plot' if src == PR_PLOT / 'auprc.csv' else 'compute'}", PREFIX[r["model"]], task, c,
                        1, r[c], r[f"{c}_ref"], TOL6, src, action="computed")
            if r["p_holm_ref"] is not None:  # figure Holm p (with SpliceAI2) vs our raw p: logged only
                fid.add("holm_vs_raw_p", PREFIX[r["model"]], task, "figure p_holm vs raw p_boot (not gated)", 1,
                        r["p_boot"], r["p_holm_ref"], TOL6, src, action="computed", gated=False)
    oc = pl.read_csv(out / "counts.tsv", separator="\t")
    for src, tab in ((COMPUTE / "counts.tsv", pl.read_csv(COMPUTE / "counts.tsv", separator="\t")),
                     (PR_PLOT / "counts.csv", pooled(PR_PLOT / "counts.csv"))):
        j = oc.join(tab, on=KEY, how="inner", suffix="_ref")
        assert j.height == tab.height, f"{src.name}: {j.height} of {tab.height} rows matched"
        for r in j.iter_rows(named=True):
            task = ".".join(r[k] for k in KEY)
            for c in COUNT_COLS:
                fid.add("counts", "-", task, c, 1, r[c], r[f"{c}_ref"], 0.0, src, action="computed")
            fid.add("counts", "-", task, "prevalence", 1, r["prevalence"], r["prevalence_ref"], TOL6, src,
                    action="computed")
    oq = pl.read_csv(out / "pr_curves.tsv", separator="\t")
    for src, tab in ((COMPUTE / "pr_curves.tsv", fig_model(pl.read_csv(COMPUTE / "pr_curves.tsv", separator="\t"))
                      .filter(pl.col("model").is_in(list(PREFIX)))),
                     (PR_PLOT / "curves.csv", fig_model(pooled(PR_PLOT / "curves.csv")))):
        for (layout, direction, site_type, model), t in tab.group_by([*KEY, "model"], maintain_order=True):
            o = oq.filter(pl.col("layout") == layout, pl.col("direction") == direction,
                          pl.col("site_type") == site_type, pl.col("model") == model)
            assert o.height == t.height, f"{src.name} {layout} {direction} {site_type} {model}: {o.height} points"
            for c in ("recall", "precision"):
                fid.add("pr_curve", PREFIX[model], f"{layout}.{direction}.{site_type}", f"max |{c} diff|", o.height,
                        float((o[c] - t[c]).abs().max()), 0.0, TOL6, src, action="computed")


def check_ranks(work: Path, fid: Fidelity) -> None:
    """null_ranks outputs vs the rank panels' ranks.csv / bars.csv and the analysis rank table (both eps)."""
    ours = pl.read_csv(work / "ranks.eps1e-4.tsv", separator="\t")
    by_eps = {e: pl.read_csv(work / f"ranks.eps{v}.tsv", separator="\t") for e, v in EPS.items()}
    cand = pl.read_csv(RANK_TABLE, separator="\t")
    folders = sorted(CASES.glob("*/ranks.csv"))
    assert len(folders) == ours.height == 4, f"{len(folders)} rank panels, {ours.height} cases"
    for f in folders:
        rk = pl.read_csv(f).row(0, named=True)
        o = ours.filter(pl.col("case_id") == rk["case_id"]).row(0, named=True)
        cid = rk["case_id"]
        fid.add("rank_panel", "-", cid, "n_null_ascu vs ranks.csv", 1, o["n_null_ascu"], rk["n_null_ascu"], 0.0, f,
                action="computed")
        bars = pl.read_csv(f.parent / "bars.csv")
        s = cand.filter(pl.col("case_id") == cid).row(0, named=True)
        fid.add("rank_table", "-", cid, "n_null_ascu vs candidates.tsv", 1, o["n_null_ascu"], s["n_null_ascu"], 0.0,
                RANK_TABLE, action="computed")
        for m, p in PREFIX.items():
            col = f"{p}_rank_prob_ascu_pct"
            fid.add("rank_panel", p, cid, f"{col} vs ranks.csv", o["n_null_ascu"], o[col], rk[col], TOL6, f,
                    action="computed")
            b = fig_model(bars).filter(pl.col("model") == m).row(0, named=True)
            tol_bar = 1.01 * TOL6 / (b["rank_pct"] * math.log(10))  # 6-decimal rank -> bar
            for c, bc, tol in (("ref", "ref", TOL5), ("alt", "alt", TOL5), ("rank_prob_ascu_pct", "rank_pct", TOL6),
                               ("neglog10_rank", "bar", tol_bar)):
                fid.add("rank_bars", p, cid, f"{p}_{c} vs bars.csv {bc}", 1, o[f"{p}_{c}"], b[bc], tol,
                        f.parent / "bars.csv", action="computed")
            fid.add("rank_table", p, cid, f"{col} vs candidates.tsv", 1, o[col], s[col], TOL6, RANK_TABLE,
                    action="computed")
            for e, t in by_eps.items():
                oe = t.filter(pl.col("case_id") == cid).row(0, named=True)
                for c in ("rank_logit_ascu_pct", "dlogit"):
                    fid.add("rank_table", p, cid, f"{p}_{c} (eps {EPS[e]}) vs candidates.tsv {p}_{c}_{e}", 1,
                            oe[f"{p}_{c}"], s[f"{p}_{c}_{e}"], TOL6, RANK_TABLE, action="computed")


def main() -> None:
    """CLI entry point: run both scripts, compare, write the fidelity rows."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="data/ folder (reads lcl/lcl427_benchmark.tsv.gz)")
    p.add_argument("--work-dir", required=True, help="output folder of the two compute runs")
    p.add_argument("--fidelity-dir", required=True, help="folder of the fidelity tables (writes compute_lcl.tsv)")
    args = p.parse_args()
    setup_logging()
    t0 = time.time()
    data, work = expand(args.data_dir).resolve(), expand(args.work_dir).resolve()
    table = data / "lcl/lcl427_benchmark.tsv.gz"
    run([sys.executable, str(ROOT / "lcl/compute_pr.py"), "--dataset", str(table), "--rows", "ascertainable",
         "--out-dir", str(work / "compute_pr")])
    for eps in EPS.values():
        run([sys.executable, str(ROOT / "lcl/null_ranks.py"), "--dataset", str(table), "--eps", eps,
             "--out", str(work / f"null_ranks/ranks.eps{eps}.tsv")])
    fid = Fidelity("compute_lcl")
    check_pr(work / "compute_pr", fid)
    check_ranks(work / "null_ranks", fid)
    fid.write(expand(args.fidelity_dir))
    LOGGER.info("check_compute_lcl DONE (%.1f s)", time.time() - t0)


if __name__ == "__main__":
    main()
