#!/usr/bin/env python3
"""COMPUTE: per-exon ρ(Δ periodicity, splicing effect) of 1-nt deletions + paired tests (Fig. 2g).

Compute-only extract of the manuscript's ``fig2_exon_gain_and_bias/panel_periodicity_exon_rho.py``
(``tie_rank``, ``rho_x``, ``rank_biserial``, ``boot_ci``, ``exon_rho`` and the per-exon part of
``load`` -> :func:`summarize`), run as ``--kind rho --all-only --min-n 5 --x dexcess --exact
--whole``; the plotting code is not copied.

Input: the ``compute_periodicity_variant.py --group del1 --top-frac 1.0 --exact --whole`` table
(release deposit ``data/periodicity/opensplice_del1_s3nt.tsv.gz``): one row per exonic 1-nt
deletion with ``d_excess`` (change of the exon's normalized 3-nt periodicity score),
``delta_psi_pct`` (measured ΔΨ) and the inclusion-oriented SpliceAI / SpliceAI-LORIS ΔP.

Per exon with >= ``--min-n`` deletions: Spearman ρ(d_excess, y) for y = measured, SpliceAI and
SpliceAI-LORIS, d_excess ranked with exact float ties merged (``tie_rank``); only exons whose 3
ρ are finite. Summary: median ρ per source (and of ρ_SpliceAI − ρ_LORIS), 95 % percentile CI
over ``N_BOOT`` exon resamples (seed ``SEED``), two-sided Wilcoxon p vs 0. Pairs: each model vs
measured, median difference, two-sided paired Wilcoxon p, matched-pairs rank-biserial r.

Edit vs. the panel: y is the raw Δ (ΔΨ, ΔP) instead of log2((WT + Δ) / WT); WT is constant
within an exon, so the per-exon ranks, ρ and every summary are the same. The pooled
``stats.csv`` and the ``points.csv`` log2 columns need the per-exon WT PSI / WT P (not
released) and are not computed.

Writes ``<outdir>/{exon_rho,summary,pairs}.csv`` and ``exon_rho.<ts>.log``.

Usage::

    python exon_rho.py --outdir runs/periodicity/fig2_exon_gain_and_bias/exon_rho

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import ConstantInputWarning, rankdata, spearmanr, wilcoxon

LOGGER = logging.getLogger("exon_rho")
ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ROOT / "data" / "periodicity" / "opensplice_del1_s3nt.tsv.gz"
# source -> y column of the variants table (the panel's log2 columns, same per-exon ranks)
SOURCES: dict[str, str] = {"measured": "delta_psi_pct", "spliceai": "spliceai", "loris": "loris"}
PAIRS: tuple[tuple[str, str], ...] = (("spliceai", "measured"), ("loris", "measured"))
X_COL = "d_excess"  # --x dexcess
MIN_N = 5  # the panel's --min-n 5
N_BOOT, SEED = 10_000, 0
TIE_TOL = 1e-12
GAP_MIN = 1e-11


def tie_rank(x: np.ndarray, gap_min: float = GAP_MIN) -> np.ndarray:
    """Average ranks of ``x``, a value within ``TIE_TOL`` of its sorted predecessor tied to it.

    ``gap_min`` only sets the asserted-empty window ``[TIE_TOL, gap_min)``; the ranks do not
    depend on it.
    """

    o = np.argsort(x, kind="stable")
    d = np.diff(x[o])
    assert not ((d >= TIE_TOL) & (d < gap_min)).any(), "ambiguous tie in x"
    ranks = np.empty(len(x))
    ranks[o] = rankdata(np.concatenate([[0], np.cumsum(d >= TIE_TOL)]))
    return ranks


def rho_x(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman (ρ, two-sided p) of the tie-merged ranks of ``x`` (``X_COL``) vs ``y``."""

    res = spearmanr(tie_rank(x), y)
    return float(res.statistic), float(res.pvalue)


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial r of paired differences ``d``: (T+ − T−) / (T+ + T−).

    The effect size of the Wilcoxon signed-rank test (zeros dropped, as its default); −1..1,
    > 0 = a > b.
    """

    d = d[d != 0]
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot_ci(v: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    """95 % percentile CI of the median of ``v`` over the bootstrap resamples ``idx``."""

    lo, hi = np.percentile(np.median(v[idx], axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def exon_rho(pts: pl.DataFrame, min_n: int) -> pl.DataFrame:
    """Per group × exon with >= ``min_n`` variants: Spearman ρ(``X_COL``, y) per source.

    Returns
    -------
    pl.DataFrame
        group, exon_key, n, rho_measured, rho_spliceai, rho_loris, delta (= rho_spliceai −
        rho_loris); only exons whose 3 ρ are all finite.
    """

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)  # constant y -> nan, dropped
        for (g, e), sub in pts.group_by("group", "exon_key", maintain_order=True):
            if sub.height < min_n:
                continue
            x = sub[X_COL].to_numpy()
            rows.append({"group": g, "exon_key": e, "n": sub.height, **{
                f"rho_{s}": rho_x(x, sub[y].to_numpy())[0]
                for s, y in SOURCES.items()}})
    rho = pl.DataFrame(rows)
    cols = [f"rho_{s}" for s in SOURCES]
    ok = rho.filter(pl.all_horizontal(pl.col(c).is_not_nan() for c in cols))
    LOGGER.info("exons with >= %d variants / with a finite ρ for all 3 sources (kept):\n%s",
                min_n, rho.group_by("group", maintain_order=True).len("n_min").join(
                    ok.group_by("group").len("n_kept"), on="group"))
    return (ok.sort("group", "exon_key")
            .with_columns(delta=pl.col("rho_spliceai") - pl.col("rho_loris")))


def summarize(pts: pl.DataFrame, min_n: int = MIN_N) -> dict[str, pl.DataFrame]:
    """Per-exon ρ and their summary (median, bootstrap CI, Wilcoxon) and model-vs-measured pairs.

    Parameters
    ----------
    pts
        Variants table: group, exon_key, ``X_COL`` and the ``SOURCES`` y columns.
    min_n
        Minimum variants of an exon.

    Returns
    -------
    dict
        ``exon_rho``, ``summary`` and ``pairs`` (columns as the panel's dumps).
    """

    groups = pts["group"].unique(maintain_order=True).to_list()
    assert pts.select(X_COL, *SOURCES.values()).null_count().sum_horizontal().item() == 0
    rho = exon_rho(pts, min_n)
    rows = []
    for g in groups:
        sub = rho.filter(pl.col("group") == g)
        idx = np.random.default_rng(SEED).integers(0, sub.height, (N_BOOT, sub.height))
        for s in (*SOURCES, "delta"):
            v = sub["delta" if s == "delta" else f"rho_{s}"].to_numpy()
            lo, hi = boot_ci(v, idx)
            rows.append({"group": g, "source": s, "n_exons": len(v),
                         "median": float(np.median(v)), "ci_lo": lo, "ci_hi": hi,
                         "wilcoxon_p": float(wilcoxon(v).pvalue)})
    summary = pl.DataFrame(rows)
    LOGGER.info("per-exon ρ (median, %d-resample 95%% CI, Wilcoxon p vs 0; delta = SpliceAI "
                "− SpliceAI-LORIS, paired):\n%s", N_BOOT, summary)
    pairs = pl.DataFrame([
        {"group": g, "a": a, "b": b, "n_exons": sub.height, "median_diff": float(np.median(d)),
         "wilcoxon_p": float(wilcoxon(d).pvalue), "rank_biserial": rank_biserial(d)}
        for g in groups for sub in [rho.filter(pl.col("group") == g)]
        for a, b in PAIRS for d in [(sub[f"rho_{a}"] - sub[f"rho_{b}"]).to_numpy()]])
    LOGGER.info("paired Wilcoxon of per-exon ρ, a vs b (median_diff = median of a − b):\n%s",
                pairs)
    return {"exon_rho": rho, "summary": summary, "pairs": pairs}


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", default=str(VARIANTS),
                        help="compute_periodicity_variant.py del1 table (TSV, may be gzipped)")
    parser.add_argument("--min-n", type=int, default=MIN_N, help="min deletions per exon")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            outdir / f"exon_rho.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    src = Path(os.path.expandvars(os.path.expanduser(args.variants)))
    pts = pl.read_csv(src, separator="\t")
    LOGGER.info("read %s: %d variants, %d exons, groups %s", src, pts.height,
                pts["exon_key"].n_unique(), pts["group"].unique().to_list())
    for name, df in summarize(pts, args.min_n).items():
        df.write_csv(outdir / f"{name}.csv")
        LOGGER.info("wrote %s (%d rows)", outdir / f"{name}.csv", df.height)
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
