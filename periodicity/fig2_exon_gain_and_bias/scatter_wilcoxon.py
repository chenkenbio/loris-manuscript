#!/usr/bin/env python3
"""COMPUTE: per-exon ρ of SpliceAI vs SpliceAI-LORIS, winner counts and paired Wilcoxon (Fig. 2e).

Compute-only extract of the manuscript's ``fig2_exon_gain_and_bias/panel_scatter.py`` (``load``
and the ``--wilcoxon`` test of ``draw``) with ``assign_group`` of the analysis repo's
``loris_plots/scripts/compare_scatter.py``, run as ``--family spliceai --epsilon 0
--subax-hist --v5 --exact --wilcoxon``; the plotting code is not copied.

Input: ``compute_per_exon.py --family <family>`` (``<family>.per_exon.tsv``), region
``all_variants`` (every SNV and deletion of the exon, exons with >= 5 variants): x = ρ_base,
y = ρ_LORIS (Spearman with measured ΔΨ). Group ``a`` = base higher by > ε, ``b`` = LORIS higher
by > ε, else ``tie``. Test: two-sided paired Wilcoxon signed-rank of y vs x over the exons.

Writes ``<outdir>/points.csv`` (family, epsilon, exon_key, n_var, x, y, delta, group; = the
panel's dump), ``<outdir>/wilcoxon.csv`` (family, epsilon, n_exons, n_a, n_b, n_tie, T, p) and
``scatter_wilcoxon.<ts>.log``.

Usage::

    python scatter_wilcoxon.py --family spliceai --epsilon 0 --outdir runs/periodicity/fig2_exon_gain_and_bias/scatter_spliceai_eps0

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
from scipy.stats import wilcoxon

LOGGER = logging.getLogger("scatter_wilcoxon")
HERE = Path(__file__).resolve().parent
COMPUTE_DIR = HERE.parents[1] / "runs" / "periodicity" / HERE.name / "compute.exact"
FAMILIES: tuple[str, ...] = ("spliceai", "pangolin")
EPSILON = 0.02  # fig2 style.EPSILON (the panel runs --epsilon 0)


def assign_group(
    x: np.ndarray, y: np.ndarray, epsilon: float
) -> np.ndarray:
    """Assign each (x, y) pair to the A-win / B-win / tie group.

    Parameters
    ----------
    x, y : np.ndarray
        Paired values of model A and model B (finite, same length).
    epsilon : float
        Tie half-width; ``|x - y| == epsilon`` counts as a tie.

    Returns
    -------
    np.ndarray
        String array with values ``"a"``, ``"b"`` or ``"tie"``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite; drop NaN/inf before grouping")
    return np.where(x > y + epsilon, "a", np.where(y > x + epsilon, "b", "tie"))


def load(family: str, compute_dir: str | Path = COMPUTE_DIR,
         epsilon: float = EPSILON) -> dict[str, pl.DataFrame]:
    """Per-exon ρ of both arms on all variants (SNVs + deletions), with the ε winner group.

    Parameters
    ----------
    family
        ``style.FAMILIES`` key.
    compute_dir
        Directory of ``<family>.per_exon.tsv``.
    epsilon
        Tie half-width of the winner groups (0 = no tie band).

    Returns
    -------
    dict
        ``points``: family, epsilon, exon_key, n_var, x (ρ_base), y (ρ_ft), delta (y − x),
        group (``a`` base wins / ``b`` lncRNA-FT wins / ``tie``); one row per exon.
    """

    path = Path(compute_dir) / f"{family}.per_exon.tsv"
    pts = (pl.read_csv(path, separator="\t").filter(pl.col("region") == "all_variants")
           .select(pl.lit(family).alias("family"), pl.lit(epsilon).alias("epsilon"),
                   "exon_key", "n_var", pl.col("rho_base").alias("x"),
                   pl.col("rho_ft").alias("y"), "delta")
           .sort("exon_key"))
    pts = pts.with_columns(pl.Series("group", assign_group(pts["x"].to_numpy(),
                                                           pts["y"].to_numpy(), epsilon)))
    LOGGER.info("read %s: %d exons; ε %g groups %s", path, pts.height, epsilon,
                dict(pts.group_by("group").len().sort("group").iter_rows()))
    return {"points": pts}


def test(pts: pl.DataFrame) -> pl.DataFrame:
    """Winner counts and the two-sided paired Wilcoxon of ρ_ft (y) vs ρ_base (x) (``draw``)."""

    res = wilcoxon(pts["y"].to_numpy(), pts["x"].to_numpy())
    LOGGER.info("paired Wilcoxon ρ_ft vs ρ_base: n %d, T %g, p %.3g", pts.height,
                res.statistic, res.pvalue)
    counts = dict(pts.group_by("group").len().iter_rows())
    return pl.DataFrame([{"family": pts["family"][0], "epsilon": pts["epsilon"][0],
                          "n_exons": pts.height, **{f"n_{g}": counts.get(g, 0)
                                                    for g in ("a", "b", "tie")},
                          "T": float(res.statistic), "p": float(res.pvalue)}])


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--compute-dir", default=str(COMPUTE_DIR),
                        help="dir of <family>.per_exon.tsv (compute_per_exon.py)")
    parser.add_argument("--epsilon", type=float, default=EPSILON,
                        help="tie half-width (the Fig. 2e panel: 0)")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir)))
    outdir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            outdir / f"scatter_wilcoxon.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    pts = load(args.family, Path(os.path.expandvars(os.path.expanduser(args.compute_dir))),
               args.epsilon)["points"]
    pts.write_csv(outdir / "points.csv")
    test(pts).write_csv(outdir / "wilcoxon.csv")
    LOGGER.info("wrote %s, %s", outdir / "points.csv", outdir / "wilcoxon.csv")
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
