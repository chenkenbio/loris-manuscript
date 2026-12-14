#!/usr/bin/env python3
"""COMPUTE (extract of ``supp_margin_sweep/panel_margin_sweep_k.py`` + ``panel_margin_sweep_k19.py``):
SpliceAI ΔP (or |ΔP|) at every block size k against the protected exon-end size.

Per exon of the common set (mRNA 578 | lncRNA 426 exons, the same at every margin), margin
(1, 3, 10, 20, 50 nt) and k: the donor and acceptor value of ``ladder.load`` (``--value raw``:
mean signed ΔP = P(shuffled) − P(reference) over the 10 shuffles of each site; ``abs``: mean |ΔP|,
R_PD/PP's m(k)) and their mean; ``points`` = mean over exons ± 95 % CI (1.96 × SEM) per cohort x
margin x k. SpliceAI base (``spliceai.base.m1``).

Inputs: the release score tables (``shuffle_data``, ``--data-dir``: margins 1 / 10 / 20 / 50 =
``scores.margin_sweep``, margin 3 = ``scores.mrna`` / ``scores.lncrna`` on the common set).
``load_cohort`` / ``load`` are the figure's; the drawing code is not copied. Writes
``<outdir>/{per_exon,points}.csv`` (the figure's ``data/margin_sweep_k1-9[.abs]/``; Supp. Fig. 3
a-d with the default k = 1-9).

Usage: ``python margin_sweep_k.py --value abs --outdir <dir>``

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
from typing import Sequence

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
from shuffle_data import (MARGINS, add_data_arg, common_exons, dump_data, run_dir,  # noqa: E402
                          runs_for_margin, set_data_dir)  # (build_inputs / style names)
from compute_margin_sweep import ARM, N_REP  # noqa: E402
from ladder import load as load_ladder  # noqa: E402

LOGGER = logging.getLogger("panel_margin_sweep_k")

COHORTS: dict[str, str] = {"mrna": "mRNA", "lncrna": "lncRNA"}
# k -> (legend label, colour), Okabe-Ito; in-frame k = 3 in black
KS: dict[int, tuple[str, str]] = {2: ("k = 2", "#56B4E9"), 3: ("k = 3 (in frame)", "#000000"),
                                  4: ("k = 4", "#E69F00")}
# value kind -> per-exon column stem (panel_k_ladder.load(value=...))
VALUE_COLS: dict[str, str] = {"raw": "dP", "abs": "absdP"}


def load_cohort(cohort: str, ks: Sequence[int] = tuple(KS), value: str = "raw") -> pl.DataFrame:
    """Per exon x margin x k: donor / acceptor value and their mean.

    Parameters
    ----------
    cohort
        ``"mrna"`` or ``"lncrna"``.
    ks
        Block sizes to keep (default ``KS``: 2, 3, 4).
    value
        ``"raw"``: per site the mean signed ΔP over the 10 shuffles (columns ``dP_*``);
        ``"abs"``: the mean |ΔP| (columns ``absdP_*``; R_PD/PP's m(k)).

    Returns
    -------
    pl.DataFrame
        ``cohort, margin, k, exon_id, <c>_donor, <c>_acceptor, <c>`` on the common exon set,
        ``<c>`` = ``VALUE_COLS[value]``.
    """

    col = VALUE_COLS[value]
    exons = common_exons(cohort)["exon_id"].to_list()
    out = []
    for m in MARGINS:
        root = runs_for_margin(3, cohort) if m == 3 else run_dir(cohort, m)
        pe = (load_ladder([ARM], margin=m, src=root, exons=exons, value=value)["per_exon"]
              .filter(pl.col("block_size").is_in(list(ks))))
        assert (pe["n_rep"] == N_REP).all(), f"{cohort} {m} nt: not {N_REP} reps per site"
        wide = (pe.pivot(on="site", index=["block_size", "exon_id"], values="value")
                .rename({"block_size": "k", "donor": f"{col}_donor",
                         "acceptor": f"{col}_acceptor"}))
        assert wide.height == len(exons) * len(ks), f"{cohort} {m} nt: exons missing"
        assert wide.null_count().sum_horizontal().item() == 0, f"{cohort} {m} nt: a site missing"
        out.append(wide.select(
            pl.lit(cohort).alias("cohort"), pl.lit(m).alias("margin"), "k", "exon_id",
            f"{col}_donor", f"{col}_acceptor",
            ((pl.col(f"{col}_donor") + pl.col(f"{col}_acceptor")) / 2).alias(col)))
    return pl.concat(out).sort("margin", "k", "exon_id")


def load(ks: Sequence[int] = tuple(KS), value: str = "raw") -> dict[str, pl.DataFrame]:
    """``per_exon`` (both cohorts) and ``points`` (mean ± 1.96 SEM per cohort x margin x k),
    block sizes ``ks``, ``value`` as :func:`load_cohort`."""

    col = VALUE_COLS[value]
    per_exon = pl.concat([load_cohort(c, ks, value) for c in COHORTS])  # cohort order
    sem = pl.col(col).std() / pl.len().sqrt()
    points = (per_exon.group_by("cohort", "margin", "k", maintain_order=True)
              .agg(pl.col(col).mean().alias("mean"),
                   (pl.col(col).mean() - 1.96 * sem).alias("ci_lo"),
                   (pl.col(col).mean() + 1.96 * sem).alias("ci_hi"),
                   pl.len().alias("n_exon")))
    return {"per_exon": per_exon, "points": points}


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--value", choices=tuple(VALUE_COLS), default="raw",
                        help="raw = signed ΔP (default), abs = |ΔP|")
    parser.add_argument("--ks", default="1,2,3,4,5,6,7,8,9",
                        help="block sizes (default 1-9 = panel_margin_sweep_k19.KS19)")
    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
    add_data_arg(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    set_data_dir(args.data_dir)
    data = load(ks=tuple(int(k) for k in args.ks.split(",")), value=args.value)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4):
        LOGGER.info("points (%d rows):\n%s", data["points"].height, data["points"])
    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
