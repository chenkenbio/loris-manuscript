#!/usr/bin/env python3
"""csp055: FAS exon 6 ρ_all of the 4 SpliceAI training arms (the FT-pair heatmap's FAS cell).

ρ_all = Spearman ρ of the exact-site score vs measured PSI, every library variant counted by
name (protocol ``by_name``, class ``all``, n = 7,918). Score = Σ (ALT − REF) of the member-mean
probability at the annotated acceptor / donor, from the csp059 member files
(``exact_inputs.FAS_PREDS`` / ``FAS_MEMBERS``; mRNA-FT and joint-base = csp059 wave 2), through
``fig2_fas_sub-ins-del/compute_fas.py``'s loader (imported read-only); point estimates only
(the dot plot draws no CI). The ±50-nt max-Δ score of the npz tracks is retired
(``archived/pm50_readout/``, 2026-11-20).

Assert: the base / LORIS ρ equal ``fig2_fas_sub-ins-del/data/compute/rho_by_class.tsv``.

Writes ``data/compute/fas/rho_all.tsv`` (arm, n, rho, members) + a timestamped log there.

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

import polars as pl

HERE = Path(__file__).resolve().parent
FAS = HERE.parent / "fig2_fas_sub-ins-del"  # data (the manuscript's figure folder)
METRICS = Path(__file__).resolve().parents[2] / "metrics"  # release copy: code from variant_effect/metrics
sys.path.insert(0, str(METRICS / "fig2_fas_sub-ins-del"))
import compute_fas as cf  # noqa: E402  (read-only; puts FAS's style.py on the path)

LOGGER = logging.getLogger("compute_fas_arms")
ARMS = ["spliceai.base.ens", "spliceai.mrna.ens", "jointbase.ens", "spliceai.lncrna.ens"]  # plot order
REFERENCE = FAS / "data/compute/rho_by_class.tsv"
N_FAS = 7_918


def rho_all(table: pl.DataFrame) -> pl.DataFrame:
    """ρ_all per arm.

    Parameters
    ----------
    table
        The FAS library table (``variant_id``, ``psi``).

    Returns
    -------
    pl.DataFrame
        arm, n, rho, members (csp059 stems).
    """
    psi = table["psi"].to_numpy()
    cf.exact_inputs.check_fas(ARMS)
    rows = []
    for arm in ARMS:
        score, members = cf.load_arm(arm, table["variant_id"])
        rows.append({"arm": arm, "n": len(psi), "rho": cf.spearman(psi, score),
                     "members": ",".join(members)})
        LOGGER.info("%s: n=%d rho=%.6f (%s/{%s}.tsv)", arm, len(psi), rows[-1]["rho"],
                    cf.exact_inputs.FAS_PREDS, rows[-1]["members"])
    return pl.DataFrame(rows)


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", default=str(cf.TABLE), help="FAS library table")
    p.add_argument("--out-dir", default=str(HERE / "data/compute/fas"))
    args = p.parse_args()
    od = Path(os.path.expanduser(args.out_dir))
    od.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(od / f"compute_fas_arms.{time.strftime('%Y%m%d_%H%M%S')}.log")])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s  host: %s", os.getcwd(), socket.gethostname())

    table = pl.read_csv(cf.expand(args.table), separator="\t", columns=["variant_id", "psi"])
    assert table.height == N_FAS, table.height
    out = rho_all(table)
    ref = (pl.read_csv(REFERENCE, separator="\t")
           .filter((pl.col("protocol") == "by_name") & (pl.col("class") == "all"))
           .select(pl.col("predictor").alias("arm"), pl.col("rho").alias("ref"),
                   pl.col("n").alias("n_ref")))
    j = out.join(ref, on="arm", how="inner")
    assert j.height == 2 and (j["n"] == j["n_ref"]).all(), j
    d = float((j["rho"] - j["ref"]).abs().max())
    assert d < 1e-12, (d, j)
    LOGGER.info("base / LORIS == %s (max |d| %.1e)", REFERENCE, d)
    out.write_csv(od / "rho_all.tsv", separator="\t")
    LOGGER.info("wrote %s\n%s", od / "rho_all.tsv", out.select("arm", "n", "rho"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
