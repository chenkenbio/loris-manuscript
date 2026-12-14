#!/usr/bin/env python3
"""COMPUTE (extract of ``fig2_shuffle_bias/panel_ft_ladder.py``): base vs LORIS ladder tables.

Per-exon ladder of a base / lncRNA-FT pair (``ladder.load``, ``--value raw``) plus the per-site
reading frame bias (the per-site version of the pooled R_OF/IF of ``compute_shuffle_bias``): per
exon ``m_e(k)`` = mean over replicates of ``|ΔP|``, averaged over the off-frame ks ``RF_OF`` = 4,
5, 7, 8 (``m_e(OF)``) and the in-frame ks ``RF_IF`` = 3, 6 (``m_e(IF)``); ``R = mean_e m_e(OF) /
mean_e m_e(IF)`` (``stat`` mean; median: medians of those per-exon means) with an exon-bootstrap
95 % CI (``N_BOOT`` draws, ``SEED``). One resample index over the sorted cohort exons (asserted =
the cohort manifest) is shared by both arms, so ``ΔR = R_FT - R_base`` gets a paired CI and a
two-sided bootstrap p (floor 1 / ``N_BOOT``).

Inputs: the release score tables (``shuffle_data``, ``--data-dir``). The drawing code is not
copied; ``load`` is the figure's (the manifest read from ``data/exons/``). Writes
``<outdir>/{per_exon,summary,bias,bias_pairs}.csv`` (the figure's
``data/ladder_violin_raw_<model>_ft.p3nt.exact/``; ED Fig. 5).

Usage: ``python ft_ladder.py --arms spliceai.base,spliceai.lncrna --outdir <dir>``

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
sys.path.insert(0, str(HERE))  # release copy: compute_shuffle_bias.py, ladder.py, shuffle_data.py
from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402
from ladder import RF_IF, RF_OF  # noqa: E402
from ladder import load as load_ladder  # noqa: E402
from shuffle_data import (  # noqa: E402  (the release-table loader; style.py names)
    DEFAULT_MARGIN, SITES, add_data_arg, add_margin_arg, dump_data, manifest_path, runs_for_margin,
    set_data_dir,
)

LOGGER = logging.getLogger("panel_ft_ladder")
STATS = ("mean", "median")


def _site_magnitudes(per_exon: pl.DataFrame, arm: str, site: str) -> pl.DataFrame:
    """Per-exon ``m_num`` = mean m(``RF_OF``), ``m_den`` = mean m(``RF_IF``) of one arm x site.

    Sorted by exon id; asserts every exon holds every k (``mean_horizontal`` skips nulls).
    """

    sub = per_exon.filter((pl.col("arm") == arm) & (pl.col("site") == site)
                          & pl.col("block_size").is_in([*RF_OF, *RF_IF]))
    wide = sub.pivot(on="block_size", index="exon_id", values="magnitude")
    assert wide.select(pl.exclude("exon_id")).null_count().sum_horizontal().item() == 0, \
        f"{arm} {site}: exons without every k of {RF_OF} / {RF_IF}"
    return wide.select("exon_id",
                       pl.mean_horizontal([str(k) for k in RF_OF]).alias("m_num"),
                       pl.mean_horizontal([str(k) for k in RF_IF]).alias("m_den")
                       ).sort("exon_id")


def load(arms: list[str], margin: int = DEFAULT_MARGIN) -> dict[str, pl.DataFrame]:
    """Per-exon ladder of a base / lncRNA-FT pair plus per-site R_OF/IF and paired ΔR.

    Parameters
    ----------
    arms
        ``[base, ft]`` arm keys (``fig1_shuffling_test/style.ARM_MEMBERS``).
    margin
        Protected junction margin (nt) of the exact-site runs (``style.runs_for_margin``) and
        their manifest.

    Returns
    -------
    dict
        ``per_exon`` and ``summary`` (``panel_k_ladder.load(arms, value="raw")``),
        ``bias`` (arm, site, stat, R, R_lo, R_hi, m_num, m_den, n) and ``bias_pairs`` (site,
        stat, R_base, R_ft, dR, dR_lo, dR_hi, p_boot, n, n_boot).
    """

    base, ft = arms
    ladder = load_ladder(arms, margin=margin, value="raw")
    per_exon = ladder["per_exon"]
    manifest = manifest_path("mrna", margin)  # release copy: data/exons/shuffle_mrna.manifest.tsv
    cohort = sorted(pl.read_csv(manifest, separator="\t")
                    .filter(pl.col("status") == "kept")["exon_id"].to_list())
    n = len(cohort)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))  # shared by both arms
    bias, pairs = [], []
    for site in SITES:
        boot = {}
        for arm in arms:
            m = _site_magnitudes(per_exon, arm, site)
            assert m["exon_id"].to_list() == cohort and m.null_count().sum_horizontal().item() == 0, \
                f"{arm} {site}: exons != the {n} of {manifest}"
            m_num, m_den = m.select("m_num").to_numpy(), m.select("m_den").to_numpy()  # (n, 1)
            point, boot[arm] = ratios(m_num, m_den), boot_ratios(m_num, m_den, idx)
            pooled = {"mean": (m_num.mean(), m_den.mean()),
                      "median": (np.median(m_num), np.median(m_den))}
            for stat in STATS:
                lo, hi = np.percentile(boot[arm][f"R_{stat}"].to_numpy(), [2.5, 97.5])
                bias.append({"arm": arm, "site": site, "stat": stat, "R": point[stat],
                             "R_lo": float(lo), "R_hi": float(hi),
                             "m_num": float(pooled[stat][0]), "m_den": float(pooled[stat][1]),
                             "n": n, "n_boot": N_BOOT})
        for stat in STATS:
            r = {b["arm"]: b["R"] for b in bias if b["site"] == site and b["stat"] == stat}
            d = (boot[ft][f"R_{stat}"] - boot[base][f"R_{stat}"]).to_numpy()
            lo, hi = np.percentile(d, [2.5, 97.5])
            p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / N_BOOT)
            pairs.append({"site": site, "stat": stat, "base": base, "ft": ft,
                          "R_base": r[base], "R_ft": r[ft], "dR": r[ft] - r[base],
                          "dR_lo": float(lo), "dR_hi": float(hi), "p_boot": float(p),
                          "n": n, "n_boot": N_BOOT})
    return {"per_exon": per_exon, "summary": ladder["summary"], "bias": pl.DataFrame(bias),
            "bias_pairs": pl.DataFrame(pairs)}


def main() -> None:
    """CLI entry point: a base / LORIS pair -> per_exon / summary / bias / bias_pairs CSVs."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default="spliceai.base,spliceai.lncrna",
                        help="base,lncRNA-FT arm keys (shuffle_data.ARM_MODELS)")
    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
    add_margin_arg(parser)
    add_data_arg(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    set_data_dir(args.data_dir)
    LOGGER.info("runs: %s (margin %d)", runs_for_margin(args.margin), args.margin)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if len(arms) != 2:
        raise SystemExit(f"--arms needs base,lncRNA-FT, got {arms}")
    data = load(arms, margin=args.margin)
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        for key in ("summary", "bias", "bias_pairs"):
            LOGGER.info("%s:\n%s", key, data[key])
    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
