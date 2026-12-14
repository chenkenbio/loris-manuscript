#!/usr/bin/env python3
"""COMPUTE (extract of ``fig1_shuffling_test/panel_k_ladder.py``): block-size ladder tables.

Per exon of the cohort, per site and block size k = 1-9, the mean over the 10 replicates of
``ΔP = P' - P`` (``value``, ``--value raw``) or ``|ΔP|`` (``abs``) and ``magnitude`` = mean
``|ΔP|``; per (arm, site, k) the mean / SD / median over exons (``summary``). Reading frame bias
per arm x site: ``m_e(OF)`` / ``m_e(IF)`` = the exon's magnitude averaged over the off-frame ks
``RF_OF`` = 4, 5, 7, 8 / in-frame ks ``RF_IF`` = 3, 6; ``R_OF/IF = mean_e m_e(OF) / mean_e
m_e(IF)`` with an exon-bootstrap 95 % CI (2,000 draws, seed 0); ``d_z`` = mean / SD of the paired
``d_e = m_e(OF) - m_e(IF)`` (paired Wilcoxon p, % of exons with ``d_e > 0``). For two arms (base,
LORIS) ``bias_pairs`` compares them on their common exons: ``ΔR = R_FT - R_base`` with a paired
exon-bootstrap CI and two-sided bootstrap p, ``Δd_z`` and a Wilcoxon test of ``d_e``.

Inputs: the release score tables (``shuffle_data.read_arms``, ``--data-dir``); arms are the
figure keys (``shuffle_data.ARM_MODELS``). The drawing code (violin / line views) is not copied;
``load``, ``bias_table`` and ``bias_pairs`` are the figure's functions (``load`` reads the release
tables: δ = 0 rows only, no log2FC). Writes ``<outdir>/{per_exon,summary,bias[,bias_pairs]}.csv``
(the figure's ``data/ladder_violin_raw_<tag>.p3nt.exact/``; ED Fig. 2b-g with ``--arms <base model>``).

Usage: ``python ladder.py --arms spliceai.base --outdir <dir>``

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from collections.abc import Collection
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))  # release copy: shuffle_data.py
from shuffle_data import (  # noqa: E402  (the release-table loader; style.py names)
    DEFAULT_MARGIN, SITES, add_data_arg, add_margin_arg, dump_data, read_arms, runs_for_margin,
    set_data_dir,
)

LOGGER = logging.getLogger("panel_k_ladder")

# R_OF/IF (fs_ge4) = mean m(OF) / mean m(IF), off-frame over in-frame block sizes, k >= 3
# (the shuffle skill's rf_ratio); compute_shuffle_bias imports them
RF_OF, RF_IF = (4, 5, 7, 8), (3, 6)
N_BOOT = 2000



def _magnitudes(per_exon: pl.DataFrame, arm: str, site: str) -> pl.DataFrame:
    """Per-exon ``m_num`` = mean m(``RF_OF``), ``m_den`` = mean m(``RF_IF``) of one arm x site.

    Exons missing any of these ks are dropped.
    """

    sub = per_exon.filter((pl.col("arm") == arm) & (pl.col("site") == site)
                          & pl.col("block_size").is_in([*RF_OF, *RF_IF]))
    wide = sub.pivot(on="block_size", index="exon_id", values="magnitude").drop_nulls()
    return wide.select("exon_id",
                       pl.mean_horizontal([str(k) for k in RF_OF]).alias("m_num"),
                       pl.mean_horizontal([str(k) for k in RF_IF]).alias("m_den"))


def _ratio(m_num: np.ndarray, m_den: np.ndarray) -> float:
    """``mean(m_num) / mean(m_den)``."""

    return float(m_num.mean() / m_den.mean())


def _boot_ratio(m_num: np.ndarray, m_den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Bootstrap ``R`` over exon resamples ``idx`` (``N_BOOT x n``)."""

    return m_num[idx].mean(axis=1) / m_den[idx].mean(axis=1)


def _dz(d: np.ndarray) -> float:
    """Paired Cohen's ``d_z = mean / SD`` (``nan`` without spread)."""

    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def bias_table(per_exon: pl.DataFrame, arms: list[str]) -> pl.DataFrame:
    """Reading frame bias per arm x site: ``R`` [bootstrap CI], ``d_z``, Wilcoxon p, % > 0."""

    rows = []
    for arm in arms:
        for site in SITES:
            m = _magnitudes(per_exon, arm, site)
            m_num, m_den = m["m_num"].to_numpy(), m["m_den"].to_numpy()
            n = m_num.shape[0]
            idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
            lo, hi = np.percentile(_boot_ratio(m_num, m_den, idx), [2.5, 97.5])
            d = m_num - m_den
            rows.append({
                "arm": arm, "site": site, "k_num": ",".join(map(str, RF_OF)),
                "k_den": ",".join(map(str, RF_IF)),
                "mean_m_num": float(m_num.mean()), "mean_m_den": float(m_den.mean()),
                "R": _ratio(m_num, m_den), "R_lo": float(lo), "R_hi": float(hi),
                "mean_d": float(d.mean()), "d_z": _dz(d),
                "wilcoxon_p": float(wilcoxon(d).pvalue), "pct_d_pos": float(100 * (d > 0).mean()),
                "n": n, "n_boot": N_BOOT,
            })
    return pl.DataFrame(rows)


def bias_pairs(per_exon: pl.DataFrame, base: str, ft: str) -> pl.DataFrame:
    """Base vs FT on their common exons: ``ΔR`` [paired bootstrap CI, p], ``Δd_z``, Wilcoxon."""

    rows = []
    for site in SITES:
        m = _magnitudes(per_exon, base, site).join(
            _magnitudes(per_exon, ft, site), on="exon_id", suffix="_ft")
        b_num, b_den = m["m_num"].to_numpy(), m["m_den"].to_numpy()
        f_num, f_den = m["m_num_ft"].to_numpy(), m["m_den_ft"].to_numpy()
        n = b_num.shape[0]
        idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))  # same exons, both arms
        boot = _boot_ratio(f_num, f_den, idx) - _boot_ratio(b_num, b_den, idx)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / N_BOOT)
        d_b, d_f = b_num - b_den, f_num - f_den
        rows.append({
            "site": site, "base": base, "ft": ft, "n_common": n,
            "R_base": _ratio(b_num, b_den), "R_ft": _ratio(f_num, f_den),
            "dR": _ratio(f_num, f_den) - _ratio(b_num, b_den), "dR_lo": float(lo),
            "dR_hi": float(hi), "p_boot": float(p),
            "d_z_base": _dz(d_b), "d_z_ft": _dz(d_f), "d_d_z": _dz(d_f) - _dz(d_b),
            "wilcoxon_p_d": float(wilcoxon(d_b - d_f).pvalue), "n_boot": N_BOOT,
        })
    return pl.DataFrame(rows)


def load(arms: list[str], margin: int = DEFAULT_MARGIN, value: str = "raw",
         src: str | Path | None = None,
         exons: Collection[str] | None = None) -> dict[str, pl.DataFrame]:
    """Per-exon, per-k summary and reading frame bias tables of the block-size ladder.

    Parameters
    ----------
    arms
        Arm keys (``style.ARM_MEMBERS``), in plotting order; with two arms the first is
        the base and the second the fine-tune (``bias_pairs``).
    margin
        Protected junction margin (selects the ``m<margin>.*`` runs).
    value
        ``"raw"`` = mean ``ΔP`` per exon; ``"abs"`` = mean ``|ΔP|``; ``"log2fc"`` = mean
        ``log2FC`` (reference ``P >= 0.5`` exons only).
    src
        Release tables of the cohort x margin (``shuffle_data.Source``); ``None`` = the mRNA
        cohort at ``margin`` (``shuffle_data.runs_for_margin``).
    exons
        Keep only these exon ids (e.g. a cohort subset); ``None`` = every scored exon.

    Returns
    -------
    dict
        ``per_exon`` (arm, site, block_size, exon_id, exon_len, value, magnitude, n_rep),
        ``summary`` (arm, site, block_size, mean, sd, median, n), ``bias`` (one row per
        arm x site) and, for two arms, ``bias_pairs`` (one row per site).
    """

    if value == "log2fc":  # release copy: the tables hold P, not the log2FC subset
        raise SystemExit("--value log2fc is not available from the release tables (raw / abs)")
    if src is None:
        src = runs_for_margin(margin)
    long = read_arms(src, arms, margin)  # release tables: codon-aligned (δ = 0) rows only
    if exons is not None:
        long = long.filter(pl.col("exon_id").is_in(list(exons)))
    col = "log2fc" if value == "log2fc" else "delta"
    v = pl.col(col).abs() if value == "abs" else pl.col(col)
    rank = {a: i for i, a in enumerate(arms)}
    per_exon = (
        long.drop_nulls(col)  # log2fc is null off the reference P >= 0.5 subset
        .group_by(["arm", "site", "block_size", "exon_id", "exon_len"])
        .agg(v.mean().alias("value"), pl.col(col).abs().mean().alias("magnitude"),
             pl.len().alias("n_rep"))
        .with_columns(pl.col("arm").replace_strict(rank).alias("_r"),
                      pl.lit(value).alias("value_kind"), pl.lit(margin).alias("margin"))
        .sort(["_r", "site", "block_size", "exon_id"]).drop("_r")
    )
    summary = (
        per_exon.group_by(["arm", "site", "block_size"], maintain_order=True)
        .agg(pl.col("value").mean().alias("mean"), pl.col("value").std().alias("sd"),
             pl.col("value").median().alias("median"), pl.len().alias("n"),
             pl.col("value_kind").first(), pl.col("margin").first())
    )
    data = {"per_exon": per_exon, "summary": summary, "bias": bias_table(per_exon, arms)}
    if len(arms) == 2:
        data["bias_pairs"] = bias_pairs(per_exon, *arms)
    return data


def main() -> None:
    """CLI entry point: arms -> per_exon / summary / bias (/ bias_pairs) CSVs."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", default="spliceai.base",
                        help="comma-separated arm keys (shuffle_data.ARM_MODELS); two arms = "
                             "base, lncRNA-FT (adds bias_pairs)")
    parser.add_argument("--value", choices=["raw", "abs"], default="raw",
                        help="per-exon mean of ΔP (raw) or |ΔP| (abs)")
    parser.add_argument("--outdir", required=True, help="output folder of the CSVs")
    add_margin_arg(parser)
    add_data_arg(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())

    set_data_dir(args.data_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    src = runs_for_margin(args.margin)
    LOGGER.info("src: %s (margin %d)", src, args.margin)
    data = load(arms, args.margin, args.value, src)
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        LOGGER.info("summary:\n%s", data["summary"])
        for key in ("bias", "bias_pairs"):
            if key in data:
                LOGGER.info("%s:\n%s", key, data[key])
    LOGGER.info("data dir: %s", dump_data(data, args.outdir))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
