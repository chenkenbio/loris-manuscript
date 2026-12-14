#!/usr/bin/env python3
"""COMPUTE: shuffle-based reading frame bias R_OF/IF of one model arm, donor + acceptor pooled.

The shuffle analogue of the deletion R₁/₃ (off-frame over in-frame). On the exact-site
shuffle runs (csh019: 591 canonical exons, stop-codon-free plain-span shuffles with a 3-nt
protected junction margin and the (span mod k) leftover held in place, 10 replicates, one
weight per model, P read at the annotated site base; ``style.runs_for_margin``) the per-exon
magnitude ``m(k)`` = mean over replicates of ``|ΔP|`` per site, read with
``fig1_shuffling_test/panel_k_ladder.load`` (imported read-only). Pooling the donor and
acceptor sites (exon x site observations), each score of ``SCORES`` (numerator ks over
denominator ks; several ks pool as observations):

* ``R_mean   = mean m(num) / mean m(den)``
* ``R_median = median m(num) / median m(den)``

R > 1: moving bases off their codon position (off-frame k) hurts more than keeping it
(in-frame k). The headline is ``RF_ge4`` = R_OF/IF (fs_ge4, since 2026-11-07): OF k = 4, 5,
7, 8 over IF k = 3, 6 (``RF_OF`` / ``RF_IF``, from ``panel_k_ladder``); each observation
has 4 OF and 2 IF values, so its mean ratio equals ``mean_e mean_OF m / mean_e mean_IF m``
(``fig2_readingframe_bias`` fs_ge4). ``R43`` (``K_NUM`` / ``K_DEN``, mean m(4) / mean m(3),
the headline until 2026-11-07; ``fig2_readingframe_bias``'s gate and version comparison read
it), ``R23``, ``R453`` and ``R76`` are kept for the tables.
The 95 % CI comes from an exon-cluster bootstrap (``N_BOOT`` draws, seed 0; both sites of an
exon move together). The resample index is built over the sorted exon ids, asserted equal to
the run manifest's kept exons, so every arm and score shares the same draws and
differences between arms are paired (``summarize_shuffle_bias.py``).

Writes ``<outdir>/<arm>.tsv`` (arm, label, score, k_num, k_den, stat ∈ {mean, median}, R,
R_lo, R_hi, m_num, m_den, n_exon, n_obs = exon x site observations, n_boot),
``<arm>.boot.tsv`` (draw, ``<score>_<stat>``) and a timestamped log; default outdir
``data/compute_shuffle_bias.p3nt.exact``. ``--margin`` (default 3, the only scored margin)
picks the run root. ±3 readout retired 2026-11-19 (backup 884351a).

Usage: ``compute_shuffle_bias.py --arm spliceai.base [--margin 3] [--outdir DIR]``

Release copy (loris-manuscript ``shuffle_test/metrics``): the magnitudes come from ``ladder.load`` on the release
score tables (``shuffle_data``, ``--data-dir``; arms = figure keys, ``shuffle_data.ARM_MODELS``,
incl. the Fig. 2c controls ``spliceai.novmrnaFT`` / ``spliceai.novlncFT`` / ``jointbase``), the
cohort from ``data/exons/shuffle_mrna.manifest.tsv``; default outdir
``runs/shuffle_metrics/compute_shuffle_bias``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # release copy: ladder.py + shuffle_data.py (release-table loader)
from ladder import RF_IF, RF_OF  # noqa: E402  (the headline R_OF/IF ks)
from ladder import load as load_ladder  # noqa: E402
from shuffle_data import (  # noqa: E402  (style.py names)
    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, OUT, add_data_arg, add_margin_arg, manifest_path,
    runs_for_margin, set_data_dir,
)

LOGGER = logging.getLogger("compute_shuffle_bias")
K_NUM, K_DEN = 4, 3  # the old headline R43 (compute_readingframe_bias's gate reads its rows)
# score -> (numerator ks, denominator ks); several ks pool as observations
SCORES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "R43": ((4,), (3,)), "R23": ((2,), (3,)), "R453": ((4, 5), (3,)), "R76": ((7,), (6,)),
    "RF_ge4": (RF_OF, RF_IF),
}
N_BOOT = 2000
SEED = 0


def magnitudes(arm: str, margin: int = DEFAULT_MARGIN
               ) -> tuple[list[str], dict[int, np.ndarray]]:
    """Per-exon, per-site ``m(k)`` of one arm, every k of ``SCORES``.

    Parameters
    ----------
    arm
        Arm key of ``fig1_shuffling_test/style.ARM_MEMBERS``.
    margin
        Protected junction margin (nt) of the exact-site runs (``style.runs_for_margin``).

    Returns
    -------
    tuple
        ``(exon_ids, {k: m})``: sorted exon ids and one ``(n_exon, 2)`` array per k (columns
        donor, acceptor).
    """
    ks = sorted({k for num, den in SCORES.values() for k in num + den})
    per_exon = (load_ladder([arm], margin=margin)["per_exon"]
                .filter(pl.col("block_size").is_in(ks))
                .with_columns(pl.format("m{}_{}", "block_size", "site").alias("key")))
    wide = per_exon.pivot(on="key", index="exon_id", values="magnitude").sort("exon_id")
    cols = {k: [f"m{k}_{s}" for s in ("donor", "acceptor")] for k in ks}
    assert wide.select(sum(cols.values(), [])).null_count().sum_horizontal().item() == 0, \
        f"{arm}: exons without both sites at k = {ks}"
    return wide["exon_id"].to_list(), {k: wide.select(c).to_numpy() for k, c in cols.items()}


def ratios(m2: np.ndarray, m3: np.ndarray) -> dict[str, float]:
    """Pooled ``R_mean`` / ``R_median`` over all exon x site observations."""

    return {"mean": float(m2.mean() / m3.mean()),
            "median": float(np.median(m2) / np.median(m3))}


def boot_ratios(m2: np.ndarray, m3: np.ndarray, idx: np.ndarray) -> pl.DataFrame:
    """Bootstrap ``R_mean`` / ``R_median`` over exon resamples ``idx`` (``N_BOOT x n``)."""

    b2 = m2[idx].reshape(idx.shape[0], -1)  # (draw, exon x site): both sites of an exon
    b3 = m3[idx].reshape(idx.shape[0], -1)
    return pl.DataFrame({"draw": np.arange(idx.shape[0]),
                         "R_mean": b2.mean(axis=1) / b3.mean(axis=1),
                         "R_median": np.median(b2, axis=1) / np.median(b3, axis=1)})


def main() -> None:
    """CLI entry point: one arm -> its pooled R table (every score) and bootstrap draws."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=sorted(ARM_MEMBERS),
                        help="model arm (shuffle_data.ARM_MODELS key)")
    add_margin_arg(parser)
    add_data_arg(parser)
    parser.add_argument("--outdir", default=None,
                        help="default runs/shuffle_metrics/compute_shuffle_bias")
    args = parser.parse_args()
    set_data_dir(args.data_dir)
    runs = runs_for_margin(args.margin)
    outdir = Path(os.path.expandvars(os.path.expanduser(
        args.outdir or OUT / "compute_shuffle_bias")))
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.arm}.{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s; loader: %s; member: %s", os.getcwd(), HERE, ARM_MEMBERS[args.arm])
    LOGGER.info("runs: %s (margin %d)", runs, args.margin)

    exons, m = magnitudes(args.arm, margin=args.margin)
    manifest = manifest_path("mrna", args.margin)
    cohort = sorted(pl.read_csv(manifest, separator="\t")
                    .filter(pl.col("status") == "kept")["exon_id"].to_list())
    assert exons == cohort, f"{args.arm}: {len(exons)} exons != the {len(cohort)} of {manifest}"
    n = len(exons)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    rows, boot = [], {"draw": np.arange(N_BOOT)}
    for score, (num, den) in SCORES.items():
        m_num = np.concatenate([m[k] for k in num], axis=1)  # (n_exon, 2 x len(num))
        m_den = np.concatenate([m[k] for k in den], axis=1)
        draws = boot_ratios(m_num, m_den, idx)
        point = ratios(m_num, m_den)
        pooled = {"mean": (m_num.mean(), m_den.mean()),
                  "median": (np.median(m_num), np.median(m_den))}
        for stat, r in point.items():
            boot[f"{score}_{stat}"] = draws[f"R_{stat}"].to_numpy()
            lo, hi = np.percentile(boot[f"{score}_{stat}"], [2.5, 97.5])
            rows.append({"arm": args.arm, "label": ARM_LABELS[args.arm], "score": score,
                         "k_num": ",".join(map(str, num)), "k_den": ",".join(map(str, den)),
                         "stat": stat, "R": r, "R_lo": float(lo), "R_hi": float(hi),
                         "m_num": float(pooled[stat][0]), "m_den": float(pooled[stat][1]),
                         "n_exon": n, "n_obs": 2 * n, "n_boot": N_BOOT})
    table = pl.DataFrame(rows)
    table.write_csv(outdir / f"{args.arm}.tsv", separator="\t")
    pl.DataFrame(boot).write_csv(outdir / f"{args.arm}.boot.tsv", separator="\t")
    for row in rows:
        LOGGER.info("%s %s %s: R = %.3f [%.3f, %.3f] (m_num %.4f / m_den %.4f; %d exons)",
                    args.arm, row["score"], row["stat"], row["R"], row["R_lo"], row["R_hi"],
                    row["m_num"], row["m_den"], n)
    LOGGER.info("wrote %s/%s.{tsv,boot.tsv} in %.1fs", outdir, args.arm, time.time() - t0)


if __name__ == "__main__":
    main()
