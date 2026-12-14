#!/usr/bin/env python3
"""COMPUTE: reading frame bias d_z and R_OF/IF (off-frame vs in-frame shuffles), one arm.

From the saved shuffle scores (no rescoring), per exon x site the magnitude ``m(k)`` = mean
over the 10 replicates of ``|ΔP|`` (``../fig1_shuffling_test/panel_k_ladder.load``,
imported read-only, as for R₄/₃). For each version of ``VERSIONS`` (OF = off-frame block
sizes k ∉ 3ℤ, IF = in-frame k ∈ 3ℤ):

* ``d = mean_{k∈OF} m(k) − mean_{k∈IF} m(k)`` per exon x site observation;
* ``d_z = mean(d) / SD(d)`` (paired Cohen's d_z, ddof 1), donor and acceptor pooled
  (n_obs = 2 x exons);
* ``R = R_OF/IF = mean_obs(mean_OF m) / mean_obs(mean_IF m)``, the pooled-mean ratio of
  R₄/₃ generalised to the k sets: OF / IF pooled as observations, as
  ``compute_shuffle_bias.SCORES`` R453 does (``ratios`` / ``boot_ratios`` on the per-obs
  OF and IF means, ``(n_exon, 2)`` each).

The 95 % CI is an exon-cluster bootstrap (``N_BOOT`` = 2,000 draws, seed 0; both sites of
an exon move together), the R₄/₃ design of ``../fig2_shuffle_bias/compute_shuffle_bias``
(``N_BOOT``, ``SEED``, ``ratios``, ``boot_ratios`` imported read-only), so every arm of one
cohort shares the same draws and base vs LORIS differences are paired.

Sets (``--set``), both read at the exact site (3-nt protected junction margin, the (span mod
k) leftover held in place; ``style.runs_for_margin(margin, set)``, ``--margin`` default 3, the
only scored margin):

* ``mrna``: csh019 (591 canonical coding exons, stop-free orders; its
  ``manifest.margin3.plain``);
* ``lncrna``: csh020 (571 lncRNA exons, unconstrained orders,
  ``../supp_lncRNA-shuffle-control/data/cohort/manifest.tsv``; the 6 base arms only).

Gate: R₄/₃ (mean ratio) and its CI recomputed from the same magnitudes equal the stored
values (``STORED``: ``../fig2_shuffle_bias/data/compute_shuffle_bias.p3nt.exact/<arm>.tsv`` for
mrna, ``../supp_lncRNA-shuffle-control/data/compute_rshuffle.p3nt.exact/<arm>.tsv`` for
lncrna) to 1e-9, so the data and the draws are identical. ±3 readout retired 2026-11-19
(backup 884351a).

Writes ``<outdir>/<arm>.<set>.tsv`` (one row per version: arm, label, set, version, k_fs,
k_if, dz, dz_lo, dz_hi, R, R_lo, R_hi, m_fs, m_if, mean_d, sd_d, n_exon, n_obs, n_boot),
``<arm>.<set>.boot.tsv`` (draw, ``dz_<version>``, ``R_<version>``) and
``<arm>.<set>.<ts>.log``; default outdir ``data/compute.p3nt.exact``.

Usage: ``compute_readingframe_bias.py --arm spliceai.base --set mrna [--margin 3]``

Release copy (loris-manuscript ``shuffle_test/metrics``): the magnitudes come from ``ladder.load`` on the release
score tables (``shuffle_data``, ``--data-dir``; manifests ``data/exons/shuffle_{mrna,lncrna}.manifest.tsv``);
the R₄/₃ gate reads ``--stored-dir`` (default: this folder's ``compute_shuffle_bias.py`` /
``compute_rshuffle_models.py`` outputs); SpliceAI2 is not released; default outdir
``runs/shuffle_metrics/compute_readingframe_bias``.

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
sys.path.insert(0, str(HERE))  # release copy: the folder's scripts + shuffle_data.py
from compute_shuffle_bias import N_BOOT, SEED, boot_ratios, ratios  # noqa: E402
from ladder import load as load_ladder  # noqa: E402
from shuffle_data import (  # noqa: E402  (style.py names)
    ARM_LABELS, ARM_MEMBERS, DEFAULT_MARGIN, OUT, add_data_arg, add_margin_arg, manifest_path,
    runs_for_margin, set_data_dir,
)

LOGGER = logging.getLogger("compute_readingframe_bias")

# version -> (off-frame ks, in-frame ks)
VERSIONS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "fs_all": ((1, 2, 4, 5, 7, 8), (3, 6)),
    "fs_ge4": ((4, 5, 7, 8), (3, 6)),
    "pd45_pp3": ((4, 5), (3,)),  # = compute_shuffle_bias R453; replaced flank3 (2,4 / 3)
    "pd78_pp6": ((7, 8), (6,)),  # replaced flank6 (5,7 / 6); user, 2026-11-18
}
K_NUM, K_DEN = 4, 3  # the R₄/₃ gate
# set -> the stored R₄/₃ tables of the exact-site runs (the gate)
STORED: dict[str, Path] = {  # release copy: this folder's compute outputs
    "mrna": OUT / "compute_shuffle_bias",
    "lncrna": OUT / "compute_rshuffle",
}
LNC_ARMS = ("spliceai.base", "pangolin.base", "alphagenome.S16384",
            "splicebert.base", "sptransformer")  # the lncRNA runs scored the base models only
OUTDIR = OUT / "compute_readingframe_bias"


def run_set(set_name: str, margin: int = DEFAULT_MARGIN) -> tuple[Path, Path, Path]:
    """Exact-site run root, exon manifest and ``STORED`` gate dir of one ``--set``.

    Release copy: the cohort tables of ``shuffle_data`` and their ``data/exons/`` manifests.
    """

    root = runs_for_margin(margin, set_name)
    manifest = manifest_path(set_name, margin)
    return root, manifest, STORED[set_name]


def magnitudes(arm: str, src: Path, margin: int = DEFAULT_MARGIN
               ) -> tuple[list[str], dict[int, np.ndarray]]:
    """Per-exon, per-site ``m(k)`` of one arm, every k of ``VERSIONS`` and the gate.

    Parameters
    ----------
    arm
        Arm key of ``fig1_shuffling_test/style.ARM_MEMBERS``.
    src
        Root of the ``m<margin>.*`` run dirs.
    margin
        Protected junction margin (nt).

    Returns
    -------
    tuple
        ``(exon_ids, {k: m})``: sorted exon ids and one ``(n_exon, 2)`` array per k (columns
        donor, acceptor).
    """
    ks = sorted({k for fs, inf in VERSIONS.values() for k in fs + inf} | {K_NUM, K_DEN})
    per_exon = (load_ladder([arm], margin=margin, src=src)["per_exon"]
                .filter(pl.col("block_size").is_in(ks))
                .with_columns(pl.format("m{}_{}", "block_size", "site").alias("key")))
    wide = per_exon.pivot(on="key", index="exon_id", values="magnitude").sort("exon_id")
    cols = {k: [f"m{k}_{s}" for s in ("donor", "acceptor")] for k in ks}
    assert wide.select(sum(cols.values(), [])).null_count().sum_horizontal().item() == 0, \
        f"{arm}: exons without both sites at k = {ks}"
    return wide["exon_id"].to_list(), {k: wide.select(c).to_numpy() for k, c in cols.items()}


def dz(d: np.ndarray) -> np.ndarray:
    """Paired Cohen's ``d_z = mean / SD`` (ddof 1) over the last axis."""

    return d.mean(axis=-1) / d.std(axis=-1, ddof=1)


def set_means(m: dict[int, np.ndarray], fs: tuple[int, ...], inf: tuple[int, ...]
              ) -> tuple[np.ndarray, np.ndarray]:
    """Per exon x site ``mean_OF m(k)`` and ``mean_IF m(k)``, shape ``(n_exon, 2)`` each."""

    return tuple(np.mean([m[k] for k in ks], axis=0) for ks in (fs, inf))


def diff(m: dict[int, np.ndarray], fs: tuple[int, ...], inf: tuple[int, ...]) -> np.ndarray:
    """Per exon x site ``d = mean_OF m(k) − mean_IF m(k)``, shape ``(n_exon, 2)``."""

    return np.mean([m[k] for k in fs], axis=0) - np.mean([m[k] for k in inf], axis=0)


def gate(arm: str, set_name: str, m: dict[int, np.ndarray], idx: np.ndarray,
         stored_dir: Path) -> None:
    """Assert R₄/₃ [CI] from ``m`` and ``idx`` equals the stored value to 1e-9.

    ``stored_dir`` holds the stored ``<arm>.tsv`` (``STORED``).
    """

    lo, hi = np.percentile(boot_ratios(m[K_NUM], m[K_DEN], idx)["R_mean"].to_numpy(),
                           [2.5, 97.5])
    got = {"R": ratios(m[K_NUM], m[K_DEN])["mean"], "R_lo": lo, "R_hi": hi}
    stored = pl.read_csv(stored_dir / f"{arm}.tsv", separator="\t")
    if set_name == "mrna":
        ref = stored.filter((pl.col("score") == f"R{K_NUM}{K_DEN}") & (pl.col("stat") == "mean"))
    else:
        ref = stored.filter(pl.col("set") == "lncrna")
    ref = ref.row(0, named=True)
    for c, v in got.items():
        assert abs(v - ref[c]) < 1e-9, (arm, set_name, c, v, ref[c])
    LOGGER.info("gate: R43 = %.6f [%.6f, %.6f] = stored %s/%s.tsv", got["R"], lo, hi,
                stored_dir, arm)


def main() -> None:
    """CLI entry point: one arm x set -> its d_z / R table (every version) and draws."""

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=sorted(ARM_MEMBERS),
                        help="model arm (fig1_shuffling_test/style.ARM_MEMBERS key)")
    parser.add_argument("--set", dest="set_name", required=True, choices=list(STORED),
                        help="mrna = csh019 coding cohort; lncrna = csh020 (base arms only)")
    add_margin_arg(parser)
    add_data_arg(parser)
    parser.add_argument("--outdir", default=None,
                        help="default runs/shuffle_metrics/compute_readingframe_bias")
    parser.add_argument("--stored-dir", default=None,
                        help="R43 gate tables <arm>.tsv (default: STORED[--set])")
    args = parser.parse_args()
    set_data_dir(args.data_dir)
    if args.set_name == "lncrna" and args.arm not in LNC_ARMS:
        parser.error(f"--set lncrna has the base arms only: {LNC_ARMS}")
    outdir = Path(os.path.expandvars(os.path.expanduser(args.outdir or OUTDIR)))
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.arm}.{args.set_name}"
    log = outdir / f"{stem}.{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    src, manifest, stored_dir = run_set(args.set_name, args.margin)
    stored_dir = Path(os.path.expanduser(args.stored_dir)) if args.stored_dir else stored_dir
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s; src: %s (margin %d); member: %s", os.getcwd(), src, args.margin,
                ARM_MEMBERS[args.arm])

    exons, m = magnitudes(args.arm, src, args.margin)
    cohort = pl.read_csv(manifest, separator="\t")
    if "status" in cohort.columns:  # the mRNA manifest lists dropped exons too
        cohort = cohort.filter(pl.col("status") == "kept")
    cohort = sorted(cohort["exon_id"].to_list())
    assert exons == cohort, f"{stem}: {len(exons)} exons != the {len(cohort)} of {manifest}"
    n = len(exons)
    idx = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    gate(args.arm, args.set_name, m, idx, stored_dir)

    rows, boot = [], {"draw": np.arange(N_BOOT)}
    for version, (fs, inf) in VERSIONS.items():
        d = diff(m, fs, inf)
        boot[f"dz_{version}"] = dz(d[idx].reshape(N_BOOT, -1))  # both sites of an exon
        lo, hi = np.percentile(boot[f"dz_{version}"], [2.5, 97.5])
        m_fs, m_if = set_means(m, fs, inf)
        boot[f"R_{version}"] = boot_ratios(m_fs, m_if, idx)["R_mean"].to_numpy()
        r_lo, r_hi = np.percentile(boot[f"R_{version}"], [2.5, 97.5])
        flat = d.ravel()
        rows.append({
            "arm": args.arm, "label": ARM_LABELS[args.arm], "set": args.set_name,
            "version": version, "k_fs": ",".join(map(str, fs)),
            "k_if": ",".join(map(str, inf)), "dz": float(dz(flat)), "dz_lo": float(lo),
            "dz_hi": float(hi), "R": ratios(m_fs, m_if)["mean"], "R_lo": float(r_lo),
            "R_hi": float(r_hi),
            "m_fs": float(np.mean([m[k] for k in fs])),
            "m_if": float(np.mean([m[k] for k in inf])),
            "mean_d": float(flat.mean()), "sd_d": float(flat.std(ddof=1)),
            "n_exon": n, "n_obs": flat.size, "n_boot": N_BOOT,
        })
    table = pl.DataFrame(rows)
    table.write_csv(outdir / f"{stem}.tsv", separator="\t")
    pl.DataFrame(boot).write_csv(outdir / f"{stem}.boot.tsv", separator="\t")
    for r in rows:
        LOGGER.info("%s %s: d_z = %.3f [%.3f, %.3f], R = %.3f [%.3f, %.3f] "
                    "(m_fs %.4f / m_if %.4f; %d exons)", stem, r["version"], r["dz"],
                    r["dz_lo"], r["dz_hi"], r["R"], r["R_lo"], r["R_hi"], r["m_fs"],
                    r["m_if"], n)
    LOGGER.info("wrote %s/%s.{tsv,boot.tsv} in %.1fs", outdir, stem, time.time() - t0)


if __name__ == "__main__":
    main()
