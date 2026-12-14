#!/usr/bin/env python3
r"""Reduce raw shuffle scores to per-(handle x mode x site) Δ / retention metrics (base env).

Reads the tidy Parquet from ``run_shuffle_test.py`` and, for each shuffle replicate,
computes the two read-outs the probe cares about -- at the **donor** and **acceptor**
**separately**:

* ``delta      = shuffled_score - original_score``   (how far the site confidence moved)
* ``retention  = shuffled_score / original_score``   (fraction of confidence retained)

Outputs (pure compute; plotting is a separate script):

* ``shuffle_deltas.tsv`` -- long, one row per (exon x handle x mode x replicate x site):
  the per-observation deltas, the raw material for the violin figures.
* ``shuffle_metrics.tsv`` -- aggregated per (handle x mode x site): mean/median/sd of Δ
  and of retention, plus the count. The headline table + plot-data sidecar.
* ``rf_ratio.tsv`` -- the reading-frame bias ratio R_OF/IF (fs_ge4: off-frame k = 4, 5, 7, 8
  over in-frame k = 3, 6, mean |Δ| on the codon-aligned rows) with a 95 % exon-bootstrap CI,
  per handle x site (``both`` = donor and acceptor pooled, the headline row).

By default metrics are computed on the **ensemble-mean** rows (``member ==
"ensemble_mean"`` when ``run_shuffle_test.py`` was run ``--per-member``; otherwise every
row, since a plain run already writes one ensemble row per variant). ``--level member``
instead reports each member as its own ``handle`` (``<handle>::<member>``).

Env: base ``$HOME/opt/miniforge3/bin/python`` (numpy + polars).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

_MEAN_LABEL = "ensemble_mean"
#: original scores below this are treated as too small for a meaningful ratio.
_RETENTION_EPS = 1e-6
#: ε for the log2 fold-change (house KO convention log2((P+ε)/(P_ref+ε))).
_LOG2_EPS = 1e-6
#: WT (original) score floor for the "common-callable" subset the log2 FC is computed on.
_WT_CALLABLE = 0.5
#: largest register-preserving block size used for the codon-disrupting contrast. k >= 9 is
#: excluded: a >=9 nt block has a high chance of keeping an exonic splicing enhancer/silencer
#: (ESE/ESS, ~6-8 nt) intact regardless of the codon-grid offset, so its "disruption" would
#: confound codon-identity loss with motif preservation. (The aligned k-sweep / frame_contrast
#: still use all k; this cap applies only to the aligned-vs-disrupted comparison.)
CODON_DISRUPT_MAX_K = 6
#: reading-frame bias ratio R_OF/IF, version fs_ge4: off-frame (k not in 3Z) over in-frame
#: (k in 3Z) block sizes. k = 1, 2 are left out (they hurt for reasons unrelated to frame).
RF_OF_K = (4, 5, 7, 8)
RF_IF_K = (3, 6)
#: exon-cluster bootstrap draws and seed for the R_OF/IF 95 % CI.
RF_N_BOOT = 2000
RF_SEED = 0
_RF_COLS = {
    "handle": pl.Utf8, "site": pl.Utf8, "k_of": pl.Utf8, "k_if": pl.Utf8,
    "R": pl.Float64, "R_lo": pl.Float64, "R_hi": pl.Float64, "log2R": pl.Float64,
    "log2R_lo": pl.Float64, "log2R_hi": pl.Float64, "m_of": pl.Float64, "m_if": pl.Float64,
    "n_exon": pl.Int64, "n_obs": pl.Int64, "n_boot": pl.Int64,
}


def expand_path(path: str | os.PathLike[str]) -> str:
    """Expand ``~`` and environment variables in a filesystem path."""
    return os.path.expandvars(os.path.expanduser(str(path)))


def to_long_deltas(df: pl.DataFrame, level: str) -> pl.DataFrame:
    """Melt shuffle rows into a long per-observation Δ / retention table.

    Parameters
    ----------
    df : polars.DataFrame
        Raw scores from ``run_shuffle_test.py``.
    level : {"mean", "member"}
        ``"mean"`` keeps the ensemble-mean rows (or all rows if there is no ``member``
        column); ``"member"`` keeps individual members and folds the member id into the
        ``handle`` column as ``<handle>::<member>``.

    Returns
    -------
    polars.DataFrame
        Columns: ``exon_id, gene_name, gene_type, strand, exon_len, n_shuffle_codons,
        handle, mode, replicate, codon_offset, site, score, orig_score, delta, retention,
        impact_log2, block_size, frame_preserving, codon_aligned``. ``impact_log2 =
        log2((score + ε)/(orig_score + ε))`` is the house KO log2 fold-change alongside the
        raw ``delta``; it is **null** off the WT-callable subset (``orig_score < 0.5``).
    """
    # tolerate older parquet with no codon-disrupting rows: treat every row as aligned
    if "codon_offset" not in df.columns:
        df = df.with_columns(pl.lit(0).alias("codon_offset"))
    has_member = "member" in df.columns
    if has_member:
        if level == "mean":
            df = df.filter(pl.col("member") == _MEAN_LABEL)
        else:  # per-member: fold member into handle, drop the mean rows
            df = df.filter(pl.col("member") != _MEAN_LABEL).with_columns(
                (pl.col("handle") + "::" + pl.col("member")).alias("handle")
            )
    shuf = df.filter(pl.col("mode") != "original")

    id_cols = ["exon_id", "gene_name", "gene_type", "strand", "exon_len",
               "n_shuffle_codons", "handle", "mode", "replicate", "codon_offset"]
    parts = []
    for site, score_col, orig_col in (
        ("donor", "donor_score", "orig_donor_score"),
        ("acceptor", "acceptor_score", "orig_acceptor_score"),
    ):
        parts.append(shuf.select([
            *id_cols,
            pl.lit(site).alias("site"),
            pl.col(score_col).alias("score"),
            pl.col(orig_col).alias("orig_score"),
        ]))
    long = pl.concat(parts)
    return long.with_columns([
        (pl.col("score") - pl.col("orig_score")).alias("delta"),
        pl.when(pl.col("orig_score").abs() > _RETENTION_EPS)
          .then(pl.col("score") / pl.col("orig_score"))
          .otherwise(None)
          .alias("retention"),
        # log2 fold-change alongside raw Δ (house KO convention), WT>=0.5 subset only
        pl.when(pl.col("orig_score") >= _WT_CALLABLE)
          .then(((pl.col("score") + _LOG2_EPS) / (pl.col("orig_score") + _LOG2_EPS)).log(2))
          .otherwise(None)
          .alias("impact_log2"),
        # block size k from the "kN" mode label, and whether it preserves reading frame
        pl.col("mode").str.strip_prefix("k").cast(pl.Int64).alias("block_size"),
    ]).with_columns([
        # k % 3 == 0 preserves the register even for the off-frame (disrupted) rows
        (pl.col("block_size") % 3 == 0).alias("frame_preserving"),
        # codon_offset == 0 => codon-aligned shuffle; != 0 (±1) => codon-disrupting off-frame
        (pl.col("codon_offset") == 0).alias("codon_aligned"),
    ])


def aggregate(long: pl.DataFrame) -> pl.DataFrame:
    """Aggregate the long Δ table to per-(handle x mode x site) summary stats.

    Aggregates twice: over all observations for the spread stats, and per-exon-mean
    first for the across-exon SEM (``sem_exon_delta``) -- the honest error bar for the
    ``k``-sweep plot, since the 5 replicates of one exon are not independent.
    ``codon_offset`` is a group key so aligned (``δ = 0``) and codon-disrupted (``δ > 0``)
    rows at the same ``k`` (e.g. k=3) never merge.
    """
    per_obs = long.group_by(
        ["handle", "mode", "site", "block_size", "frame_preserving", "codon_offset"]
    ).agg([
        pl.len().alias("n"),
        pl.col("delta").mean().alias("mean_delta"),
        pl.col("delta").median().alias("median_delta"),
        pl.col("delta").std().alias("sd_delta"),
        pl.col("retention").mean().alias("mean_retention"),
        pl.col("retention").median().alias("median_retention"),
        pl.col("retention").std().alias("sd_retention"),
    ])
    # per-exon mean first, then across-exon SEM (the exon is the unit of replication).
    # mean_impact_log2 (the log2-FC alongside) is likewise a mean over per-exon means,
    # on the WT>=0.5 subset (nulls off it are skipped by mean/count).
    per_exon = long.group_by(["handle", "mode", "site", "codon_offset", "exon_id"]).agg([
        pl.col("delta").mean().alias("exon_delta"),
        pl.col("impact_log2").mean().alias("exon_impact_log2"),
    ])
    sem = per_exon.group_by(["handle", "mode", "site", "codon_offset"]).agg([
        pl.col("exon_delta").mean().alias("mean_delta_exon"),
        (pl.col("exon_delta").std() / pl.col("exon_delta").count().sqrt()).alias("sem_exon_delta"),
        pl.col("exon_delta").count().alias("n_exon"),
        pl.col("exon_impact_log2").mean().alias("mean_impact_log2"),
    ])
    return (
        per_obs.join(sem, on=["handle", "mode", "site", "codon_offset"])
        .sort(["handle", "site", "block_size", "codon_offset"])
        .with_columns([pl.col(c).round(5) for c in
                       ["mean_delta", "median_delta", "sd_delta",
                        "mean_retention", "median_retention", "sd_retention",
                        "mean_delta_exon", "sem_exon_delta", "mean_impact_log2"]])
    )


def frame_contrast(long: pl.DataFrame) -> pl.DataFrame:
    """Per-(handle x site) mean Δ at frame-preserving vs frame-breaking block sizes.

    Directly answers "do multiples of 3 (3/6/9) have smaller impact?": compares the mean
    Δ of ``k in {3,6,9}`` against ``k in {1,2,4,5,7,8}`` (per-exon-mean aggregated first).
    Computed on the **codon-aligned** rows only (``codon_offset == 0``), so its meaning --
    register-preserving vs register-breaking on the aligned sweep -- is unchanged by the
    added off-frame rows.
    """
    long = long.filter(pl.col("codon_offset") == 0)
    per_exon = long.group_by(["handle", "site", "frame_preserving", "exon_id"]).agg(
        pl.col("delta").mean().alias("exon_delta")
    )
    return (
        per_exon.group_by(["handle", "site", "frame_preserving"]).agg([
            pl.col("exon_delta").mean().round(5).alias("mean_delta"),
            pl.col("exon_delta").median().round(5).alias("median_delta"),
            pl.len().alias("n_exon"),
        ]).sort(["handle", "site", "frame_preserving"])
    )


def codon_contrast(long: pl.DataFrame) -> pl.DataFrame:
    """Per-(handle x site x block_size) codon-aligned vs codon-disrupted Δ, **split per k**.

    The **single-value codon-identity metric** of the two-axis reporting contract (the other
    axis, register-periodicity, is the qualitative ``k``-sweep ladder). Restricts to
    register-preserving block sizes (``k % 3 == 0``, i.e. ``frame_preserving``) up to
    :data:`CODON_DISRUPT_MAX_K` (``k = 3, 6``; ``k >= 9`` dropped -- a big block likely keeps
    an exonic splicing enhancer/silencer intact regardless of the grid offset) -- where the
    aligned and off-frame shuffles both keep every base's ``pos % 3`` -- and, **per k**, per
    exon, contrasts the mean Δ of the **codon-aligned** shuffle (``δ = 0``) against the
    **codon-disrupted** off-frame shuffle (``δ = ±1``, both straddle phases pooled). Pairing on
    the exon, the across-exon means and the paired difference
    ``mean_delta_disrupted − mean_delta_aligned`` isolate the codon-*usage* contribution with
    periodic register held constant: a non-zero difference means the model reads codon
    *identity*, not just periodic register.

    Emitting **one row per (handle, site, block_size)** (instead of pooling ``k∈{3,6}``) makes
    the ``block_size == 3`` row the **headline "3nt" single value** — register fixed, codon
    identity destroyed with the minimal off-frame shift — while ``block_size == 6`` is kept as
    an **appendix** row.

    Effect size is the **paired Cohen's dz** ``cohen_d = mean(diff) / sd(diff)`` over the
    exon-paired differences ``diff = delta_disrupted − delta_aligned`` (exon = unit of
    replication, ``sd`` with ``ddof = 1``): a signed, unitless magnitude of the
    codon-usage effect (negative ⇒ disruption lowers the score more).

    **Raw ΔP is PRIMARY; the log2 fold-change is reported ALONGSIDE.** The house KO
    convention ``log2fc = log2((P_disrupted + ε)/(P_aligned + ε))`` (``ε = 1e-6``, computed
    on the **WT >= 0.5** common-callable subset) is added as ``mean_log2fc`` with its own
    paired dz ``cohen_d_log2``; ``P_ref`` for the codon value is the aligned shuffle (the
    original cancels). The raw-ΔP ``mean_paired_diff`` / ``cohen_d`` stay the headline columns.

    Parameters
    ----------
    long : polars.DataFrame
        The long Δ table from :func:`to_long_deltas` (needs ``frame_preserving``,
        ``codon_aligned``, ``score``, ``orig_score``).

    Returns
    -------
    polars.DataFrame
        One row per ``(handle, site, block_size)``. PRIMARY (raw ΔP, all paired exons):
        ``mean_delta_aligned``, ``mean_delta_disrupted``, ``mean_paired_diff``
        (disrupted − aligned), ``cohen_d`` (paired dz), ``n_exon``. ALONGSIDE (log2 FC,
        WT >= 0.5 subset): ``mean_log2fc``, ``cohen_d_log2`` (paired dz of log2fc),
        ``n_exon_log2``. Empty when the run carried no codon-disrupting rows.
    """
    rp = long.filter(pl.col("frame_preserving") & (pl.col("block_size") <= CODON_DISRUPT_MAX_K))
    per_exon = rp.group_by(["handle", "site", "block_size", "codon_aligned", "exon_id"]).agg([
        pl.col("delta").mean().alias("exon_delta"),
        pl.col("score").mean().alias("exon_score"),
        pl.col("orig_score").first().alias("orig_score"),   # same per exon x site x handle
    ])
    aligned = per_exon.filter(pl.col("codon_aligned")).select(
        ["handle", "site", "block_size", "exon_id",
         pl.col("exon_delta").alias("delta_aligned"),
         pl.col("exon_score").alias("score_aligned"), "orig_score"]
    )
    disrupted = per_exon.filter(~pl.col("codon_aligned")).select(
        ["handle", "site", "block_size", "exon_id",
         pl.col("exon_delta").alias("delta_disrupted"),
         pl.col("exon_score").alias("score_disrupted")]
    )
    paired = aligned.join(
        disrupted, on=["handle", "site", "block_size", "exon_id"], how="inner"
    ).with_columns(
        (pl.col("delta_disrupted") - pl.col("delta_aligned")).alias("paired_diff")
    ).with_columns(
        # log2 FC of disrupted vs aligned on the WT-callable subset only (else null -> skipped)
        pl.when(pl.col("orig_score") >= _WT_CALLABLE)
          .then(((pl.col("score_disrupted") + _LOG2_EPS) / (pl.col("score_aligned") + _LOG2_EPS)).log(2))
          .otherwise(None).alias("log2fc")
    )
    return (
        paired.group_by(["handle", "site", "block_size"]).agg([
            pl.col("delta_aligned").mean().round(5).alias("mean_delta_aligned"),
            pl.col("delta_disrupted").mean().round(5).alias("mean_delta_disrupted"),
            pl.col("paired_diff").mean().round(5).alias("mean_paired_diff"),
            # paired Cohen's dz = mean(diff) / sd(diff); null when <2 exons or zero spread
            (pl.col("paired_diff").mean() / pl.col("paired_diff").std()).round(4).alias("cohen_d"),
            pl.len().alias("n_exon"),
            # log2 FC alongside (WT>=0.5 subset; nulls skipped by mean/std/count)
            pl.col("log2fc").mean().round(5).alias("mean_log2fc"),
            (pl.col("log2fc").mean() / pl.col("log2fc").std()).round(4).alias("cohen_d_log2"),
            pl.col("log2fc").is_not_null().sum().alias("n_exon_log2"),
        ]).sort(["handle", "site", "block_size"])
    )


def rf_ratio(long: pl.DataFrame) -> pl.DataFrame:
    """Per-handle reading-frame bias ratio R_OF/IF (fs_ge4) with a 95 % exon-bootstrap CI.

    On the codon-aligned rows (``codon_offset == 0``), the magnitude ``m(k)`` is the mean
    ``|Δ|`` over the replicates per (site, k, exon). With OF = :data:`RF_OF_K` and IF =
    :data:`RF_IF_K`::

        R = mean_obs(mean_{k in OF} m(k)) / mean_obs(mean_{k in IF} m(k))

    where an observation is one exon x site. Only exons that have every k at both sites are
    kept. The CI is an exon-cluster bootstrap: ``default_rng(RF_SEED).integers(0, n,
    (RF_N_BOOT, n))`` over the sorted exon ids, both sites of an exon resampled together,
    ``np.percentile`` 2.5 / 97.5. The draws depend only on ``n``, so handles scored on the
    same exons share them (paired base vs fine-tune differences). ``log2R*`` are the log2 of
    ``R*`` (monotone, so the CI maps exactly).

    Parameters
    ----------
    long : polars.DataFrame
        The long Δ table from :func:`to_long_deltas`.

    Returns
    -------
    polars.DataFrame
        Three rows per handle, ``site`` = ``both`` (donor and acceptor pooled, the headline
        value), ``donor``, ``acceptor``. Columns: ``handle, site, k_of, k_if, R, R_lo, R_hi,
        log2R, log2R_lo, log2R_hi, m_of, m_if, n_exon, n_obs, n_boot``. A handle without
        every k (see ``--block-sizes``) is skipped with a warning; the table can be empty.
    """
    ks = RF_OF_K + RF_IF_K
    sites = ("donor", "acceptor")
    aligned = long.filter((pl.col("codon_offset") == 0) & pl.col("block_size").is_in(ks))
    rows = []
    for handle in sorted(long["handle"].unique().to_list()):
        sub = aligned.filter(pl.col("handle") == handle)
        missing = sorted(set(ks) - set(sub["block_size"].unique().to_list()))
        if missing:
            logger.warning("rf_ratio: %s has no aligned rows at k = %s -- skipped",
                           handle, missing)
            continue
        wide = (
            sub.group_by(["site", "block_size", "exon_id"])
            .agg(pl.col("delta").abs().mean().alias("m"))
            .with_columns(pl.format("{}_{}", "block_size", "site").alias("key"))
            .pivot(on="key", index="exon_id", values="m")
        )
        cols = {k: [f"{k}_{s}" for s in sites] for k in ks}
        n_all = wide.height
        wide = wide.drop_nulls(sum(cols.values(), [])).sort("exon_id")
        n = wide.height
        if n < n_all:
            logger.warning("rf_ratio: %s drops %d of %d exons without every k at both sites",
                           handle, n_all - n, n_all)
        # per exon x site mean over the OF / IF block sizes, shape (n, 2) each
        m_of = np.mean([wide.select(cols[k]).to_numpy() for k in RF_OF_K], axis=0)
        m_if = np.mean([wide.select(cols[k]).to_numpy() for k in RF_IF_K], axis=0)
        idx = np.random.default_rng(RF_SEED).integers(0, n, size=(RF_N_BOOT, n))
        for site, sl in (("both", slice(None)), ("donor", slice(0, 1)),
                         ("acceptor", slice(1, 2))):
            a, b = m_of[:, sl], m_if[:, sl]
            boot = (a[idx].reshape(RF_N_BOOT, -1).mean(axis=1)
                    / b[idx].reshape(RF_N_BOOT, -1).mean(axis=1))
            r = float(a.mean() / b.mean())
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
            rows.append({
                "handle": handle, "site": site, "k_of": ",".join(map(str, RF_OF_K)),
                "k_if": ",".join(map(str, RF_IF_K)), "R": r, "R_lo": lo, "R_hi": hi,
                "log2R": float(np.log2(r)), "log2R_lo": float(np.log2(lo)),
                "log2R_hi": float(np.log2(hi)), "m_of": float(a.mean()),
                "m_if": float(b.mean()), "n_exon": n, "n_obs": a.size, "n_boot": RF_N_BOOT,
            })
    return pl.DataFrame(rows, schema=_RF_COLS)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", type=expand_path, default="results/tracks/shuffle_scores.parquet",
                   help="raw scores parquet from run_shuffle_test.py.")
    p.add_argument("--out-dir", type=expand_path, default="results/metrics",
                   help="output directory for the deltas + metrics TSVs.")
    p.add_argument("--level", choices=["mean", "member"], default="mean",
                   help="'mean' = ensemble-mean rows (default); 'member' = per member.")
    return p.parse_args()


def main() -> None:
    """CLI entry point: raw scores parquet -> deltas + metrics TSVs."""
    args = parse_args()
    logger.info("cmd: %s", " ".join(sys.argv))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_parquet(args.scores)
    logger.info("read %s (%d rows)", args.scores, df.height)

    long = to_long_deltas(df, args.level)
    metrics = aggregate(long)
    contrast = frame_contrast(long)
    codon = codon_contrast(long)
    rf = rf_ratio(long)

    deltas_path = out_dir / "shuffle_deltas.tsv"
    metrics_path = out_dir / "shuffle_metrics.tsv"
    contrast_path = out_dir / "frame_contrast.tsv"
    codon_path = out_dir / "codon_contrast.tsv"
    rf_path = out_dir / "rf_ratio.tsv"
    long.write_csv(deltas_path, separator="\t")
    metrics.write_csv(metrics_path, separator="\t")
    contrast.write_csv(contrast_path, separator="\t")
    codon.write_csv(codon_path, separator="\t")
    rf.write_csv(rf_path, separator="\t")
    logger.info("wrote %s (%d rows), %s (%d rows), %s (%d rows), %s (%d rows) and %s (%d rows)",
                deltas_path, long.height, metrics_path, metrics.height,
                contrast_path, contrast.height, codon_path, codon.height, rf_path, rf.height)

    # echo the headline tables to the log for a quick read
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        logger.info("per (handle x block_size x site x codon_offset) metrics:\n%s",
                    metrics.select(["handle", "site", "block_size", "frame_preserving",
                                    "codon_offset", "mean_delta", "mean_delta_exon",
                                    "sem_exon_delta", "mean_impact_log2", "mean_retention"]))
        logger.info("frame-preserving (k in 3,6,9) vs frame-breaking mean Δ (codon-aligned only):\n%s",
                    contrast)
        if codon.height:
            logger.info("codon-identity single value — HEADLINE k=3 (codon-aligned δ=0 vs "
                        "codon-disrupted δ=±1), raw-ΔP dz PRIMARY + log2-FC alongside, "
                        "per handle x site:\n%s",
                        codon.filter(pl.col("block_size") == 3))
            logger.info("appendix k=6 codon-identity contrast:\n%s",
                        codon.filter(pl.col("block_size") == 6))
        else:
            logger.info("no codon-disrupting rows present (aligned-only run) -- codon_contrast is empty")
        if rf.height:
            logger.info("reading-frame bias ratio R_OF/IF fs_ge4 (OF k = %s / IF k = %s, mean "
                        "|Δ|, codon-aligned; site 'both' = headline) [95%% exon-bootstrap CI]:\n%s",
                        rf["k_of"][0], rf["k_if"][0],
                        rf.select(["handle", "site", "R", "R_lo", "R_hi", "log2R", "m_of",
                                   "m_if", "n_exon"]))
        else:
            logger.warning("rf_ratio is empty: the run lacks a block size of k = %s",
                           RF_OF_K + RF_IF_K)


if __name__ == "__main__":
    main()
