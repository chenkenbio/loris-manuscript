#!/usr/bin/env python3
"""COMPUTE: 1 nt / 3 nt deletion bias R₁/₃ and accuracy ρ of one model (or the assay).

One summary point per model for the R₁/₃ × ρ scatter (``panel_del1v3_scatter.py``), so the
1 nt / 3 nt ECDF pair of every model (Fig. 1's ``del_ecdf_<family>_*``,
``del1v3_ecdf/``) fits one panel.

* **R₁/₃** = mean |Δ| of the 1 nt deletions / mean |Δ| of the 3 nt deletions (= the ratio of
  the areas above the two |Δ| ECDFs; scale-free, so published half-sums and our site sums
  compare). The assay (``--model measured``, |ΔΨ|) gives the gold standard: < 1, as 3 nt
  deletions disrupt splicing more; a codon-biased model gives > 1.
* **ρ** = median per-exon Spearman between the inclusion-oriented score and the measured ΔΨ
  (the Fig. 2c metric: ``compute_group_metrics.calculate_metrics``, exons with >=
  ``--min-exon-variants`` deletions) on the **same deletions, 1 nt and 3 nt pooled**, so a
  length offset that mis-ranks deletions across lengths lowers ρ. The pooled (global)
  Spearman is saved as well (point value only), and the median per-exon ρ of each length
  alone (``rho_1nt`` / ``rho_3nt``, same exons and bootstrap weights; the heatmap panel).
* Deletions (``--region``): ``exonbody``, the 1 nt and 3 nt deletions inside the exon, 3–99 nt
  from the nearest site (:func:`deletion_set`, the rule of
  ``panel_del1v3_ecdf.exon_body_deletions``), ``--no-stop`` keeping the stop-gain-free ones;
  ``--keep-ties`` also keeps the exon-centre deletions (equal intact nt to both sites, side
  ``centre``), i.e. Fig. 1's ``panel_del_1v3_ybreak.gap_sets`` exonic set (default outdir
  ``data/compute_del1v3.ties``);
  ``intron``, those entirely in a flanking intron outside the motif's intronic bases (>= 20 nt
  from the acceptor, >= 6 nt from the donor) and < 70 nt from the exon (Fig. 1's
  ``panel_del_distance.intron_deletions``, copied).
* ``--exact`` (csp052): OpenSplice's exact-site readout, ``compute_performance``'s inputs
  swapped for ``../exact_inputs.py`` (GNAO1_e2 donor fixed); default outdir
  ``data/compute_del1v3[.ties].exact``. Release copy: always on, the inputs derived from the
  release tables (``exact_inputs.use_release_data(--data-dir)``); ``ARM_DEL`` = the Fig. 2c
  control arms of ``controls.opensplice.tsv.gz``; default outdir
  ``<repo>/runs/deletion_bias/compute_del1v3[.ties].exact``. The extra arms' exact deletions
  (``exact_inputs.ARM_DEL``, round 3: mRNA-FT / joint-base csp055, lncRNA-only, SpliceAI2
  m01 and SpliceBERT gtex.2020 csp056) are read like ``LAB_TSV`` models; any other model
  without an exact file fails (an ``ARM_DEL`` file not scored yet raises on read).
* CIs: exon-cluster bootstrap, ``--n-boot`` multinomial exon weight vectors from ``--seed``
  over the sorted exon ids, shared by both axes. The exon set does not depend on the model
  (full score coverage is asserted), so every model of a region draws the same weights:
  ``<model>.boot.tsv`` replicates of two models are paired (ΔR, ``panel_del1v3_scatter``).
* Cliff's δ (1 nt → 3 nt, > 0 = 3 nt larger |Δ|) and the two-sided Mann–Whitney U P of |Δ|,
  as in the ECDF panels.

Writes ``<outdir>/<region>[_nostop]/<model>.tsv`` (one row), ``<model>.boot.tsv`` (boot, R,
rho, rho_1nt, rho_3nt) and a timestamped log beside them. ``--model`` takes any ``compute_performance
.load_scores`` model id (ensembles, ``LAB_TSV``, ``PUBLISHED``, SpliceAI2) or ``measured``.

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
from types import ModuleType

import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu

METRICS = Path(__file__).resolve().parents[1] / "variant_effect" / "metrics"  # release copy
sys.path.insert(0, str(METRICS / "fig2_opensplice_performance"))
import compute_performance  # noqa: E402
from compute_performance import (  # noqa: E402
    METRICS_SCRIPT, MPRA, SDV_PP, import_script, load_scores, load_variants, stop_status,
)
BODY_MIN_NT = 3  # release copy: panel_del1v3_ecdf constants inlined (exon body: >= 3 nt from
GROUPS: tuple[str, ...] = ("1nt", "3nt")  # the nearest site, < X_MAX nt)
X_MAX = 100
HERE = Path(__file__).resolve().parent

LOGGER = logging.getLogger("compute_del1v3_bias")
REGIONS: tuple[str, ...] = ("exonbody", "intron")
MEASURED = "measured"  # --model: the assay's |ΔΨ| (no ρ)
# intronic deletions (fig1 panel_del_distance): outside the MaxEntScan motif's intronic
# bases, >= INTRON_MIN_NT[side] nt from the site, and < INTRON_X_MAX nt from the exon
INTRON_MIN_NT: dict[str, int] = {"acceptor": 20, "donor": 6}
INTRON_X_MAX = 70
N_BOOT = 2000
SEED = 0


def deletion_set(region: str, no_stop: bool = False, keep_ties: bool = False) -> pl.DataFrame:
    """The 1 nt and 3 nt deletions of ``region`` with their measured ΔΨ.

    Parameters
    ----------
    region
        ``"exonbody"`` (inside the exon, ``BODY_MIN_NT``–``X_MAX - 1`` nt from the nearest
        site; ties at the exon centre dropped unless ``keep_ties``) or ``"intron"``
        (entirely in a flanking intron, ``INTRON_MIN_NT[side]``–``INTRON_X_MAX - 1`` nt from
        the exon).
    no_stop
        Exon body only: keep the deletions without stop-codon gain (``stop_status``
        ``"kept"``).
    keep_ties
        Exon body only: keep the exon-centre deletions (equal intact nt to both sites) as
        side ``"centre"``, dist = that gap (Fig. 1's ``gap_sets`` exonic set).

    Returns
    -------
    pl.DataFrame
        variant_id, exon_id, group (``"1nt"`` / ``"3nt"``), side, dist, delta_psi_pct; one row
        per deletion.
    """

    assert region in REGIONS, region
    assert not (no_stop and region == "intron"), "no stop-codon status for intronic deletions"
    assert not (keep_ties and region == "intron"), "centre ties: exon body only"
    dels = load_variants("del").filter(pl.col("del_len").is_in([1, 3]))
    if region == "exonbody":  # module attributes read now (--exact swaps them)
        dels = stop_status(dels, compute_performance.FRAME, compute_performance.STOP_GAIN)
    coords = pl.read_parquet(MPRA, columns=["variant_id", "strand", "del_start", "exon_start",
                                            "exon_end"])
    n0 = dels.height
    pts = dels.join(coords, on="variant_id", how="inner", validate="1:1",
                    maintain_order="left").with_columns(
        (pl.col("del_len").cast(pl.String) + "nt").alias("group"))
    assert pts.height == n0, (pts.height, n0)
    plus = pl.col("strand") == "+"
    if region == "exonbody":  # panel_del1v3_ecdf.exon_body_deletions
        # intact exonic nt on each side; exon [exon_start, exon_end] closed
        left = pl.col("del_start") - pl.col("exon_start")
        right = pl.col("exon_end") - (pl.col("del_start") + pl.col("del_len") - 1)
        pts = pts.with_columns(pl.when(plus).then(left).otherwise(right).alias("gap_acc"),
                               pl.when(plus).then(right).otherwise(left).alias("gap_don"))
        tie = pl.col("gap_acc") == pl.col("gap_don")  # the exon centre
        pts = pts.filter((pl.col("gap_acc") >= 0) & (pl.col("gap_don") >= 0))
        if not keep_ties:
            pts = pts.filter(~tie)
        pts = pts.with_columns(
            pl.when(tie).then(pl.lit("centre"))
            .when(pl.col("gap_acc") < pl.col("gap_don")).then(pl.lit("acceptor"))
            .otherwise(pl.lit("donor")).alias("side"),
            pl.min_horizontal("gap_acc", "gap_don").alias("dist"))
        pts = pts.filter(pl.col("dist").is_between(BODY_MIN_NT, X_MAX - 1))
        if no_stop:
            pts = pts.filter(pl.col("reason") == "kept")
    else:  # fig1 panel_del_distance.intron_deletions
        # intact intronic nt between the deletion [del_start, del_start + del_len) and the
        # closed exon, genomic left / right of the exon; acceptor / donor by strand
        left = pl.col("exon_start") - (pl.col("del_start") + pl.col("del_len"))
        right = pl.col("del_start") - pl.col("exon_end") - 1
        pts = pts.with_columns(pl.when(plus).then(left).otherwise(right).alias("gap_acc"),
                               pl.when(plus).then(right).otherwise(left).alias("gap_don"))
        assert pts.filter((pl.col("gap_acc") >= 0) & (pl.col("gap_don") >= 0)).height == 0
        pts = pts.with_columns(
            pl.when(pl.col("gap_acc") >= 0).then(pl.lit("acceptor"))
            .when(pl.col("gap_don") >= 0).then(pl.lit("donor")).alias("side"),
            pl.when(pl.col("gap_acc") >= 0).then("gap_acc").otherwise("gap_don").alias("dist"))
        pts = pts.filter(pl.col("side").is_not_null()).filter(
            (pl.col("dist") >= pl.col("side").replace_strict(INTRON_MIN_NT))
            & (pl.col("dist") < INTRON_X_MAX))
    pts = pts.select("variant_id", "exon_id", "group", "side", "dist", "delta_psi_pct")
    LOGGER.info("%s%s%s: %s deletions, %d exons, per side and length:\n%s", region,
                " (stop-gain-free)" if no_stop else "",
                " (centre ties kept)" if keep_ties else "", f"{pts.height:,}",
                pts["exon_id"].n_unique(),
                pts.group_by("side", "group").len()
                .pivot(on="group", index="side", values="len").select("side", *GROUPS)
                .sort("side"))
    return pts


def score_points(dels: pl.DataFrame, model: str) -> tuple[pl.DataFrame, str]:
    """``dels`` plus the model's raw ``score`` (full coverage asserted) and its direction."""

    scores, direction = load_scores("del", model)
    assert scores["variant_key"].is_unique().all(), model
    pts = dels.join(scores, left_on="variant_id", right_on="variant_key", how="left",
                    validate="1:1", maintain_order="left")
    missing = pts["score"].null_count() + pts["score"].is_nan().sum()
    assert missing == 0, f"{model}: {missing} of {dels.height} deletions have no score"
    return pts, direction


def bias_stats(pts: pl.DataFrame, mod: ModuleType, direction: str | None,
               min_exon_variants: int = 5, n_boot: int = N_BOOT,
               seed: int = SEED) -> tuple[dict[str, object], pl.DataFrame]:
    """R₁/₃, ρ and the 1 nt vs 3 nt test of one model, with exon-bootstrap CIs.

    Parameters
    ----------
    pts
        :func:`deletion_set` rows plus ``y`` (|Δ| of the model, or |ΔΨ|) and, unless
        ``direction`` is None, the raw ``score``.
    mod
        The imported ``compute_group_metrics`` module.
    direction
        ``score_direction`` of ``score``; None for the assay (no ρ).
    min_exon_variants
        Min deletions of an exon for its ρ.
    n_boot, seed
        Bootstrap replicates and RNG seed (multinomial exon weights).

    Returns
    -------
    tuple
        The summary row and the bootstrap replicates (boot, R, rho, rho_1nt, rho_3nt).
    """

    exons, codes = np.unique(pts["exon_id"].to_numpy().astype(str), return_inverse=True)
    n_exon = len(exons)
    y = pts["y"].to_numpy()
    is1 = (pts["group"] == GROUPS[0]).to_numpy()
    s1 = np.bincount(codes, weights=np.where(is1, y, 0.0), minlength=n_exon)
    s3 = np.bincount(codes, weights=np.where(is1, 0.0, y), minlength=n_exon)
    n1 = np.bincount(codes, weights=is1.astype(float), minlength=n_exon)
    n3 = np.bincount(codes, weights=(~is1).astype(float), minlength=n_exon)
    weights = np.random.default_rng(seed).multinomial(n_exon, np.full(n_exon, 1 / n_exon),
                                                      size=n_boot).astype(float)
    ratio = (weights @ s1 / (weights @ n1)) / (weights @ s3 / (weights @ n3))
    r_point = (s1.sum() / n1.sum()) / (s3.sum() / n3.sum())

    a, b = y[is1], y[~is1]
    mwu = mannwhitneyu(a, b, alternative="two-sided")
    row: dict[str, object] = {
        "R": r_point, "R_lo": float(np.quantile(ratio, 0.025)),
        "R_hi": float(np.quantile(ratio, 0.975)),
        "rho": None, "rho_lo": None, "rho_hi": None, "rho_pooled": None,
        "n_1nt": len(a), "n_3nt": len(b), "n_exon": n_exon, "n_exon_rho": None,
        **{c: None for g in GROUPS
           for c in (f"rho_{g}", f"rho_{g}_lo", f"rho_{g}_hi", f"n_exon_rho_{g}")},
        "mean_1nt": float(a.mean()), "mean_3nt": float(b.mean()),
        "median_1nt": float(np.median(a)), "median_3nt": float(np.median(b)),
        # U counts pairs with 1 nt > 3 nt (ties half): Cliff's δ of 3 nt vs 1 nt
        "cliffs_delta": 1 - 2 * float(mwu.statistic) / (len(a) * len(b)),
        "mwu_p": float(mwu.pvalue), "n_boot": n_boot, "seed": seed}
    rho_boot = np.full(n_boot, np.nan)
    rho_len_boot = {g: np.full(n_boot, np.nan) for g in GROUPS}
    if direction is not None:
        inclusion, loss = mod.orient_scores(pts["score"].to_numpy(), direction)
        delta = pts["delta_psi_pct"].to_numpy()
        res = mod.calculate_metrics(inclusion, loss, delta, delta <= SDV_PP, exons[codes],
                                    min_exon_variants, 20)
        exon_rho = mod._exon_correlations(inclusion, delta, codes, n_exon, min_exon_variants)
        rho_boot = np.array([mod._weighted_median(exon_rho, w.astype(np.int64))
                             for w in weights])
        assert np.isclose(mod._weighted_median(exon_rho, np.ones(n_exon, np.int64)),
                          res.values["median_exon_spearman"])
        row |= {"rho": res.values["median_exon_spearman"],
                "rho_lo": float(np.nanquantile(rho_boot, 0.025)),
                "rho_hi": float(np.nanquantile(rho_boot, 0.975)),
                "rho_pooled": res.values["pooled_spearman"],
                "n_exon_rho": res.n_exons_metric["median_exon_spearman"]}
        # ρ of each length alone: same exon codes and weights, so paired with the pooled ρ
        for g, mask in zip(GROUPS, (is1, ~is1)):
            exon_rho_g = mod._exon_correlations(inclusion[mask], delta[mask], codes[mask],
                                                n_exon, min_exon_variants)
            rho_len_boot[g] = np.array([mod._weighted_median(exon_rho_g, w.astype(np.int64))
                                        for w in weights])
            row |= {f"rho_{g}": mod._weighted_median(exon_rho_g, np.ones(n_exon, np.int64)),
                    f"rho_{g}_lo": float(np.nanquantile(rho_len_boot[g], 0.025)),
                    f"rho_{g}_hi": float(np.nanquantile(rho_len_boot[g], 0.975)),
                    f"n_exon_rho_{g}": int(np.isfinite(exon_rho_g).sum())}
    boot = pl.DataFrame({"boot": np.arange(n_boot), "R": ratio, "rho": rho_boot,
                         **{f"rho_{g}": v for g, v in rho_len_boot.items()}})
    return row, boot


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True,
                        help="compute_performance.load_scores model id, or 'measured' (assay)")
    parser.add_argument("--region", default="exonbody", choices=list(REGIONS),
                        help="exonbody (default): 3–99 nt from the nearest site; intron: "
                             "outside the motif, < 70 nt from the exon")
    parser.add_argument("--no-stop", action="store_true",
                        help="exon body: keep deletions without stop-codon gain only")
    parser.add_argument("--keep-ties", action="store_true",
                        help="exon body: also keep the exon-centre deletions (equal intact nt "
                             "to both sites; Fig. 1's gap_sets exonic set); default outdir "
                             "data/compute_del1v3.ties")
    parser.add_argument("--min-exon-variants", type=int, default=5,
                        help="min deletions of an exon for its ρ (default 5)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT,
                        help=f"exon-bootstrap replicates (default {N_BOOT})")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"bootstrap seed, shared by every model (default {SEED})")
    parser.add_argument("--outdir", default=None,
                        help="parent dir of <region>[_nostop]/<model>.tsv (default "
                             "<repo>/runs/deletion_bias/compute_del1v3[.ties].exact)")
    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                        help="csp052 exact-site readout (../exact_inputs.py scores + labels)")
    parser.add_argument("--data-dir", default=str(HERE.parent / "data"),
                        help="release data/ folder (default: the repo's data/)")
    args = parser.parse_args()
    if args.keep_ties and args.region != "exonbody":
        parser.error("--keep-ties: exon body only")
    sub = args.region + ("_nostop" if args.no_stop else "")
    parent = args.outdir or str(HERE.parent / "runs" / "deletion_bias" / ("compute_del1v3"
                                                 + (".ties" if args.keep_ties else "")
                                                 + (".exact" if args.exact else "")))
    outdir = Path(os.path.expandvars(os.path.expanduser(parent))) / sub
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.model}.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:
        sys.path.insert(0, str(METRICS))
        import exact_inputs
        exact_inputs.use_release_data(args.data_dir)
        exact_inputs.swap(compute_performance, ["PRED", "LAB_TSV", "REFINED", "MPRA", "FRAME",
                                                "STOP_GAIN", "SPLICEAI2_TSV"])
        exact_inputs.swap(sys.modules[__name__], ["MPRA"])
        # round 3: the extra arms' exact deletions, read as LAB_TSV models (a copy: the
        # exact_inputs map itself is not mutated)
        compute_performance.LAB_TSV = {**compute_performance.LAB_TSV, **exact_inputs.ARM_DEL}
        LOGGER.info("--exact: inputs from %s; + ARM_DEL %s", exact_inputs.EXACT_ROOT,
                    sorted(exact_inputs.ARM_DEL))

    mod = import_script("compute_group_metrics", METRICS_SCRIPT)
    pts = deletion_set(args.region, args.no_stop, args.keep_ties)
    if args.model == MEASURED:
        direction = None
        pts = pts.with_columns(pl.col("delta_psi_pct").abs().alias("y"))
    else:
        pts, direction = score_points(pts, args.model)
        pts = pts.with_columns(pl.col("score").abs().alias("y"))
        LOGGER.info("model %s (%s): %s deletions scored", args.model, direction,
                    f"{pts.height:,}")
    row, boot = bias_stats(pts, mod, direction, args.min_exon_variants, args.n_boot,
                           args.seed)
    out = pl.DataFrame([{"model": args.model, "region": sub, **row}])
    path = outdir / f"{args.model}.tsv"
    out.write_csv(path, separator="\t")
    boot.write_csv(outdir / f"{args.model}.boot.tsv", separator="\t")
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        LOGGER.info("wrote %s (+ .boot.tsv):\n%s", path,
                    out.select("model", "region", "R", "R_lo", "R_hi", "rho", "rho_lo",
                               "rho_hi", "rho_pooled", "cliffs_delta", "mwu_p"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
