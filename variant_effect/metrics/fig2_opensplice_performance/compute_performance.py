#!/usr/bin/env python3
"""COMPUTE: OpenSplice performance per variant group, one panel (SNVs or deletions).

For every x group of ``style.PANEL_GROUPS[--panel]`` and every model of ``style.MODELS``
(15 models: the 6 SpliceAI / Pangolin arm ensembles, OpenSplice's published
SpliceTransformer and AlphaGenome scores, SpliceAI2 from the official CLI scores in
``SPLICEAI2_TSV``, git-ignored, internal licence, and the AlphaGenome 16k / SpliceBERT /
SpliceTransformer base and lncRNA-FT scores of ``LAB_TSV``, SpliceBERT from its native
900/300 scorer, the others from the lab's scorer) it
computes the three metrics of the analysis repo's ``compute_group_metrics.py``: median
per-exon Spearman ρ, pooled Spearman ρ and auPRC of
SDVs (ΔΨ <= -50 pp). Point values only, no bootstrap. ``orient_scores`` and
``calculate_metrics`` are imported read-only from ``METRICS_SCRIPT`` (its ``main()`` is
guarded, so the import has no side effects): each model is oriented by its
``score_direction`` (published scores: ``inclusion_positive``), exons with < 5 variants
have no ρ, auPRC needs >= 20 SDVs and >= 20 non-SDVs.

* Region: **MaxEntScan** mode (``cutoffs.default.json``), as Fig. 1 and the Extended Data
  figures. SNVs: ``var_len_col=None``; deletions: ``var_len_col="del_len"`` (+ ``strand``),
  so a deletion is labelled by its deleted bases: splice site if any of them falls in a
  junction window. The stored ``partition``
  column (mpra mode) and the analysis repo's MPRA-calibrated windows are not used.
* SNV groups (:func:`add_groups`): all SNVs of each region, and the exonic-region SNVs by
  ANNOVAR ``exonicfunc_refgene`` (``IMPACT``; missense, stop codon = stop-gain + stop-loss,
  synonymous). An exonic coding SNV is in both "all" and its class.
* Deletion groups: 1 / 3 / 6 / 21 nt per region.
* ``--panel pooled`` (supplementary): all regions pooled, so ``region`` holds the variant
  type: all SNVs (``snv``), 1 / 3 / 6 / 21 nt deletions (``del``), and SNVs + those deletions
  merged (``all``; each exon's ρ then ranks its SNVs and deletions together). Arm-ensemble
  scores come from both ``PRED`` tables (disjoint variant keys).
* ``--panel pooled_class`` (supplementary, ``panel_performance_dots.py``): ``pooled``
  without the merged group, + every SNV inside the assayed exon under its ANNOVAR coding
  class (missense, stop codon, synonymous), the regions pooled (``snv``'s classes are exonic
  only; :func:`coding_classes`).
* ``--panel region_class`` (supplementary, ``panel_performance_dots.py --region``): the
  SNV and deletion groups of ``pooled_class`` within each MaxEntScan region: all SNVs,
  the exonic-region SNVs inside the assayed exon under their coding class, 1 / 3 / 6 / 21 nt
  deletions (the groups ``snv`` and ``del`` share with it are the same variants, so the same
  values). The splice-site region has no coding classes; its SNVs and deletions are split
  again by nearest junction (``site``: donor = 5′ splice site, acceptor = 3′; a variant in
  both windows goes to the nearer one), ``style.REGION_GROUPS``.
* ``--panel del1_stop`` (supplementary): the exonic 1 nt deletions by stop-codon gain
  (:func:`stop_status`, the Fig. 1 ``--no-stop`` rule): all, stop gain, and no stop
  (noncoding, or clean CDS without a stop in the shifted frame before the exon end), and
  other = everything but the stop gains (no stop + the partial-CDS / ambiguous-phase
  deletions; ``style.EXTRA_GROUPS``, the gain-dot panel's partition). Stop gain, no stop and
  other keep only the exons with >= ``--min-exon-variants`` deletions of that subset (the
  exons with a per-exon ρ), so n, pooled ρ and auPRC count the same exons as the median ρ;
  all is not filtered.
* ``exon_id`` is the exon key (= the analysis repo's ``exon_key``).
* ``--with-jointbase`` (csp038, opt-in): ``style.MODELS`` + joint-base (``style.JOINTBASE``,
  ``LAB_TSV``), for ``--set joint`` of ``panel_performance_bars.py``. It needs an
  ``--outdir`` outside this folder's ``data/compute`` (normally
  ``style.JOINT_DIR / "data/compute/opensplice"``), so the default tables never change.
* ``--with-lncbase`` (csp040, opt-in, as ``--with-jointbase``): + lncRNA-only
  (``style.LNCBASE``, ``LAB_TSV``), for ``--set lnconly``; ``--outdir`` normally
  ``style.LNC_DIR / "data/compute/opensplice"``.
* ``--exact`` (csp052): OpenSplice's exact-site readout. ``PRED``, ``LAB_TSV``, ``REFINED``,
  ``MPRA``, ``FRAME``, ``STOP_GAIN`` and ``SPLICEAI2_TSV`` are swapped for the
  ``../exact_inputs.py`` entries (GNAO1_e2 donor fixed), the models without an exact file
  (the mRNA-FT arms) are left out, default ``--outdir`` ``data/compute.exact``. Not with
  ``--with-jointbase`` / ``--with-lncbase``.

Writes ``<outdir>/<panel>.metrics.tsv`` (region, group, model, metric, value, n, n_pos,
n_exons_total, n_exons_metric, n_eligible, n_exons_eligible) and a timestamped log beside
it. ``n_eligible`` / ``n_exons_eligible`` = the variants / exons the metric uses, the same
for every model (median ρ: the exons with >= ``--min-exon-variants`` variants of the group
and the variants in them; pooled ρ, auPRC: every variant, = n / n_exons_total);
``n_exons_metric`` = the exons with a finite ρ, which tied scores can make smaller per model
(AG's published scores).
``partition_expr``, ``stop_status`` and ``load_published`` are copied from
``fig1_1nt3nt_deletions/deletions.py`` / ``archived/extended_fig_opensplice_by_variant/snvs.py``.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shlex
import sys
import time
from pathlib import Path
from types import ModuleType

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (ANALYSIS, EXTRA_GROUPS, HERE, JOINT_DIR, JOINTBASE, LNC_DIR,  # noqa: E402
                   LNCBASE, MODELS, PANEL_GROUPS)

LOGGER = logging.getLogger("compute_performance")
COMPUTE_DIR = HERE / "data" / "compute"  # default --outdir
FT = ANALYSIS / "analysis/spliceai-pangolin_FT"
MPRA = FT / "mpra-eval/eval_opensplice_del/inputs/opensplice.mpra.partitioned.parquet"
FRAME = MPRA.parent / "deletion_frame.parquet"  # coding frame class of every deletion
# stop-codon gain of the clean-CDS deletions, from fig1_1nt3nt_deletions/stop_gain.py (the
# Fig. 1 --no-stop rule); rerun it there if missing
STOP_GAIN = HERE.parent / "fig1_1nt3nt_deletions/data/stop_gain/stop_gain.tsv"
CLEAN_CDS = ("frameshift", "aligned", "straddling")  # Fig. 1 style.FRAME_SUFFIX keys
PRED: dict[str, Path] = {  # panel -> arm-ensemble predictions (variant_key, model, score)
    "snv": FT / "performance-by-variant-type/results/opensplice/predictions/predictions.parquet",
    "del": FT / "mpra-eval/eval_opensplice_del/inputs/predictions.parquet",
}
METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "helpers/compute_group_metrics.py"  # release copy
REFINED = ANALYSIS / "data/benchmark-MPRA/opensplice.refined.GRCh38.tsv"  # OpenSplice table
IMPACT = (ANALYSIS / "data/benchmark-MPRA/analysis/protein-level-change"
          / "opensplice.protein_impact.tsv")  # ANNOVAR refGeneWithVer, key = variant_id
PARTITION_SKILL = Path(__file__).resolve().parents[1] / "partition/loris_partition_variants"  # release
N_SNV = 306_343  # mut_type == "sub"
N_DEL: dict[int, int] = {1: 71_810, 3: 72_638, 6: 71_340, 21: 67_973}  # per del_len
SDV_PP = -50.0  # SDV: measured ΔΨ <= -50 pp (as grouped_variants.parquet ``sdv``)
PUBLISHED: dict[str, str] = {  # model -> OpenSplice's in-table score column (genome context)
    "spt.published_genome": "splicetransformer_genome__splice_transformer_genomic_delta_mean",
    "ag.published_genome": "alphagenome_genome__mean_delta_splice",
}
SPLICEAI2 = "spliceai2.base.ens"
# official CLI scores (Illumina's exact-site rule), git-ignored (internal licence)
SPLICEAI2_TSV = (HERE.parents[1] / "supplementary_materials/spliceai2-eval/scores"
                 / "opensplice.spliceai2_cli_scores.tsv.gz")
# lncrna_ft set: the lab's scorer (Δdonor + Δacceptor at the exon's annotated sites) on every
# OpenSplice variant, inclusion-positive. AlphaGenome: csp027 single weights at 16k context.
# SpliceBERT: the native 900/300 scorer (900-nt windows, central 300 nt, the SpliceBERT
# GTEx geometry; Δdonor + Δacceptor as above), 5-model ensembles: the GTEx (mRNA) models
# (base, csp033) vs mlm-mrna-lncrna-ft, those models fine-tuned on lncRNA (FT,
# analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft). Until 2026-10-26 (backup 8634c72):
# csp002 v1 lab-scorer (1024 nt) ensembles, GTEx (base) / mlm-lncrna-ft (FT)
SB_FT = ANALYSIS / "analysis/splicebert_ft/csp040.mlm-mrna-lncrna-ft"
LAB_TSV: dict[str, Path] = {
    "ag.base.S16384": ANALYSIS / "analysis/alphagenome_ft/mpra-eval/eval_opensplice/preds"
    / "ag.base.S16384.tsv",
    "ag.decFT.lr5e-4.S16384": ANALYSIS / "analysis/alphagenome_ft/mpra-eval/eval_opensplice"
    / "preds/ag.decFT.lr5e-4.S16384.tsv",
    "splicebert.base.ens": ANALYSIS / "analysis/splicebert_ft/csp033.gtex_native_opensplice"
    / "preds/splicebert.gtex.ens.tsv",
    "splicebert.lncrna.ens": SB_FT / "preds/opensplice/splicebert.mlm-mrna-lncrna-ft.ens.tsv",
    # SpliceTransformer: the converted published weights (base) vs csp045's full fine-tune
    # (lr 1e-4, best.lncrna.pt), native 9 kb input, the same scorer. Until 2026-11-03
    # (backup 8e855e9): csp026's frozen-encoder FT spt.frozenFT.lr3e-4
    "spt.base": ANALYSIS / "analysis/sptransformer_ft/mpra-eval/eval_opensplice/preds"
    / "spt.base.tsv",
    "spt.fullFT.lr1e-4": ANALYSIS / "analysis/sptransformer_ft"
    / "csp045.sptransformer_lncRNA_LoRA-full/mpra-eval/eval_opensplice/preds"
    / "spt.fullFT.lr1e-4.tsv",
    # joint-base (csp038, --with-jointbase only): 5-seed member mean, the same scorer; SNVs
    # from dev/cisplice-bases + deletions, merged by JOINT_DIR's score_all.sh
    JOINTBASE: JOINT_DIR / "data/scores/opensplice/jointbase.ens.tsv",
    # lncRNA-only (csp040, --with-lncbase only): 5-seed member mean, the same scorer, every
    # SNV + deletion (LNC_DIR's score_all.sh)
    LNCBASE: LNC_DIR / "data/scores/opensplice/lncbase.ens.tsv",
}
CODING: dict[str, str] = {  # exonicfunc_refgene -> group
    "nonsynonymous SNV": "missense", "stopgain": "stop", "stoploss": "stop",
    "synonymous SNV": "synonymous",
}


def import_script(name: str, path: Path) -> ModuleType:
    """Import a Python file as a module (read-only; no ``sys.path`` change)."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve string annotations via sys.modules
    spec.loader.exec_module(mod)
    return mod


def partition_expr(var_len_col: str | None) -> pl.Expr:
    """MaxEntScan-mode region expression from the partition skill (imported read-only)."""

    path = PARTITION_SKILL / "scripts" / "partition_variants.py"
    mod = import_script("partition_variants", path)
    cut = json.loads((PARTITION_SKILL / "cutoffs.default.json").read_text())
    assert cut["mode"] == "maxentscan", cut
    LOGGER.info("partition: %s, cutoffs %s, var_len_col=%s", path,
                {k: cut[k] for k in ("a_ex", "a_in", "d_ex", "d_in")}, var_len_col)
    return mod.partition_expr("dist_to_acceptor", "dist_to_donor", cut,
                              var_len_col=var_len_col)


def load_variants(panel: str) -> pl.DataFrame:
    """OpenSplice SNVs or 1 / 3 / 6 / 21 nt deletions with region, measured ΔΨ and SDV label.

    Returns
    -------
    pl.DataFrame
        variant_id, exon_id, region, del_len (null for SNVs), delta_psi_pct, sdv, in_exon
        (inside the assayed exon: OpenSplice's ``region_label`` is "exon"), site (nearest
        junction, ``"acceptor"`` if ``|dist_to_acceptor| <= |dist_to_donor|`` else
        ``"donor"``, the partition skill's ``nearest_site``).
    """

    if panel in ("pooled", "pooled_class"):  # both variant types, region := type
        out = pl.concat([load_variants(p).with_columns(pl.lit(p).alias("region"))
                         for p in PRED])
        assert out["variant_id"].is_unique().all()
        return out
    if panel == "region_class":  # both variant types, each in its MaxEntScan region
        out = pl.concat([load_variants(p) for p in PRED])
        assert out["variant_id"].is_unique().all()
        return out
    mpra = pl.read_parquet(MPRA, columns=["variant_id", "exon_id", "mut_type", "del_len",
                                          "dist_to_acceptor", "dist_to_donor", "strand",
                                          "region_label", "delta_psi_pct"])
    if panel == "snv":
        mpra = mpra.filter(pl.col("mut_type") == "sub").with_columns(
            partition_expr(None).alias("region"))
        assert mpra.height == N_SNV, mpra.height
    else:
        mpra = mpra.filter(pl.col("del_len").is_in(list(N_DEL))).with_columns(
            partition_expr("del_len").alias("region"))
        counts = dict(mpra.group_by("del_len").len().iter_rows())
        assert counts == N_DEL, counts
    # nearest junction, the partition skill's nearest_site rule (its main(); ties: acceptor)
    nearest_acc = pl.col("dist_to_acceptor").abs() <= pl.col("dist_to_donor").abs()
    out = mpra.select("variant_id", "exon_id", "region", "del_len", "delta_psi_pct",
                      (pl.col("delta_psi_pct") <= SDV_PP).alias("sdv"),
                      (pl.col("region_label") == "exon").alias("in_exon"),
                      pl.when(nearest_acc).then(pl.lit("acceptor")).otherwise(pl.lit("donor"))
                      .alias("site"))
    assert out["variant_id"].is_unique().all()
    assert out.drop("del_len").null_count().sum_horizontal().item() == 0
    LOGGER.info("%s: %s variants from %s, %s exons, %s SDVs", panel, f"{out.height:,}", MPRA,
                out["exon_id"].n_unique(), f"{out['sdv'].sum():,}")
    return out


def stop_status(variants: pl.DataFrame, frame_path: Path = FRAME,
                stop_path: Path = STOP_GAIN) -> pl.DataFrame:
    """Add the stop-codon gain status ``reason`` of every deletion.

    ``reason`` is ``"kept"`` (noncoding, or clean CDS with ``stop_gain == False`` in
    ``stop_path``), ``"stop_gain"``, ``"undetermined"`` (``stop_gain`` null: the junction
    codon is not complete in the exon) or ``"other"`` (partial CDS or ambiguous phase, so
    stop gain cannot be ruled out).

    Parameters
    ----------
    variants
        Deletions with ``variant_id`` and ``region``.
    frame_path
        ``deletion_frame.parquet`` (variant_key, frame_class).
    stop_path
        ``stop_gain.tsv`` (variant_id, frame_class, stop_gain).

    Returns
    -------
    pl.DataFrame
        ``variants`` plus ``reason``.
    """

    frame = pl.read_parquet(frame_path, columns=["variant_key", "frame_class"])
    stop = pl.read_csv(stop_path, separator="\t", columns=["variant_id", "frame_class",
                                                           "stop_gain"],
                       schema_overrides={"stop_gain": pl.Boolean})
    out = (
        variants.join(frame, left_on="variant_id", right_on="variant_key", how="inner",
                      validate="1:1", maintain_order="left")
        .join(stop.rename({"frame_class": "stop_frame"}), on="variant_id", how="left",
              validate="1:1", maintain_order="left")
    )
    assert out.height == variants.height, (out.height, variants.height)
    # every clean-CDS deletion has a stop_gain row of the same class (else stale TSV)
    clean = pl.col("frame_class").is_in(list(CLEAN_CDS))
    assert out.select((clean == pl.col("stop_frame").is_not_null()).all()).item(), \
        f"{stop_path} does not match the clean-CDS deletions: rerun stop_gain.py"
    assert out.filter(clean).select((pl.col("frame_class") == pl.col("stop_frame")).all()) \
        .item(), f"{stop_path}: frame classes differ, rerun stop_gain.py"
    out = out.with_columns(
        pl.when(pl.col("frame_class") == "noncoding").then(pl.lit("kept"))
        .when(pl.col("frame_class") == "other").then(pl.lit("other"))
        .when(pl.col("stop_gain").is_null()).then(pl.lit("undetermined"))
        .when(pl.col("stop_gain")).then(pl.lit("stop_gain"))
        .otherwise(pl.lit("kept")).alias("reason"))
    LOGGER.info("stop-codon gain (%s, %s), deletions per reason:\n%s", frame_path, stop_path,
                out.group_by("region", "reason").len()
                .pivot(on="reason", index="region", values="len").fill_null(0).sort("region"))
    return out.select(*variants.columns, "reason")


def coding_classes(snv: pl.DataFrame, region: str | None = None) -> pl.DataFrame:
    """The SNVs of ``region`` (``None``: every region) under their ANNOVAR coding class.

    ``group`` = :data:`CODING` of ``exonicfunc_refgene`` (``IMPACT``); the other SNVs (UTR,
    start-loss, unknown, ...) are dropped. So are the SNVs outside the assayed exon
    (``in_exon`` false: the intronic region and the splice-site region's intron side): they
    are never split by class, since their class is another RefSeq isoform's.

    Returns
    -------
    pl.DataFrame
        The coding rows of ``snv`` (its columns) plus ``group``.
    """

    impact = pl.read_csv(IMPACT, separator="\t", infer_schema_length=0,
                         columns=["key", "exonicfunc_refgene"])
    joined = snv.join(impact, left_on="variant_id", right_on="key", how="left",
                      validate="1:1")
    assert joined["exonicfunc_refgene"].null_count() == 0, "SNVs missing from IMPACT"
    if region is not None:
        joined = joined.filter(pl.col("region") == region)
    func = pl.col("exonicfunc_refgene")
    LOGGER.info("%s SNVs by exonicfunc_refgene (IMPACT %s):\n%s",
                f"{region}-region" if region else "all-region", IMPACT,
                joined.group_by("exonicfunc_refgene").len().sort("len", descending=True))
    return (joined.filter(pl.col("in_exon") & func.is_in(list(CODING)))
            .with_columns(func.replace_strict(CODING).alias("group"))
            .select(*snv.columns, "group"))


def add_groups(variants: pl.DataFrame, panel: str,
               min_exon_variants: int = 5) -> pl.DataFrame:
    """Long table of (variant, x group): ``variants`` plus ``group``.

    snv: every SNV as ``"all"`` of its region; the exonic-region SNVs again under their
    ANNOVAR class (:func:`coding_classes`; others, e.g. UTR / start-loss / unknown, in "all"
    only). del: ``f"{del_len}nt"``. Only the (region, group) pairs of
    ``style.PANEL_GROUPS[panel]`` (+ ``style.EXTRA_GROUPS[panel]``) are kept. pooled:
    ``"all"`` SNVs and ``f"{del_len}nt"`` deletions under their type, and every variant once
    more under ``("all", "all")``. pooled_class: pooled's typed groups, and every SNV (all
    regions) again under its coding class instead of the merged group. region_class: snv's "all" and the exonic coding
    classes, del's groups, and the splice-site variants again by nearest junction
    (``site``): ``"donor"`` / ``"acceptor"`` SNVs, ``f"{site}_{del_len}nt"`` deletions.
    del1_stop: the 1 nt deletions by :func:`stop_status` as ``"1nt_all"``, ``"1nt_stop"``
    (stop gain), ``"1nt_nostop"`` (kept) and ``"1nt_other"`` (everything but the stop
    gains); the last three only in the (region, exon) pairs with >= ``min_exon_variants``
    deletions of that subset.
    """

    if panel == "snv":
        out = pl.concat([variants.with_columns(pl.lit("all").alias("group")),
                         coding_classes(variants, "exonic")])
    elif panel in ("pooled", "pooled_class"):
        typed = variants.with_columns(
            pl.when(pl.col("region") == "snv").then(pl.lit("all"))
            .otherwise(pl.col("del_len").cast(pl.String) + "nt").alias("group"))
        extra = (variants.with_columns(pl.lit("all").alias("region"),
                                       pl.lit("all").alias("group")) if panel == "pooled"
                 else coding_classes(variants.filter(pl.col("region") == "snv")))
        out = pl.concat([typed, extra])
    elif panel == "region_class":
        snv = pl.col("del_len") == 0  # SNVs: del_len 0
        length = pl.col("del_len").cast(pl.String) + "nt"
        out = pl.concat([
            variants.with_columns(pl.when(snv).then(pl.lit("all")).otherwise(length)
                                  .alias("group")),
            variants.filter(pl.col("region") == "splice_site")
            .with_columns(pl.when(snv).then(pl.col("site"))
                          .otherwise(pl.col("site") + "_" + length).alias("group")),
            coding_classes(variants.filter(snv))])  # splice-site classes: not in PANEL_GROUPS
    elif panel == "del1_stop":  # FRAME / STOP_GAIN read now (--exact swaps them)
        del1 = stop_status(variants.filter(pl.col("del_len") == 1), FRAME, STOP_GAIN)
        subsets = [("1nt_all", del1)]
        reason = pl.col("reason")
        for group, expr in (("1nt_stop", reason == "stop_gain"), ("1nt_nostop", reason == "kept"),
                            ("1nt_other", reason != "stop_gain")):
            sub = del1.filter(expr)
            exons = (sub.group_by("region", "exon_id").len()
                     .filter(pl.col("len") >= min_exon_variants).select("region", "exon_id"))
            LOGGER.info("%s: (region, exon) pairs with >= %d of its 1 nt deletions:\n%s",
                        group, min_exon_variants, exons.group_by("region").len().sort("region"))
            subsets.append((group, sub.join(exons, on=["region", "exon_id"], how="semi",
                                            maintain_order="left")))
        out = pl.concat([
            frame.select(*variants.columns).with_columns(pl.lit(group).alias("group"))
            for group, frame in subsets])
    else:
        out = variants.with_columns((pl.col("del_len").cast(pl.String) + "nt").alias("group"))
    keep = pl.DataFrame(PANEL_GROUPS[panel] + EXTRA_GROUPS.get(panel, ()),
                        schema=["region", "group"], orient="row")
    out = out.join(keep, on=["region", "group"], how="semi")
    LOGGER.info("%s groups:\n%s", panel,
                out.group_by("region", "group")
                .agg(pl.len().alias("n"), pl.col("sdv").sum().alias("n_sdv"),
                     pl.col("exon_id").n_unique().alias("n_exon"))
                .join(keep.with_row_index("order"), on=["region", "group"]).sort("order"))
    return out


def load_published(model: str) -> pl.DataFrame:
    """OpenSplice's published score of ``model`` (a ``PUBLISHED`` key; inclusion-oriented).

    Returns
    -------
    pl.DataFrame
        variant_key, score (one row per OpenSplice variant).
    """

    col = PUBLISHED[model]
    pred = (pl.read_csv(REFINED, separator="\t", columns=["variant_id", col],
                        infer_schema_length=0)
            .select(pl.col("variant_id").alias("variant_key"),
                    pl.col(col).cast(pl.Float64).alias("score")))
    LOGGER.info("model %s (published, %s): %s rows from %s", model, col,
                f"{pred.height:,}", REFINED)
    return pred


def load_scores(panel: str, model: str) -> tuple[pl.DataFrame, str]:
    """Scores of one model for one panel: (variant_key, score) and its score direction."""

    if model == SPLICEAI2:  # one CLI file, every SNV and deletion (inclusion-oriented)
        pred = (pl.read_csv(SPLICEAI2_TSV, separator="\t", columns=["variant_id", "score"])
                .rename({"variant_id": "variant_key"}))
        LOGGER.info("model %s (official CLI): %s rows from %s", model, f"{pred.height:,}",
                    SPLICEAI2_TSV)
        return pred, "inclusion_positive"
    if model in LAB_TSV:  # one file per model, every SNV and deletion (inclusion-oriented)
        pred = (pl.read_csv(LAB_TSV[model], separator="\t", columns=["variant_id", "score"],
                            schema_overrides={"score": pl.Float64})
                .rename({"variant_id": "variant_key"}))
        LOGGER.info("model %s (LAB_TSV): %s rows from %s", model, f"{pred.height:,}",
                    LAB_TSV[model])
        return pred, "inclusion_positive"
    if model in PUBLISHED:
        return load_published(model), "inclusion_positive"  # OpenSplice's deltas
    paths = (list(PRED.values()) if panel in ("pooled", "pooled_class", "region_class")
             else [PRED["del" if panel == "del1_stop" else panel]])
    pred = (pl.concat([pl.scan_parquet(p) for p in paths]).filter(pl.col("model") == model)
            .select("variant_key", "score", "score_direction").collect())
    directions = pred["score_direction"].unique().to_list()
    assert len(directions) == 1, directions
    LOGGER.info("model %s: %s rows from %s, %s", model, f"{pred.height:,}", paths,
                directions[0])
    return pred.select("variant_key", "score"), directions[0]


def group_metrics(grouped: pl.DataFrame, model: str, direction: str, mod: ModuleType,
                  min_exon_variants: int, min_class_count: int) -> list[dict[str, object]]:
    """Point metrics of one model in every (region, group) of ``grouped``.

    Parameters
    ----------
    grouped
        Long (variant, group) table with exon_id, region, group, delta_psi_pct, sdv, score.
    model
        Model id (recorded in the rows).
    direction
        ``score_direction`` of the raw score (``mod.orient_scores``).
    mod
        The imported ``compute_group_metrics`` module.
    min_exon_variants, min_class_count
        ``mod.calculate_metrics`` thresholds.

    Returns
    -------
    list of dict
        One row per (region, group, metric). ``n_eligible`` / ``n_exons_eligible``: the
        variants / exons the metric uses, the same for every model (median ρ: the exons with
        >= ``min_exon_variants`` variants of the group, as ``mod.calculate_metrics``, and the
        variants in them; pooled ρ, auPRC: every variant). A model's ``n_exons_metric`` can be
        smaller (an exon whose scores are all tied has no ρ).
    """

    rows: list[dict[str, object]] = []
    for (region, group), frame in grouped.group_by("region", "group", maintain_order=True):
        inclusion, loss = mod.orient_scores(frame["score"].to_numpy(), direction)
        sdv = frame["sdv"].to_numpy()
        res = mod.calculate_metrics(inclusion, loss, frame["delta_psi_pct"].to_numpy(), sdv,
                                    frame["exon_id"].to_numpy(), min_exon_variants,
                                    min_class_count)
        eligible = frame.group_by("exon_id").len().filter(pl.col("len") >= min_exon_variants)
        for metric in mod.METRICS:
            per_exon = metric == "median_exon_spearman"
            rows.append({"region": region, "group": group, "model": model, "metric": metric,
                         "value": res.values[metric], "n": frame.height,
                         "n_pos": int(sdv.sum()), "n_exons_total": res.n_exons_total,
                         "n_exons_metric": res.n_exons_metric[metric],
                         "n_eligible": int(eligible["len"].sum()) if per_exon else frame.height,
                         "n_exons_eligible": (eligible.height if per_exon
                                              else res.n_exons_total)})
    return rows


def compute(grouped: pl.DataFrame, panel: str, models: tuple[str, ...],
            min_exon_variants: int = 5, min_class_count: int = 20) -> pl.DataFrame:
    """Join each model's scores 1:1 (full coverage asserted) and compute the metrics."""

    mod = import_script("compute_group_metrics", METRICS_SCRIPT)
    LOGGER.info("metrics from %s: %s", METRICS_SCRIPT, mod.METRICS)
    ids = grouped.select("variant_id").unique()
    rows: list[dict[str, object]] = []
    for model in models:
        t0 = time.time()
        scores, direction = load_scores(panel, model)
        assert scores["variant_key"].is_unique().all(), model
        scored = ids.join(scores, left_on="variant_id", right_on="variant_key", how="left",
                          validate="1:1")
        missing = scored["score"].null_count() + scored["score"].is_nan().sum()
        assert missing == 0, f"{model}: {missing} of {ids.height} variants have no score"
        points = grouped.join(scored, on="variant_id", how="inner", validate="m:1")
        assert points.height == grouped.height, (points.height, grouped.height)
        rows += group_metrics(points, model, direction, mod, min_exon_variants,
                              min_class_count)
        LOGGER.info("model %s: %d groups in %.1fs", model, points.n_unique(["region", "group"]),
                    time.time() - t0)
    return pl.DataFrame(rows)


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panel", required=True, choices=list(PANEL_GROUPS),
                        help="snv: SNVs; del: 1 / 3 / 6 / 21 nt deletions; pooled: all regions "
                             "pooled, SNVs / deletions / both merged; pooled_class: all "
                             "regions pooled, SNVs (+ coding classes) / deletions; "
                             "region_class: pooled_class per region; del1_stop: "
                             "exonic 1 nt deletions by stop-codon gain")
    parser.add_argument("--outdir", default=None,
                        help="output dir for <panel>.metrics.tsv and the log (default "
                             f"{COMPUTE_DIR}[.exact])")
    parser.add_argument("--min-exon-variants", type=int, default=5,
                        help="min variants of an exon for its ρ (default 5)")
    parser.add_argument("--min-class-count", type=int, default=20,
                        help="min SDVs and non-SDVs for auPRC (default 20)")
    parser.add_argument("--with-jointbase", action="store_true",
                        help=f"also {JOINTBASE} (csp038; opt-in, needs an --outdir outside "
                             f"{COMPUTE_DIR}, e.g. {JOINT_DIR / 'data/compute/opensplice'})")
    parser.add_argument("--with-lncbase", action="store_true",
                        help=f"also {LNCBASE} (csp040; opt-in, needs an --outdir outside "
                             f"{COMPUTE_DIR}, e.g. {LNC_DIR / 'data/compute/opensplice'})")
    parser.add_argument("--exact", action="store_true", default=True,  # release copy: exact only
                        help="csp052 exact-site readout: ../exact_inputs.py scores + labels, "
                             "in-scope models only, default --outdir data/compute.exact")
    args = parser.parse_args()
    if args.exact and (args.with_jointbase or args.with_lncbase):
        parser.error("--exact: no exact scores for joint-base / lncRNA-only")
    outdir = Path(os.path.expandvars(os.path.expanduser(
        args.outdir or str(COMPUTE_DIR) + (".exact" if args.exact else ""))))
    if args.with_jointbase and outdir.resolve() == COMPUTE_DIR:  # keep the default tables
        parser.error(f"--with-jointbase needs an --outdir outside {COMPUTE_DIR}")
    if args.with_lncbase and outdir.resolve() == COMPUTE_DIR:
        parser.error(f"--with-lncbase needs an --outdir outside {COMPUTE_DIR}")
    models = (*MODELS, JOINTBASE) if args.with_jointbase else MODELS
    if args.with_lncbase:
        models = (*models, LNCBASE)
    if args.exact:  # the mRNA-FT arms have no exact scores
        models = tuple(m for m in models if ".mrna." not in m)
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / f"{args.panel}.metrics.{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log)])
    t0 = time.time()
    LOGGER.info("cmd: %s", " ".join(map(shlex.quote, sys.argv)))
    LOGGER.info("cwd: %s", os.getcwd())
    LOGGER.info("log: %s", log)
    if args.exact:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import exact_inputs
        exact_inputs.swap(sys.modules[__name__], ["PRED", "LAB_TSV", "REFINED", "MPRA",
                                                   "FRAME", "STOP_GAIN", "SPLICEAI2_TSV"])
        LOGGER.info("--exact: inputs from %s; not computed (no exact scores): %s",
                    exact_inputs.EXACT_ROOT, [m for m in MODELS if m not in models])

    grouped = add_groups(load_variants(args.panel), args.panel, args.min_exon_variants)
    metrics = compute(grouped, args.panel, models, args.min_exon_variants,
                      args.min_class_count)
    # n is a property of the group, not the model: every model scores the same variants
    n_models = metrics.group_by("region", "group").agg(pl.col("n").n_unique().alias("k"))
    assert (n_models["k"] == 1).all(), n_models
    # sign check: splice-site variants carry the strongest effects, so ρ must be clearly > 0
    ss = metrics.filter((pl.col("region") == "splice_site")
                        & (pl.col("metric") == "pooled_spearman"))
    assert (ss["value"] > 0.1).all(), ss
    if args.panel in ("pooled", "pooled_class"):  # every SNV / deletion of the study
        n = {(r, g): k for r, g, k in metrics.select("region", "group", "n").unique().iter_rows()}
        expected = {("snv", "all"): N_SNV, **{("del", f"{k}nt"): v for k, v in N_DEL.items()}}
        if args.panel == "pooled":
            expected[("all", "all")] = N_SNV + sum(N_DEL.values())
        assert {k: n.get(k) for k in expected} == expected, n
    order = pl.DataFrame(PANEL_GROUPS[args.panel] + EXTRA_GROUPS.get(args.panel, ()),
                         schema=["region", "group"], orient="row").with_row_index("order")
    metrics = (metrics.join(order, on=["region", "group"])
               .with_columns(pl.col("model").replace_strict(
                   {m: i for i, m in enumerate(models)}, return_dtype=pl.Int64)
                   .alias("model_order"))
               .sort("order", "model_order", "metric").drop("order", "model_order"))
    out = outdir / f"{args.panel}.metrics.tsv"
    metrics.write_csv(out, separator="\t")
    LOGGER.info("wrote %s (%d rows)", out, metrics.height)
    LOGGER.info("median per-exon Spearman ρ:\n%s",
                metrics.filter(pl.col("metric") == "median_exon_spearman")
                .pivot(on="model", index=["region", "group", "n"], values="value"))
    LOGGER.info("done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
